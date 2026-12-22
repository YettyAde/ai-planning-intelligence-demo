"""Test the forecast on the last 26 history weeks, always forecasting from past data only.

Starting points move forward one week at a time. At each one everything is refitted
(cleaning, baseline, lift, dip) and the next 4 weeks are forecast.

Usage: python pipeline/backtest.py
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one thread per worker, so workers do not compete

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.forecast import KEY, ROOT, WEEK, load_inputs, run  # noqa: E402

TEST_WEEKS = 26
AHEAD = 4


def origins(last_week):
    """Every Monday from which all 4 forecast weeks fall inside the test window."""
    first = last_week - (TEST_WEEKS - 1) * WEEK
    return list(pd.date_range(first, periods=TEST_WEEKS - AHEAD + 1, freq="W-MON"))


def forecast_from(origin, inputs=None):
    """Forecast 4 weeks from one starting point and attach what actually sold."""
    sales, promos, master = inputs or load_inputs()
    result = run(sales, promos, master, origin, AHEAD)
    out = result["forecast"].merge(
        sales[[*KEY, "week_start", "units_sold"]], on=[*KEY, "week_start"], validate="1:1")
    non_standard = result["methods"].query("method != 'Holt-Winters'")
    return out.assign(origin=origin), non_standard.assign(origin=origin)


def score(actual, predicted):
    """WAPE, MAPE (weeks with sales only) and bias, all as shares of actual units."""
    error = predicted - actual
    sold = actual > 0
    return {
        "wape": error.abs().sum() / actual.sum(),
        "mape": (error[sold].abs() / actual[sold]).mean(),
        "bias": error.sum() / actual.sum(),
        "actual_units": int(actual.sum()),
        "pair_weeks": len(actual),
    }


def accuracy(results):
    cuts = [("Overall", "All channels", results),
            ("Promo weeks", "All channels", results[results.on_promo == 1])]
    cuts += [("By channel", channel, g) for channel, g in results.groupby("channel")]
    rows = [{"scope": scope, "channel": channel, "model": label, **score(g.units_sold, g[column])}
            for scope, channel, g in cuts
            for label, column in (("Forecast", "forecast"), ("Seasonal naive", "naive"))]
    return pd.DataFrame(rows)


def override_bias(overrides, sales):
    merged = overrides.merge(sales, on=[*KEY, "week_start"], validate="1:1")
    totals = merged.groupby("channel", as_index=False)[["manual_override_units", "units_sold"]].sum()
    totals["bias"] = totals.manual_override_units / totals.units_sold - 1
    return totals


def main(out_dir=ROOT / "outputs"):
    sales, _, _ = load_inputs()
    starts = origins(sales.week_start.max())
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        parts = list(pool.map(forecast_from, starts))
    results = pd.concat([p[0] for p in parts], ignore_index=True)
    non_standard = pd.concat([p[1] for p in parts], ignore_index=True)

    out_dir = Path(out_dir)
    table = accuracy(results)
    table.to_parquet(out_dir / "accuracy.parquet", index=False)
    results.to_parquet(out_dir / "backtest.parquet", index=False)  # stores.py scores the stores on the same weeks
    overrides = pd.read_csv(ROOT / "data/planner_adjustments.csv", parse_dates=["week_start"])
    bias = override_bias(overrides, sales)
    bias.to_parquet(out_dir / "override_bias.parquet", index=False)
    return table, bias, results, non_standard


if __name__ == "__main__":
    table, bias, _, non_standard = main()
    print(table.round(3).to_string(index=False))
    print(bias.round(3).to_string(index=False))
    print(non_standard.groupby([*KEY, "method"]).size().to_string())
