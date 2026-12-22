"""Stage 2, replenishment: project stock week by week and flag stockout and overstock risk.

End of week stock = previous end + allocation receipts + open PO receipts - forecast.
A negative balance is demand that cannot be filled; it carries forward until supply catches up.

Usage: python pipeline/radar.py  (after forecast.py and allocation.py)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import allocation  # noqa: E402

KEY = ["sku_id", "channel"]
WEEK = pd.Timedelta(weeks=1)
AHEAD = 4  # weeks of forecast used to turn units into weeks of supply
MAX_WEEKS = 12
SEASON_END_WEEKS = 4
SEASON_END = pd.Timestamp("2027-06-21")


def average_ahead(forecast):
    """Average forecast of the next 4 weeks; the last weeks use the final 4 weeks of the horizon."""
    n = len(forecast)
    starts = [min(i + 1, max(n - AHEAD, 0)) for i in range(n)]
    return np.array([forecast[s : s + AHEAD].mean() for s in starts])


def project(forecast, inventory, pos, shipped):
    """One row per pair and week, with every movement and the closing stock."""
    out = forecast.sort_values([*KEY, "week_start"], ignore_index=True)
    po = pos.groupby([*KEY, "expected_week"]).qty.sum().rename("po_receipts")
    built = shipped.groupby([*KEY, "week_start"]).units.sum().rename("allocation_receipts")
    out = out.merge(built.reset_index(), on=[*KEY, "week_start"], how="left")
    out = out.merge(po.reset_index().rename(columns={"expected_week": "week_start"}),
                    on=[*KEY, "week_start"], how="left")
    out = out.merge(inventory, on=KEY, validate="m:1")
    out[["po_receipts", "allocation_receipts"]] = out[["po_receipts", "allocation_receipts"]].fillna(0)
    change = out.allocation_receipts + out.po_receipts - out.forecast
    out["end_units"] = out.on_hand_units + change.groupby([out.sku_id, out.channel]).cumsum()
    out["start_units"] = out.end_units - change
    ahead = out.groupby(KEY).forecast.transform(lambda s: average_ahead(s.to_numpy()))
    out["average_next_4_weeks"] = ahead
    out["weeks_of_supply"] = out.end_units.clip(lower=0) / ahead
    return out[[*KEY, "week_start", "start_units", "allocation_receipts", "po_receipts", "forecast", "baseline",
                "on_promo", "end_units", "safety_stock_units", "average_next_4_weeks", "weeks_of_supply"]]


def stockout_driver(week, last_year):
    """Why demand outruns supply in the first short week.

    Promo if an event is running. Otherwise the larger of the seasonal rise (that week against
    an average week of last year) and the trend (horizon against the same weeks last year).
    """
    if week.on_promo:
        return "promo"
    season = week.baseline / last_year["average_week"]
    return "season" if season >= last_year["growth"] else "trend"


def overstock_driver(g):
    """What put the extra stock there: one oversized PO, the allocation, or stock already on hand."""
    biggest = g.loc[g.po_receipts.idxmax()]
    if biggest.po_receipts > 2 * AHEAD * biggest.average_next_4_weeks:
        return "oversized open PO"
    if g.allocation_receipts.sum() > max(g.po_receipts.sum(), g.start_units.iloc[0]):
        return "allocation"
    return "open POs" if g.po_receipts.sum() > g.start_units.iloc[0] else "stock on hand"


def planned_lift_scenario(forecast, lift):
    """Extra units had replenishment used the lift Sales planned, for each pair's most over-planned event."""
    rows = []
    by_pair = {k: g.set_index("week_start") for k, g in forecast.groupby(KEY)}
    for e in lift[lift.is_future].itertuples():
        weeks = by_pair[(e.sku_id, e.channel)].loc[e.start_week : e.end_week]
        extra = (weeks.baseline * (1 + e.planned_lift) - weeks.forecast).sum()
        rows.append((e.sku_id, e.channel, e.event_name, e.planned_lift, e.measured_lift, e.lift_gap_points, extra))
    events = pd.DataFrame(rows, columns=[*KEY, "lift_event", "planned_lift", "measured_lift", "lift_gap_points",
                                         "scenario_excess_units"])
    out = events.sort_values("scenario_excess_units", ascending=False, kind="stable").drop_duplicates(KEY)
    return out.assign(scenario_excess_units=out.scenario_excess_units.clip(lower=0))


def summarise(weekly, master, last_year, run_date):
    """One row per pair: stockout and overstock columns."""
    info = master.set_index("sku_id")
    rows = []
    for (sku, channel), g in weekly.groupby(KEY):
        cost, lead = info.unit_cost[sku], int(info.lead_time_weeks[sku])
        risk, short = g[g.end_units < g.safety_stock_units], g[g.end_units < 0]
        first_short = short.week_start.iloc[0] if len(short) else pd.NaT
        order_by = first_short - lead * WEEK
        shortfall = max(0.0, -g.end_units.min())
        last = g[g.week_start == SEASON_END].iloc[0]
        season_end = max(0.0, last.end_units)
        excess = max(0.0, season_end - SEASON_END_WEEKS * last.average_next_4_weeks)
        over = bool(g.weeks_of_supply.max() > MAX_WEEKS or excess > 0)
        rows.append({
            "sku_id": sku, "name": info["name"][sku], "channel": channel,
            "lead_time_weeks": lead, "unit_cost": cost,
            "first_risk_week": risk.week_start.iloc[0] if len(risk) else pd.NaT,
            "first_short_week": first_short, "shortfall_units": shortfall,
            "shortfall_value": shortfall * cost, "order_by_week": order_by,
            "actionable": bool(len(short) and order_by >= run_date),
            "driver": stockout_driver(short.iloc[0], last_year.loc[(sku, channel)]) if len(short) else None,
            "max_weeks_of_supply": g.weeks_of_supply.max(), "end_of_season_units": season_end,
            "end_of_season_weeks_of_supply": season_end / last.average_next_4_weeks,
            "excess_units": excess, "excess_value": excess * cost, "overstock": over,
            "excess_driver": overstock_driver(g) if over else None,
        })
    return pd.DataFrame(rows)


def history_summary(sales, forecast):
    """Average week over the last year, and forecast growth against the same weeks last year."""
    recent = sales[sales.week_start > sales.week_start.max() - 52 * WEEK]
    total = forecast.groupby(KEY)[["forecast", "naive"]].sum()
    return pd.DataFrame({"average_week": recent.groupby(KEY).units_sold.mean(),
                         "growth": total.forecast / total.naive})


def run(forecast, lift, sales, supply, allocated, rule=allocation.FAIR):
    """Return (radar, weekly projection)."""
    shipped = allocation.receipts(allocated, supply["dc"], rule)
    weekly = project(forecast, supply["inventory"], supply["pos"], shipped)
    radar = summarise(weekly, supply["master"], history_summary(sales, forecast), forecast.week_start.min())
    radar = radar.merge(planned_lift_scenario(forecast, lift), on=KEY, how="left", validate="1:1")
    radar["scenario_excess_units"] = radar.scenario_excess_units.fillna(0.0)
    radar["scenario_excess_value"] = radar.scenario_excess_units * radar.unit_cost
    average_week = weekly.groupby(KEY).forecast.mean().reindex(pd.MultiIndex.from_frame(radar[KEY])).to_numpy()
    radar["scenario_overstock"] = radar.scenario_excess_units >= average_week  # at least a week of sales
    return radar, weekly


def main(out_dir=ROOT / "outputs", data_dir=ROOT / "data"):
    saved, out_dir = ROOT / "outputs", Path(out_dir)
    sales = pd.read_csv(Path(data_dir) / "sales_weekly.csv", parse_dates=["week_start"])
    radar, weekly = run(pd.read_parquet(saved / "forecast.parquet"), pd.read_parquet(saved / "lift.parquet"),
                        sales, allocation.load_supply(data_dir), pd.read_parquet(saved / "allocation.parquet"))
    radar.to_parquet(out_dir / "radar.parquet", index=False)
    weekly.to_parquet(out_dir / "projection.parquet", index=False)
    return radar


if __name__ == "__main__":
    table = main()
    print(table[table.shortfall_units > 0][[*KEY, "first_short_week", "shortfall_units"]].to_string(index=False))
    print(table[table.overstock][[*KEY, "excess_units", "excess_driver"]].to_string(index=False))
