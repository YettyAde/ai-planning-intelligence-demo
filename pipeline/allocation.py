"""Stage 1, initial allocation: split each SKU's spring build across its channels.

Season need = horizon forecast + safety stock - on hand - open POs, never below zero.

Usage: python pipeline/allocation.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = ["sku_id", "channel"]
WEEK = pd.Timedelta(weeks=1)
FULL, FAIR, MARGIN = "full need", "fair share", "margin first"


def load_supply(data_dir=ROOT / "data"):
    data_dir = Path(data_dir)
    return {
        "master": pd.read_csv(data_dir / "sku_master.csv"),
        "inventory": pd.read_csv(data_dir / "inventory.csv"),
        "pos": pd.read_csv(data_dir / "open_pos.csv", parse_dates=["expected_week"]),
        "dc": pd.read_csv(data_dir / "dc_supply.csv", parse_dates=["week_start"]),
        "terms": pd.read_csv(data_dir / "sku_channel_terms.csv"),
    }


def season_need(forecast, inventory, pos):
    """Units each pair still needs for the season, rounded up to whole units."""
    out = inventory.merge(forecast.groupby(KEY).forecast.sum().reset_index(), on=KEY, validate="1:1")
    out = out.merge(pos.groupby(KEY).qty.sum().rename("po_units").reset_index(), on=KEY, how="left")
    gap = out.forecast + out.safety_stock_units - out.on_hand_units - out.po_units.fillna(0)
    out["need"] = np.ceil(gap.clip(lower=0).round(6)).astype(int)
    return out[[*KEY, "need"]]


def whole_units(shares, total):
    """Round shares to whole units that still add up to total (largest fractions round up)."""
    units = np.floor(shares + 1e-9).astype(int)
    order = np.argsort(-(shares - units), kind="stable")
    units[order[: int(total) - units.sum()]] += 1
    return units


def fair_share(need, build):
    """Every channel gets the same percentage of its need."""
    return whole_units(need * build / need.sum(), build)


def margin_first(need, build, minimum, margin):
    """Committed minimums first, then the rest to the highest margin per unit, up to need."""
    if minimum.sum() >= build:  # not enough even for the minimums: share them out evenly
        return whole_units(minimum * build / minimum.sum(), build)
    units = minimum.copy()
    left = build - units.sum()
    for i in np.argsort(-margin, kind="stable"):
        extra = min(left, need[i] - units[i])
        units[i] += extra
        left -= extra
    return units


def allocate(need, build, terms):
    """One row per pair and rule. A SKU whose build covers total need has the single rule "full need"."""
    table = need.merge(terms, on=KEY, validate="1:1")
    table["committed_min"] = np.ceil((table.need * table.committed_min_pct).round(6)).astype(int)
    frames = []
    for sku, g in table.groupby("sku_id"):
        wanted, available = g.need.to_numpy(), int(build.get(sku, 0))
        if available >= wanted.sum():
            results = {FULL: wanted}
        else:
            results = {
                FAIR: fair_share(wanted, available),
                MARGIN: margin_first(wanted, available, g.committed_min.to_numpy(), g.margin_per_unit.to_numpy()),
            }
        frames += [g.assign(rule=rule, allocated=units) for rule, units in results.items()]
    out = pd.concat(frames, ignore_index=True)
    out["short"] = out.need - out.allocated
    out["margin_earned"] = out.allocated * out.margin_per_unit
    return out[[*KEY, "rule", "need", "committed_min", "allocated", "short", "margin_per_unit", "margin_earned"]]


def receipts(allocation, dc, rule=FAIR):
    """Weekly units reaching each channel: the week after each DC batch, in proportion to it."""
    chosen = allocation[allocation.rule.isin([FULL, rule])]
    frames = []
    for a in chosen.itertuples():
        batches = dc[dc.sku_id == a.sku_id].sort_values("week_start")
        running = np.rint(a.allocated * batches.units_available.cumsum() / batches.units_available.sum())
        frames.append(pd.DataFrame({
            "sku_id": a.sku_id, "channel": a.channel, "week_start": batches.week_start + WEEK,
            "units": np.diff(running, prepend=0).astype(int)}))
    return pd.concat(frames, ignore_index=True)


def run(forecast, supply):
    need = season_need(forecast, supply["inventory"], supply["pos"])
    return allocate(need, supply["dc"].groupby("sku_id").units_available.sum(), supply["terms"])


def main(out_dir=ROOT / "outputs", data_dir=ROOT / "data"):
    out_dir = Path(out_dir)
    result = run(pd.read_parquet(ROOT / "outputs" / "forecast.parquet"), load_supply(data_dir))
    result.to_parquet(out_dir / "allocation.parquet", index=False)
    return result


if __name__ == "__main__":
    print(main().groupby("rule")[["need", "allocated", "short"]].sum().to_string())
