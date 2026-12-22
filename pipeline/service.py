"""For Sales, Marketing and Finance: fill rate, revenue at risk, promo conflicts and who owns each action.

Reads only what the earlier steps saved. The channel and store results are never changed.

Usage: python pipeline/service.py  (after stores.py)
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import allocation  # noqa: E402

KEY = ["sku_id", "channel"]
ALL_PRODUCTS, ALL_CHANNELS = "All products", "All channels"
DIRECT = "keter.com"  # Keter's own site: no retail buyer to warn
PROMO_FIELDS = ["start_week", "end_week", "first_conflict_week", "units_short", "units_below_safety", "status"]


def filled(weekly):
    """Units each week's demand gets on time: what is available to sell that week, up to that week's demand.

    Stock left from the week before plus deliveries is available, after any demand still waiting is served.
    Demand met by a later delivery counts as missed, so a shortage shows even when the season total catches up.
    """
    available = (weekly.start_units + weekly.po_receipts + weekly.allocation_receipts).clip(lower=0)
    return np.minimum(available, weekly.forecast)


def fill_rate(weekly, by):
    """Projected fill rate = units available to sell / projected demand, for each group in `by`."""
    out = weekly.assign(demand_units=weekly.forecast, filled_units=filled(weekly)).groupby(by)[
        ["demand_units", "filled_units"]].sum()
    return out.assign(fill_rate=out.filled_units / out.demand_units)


def prices(master, terms):
    """Selling price per SKU and channel: unit cost + Keter's margin per unit. What Keter is paid, not a shelf price."""
    out = terms.merge(master[["sku_id", "unit_cost"]], on="sku_id", validate="m:1")
    return out.assign(selling_price=out.unit_cost + out.margin_per_unit).set_index(KEY).selling_price


def add_revenue(table, price):
    """The radar or store radar with the selling price and the shortfall at that price."""
    each = price.reindex(pd.MultiIndex.from_frame(table[KEY])).to_numpy()
    return table.assign(selling_price=each, shortfall_revenue=table.shortfall_units * each)


def service_table(weekly, store_weekly, radar, store_radar, price):
    """Fill rate and shortfall for every product, channel and store, and for the totals.

    Totals use "All products" and "All channels". store_id is empty on channel rows.
    """
    frames = []
    for moves, table, keys in (
            (weekly, radar, (KEY, ["channel"], [])), (store_weekly, store_radar, ([*KEY, "store_id"], ["channel", "store_id"]))):
        moves = moves.assign(sku_total=ALL_PRODUCTS, channel_total=ALL_CHANNELS)
        table = add_revenue(table, price).assign(sku_total=ALL_PRODUCTS, channel_total=ALL_CHANNELS)
        for key in keys:
            by = ["sku_id" if "sku_id" in key else "sku_total", "channel" if "channel" in key else "channel_total",
                  *[c for c in key if c == "store_id"]]
            short = table.groupby(by)[["shortfall_units", "shortfall_value", "shortfall_revenue"]].sum()
            frames.append(fill_rate(moves, by).join(short).reset_index().rename(
                columns={"sku_total": "sku_id", "channel_total": "channel"}))
    out = pd.concat(frames, ignore_index=True)
    out["store_id"] = out.store_id.astype(object).where(out.store_id.notna(), None)
    return out[[*KEY, "store_id", "demand_units", "filled_units", "fill_rate", "shortfall_units", "shortfall_value",
                "shortfall_revenue"]]


def promo_conflicts(lift, weekly, names, store_names=None):
    """Planned promotions that overlap a week with stock below safety stock, or below zero.

    One row per event and product, for each channel, or for each store when `weekly` is by store.
    units_short and units_below_safety are the worst week inside the promotion.
    """
    place = "store_id" if "store_id" in weekly else "channel"
    stock = {k: g for k, g in weekly.groupby(["sku_id", "channel"])}
    rows = []
    for e in lift[lift.is_future].itertuples():
        mine = stock.get((e.sku_id, e.channel))
        if mine is None:
            continue
        for where, g in mine[mine.week_start.between(e.start_week, e.end_week)].groupby(place):
            low = g[g.safety_stock_units - g.end_units >= 1]  # a whole unit, as in the store radar
            if low.empty:
                continue
            units = -g.end_units.min()
            rows.append({
                "event_id": e.event_id, "event_name": e.event_name, "sku_id": e.sku_id, "name": names[e.sku_id],
                "channel": e.channel, "store_id": where if place == "store_id" else None,
                "where": store_names[where] if place == "store_id" else where,
                "start_week": e.start_week, "end_week": e.end_week, "first_conflict_week": low.week_start.min(),
                "units_short": units if units >= 1 else 0.0,
                "units_below_safety": (g.safety_stock_units - g.end_units).max(),
                "status": "Short" if units >= 1 else "Below safety stock"})
    out = pd.DataFrame(rows, columns=["event_id", "event_name", "sku_id", "name", "channel", "store_id", "where",
                                      *PROMO_FIELDS])
    return out.sort_values(["start_week", "units_short"], ascending=[True, False], ignore_index=True)


def promo_prefix(event_name):
    """Spring Black Friday -> spring_black_friday, used in the briefing's field names."""
    return re.sub(r"[^a-z0-9]+", "_", event_name.lower()).strip("_")


def owners(kind, channel):
    """Who acts. Supply orders, moves and cuts stock; Sales warns the buyer of a shortage; Marketing holds the
    promotion; Finance holds the overstock dollars. keter.com has no buyer, so Sales is not needed there."""
    warn = [] if channel == DIRECT else ["Sales"]
    return {"Reorder": ["Supply", *warn], "Expedite": ["Supply", *warn], "Transfer": ["Supply", *warn],
            "Overstock": ["Supply", "Finance"], "Promo": ["Marketing", *warn]}[kind]


def main(out_dir=ROOT / "outputs", data_dir=ROOT / "data"):
    saved, out_dir = ROOT / "outputs", Path(out_dir)
    read = {n: pd.read_parquet(saved / f"{n}.parquet") for n in (
        "projection", "store_projection", "radar", "store_radar", "lift")}
    supply = allocation.load_supply(data_dir)
    store_names = pd.read_csv(Path(data_dir) / "stores.csv").set_index("store_id").store_name
    names = supply["master"].set_index("sku_id")["name"]
    table = service_table(read["projection"], read["store_projection"], read["radar"], read["store_radar"],
                          prices(supply["master"], supply["terms"]))
    conflicts = pd.concat([
        promo_conflicts(read["lift"], read["projection"], names),
        promo_conflicts(read["lift"], read["store_projection"], names, store_names)], ignore_index=True)
    table.to_parquet(out_dir / "service.parquet", index=False)
    conflicts.to_parquet(out_dir / "promo_conflicts.parquet", index=False)
    return table, conflicts


if __name__ == "__main__":
    table, conflicts = main()
    print(table[table.sku_id == ALL_PRODUCTS].round(3).to_string(index=False))
    print(table[(table.shortfall_units > 0) & (table.sku_id != ALL_PRODUCTS) & table.store_id.isna()].round(3).to_string(index=False))
    print(conflicts.drop(columns=["name", "event_id"]).to_string(index=False, float_format="%.1f"))
