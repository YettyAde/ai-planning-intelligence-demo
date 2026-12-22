"""Numbers behind the app's cards and tables, read from the saved outputs."""

import numpy as np
import pandas as pd

from pipeline import allocation, radar, service

KEY = ["sku_id", "channel"]
WEEK = pd.Timedelta(weeks=1)
TARGET = 0.85  # season sell-through target: an assumption for this demo, not a Keter figure
DIRECT_COLUMNS = ["Amazon", "keter.com"]  # channels that are not split into stores
STEPS = [2_500, 10_000, 25_000, 50_000]  # shortfall dollars where the heat map moves to the next of its 5 colors


def only(table, family=None, channel=None):
    """Rows for one family and one channel; None means all."""
    if family:
        table = table[table.family == family]
    if channel:
        table = table[table.channel == channel]
    return table


def risk_rows(table, family=None, channel=None):
    """Pairs that run below zero, earliest first, after the filters."""
    rows = only(table[table.shortfall_units > 0], family, channel)
    return rows.sort_values(["first_short_week", "shortfall_value"], ascending=[True, False])


def kpis(risk, accuracy):
    wape = accuracy[accuracy.scope == "Overall"].set_index("model").wape
    return {"pairs": len(risk), "units": risk.shortfall_units.sum(), "value": risk.shortfall_value.sum(),
            "revenue": risk.shortfall_revenue.sum(),
            "too_late": int((~risk.actionable).sum()), "wape": wape["Forecast"], "naive_wape": wape["Seasonal naive"]}


def overstock_kpis(extra):
    """Totals over the projected rows of overstock_rows. The planned-lift scenario is never counted."""
    real = extra[extra.kind == "Projected"]
    return {"pairs": len(real), "units": real.units.sum(), "value": real.value.sum()}


def risk_coverage(items, table):
    """Which stockout and overstock pairs a briefing mentions, going by the product and channel of its radar claims."""
    cited = {(c["sku_id"], c["channel"]) for item in items for c in item["claims"] if c["table"] == "radar"}
    result = {}
    for kind, rows in (("stockouts", risk_rows(table)),
                       ("overstock", table[table.overstock].sort_values("excess_value", ascending=False))):
        found = [pair in cited for pair in zip(rows.sku_id, rows.channel)]
        result[kind] = {"covered": sum(found), "total": len(rows), "missing": rows[[not f for f in found]]}
    return result


def heat_step(value):
    """0 for no shortfall, otherwise 1 to 5 for the five colors."""
    return 0 if value <= 0 else 1 + int(np.searchsorted(STEPS, value, side="right"))


def heat_cells(table, column):
    """One row per family and column (a channel or a store) with something to show.

    Shortfall and excess are at unit cost. `lines` lists the products behind the cell for the hover text:
    (product, short or excess, units, value at cost, shortfall at selling price).
    """
    rows = []
    for (family, where), g in table.groupby(["family", column]):
        short, over = g[g.shortfall_units > 0], g[g.excess_units > 0]
        if short.empty and over.empty:
            continue
        lines = [(r.name, "short", r.shortfall_units, r.shortfall_value, r.shortfall_revenue) for r in short.itertuples(index=False)]
        lines += [(r.name, "excess", r.excess_units, r.excess_value, None) for r in over.itertuples(index=False)]
        rows.append({"family": family, "column": where, "shortfall_units": short.shortfall_units.sum(),
                     "shortfall_value": short.shortfall_value.sum(), "excess_value": over.excess_value.sum(),
                     "step": heat_step(short.shortfall_value.sum()), "too_late": bool((~short.actionable).any()),
                     "lines": lines})
    return pd.DataFrame(rows, columns=["family", "column", "shortfall_units", "shortfall_value", "excess_value", "step",
                                       "too_late", "lines"])


def store_cells(store_radar, radar):
    """Heat map cells by store, with the channels that have no stores as their own columns.

    "Too late" marks a whole channel that can no longer reorder. A store can still be helped by a transfer.
    """
    stores = heat_cells(store_radar, "store_id").assign(too_late=False)
    direct = heat_cells(radar[radar.channel.isin(DIRECT_COLUMNS)], "channel")
    return pd.concat([t for t in (stores, direct) if len(t)], ignore_index=True) if len(stores) + len(direct) else direct


# ---------- sell-through ----------

def sell_through(weekly, by):
    """Season sell-through = units sold / (starting stock + receipts), for each group in `by`.

    A product cannot sell more than it had, so units sold stop at the supply of each SKU and channel or store.
    """
    key = [c for c in ("sku_id", "channel", "store_id") if c in weekly]
    g = weekly.sort_values("week_start").groupby(key)
    out = pd.DataFrame({"start": g.start_units.first(), "receipts": g.po_receipts.sum() + g.allocation_receipts.sum(),
                        "demand": g.forecast.sum()})
    out["sold"] = np.minimum(out.demand, out.start + out.receipts)
    total = out.reset_index().groupby(by)[["start", "receipts", "sold"]].sum()
    return total.assign(sell_through=total.sold / (total.start + total.receipts))


def sold_to_date(weekly):
    """Running units sold per SKU and channel or store, in the row order of `weekly` (which must be sorted by week).

    Demand that meets an empty shelf is sold when the next delivery lands, as in the stock projection.
    """
    key = [weekly[c] for c in ("sku_id", "channel", "store_id") if c in weekly]
    arrived = weekly.groupby(key).start_units.transform("first") + (
        weekly.po_receipts + weekly.allocation_receipts).groupby(key).cumsum()
    return np.minimum(weekly.forecast.groupby(key).cumsum(), arrived)


def sell_through_curve(weekly):
    """Share of the season's whole supply sold by the end of each week, for all rows together."""
    weekly = weekly.sort_values("week_start")
    supply = weekly.groupby(KEY).start_units.first().sum() + weekly.po_receipts.sum() + weekly.allocation_receipts.sum()
    return sold_to_date(weekly).groupby(weekly.week_start).sum() / supply


# ---------- next actions ----------

def promo_summary(conflicts):
    """Channel conflicts, plus store conflicts the channel total does not show."""
    by_channel = conflicts[conflicts.store_id.isna()]
    seen = set(zip(by_channel.event_id, by_channel.sku_id))
    hidden = conflicts[conflicts.store_id.notna()
                       & pd.Series([k not in seen for k in zip(conflicts.event_id, conflicts.sku_id)], index=conflicts.index, dtype=bool)]
    return pd.concat([by_channel, hidden], ignore_index=True)


def next_actions(radar, store_radar, transfers, weekly, conflicts, names):
    """What to do, earliest date first. `act_by` is the order-by week, the week a transfer leaves, for overstock the
    week the biggest purchase order lands, or for a promotion the week it starts."""
    rows = []

    def add(kind, act_by, r, where, units, value, detail):
        rows.append({"kind": kind, "act_by": act_by, "sku_id": r.sku_id, "name": r.name, "channel": r.channel,
                     "where": where, "units": units, "value": value, "detail": detail, "owners": service.owners(kind, r.channel)})

    for r in radar[radar.shortfall_units > 0].itertuples(index=False):
        kind, detail = ("Reorder", "Order at least this much") if r.actionable else (
            "Expedite", "Too late to reorder: speed up the next delivery")
        stores = store_radar[(store_radar.sku_id == r.sku_id) & (store_radar.channel == r.channel)]
        first = stores[stores.first_short_week == stores.first_short_week.min()]
        if len(first):
            week, order = first.first_short_week.iloc[0], first.order_by_week.iloc[0]
            who = " and ".join(sorted(names[i] for i in first.store_id))
            detail += f". First to run out: {who}, week of {week:%b} {week.day}"
            if order < r.order_by_week:
                detail += f". Order by {order:%b} {order.day} to protect them too"
        add(kind, r.order_by_week, r, r.channel, r.shortfall_units, r.shortfall_value, detail)
    for r in transfers.itertuples(index=False):
        add("Transfer", r.ship_by, r, names[r.to_store], r.units, r.value, f"Suggestion: move from {names[r.from_store]}")
    for r in store_radar[store_radar.hidden].itertuples(index=False):
        left = r.shortfall_units - r.transfer_in_units
        if left >= 1:
            add("Reorder" if r.actionable else "Expedite", r.order_by_week, r, names[r.store_id], left,
                left * r.unit_cost, "Hidden by the channel total: no other store has enough to spare")
    for r in radar[radar.excess_units > 0].itertuples(index=False):
        mine = weekly[(weekly.sku_id == r.sku_id) & (weekly.channel == r.channel)]
        lands = mine.week_start[mine.po_receipts.idxmax()]
        add("Overstock", lands, r, r.channel, r.excess_units, r.excess_value,
            "Cut, delay or redirect the purchase order before it lands")
    cost = radar.set_index(KEY).unit_cost
    for r in promo_summary(conflicts).itertuples(index=False):
        dates = f"{r.start_week:%b} {r.start_week.day}" + (
            f" to {r.end_week:%b} {r.end_week.day}" if r.end_week > r.start_week else "")
        add("Promo", r.start_week, r, r.where, r.units_short, r.units_short * cost[(r.sku_id, r.channel)],
            f"{r.event_name}, {dates}: " + ("runs while stock is short. Move or shrink it unless supply is fixed first"
                                            if r.status == "Short" else "stock drops below safety stock. Watch supply"))
    out = pd.DataFrame(rows, columns=["kind", "act_by", "sku_id", "name", "channel", "where", "units", "value", "detail",
                                      "owners"])
    return out.sort_values(["act_by", "value"], ascending=[True, False], ignore_index=True)


def event_rows(lift, sku, channel):
    """Planned against measured lift per event. keter.com has no dip after events."""
    rows = lift[(lift.sku_id == sku) & (lift.channel == channel)].sort_values("start_week", ascending=False).copy()
    if channel == "keter.com":
        rows["dip"] = 0.0
    return rows


def compare_rules(allocated, sku):
    """Margin earned and allocated units under both rules; None when the build covers full need."""
    mine = allocated[allocated.sku_id == sku]
    if set(mine.rule) == {allocation.FULL}:
        return None
    fair, first = (mine[mine.rule == r].set_index("channel") for r in (allocation.FAIR, allocation.MARGIN))
    change = first.allocated - fair.allocated
    return {"margin_gain": first.margin_earned.sum() - fair.margin_earned.sum(),
            "gain_share": first.margin_earned.sum() / fair.margin_earned.sum() - 1,
            "winners": change[change > 0].sort_values(ascending=False),
            "losers": -change[change < 0].sort_values()}


def next_delivery(weekly, after):
    """First week after `after` with stock arriving: (week, units), or None."""
    arriving = weekly.po_receipts + weekly.allocation_receipts
    rows = weekly[(weekly.week_start > after) & (arriving > 0)]
    return None if rows.empty else (rows.week_start.iloc[0], arriving[rows.index[0]])


def week_spans(weeks):
    """Group week starts into runs of back-to-back weeks: [(first, last), ...]."""
    weeks = pd.Series(sorted(weeks))
    run = (weeks.diff() != WEEK).cumsum()
    return [(g.iloc[0], g.iloc[-1]) for _, g in weeks.groupby(run)]


def overstock_rows(table):
    """Overstocked pairs, then the planned-lift scenario, in one table."""
    over = table[table.overstock].sort_values("excess_value", ascending=False)
    scenario = table[table.scenario_overstock].sort_values("scenario_excess_value", ascending=False)
    real = pd.DataFrame({
        "kind": "Projected", "sku_id": over.sku_id, "name": over["name"], "channel": over.channel, "units": over.excess_units,
        "value": over.excess_value, "max_weeks": over.max_weeks_of_supply,
        "end_weeks": over.end_of_season_weeks_of_supply, "why": over.excess_driver})
    planned = pd.DataFrame({
        "kind": "Scenario only", "sku_id": scenario.sku_id, "name": scenario["name"], "channel": scenario.channel,
        "units": scenario.scenario_excess_units, "value": scenario.scenario_excess_value,
        "max_weeks": np.nan, "end_weeks": np.nan,
        "why": [f"{e} lift: {p:.0%} planned, {m:.0%} measured"
                for e, p, m in zip(scenario.lift_event, scenario.planned_lift, scenario.measured_lift)]})
    return pd.concat([real, planned], ignore_index=True)


def project(tables, supply, rule):
    """Radar and weekly projection under one allocation rule."""
    return radar.run(tables["forecast"], tables["lift"], tables["sales"], supply, tables["allocation"], rule)
