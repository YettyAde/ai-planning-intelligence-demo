"""What the Overview shows: summary sentence, five exception panels, risk timeline and action queue.

Only rearranges numbers that the earlier steps saved. Nothing here is a new calculation of stock or demand.
"""

import pandas as pd

from pipeline import service, views

KEY = ["sku_id", "channel"]
WEEK = pd.Timedelta(weeks=1)
NEAR_WEEKS = 4
VIEWS = ["All", "Supply", "Sales", "Marketing", "Finance"]
STATUS_PANELS = ["late", "fixable", "hidden", "excess"]  # these never share a SKU-location; promos cut across them
PANELS = ["late", "fixable", "hidden", "promo", "excess"]  # most severe first


def date(value):
    return f"{value:%b} {value.day}"


def short_name(name):
    """Product name without its size: "Resin Garden Shed, 6 x 5 ft" -> "Resin Garden Shed"."""
    return name.split(",")[0]


def for_view(table, view):
    """Rows owned by one team; All (or nothing chosen) keeps every row."""
    if view in (None, "All"):
        return table
    return table[[view in owners for owners in table.owners]]


def store_dates(radar, store_radar):
    """For each channel stockout whose stores run out first: the first stores, their first short week, and the
    order-by week that protects them, when that is earlier than the channel's own."""
    rows = {}
    for r in radar[radar.shortfall_units > 0].itertuples(index=False):
        stores = store_radar[(store_radar.sku_id == r.sku_id) & (store_radar.channel == r.channel)
                             & (store_radar.first_short_week < r.first_short_week)]
        if len(stores):
            first = stores[stores.first_short_week == stores.first_short_week.min()]
            order = first.order_by_week.min()
            rows[(r.sku_id, r.channel)] = {"stores": sorted(first.store_id), "short_week": first.first_short_week.iloc[0],
                                           "order_by": order if order < r.order_by_week else pd.NaT}
    return rows


# ---------- action queue ----------

def queue(actions, early, start):
    """The existing next actions without 0-unit rows, dated by the earlier order-by week where stores run out first.

    `channel_date` keeps the channel's own order-by week when the earlier one is used. `group` is the heading.
    """
    out = actions[actions.units.round() > 0].copy()
    out["channel_date"] = pd.NaT
    for i, r in out[out.kind == "Reorder"].iterrows():
        sooner = early.get((r.sku_id, r["where"]), {}).get("order_by", pd.NaT)
        if pd.notna(sooner):
            out.loc[i, ["act_by", "channel_date"]] = [sooner, r.act_by]
    out["group"] = [group(w, start) for w in out.act_by]
    return out.sort_values(["act_by", "value"], ascending=[True, False], ignore_index=True)


def group(week, start):
    """Overdue, the next 4 weeks, the rest of those months to the end of the second one, then the rest of the season."""
    if week < start:
        return "Overdue"
    near = start + NEAR_WEEKS * WEEK
    if week <= near:
        return f"Next {NEAR_WEEKS} weeks"
    first = (near + pd.offsets.MonthBegin(1)).normalize()
    split = first + pd.DateOffset(months=2)
    last = start + 25 * WEEK
    a, b = (first, split - pd.Timedelta(days=1)) if week < split else (split, last)
    return f"{a:%b} to {b:%b}"


# ---------- panels ----------

def panels(radar, store_radar, conflicts, actions, early, names):
    """One table per panel, largest first, with the same columns:
    sku_id, channel, store_id, name, where, units, value, week, owners (plus a few of the panel's own)."""
    def rows(table, kind, week):
        return pd.DataFrame({
            "sku_id": table.sku_id, "channel": table.channel, "store_id": table.get("store_id"), "name": table["name"],
            "units": table.shortfall_units, "value": table.shortfall_value, "week": week,
            "where": [names.get(s, c) for s, c in zip(table.get("store_id", table.channel), table.channel)],
            "owners": [service.owners(kind, c) for c in table.channel]})

    short = radar[radar.shortfall_units > 0]
    late, open_ = short[~short.actionable], short[short.actionable]
    result = {"late": rows(late, "Expedite", late.order_by_week)}
    fixable = rows(open_, "Reorder", open_.order_by_week)
    sooner = [early.get(k, {}).get("order_by", pd.NaT) for k in zip(open_.sku_id, open_.channel)]
    fixable["protects_stores"] = pd.notna(pd.Series(sooner, index=open_.index, dtype="datetime64[us]"))
    fixable["week"] = pd.Series(sooner, index=open_.index, dtype="datetime64[us]").fillna(open_.order_by_week)
    result["fixable"] = fixable
    hidden = store_radar[store_radar.hidden]
    result["hidden"] = rows(hidden, "Transfer", hidden.first_short_week).assign(
        covered=hidden.transfer_in_units >= hidden.shortfall_units)
    cost = radar.set_index(KEY).unit_cost
    promo = views.promo_summary(conflicts)
    stores = conflicts[conflicts.store_id.notna() & (conflicts.status == "Short")]
    stores = stores.groupby(["event_id", "sku_id"]).size()
    result["promo"] = pd.DataFrame({
        "sku_id": promo.sku_id, "channel": promo.channel, "store_id": promo.store_id, "name": promo["name"],
        "units": promo.units_short, "where": promo["where"], "week": promo.start_week, "end_week": promo.end_week,
        "value": [u * cost[k] for u, k in zip(promo.units_short, zip(promo.sku_id, promo.channel))],
        "event": promo.event_name, "watch": promo.status != "Short",
        "stores_short": [int(stores.get(k, 0)) for k in zip(promo.event_id, promo.sku_id)],
        "owners": [service.owners("Promo", c) for c in promo.channel]})
    over = actions[actions.kind == "Overstock"]
    result["excess"] = over[["sku_id", "channel", "name", "units", "value", "where", "owners"]].assign(
        store_id=None, week=over.act_by)
    largest = {"hidden": ["units"], "promo": ["units"]}
    return {k: result[k].sort_values(largest.get(k, ["value"]), ascending=False, ignore_index=True) for k in PANELS}


def locations(table):
    """SKU-locations in a panel: a product at a channel, or at one store."""
    return {(r.sku_id, r.where) for r in table.itertuples(index=False)}


def summary(parts, actions, revenue):
    """The one-sentence summary above the panels, written from the counts."""
    def count(n, one, many):
        return f"{n} {one if n == 1 else many}"

    due = actions[(actions.group == f"Next {NEAR_WEEKS} weeks") & (actions.kind == "Reorder")]
    when = f" (by {date(due.act_by.min())})" if len(due) else ""
    out = pd.concat([parts["late"], parts["fixable"]]).sku_id.nunique()
    risk = f" with ${revenue:,.0f} revenue at risk" if out else ""
    return (f"{count(len(parts['late']), 'order date has', 'order dates have')} already passed, "
            f"{count(len(due), 'order is', 'orders are')} due in the next {NEAR_WEEKS} weeks{when}, "
            f"{count(out, 'product is', 'products are')} running out{risk}, "
            f"{count(len(parts['hidden']), 'store stockout is', 'store stockouts are')} hidden by channel totals, and "
            f"${parts['excess'].value.sum():,.0f} of excess stock is on order.")


# ---------- timeline ----------

def timeline(parts, radar, weekly, lift, early):
    """One row per stockout and overstock SKU-location, in panel order and by first date, with every mark's dates.

    Bars end at `*_end`, the start of the first week that is no longer in the bar.
    """
    horizon_end = weekly.week_start.max() + WEEK
    rows = []
    for kind in ("late", "fixable", "excess"):
        for p in parts[kind].sort_values("week").itertuples(index=False):
            r = radar[(radar.sku_id == p.sku_id) & (radar.channel == p.channel)].iloc[0]
            mine = weekly[(weekly.sku_id == p.sku_id) & (weekly.channel == p.channel)]
            events = lift[lift.is_future & (lift.sku_id == p.sku_id) & (lift.channel == p.channel)]
            row = {"kind": kind, "sku_id": p.sku_id, "channel": p.channel, "name": short_name(p.name), "units": p.units,
                   "value": p.value, "order_by": pd.NaT, "store_order_by": pd.NaT, "stores": [], "store_start": pd.NaT,
                   "promos": [(e.event_name, e.start_week, e.end_week + WEEK) for e in events.itertuples()]}
            if kind == "excess":
                row |= {"bar_start": p.week, "bar_end": horizon_end, "delivery": False}
            else:
                after = views.next_delivery(mine, r.first_short_week)
                row |= {"order_by": r.order_by_week, "bar_start": r.first_short_week,
                        "bar_end": after[0] if after else horizon_end, "delivery": after is not None}
                first = early.get((p.sku_id, p.channel))
                if first:
                    row |= {"store_order_by": first["order_by"], "stores": first["stores"], "store_start": first["short_week"]}
            rows.append(row)
    return pd.DataFrame(rows, columns=["kind", "sku_id", "channel", "name", "units", "value", "order_by", "store_order_by",
                                       "stores", "store_start", "bar_start", "bar_end", "delivery", "promos"])
