"""Generate the synthetic demo data (seed 42).

Writes twelve tables to data/ as CSV, plus data/_truth.json with the planted answers.
Four of them split the retailer channels into stores; every store row adds up to its channel row.
_truth.json is for tests only: pipeline code must never read it.

Usage: python generate_data.py [output_folder]
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
HISTORY_WEEKS = 156
HORIZON_WEEKS = 26
OVERRIDE_WEEKS = 52
WEEKS = pd.date_range("2024-01-01", periods=HISTORY_WEEKS + HORIZON_WEEKS, freq="W-MON")
RUN_DATE = WEEKS[HISTORY_WEEKS]  # 2026-12-28, inventory as-of date

HD, LOW, WMT, AMZ = RETAILERS = ["Home Depot", "Lowe's", "Walmart", "Amazon"]
DIRECT = "keter.com"  # direct-to-consumer site: true shopper demand, no retailer stock-up
CHANNEL_CODE = {HD: "HD", LOW: "LOW", WMT: "WMT", AMZ: "AMZ", DIRECT: "KTR"}
CHANNEL_SIZE = {HD: 1.25, LOW: 0.85, WMT: 1.10, AMZ: 0.70}

# sku_id, name, family, unit_cost (USD), case_pack (units), typical winter units per week
SKUS = [
    ("DB-01", "Compact Resin Deck Box, 55 gal", "Deck boxes", 32.0, 2, 70),
    ("DB-02", "Resin Storage Bench Deck Box, 70 gal", "Deck boxes", 46.0, 2, 55),
    ("DB-03", "Medium Wicker-Look Deck Box, 100 gal", "Deck boxes", 54.0, 2, 65),
    ("DB-04", "Large Woodgrain Resin Deck Box, 150 gal", "Deck boxes", 78.0, 1, 80),
    ("DB-05", "Extra-Large Resin Deck Box, 230 gal", "Deck boxes", 118.0, 1, 30),
    ("SH-01", "Slim Vertical Resin Tool Shed, 4 x 2 ft", "Sheds", 135.0, 1, 34),
    ("SH-02", "Resin Garden Shed, 6 x 5 ft", "Sheds", 320.0, 1, 24),
    ("SH-03", "Resin Storage Shed, 8 x 8 ft", "Sheds", 540.0, 1, 18),
    ("PF-01", "Resin Adirondack Chair", "Patio furniture", 41.0, 4, 90),
    ("PF-02", "Resin Wicker Side Table", "Patio furniture", 19.0, 4, 85),
    ("PF-03", "3-Piece Resin Bistro Set", "Patio furniture", 72.0, 1, 45),
    ("PF-04", "4-Piece Resin Wicker Conversation Set", "Patio furniture", 190.0, 1, 28),
    ("SB-01", "Stackable Storage Bin, 12 gal", "Storage bins", 7.5, 12, 260),
    ("SB-02", "Heavy-Duty Storage Tote, 27 gal", "Storage bins", 12.0, 6, 210),
    ("SB-03", "Wheeled Storage Bin, 45 gal", "Storage bins", 21.0, 4, 130),
]
NOT_SOLD = {
    ("DB-01", HD), ("SH-01", HD), ("SB-02", HD),
    ("DB-02", LOW), ("PF-03", LOW), ("SB-01", LOW),
    ("DB-05", WMT), ("SH-03", WMT), ("PF-04", WMT),
    ("PF-01", AMZ), ("SH-02", AMZ), ("SB-03", AMZ),
}
RETAIL_PAIRS = [(s[0], c) for s in SKUS for c in RETAILERS if (s[0], c) not in NOT_SOLD]
DIRECT_SKUS = ["DB-02", "DB-03", "DB-04", "DB-05", "SH-02", "SH-03", "PF-01", "PF-03", "PF-04", "SB-03"]
DIRECT_PAIRS = [(sku, DIRECT) for sku in DIRECT_SKUS]

# Slow movers on Amazon. They do not take part in promotions.
INTERMITTENT = {("DB-05", AMZ), ("SH-03", AMZ), ("PF-04", AMZ)}
ZERO_SHARE = 0.40

# Week containing the event's key date. July 4th 2027 falls after the horizon ends.
EVENT_WEEKS = {
    "Spring Black Friday": ("SBF", ["2024-04-08", "2025-04-07", "2026-04-06", "2027-04-05"]),
    "Spring Sale": ("SPR", ["2024-04-15", "2025-04-14", "2026-04-13", "2027-04-12"]),
    "Memorial Day": ("MEM", ["2024-05-27", "2025-05-26", "2026-05-25", "2027-05-31"]),
    "July 4th": ("JUL", ["2024-07-01", "2025-06-30", "2026-06-29"]),
    "Labor Day": ("LAB", ["2024-09-02", "2025-09-01", "2026-09-07"]),
}
CHANNEL_EVENTS = {
    HD: ["Spring Black Friday", "Memorial Day", "July 4th", "Labor Day"],
    LOW: ["Spring Black Friday", "Memorial Day", "July 4th", "Labor Day"],
    WMT: ["Spring Black Friday", "Memorial Day", "July 4th"],
    AMZ: ["Memorial Day", "July 4th", "Labor Day"],
    DIRECT: ["Spring Sale", "Memorial Day", "Labor Day"],
}

# Planted problems
OVER_PLANNED = ("DB-04", HD)
BIASED_CHANNEL = WMT
OVERRIDE_BIAS = 0.15
# pair -> (first week short, week the recovery delivery lands)
SHORTAGES = {
    OVER_PLANNED: ("2027-05-24", "2027-06-14"),  # Memorial Day 2027
    ("SH-01", LOW): ("2027-04-05", "2027-05-03"),
    ("PF-02", WMT): ("2027-05-03", "2027-05-31"),
    ("SB-01", AMZ): ("2027-01-18", "2027-02-15"),
    ("DB-02", AMZ): ("2027-06-07", "2027-06-21"),
    ("PF-01", DIRECT): ("2027-04-12", "2027-05-10"),  # Spring Sale 2027
}

# Spring build: units per SKU arriving at the Keter DC in weekly batches, January to March 2027.
# Sized against season need (forecast + safety stock - on hand - open POs); tests check the percentages.
SPRING_BUILD = {
    "DB-01": 2960, "DB-02": 2150, "DB-03": 4486, "DB-04": 5653, "DB-05": 1262,
    "SH-01": 1522, "SH-02": 1190, "SH-03": 628,
    "PF-01": 6532, "PF-02": 5248, "PF-03": 2673, "PF-04": 1086,
    "SB-01": 4104, "SB-02": 3162, "SB-03": 1964,
}
SHORT_BUILDS = ["DB-02", "DB-04", "SH-03"]  # built at about 88% to 92% of need
BUILD_WEEKS = range(1, 13)  # horizon week numbers: Jan 4 to Mar 22
LATE_BUILDS = {"SB-01": range(6, 13)}  # first batch Feb 8, too late for Amazon's January shortage
BUILD_SHARE = (0.18, 0.22)  # share of season demand supplied by the build instead of open POs
# Overstock pair -> (week the oversized PO lands, extra units in average weeks of demand)
OVERSTOCKS = {
    ("SH-02", LOW): ("2027-06-07", 10),  # lands as the season ends
    ("SB-03", HD): ("2027-02-22", 12),  # lands after the January storage peak
}

# Stores: (store_id, channel, metro, region, size, spring shift in days). Names by metro only.
# South runs 2 to 3 weeks ahead of the middle of the country, North later and over a shorter spell.
STORES = [
    ("HD-ATL", HD, "Atlanta", "South", 1.10, -16), ("HD-DAL", HD, "Dallas", "South", 1.05, -18),
    ("HD-CHI", HD, "Chicago", "North", 1.00, 9), ("HD-PHL", HD, "Philadelphia", "North", 0.85, 5),
    ("LOW-CLT", LOW, "Charlotte", "South", 1.10, -14), ("LOW-HOU", LOW, "Houston", "South", 1.05, -20),
    ("LOW-CMH", LOW, "Columbus", "North", 0.90, 6), ("LOW-BOS", LOW, "Boston", "North", 0.95, 11),
    ("WMT-ORL", WMT, "Orlando", "South", 1.15, -21), ("WMT-DEN", WMT, "Denver", "North", 0.90, 7),
    ("WMT-MSP", WMT, "Minneapolis", "North", 0.95, 12),
]
STORE_PEAK_DAY = 118  # late April: the spring rush in the middle of the country
STORE_NOISE = 0.08
# Stock sitting in the wrong store: (SKU, channel) -> (store with too little, store with too much, share of the
# short store's season demand that is in the wrong place). The channel total looks fine.
MISPLACED = {
    ("PF-03", HD): ("HD-DAL", "HD-CHI", 0.50),
    ("DB-03", LOW): ("LOW-HOU", "LOW-BOS", 0.50),
    ("SB-02", WMT): ("WMT-ORL", "WMT-MSP", 0.45),
}


def seasonal_index(family, peak):
    """Seasonal multiplier for every week, where 1.0 is the winter level."""
    day = (WEEKS + pd.Timedelta(days=3)).day_of_year.to_numpy()
    if family == "Storage bins":
        return 1 + (peak - 1) * np.exp(-0.5 * ((day - 15) / 14) ** 2)
    rise = 1 / (1 + np.exp(-(day - 76) / 9))  # climbs through March
    fall = 1 / (1 + np.exp((day - 226) / 12))  # falls through August
    return 1 + (peak - 1) * rise * fall


def build_sku_master(rng):
    master = pd.DataFrame(
        [s[:5] for s in SKUS], columns=["sku_id", "name", "family", "unit_cost", "case_pack"]
    )
    master["lead_time_weeks"] = rng.integers(4, 11, len(master))
    return master


def build_promos(rng, pairs):
    """One row per event x SKU, including the true lift and dip (removed before saving)."""
    family_of = {s[0]: s[2] for s in SKUS}
    rows = []
    sold_in = {c for _, c in pairs}
    for channel in [c for c in CHANNEL_CODE if c in sold_in]:
        low, high, spread = (0.20, 0.50, 0.03) if channel == DIRECT else (0.25, 0.80, 0.04)
        for name in CHANNEL_EVENTS[channel]:
            code, weeks = EVENT_WEEKS[name]
            for key_week in pd.to_datetime(weeks):
                # July 4th always runs 1 week, so the 2027 event stays outside the horizon.
                two_weeks = name != "July 4th" and rng.random() < 0.5
                if (channel, code, key_week.year) == (HD, "MEM", 2027):
                    two_weeks = True
                start = key_week - pd.Timedelta(weeks=int(two_weeks))
                discount = {f: int(rng.integers(10, 31)) / 100 for f in dict.fromkeys(family_of.values())}
                for sku, family in family_of.items():
                    pair = (sku, channel)
                    if pair not in pairs or pair in INTERMITTENT:
                        continue
                    depth = discount[family]
                    lift = low + (depth - 0.10) / 0.20 * (high - low) + rng.normal(0, spread)
                    lift = round(float(np.clip(lift, low, high)), 3)
                    if pair == OVER_PLANNED:
                        planned = lift * rng.uniform(1.9, 2.1)
                    else:
                        planned = lift + rng.uniform(-0.15, 0.15)
                    dip = 0.0 if channel == DIRECT else round(float(rng.uniform(0.05, 0.15)), 3)
                    rows.append({
                        "event_id": f"{CHANNEL_CODE[channel]}-{code}-{key_week.year}",
                        "channel": channel,
                        "sku_id": sku,
                        "start_week": start,
                        "end_week": key_week,
                        "discount_pct": depth,
                        "event_name": name,
                        "planned_lift": round(float(planned), 3),
                        "true_lift": lift,
                        "true_dip": dip,
                    })
    return pd.DataFrame(rows).sort_values(["start_week", "channel", "sku_id"], ignore_index=True)


def build_demand(rng, promos, pairs, home_depot_units=None):
    """Expected and actual units for every pair over history plus horizon.

    home_depot_units (history units by SKU) sets the size of the keter.com pairs.
    """
    frames = []
    years = np.arange(len(WEEKS)) / 52
    sku_info = {s[0]: (s[2], s[5]) for s in SKUS}
    for sku, channel in pairs:
        direct = channel == DIRECT
        family, winter_units = sku_info[sku]
        base = 1.0 if direct else winter_units * CHANNEL_SIZE[channel] * rng.uniform(0.85, 1.15)
        growth = rng.uniform(-0.05, 0.08)
        peak = rng.uniform(1.25, 1.45) if family == "Storage bins" else rng.uniform(3.2, 3.9)
        noise_sd = rng.uniform(0.15, 0.25) if direct else rng.uniform(0.10, 0.20)
        intermittent = (sku, channel) in INTERMITTENT
        if intermittent:
            base = rng.uniform(4, 7)

        factor, on_promo = np.ones(len(WEEKS)), np.zeros(len(WEEKS), dtype=int)
        for p in promos[(promos.sku_id == sku) & (promos.channel == channel)].itertuples():
            event = (WEEKS >= p.start_week) & (WEEKS <= p.end_week)
            factor[event] *= 1 + p.true_lift
            on_promo[event] = 1
            factor[WEEKS == p.end_week + pd.Timedelta(weeks=1)] *= 1 - p.true_dip

        expected = base * (1 + growth) ** years * seasonal_index(family, peak) * factor
        if direct:
            share = rng.uniform(0.12, 0.18)
            expected *= share * home_depot_units[sku] / expected[:HISTORY_WEEKS].sum()
        noise = rng.lognormal(-noise_sd**2 / 2, noise_sd, len(WEEKS))  # averages 1.0
        units = np.maximum(np.rint(expected * noise), 0)
        if intermittent:
            zero = rng.permutation(HISTORY_WEEKS)[: round(ZERO_SHARE * HISTORY_WEEKS)]
            units = np.maximum(units, 1)
            units[zero] = 0
            expected = expected * (1 - ZERO_SHARE)
        frames.append(pd.DataFrame({
            "sku_id": sku, "channel": channel, "week_start": WEEKS,
            "units_sold": units.astype(int), "on_promo": on_promo, "expected": expected,
        }))
    return pd.concat(frames, ignore_index=True)


def build_overrides(rng, history):
    """Planner overrides: the expected level plus human error, inflated for one channel."""
    recent = history[history.week_start >= WEEKS[HISTORY_WEEKS - OVERRIDE_WEEKS]].copy()
    bias = np.where(recent.channel == BIASED_CHANNEL, OVERRIDE_BIAS, 0.0)
    error = rng.normal(0, 0.08, len(recent))
    units = np.rint(recent.expected * (1 + bias + error))
    recent["manual_override_units"] = np.maximum(units, 0).astype(int)
    return recent[["sku_id", "channel", "week_start", "manual_override_units"]].reset_index(drop=True)


def plan_supply(demand, safety, case_pack, first_arrival, shortage=None):
    """Return (on_hand, {week number: PO units}) for one pair.

    Healthy pairs hold safety stock plus 15% more than expected demand throughout.
    Shortage pairs run out partway through the first short week and stay short until
    the recovery delivery lands.
    """
    total = np.concatenate([[0.0], np.cumsum(demand)])  # total[n] = demand in first n weeks

    def through(week, cushion=2):
        return total[min(week + cushion, HORIZON_WEEKS)]

    def cases(units, rounding=np.ceil):
        return int(rounding(units / case_pack)) * case_pack

    def healthy_orders(arrivals):
        stops = arrivals[1:] + [HORIZON_WEEKS]
        orders = {a: cases(1.15 * (through(b) - through(a))) for a, b in zip(arrivals, stops)}
        return {week: qty for week, qty in orders.items() if qty > 0}

    if shortage is None:
        arrivals = list(range(first_arrival, HORIZON_WEEKS, 4))
        return int(np.ceil(safety + 1.15 * through(arrivals[0]))), healthy_orders(arrivals)

    short, recovery = shortage
    supply_before = total[short] + 0.4 * demand[short]
    arrivals = list(range(first_arrival, short - 3, 4))
    stops = [through(a, 3) for a in arrivals[1:]] + [supply_before]
    orders = {a: cases(stop - through(a, 3), np.rint) for a, stop in zip(arrivals, stops)}
    on_hand = int(round(supply_before - sum(orders.values())))

    later = healthy_orders(list(range(recovery, HORIZON_WEEKS, 4)))
    catch_up = safety + 1.15 * through(recovery) - supply_before
    later[recovery] = later.get(recovery, 0) + cases(catch_up)
    return on_hand, orders | later


def build_supply(rng, master, future, pairs):
    stock_rows, po_rows = [], []
    info = master.set_index("sku_id")
    for sku, channel in pairs:
        demand = future[(future.sku_id == sku) & (future.channel == channel)].expected.to_numpy()
        lead, case_pack = int(info.lead_time_weeks[sku]), int(info.case_pack[sku])
        safety = int(np.ceil(1.65 * 0.15 * np.sqrt(lead) * demand.mean()))
        shortage = SHORTAGES.get((sku, channel))
        if shortage:
            shortage = [WEEKS.get_loc(pd.Timestamp(w)) - HISTORY_WEEKS for w in shortage]
        on_hand, orders = plan_supply(demand, safety, case_pack, int(rng.integers(2, 6)), shortage)
        stock_rows.append((sku, channel, on_hand, safety))
        po_rows += [(sku, channel, q, WEEKS[HISTORY_WEEKS + w]) for w, q in sorted(orders.items())]
    inventory = pd.DataFrame(
        stock_rows, columns=["sku_id", "channel", "on_hand_units", "safety_stock_units"]
    )
    pos = pd.DataFrame(po_rows, columns=["sku_id", "channel", "qty", "expected_week"])
    return inventory, pos


def build_dc(rng, master):
    """Return (dc_supply, sku_channel_terms): the spring build, and margin and commitments per pair."""
    supply, terms = [], []
    cost = master.set_index("sku_id").unit_cost
    for sku, total in SPRING_BUILD.items():
        weeks = list(LATE_BUILDS.get(sku, BUILD_WEEKS))
        size = rng.uniform(0.85, 1.15, len(weeks))
        running = np.rint(total * np.cumsum(size) / size.sum()).astype(int)
        supply += [(sku, WEEKS[HISTORY_WEEKS + w], int(q))
                   for w, q in zip(weeks, np.diff(running, prepend=0))]
        retail_margin = cost[sku] * rng.uniform(0.28, 0.36)
        for channel in CHANNEL_CODE:
            if (sku, channel) in RETAIL_PAIRS:
                margin = retail_margin * rng.uniform(0.94, 1.06)
                commitment = int(rng.integers(80, 86)) / 100
            elif (sku, channel) in DIRECT_PAIRS:
                margin, commitment = retail_margin * rng.uniform(2.05, 2.45), 0.0
            else:
                continue
            terms.append((sku, channel, round(float(margin), 2), commitment))
    return (
        pd.DataFrame(supply, columns=["sku_id", "week_start", "units_available"]),
        pd.DataFrame(terms, columns=["sku_id", "channel", "margin_per_unit", "committed_min_pct"]),
    )


def cut_open_pos(rng, pos, inventory, future, master):
    """Shrink open POs to make room for the spring build, and add the two oversized POs.

    The build replaces POs landing while it ships. Later POs are trimmed so that stock, POs and
    build together cover season demand plus safety stock, with no general surplus.
    Shortage pairs keep the supply they had before their first short week.
    """
    case_pack = master.set_index("sku_id").case_pack
    kept, extra = [], []
    for stock in inventory.itertuples():
        pair = (stock.sku_id, stock.channel)
        mine = pos[(pos.sku_id == pair[0]) & (pos.channel == pair[1])].copy()
        demand = future[(future.sku_id == pair[0]) & (future.channel == pair[1])].expected.to_numpy()
        week = ((mine.expected_week - RUN_DATE).dt.days // 7).to_numpy()
        qty = mine.qty.to_numpy(dtype=float)
        target = demand.sum() + stock.safety_stock_units - stock.on_hand_units
        build = 0.0 if pair in OVERSTOCKS else rng.uniform(*BUILD_SHARE) * demand.sum()

        batches = LATE_BUILDS.get(pair[0], BUILD_WEEKS)
        shipping = (week > batches[0]) & (week <= batches[-1] + 1)
        if pair in SHORTAGES:
            fixed = week < WEEKS.get_loc(pd.Timestamp(SHORTAGES[pair][0])) - HISTORY_WEEKS
        else:
            fixed = np.zeros(len(week), dtype=bool)
        qty[~fixed] *= (target - qty[fixed].sum()) / qty[~fixed].sum()
        build = min(build, 0.95 * qty[shipping].sum())
        qty[shipping] *= 1 - build / qty[shipping].sum()

        pack = int(case_pack[pair[0]])
        mine["qty"] = (np.rint(qty / pack) * pack).astype(int)
        kept.append(mine[mine.qty > 0])
        if pair in OVERSTOCKS:
            lands, weeks_extra = OVERSTOCKS[pair]
            units = int(np.ceil(weeks_extra * demand.mean() / pack)) * pack
            extra.append({"po_id": f"PO-{len(pos) + len(extra) + 1:04d}", "sku_id": pair[0],
                          "channel": pair[1], "qty": units, "expected_week": pd.Timestamp(lands)})
    return pd.concat([*kept, pd.DataFrame(extra)], ignore_index=True)


def split_units(totals, weights):
    """Split whole totals by weight, one row each, using largest remainders: every row adds up exactly."""
    totals, weights = np.asarray(totals), np.asarray(weights, dtype=float)
    exact = totals[:, None] * weights / weights.sum(axis=1, keepdims=True)
    units = np.floor(exact + 1e-9).astype(int)
    rank = np.argsort(np.argsort(-(exact - units), axis=1, kind="stable"), axis=1)
    return units + (rank < (totals - units.sum(axis=1))[:, None])


def store_shapes(family, shifts):
    """Demand of each store over every week, before size: one row per week, one column per store."""
    if family == "Storage bins":  # the January peak is national
        return np.ones((len(WEEKS), len(shifts)))
    day = (WEEKS + pd.Timedelta(days=3)).day_of_year.to_numpy()[:, None]
    shifts = np.asarray(shifts, dtype=float)
    width = np.where(shifts > 0, 17.0, 26.0)
    rise = 1 / (1 + np.exp(-(day - 76 - shifts) / np.where(shifts > 0, 7.0, 9.0)))
    fall = 1 / (1 + np.exp((day - 226) / 12))
    rush = 1 + 0.55 * np.exp(-0.5 * ((day - STORE_PEAK_DAY - shifts) / width) ** 2)
    return 1 + 2.5 * rise * fall * rush


def build_stores(rng, history, inventory, pos, future):
    """Split the retailer tables into stores. Channel tables are read, never changed."""
    stores = pd.DataFrame(STORES, columns=["store_id", "channel", "metro", "region", "size", "shift"])
    stores["store_name"] = stores.channel + " " + stores.metro
    family_of = {s[0]: s[2] for s in SKUS}
    past, ahead = np.arange(HISTORY_WEEKS), np.arange(HISTORY_WEEKS, len(WEEKS))
    sales_rows, stock_rows, po_rows = [], [], []

    def rows(table, pair):
        return table[(table.sku_id == pair[0]) & (table.channel == pair[1])]

    for pair in [p for p in RETAIL_PAIRS if p[1] in set(stores.channel)]:
        mine = stores[stores.channel == pair[1]]
        ids = mine.store_id.tolist()
        size = mine["size"].to_numpy() * rng.lognormal(0, 0.08, len(ids))
        weights = store_shapes(family_of[pair[0]], mine["shift"]) * size
        share = weights / weights.sum(axis=1, keepdims=True)

        sold = rows(history, pair).sort_values("week_start")
        noisy = share[past] * rng.lognormal(0, STORE_NOISE, (len(past), len(ids)))
        units = split_units(sold.units_sold.to_numpy(), noisy)
        for i, store in enumerate(ids):
            sales_rows.append(pd.DataFrame({
                "sku_id": pair[0], "channel": pair[1], "store_id": store, "week_start": sold.week_start.to_numpy(),
                "units_sold": units[:, i], "on_promo": sold.on_promo.to_numpy()}))

        # Stock and purchase orders follow each store's season demand, give or take a little.
        demand = rows(future, pair).sort_values("week_start").expected.to_numpy()[:, None] * share[ahead]
        season = demand.sum(axis=0)
        plan = season * rng.uniform(0.99, 1.01, len(ids))
        if pair in MISPLACED:
            short, over, part = MISPLACED[pair]
            moved = part * season[ids.index(short)]
            plan[ids.index(short)] -= moved
            plan[ids.index(over)] += moved
        stock = rows(inventory, pair).iloc[0]
        on_hand = split_units([stock.on_hand_units], plan[None])[0]
        safety = split_units([stock.safety_stock_units], season[None])[0]
        stock_rows += [(pair[0], pair[1], s, h, b) for s, h, b in zip(ids, on_hand, safety)]
        for po in rows(pos, pair).itertuples():
            qty = split_units([po.qty], plan[None])[0]
            po_rows += [(po.po_id, pair[0], pair[1], s, q, po.expected_week) for s, q in zip(ids, qty)]
    return {
        "stores": stores[["store_id", "store_name", "channel", "metro", "region"]],
        "store_sales_weekly": pd.concat(sales_rows, ignore_index=True),
        "store_inventory": pd.DataFrame(stock_rows, columns=[
            "sku_id", "channel", "store_id", "on_hand_units", "safety_stock_units"]),
        "store_open_pos": pd.DataFrame(po_rows, columns=[
            "po_id", "sku_id", "channel", "store_id", "qty", "expected_week"]),
    }


def build_channels(rng, master, pairs, home_depot_units=None):
    """Build every channel-level table for a group of pairs."""
    promos = build_promos(rng, pairs)
    demand = build_demand(rng, promos, pairs, home_depot_units)
    history = demand[demand.week_start < RUN_DATE]
    future = demand[demand.week_start >= RUN_DATE]
    overrides = build_overrides(rng, history)
    inventory, pos = build_supply(rng, master, future, pairs)
    return promos, history, future, overrides, inventory, pos


def generate(seed=SEED):
    """Return (tables, truth) without writing anything."""
    rng = np.random.default_rng(seed)
    master = build_sku_master(rng)
    retail = build_channels(rng, master, RETAIL_PAIRS)
    sold = retail[1]
    home_depot_units = sold[sold.channel == HD].groupby("sku_id").units_sold.sum()
    # keter.com has its own random stream, so changing it never alters the retailer data.
    direct = build_channels(np.random.default_rng([seed, 1]), master, DIRECT_PAIRS, home_depot_units)
    promos, history, future, overrides, inventory, pos = (
        pd.concat(parts, ignore_index=True) for parts in zip(retail, direct)
    )
    promos = promos.sort_values(["start_week", "channel", "sku_id"], ignore_index=True)
    pos.insert(0, "po_id", [f"PO-{n:04d}" for n in range(1, len(pos) + 1)])
    # The spring build has its own stream too: only open POs change, and only by the cut below.
    dc_rng = np.random.default_rng([seed, 2])
    dc_supply, terms = build_dc(dc_rng, master)
    pos = cut_open_pos(dc_rng, pos, inventory, future, master)

    tables = {
        "sku_master": master,
        "sales_weekly": history.drop(columns="expected").reset_index(drop=True),
        "promo_calendar": promos.drop(columns=["true_lift", "true_dip"]),
        "inventory": inventory,
        "open_pos": pos,
        "planner_adjustments": overrides,
        "dc_supply": dc_supply,
        "sku_channel_terms": terms,
        # The store split has its own stream and only reads the channel tables.
        **build_stores(np.random.default_rng([seed, 3]), history, inventory, pos, future),
    }
    truth = {
        "events": [
            {"event_id": p.event_id, "sku_id": p.sku_id, "channel": p.channel,
             "true_lift": p.true_lift, "true_dip": p.true_dip}
            for p in promos.itertuples()
        ],
        "over_planned": {"sku_id": OVER_PLANNED[0], "channel": OVER_PLANNED[1]},
        "biased_channel": {"channel": BIASED_CHANNEL, "bias": OVERRIDE_BIAS},
        "intermittent_pairs": [{"sku_id": s, "channel": c} for s, c in RETAIL_PAIRS if (s, c) in INTERMITTENT],
        "direct_channel": {"channel": DIRECT, "sku_ids": DIRECT_SKUS, "true_dip": 0.0},
        "shortage_pairs": [
            {"sku_id": s, "channel": c, "first_short_week": week, "recovery_week": recovery}
            for (s, c), (week, recovery) in SHORTAGES.items()
        ],
        "expected_horizon_demand": [
            {"sku_id": s, "channel": c, "units": [round(float(u), 2) for u in g.expected]}
            for (s, c), g in future.groupby(["sku_id", "channel"])
        ],
        "short_builds": SHORT_BUILDS,
        "overstock_pairs": [
            {"sku_id": s, "channel": c, "oversized_po_week": week} for (s, c), (week, _) in OVERSTOCKS.items()
        ],
    }
    return tables, truth


def write(out_dir, seed=SEED):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables, truth = generate(seed)
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False, date_format="%Y-%m-%d")
    (out_dir / "_truth.json").write_text(json.dumps(truth, indent=1) + "\n")
    return tables


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "data"
    for table_name, rows in write(target).items():
        print(f"{table_name}: {len(rows)} rows")
