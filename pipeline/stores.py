"""Stores: middle-out forecast, store radar, hidden stockouts and suggested transfers.

Store forecast = channel forecast x the store's share of the channel that week, learned from past store sales.
The store radar is the channel radar run on stores: same projection, same flags, same thresholds.
The channel numbers are read, never changed, and store numbers always add up to them.

Usage: python pipeline/stores.py  (after forecast.py, backtest.py, allocation.py and radar.py)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import allocation, radar  # noqa: E402
from pipeline.backtest import score  # noqa: E402

KEY = ["sku_id", "channel"]
STORE = [*KEY, "store_id"]
WEEK = pd.Timedelta(weeks=1)
SMOOTH = 2  # weeks either side used to smooth the yearly share profile
TRANSFER_WEEKS = 1  # assumed time to move stock between two stores
WHOLE_UNIT = 1  # a shortage of less than one unit comes from splitting forecasts, not from missing stock


def load_stores(data_dir=ROOT / "data"):
    data_dir = Path(data_dir)
    return {
        "stores": pd.read_csv(data_dir / "stores.csv"),
        "sales": pd.read_csv(data_dir / "store_sales_weekly.csv", parse_dates=["week_start"]),
        "inventory": pd.read_csv(data_dir / "store_inventory.csv"),
        "pos": pd.read_csv(data_dir / "store_open_pos.csv", parse_dates=["expected_week"]),
    }


# ---------- forecast ----------

def week_number(weeks):
    """Week of the year, 0 to 51."""
    return np.minimum((weeks.dt.day_of_year + 2) // 7, 51)


def learn_shares(sales, family_of):
    """Share of the channel by store, for every SKU x channel and week of the year. One row adds up to 1.

    The yearly shape is learned per family and channel, where there is enough history to be steady. Each SKU
    then keeps its own split between stores, measured against that shape.
    """
    sales = sales.assign(family=sales.sku_id.map(family_of), week=week_number(sales.week_start))
    group = ["family", "channel"]
    units = sales.groupby([*group, "store_id", "week"]).units_sold.sum().unstack("week", fill_value=0)
    units = units.reindex(columns=range(52), fill_value=0)
    smooth = sum(np.roll(units.to_numpy(dtype=float), move, axis=1) for move in range(-SMOOTH, SMOOTH + 1))
    smooth = pd.DataFrame(smooth, index=units.index, columns=units.columns)
    shape = (smooth / smooth.groupby(level=group).transform("sum")).stack().rename("shape").reset_index()

    sold = sales.groupby([*KEY, "family", "week"]).units_sold.sum().rename("total").reset_index()
    out = sold.merge(shape, on=[*group, "week"])
    expected = (out.total * out["shape"]).groupby([out[c] for c in STORE]).sum()
    own = sales.groupby(STORE).units_sold.sum() / expected
    out["share"] = out["shape"] * own.reindex(pd.MultiIndex.from_frame(out[STORE])).to_numpy()
    out["share"] /= out.groupby([*KEY, "week"]).share.transform("sum")
    return out[[*STORE, "week", "share"]]


def split_forecast(forecast, shares, columns=("forecast", "baseline")):
    """Channel rows x store share. Channels without stores drop out."""
    out = forecast.assign(week=week_number(forecast.week_start)).merge(shares, on=[*KEY, "week"])
    for column in columns:
        out[column] = out[column] * out.share
    return out.drop(columns="week")


def last_year(table, sales):
    """Each store's own sales 52 weeks earlier, as the benchmark."""
    old = sales[[*STORE, "week_start", "units_sold"]].rename(columns={"units_sold": "naive"})
    return table.drop(columns="naive").merge(
        old.assign(week_start=old.week_start + 52 * WEEK), on=[*STORE, "week_start"], how="left", validate="m:1")


def store_accuracy(backtest, sales, family_of):
    """Store WAPE next to channel WAPE, on the same weeks, products and starting points.

    Shares are learned again at every starting point, from sales before it.
    """
    channels = sales.channel.unique()
    channel_rows = backtest[backtest.channel.isin(channels)]
    parts = []
    for origin, g in channel_rows.groupby("origin"):
        shares = learn_shares(sales[sales.week_start < origin], family_of)
        parts.append(split_forecast(g.drop(columns="units_sold"), shares, ["forecast"]))
    rows = last_year(pd.concat(parts, ignore_index=True), sales)
    rows = rows.merge(sales[[*STORE, "week_start", "units_sold"]], on=[*STORE, "week_start"], validate="m:1")
    cuts = [("Channel", "All retailers with stores", None, channel_rows), ("Store", "All retailers with stores", None, rows)]
    for channel in channels:
        cuts += [("Channel", channel, None, channel_rows[channel_rows.channel == channel]),
                 ("Store", channel, None, rows[rows.channel == channel])]
    cuts += [("One store", channel, store, g) for (channel, store), g in rows.groupby(["channel", "store_id"])]
    return pd.DataFrame([
        {"level": level, "channel": channel, "store_id": store, "model": label, **score(g.units_sold, g[column])}
        for level, channel, store, g in cuts
        for label, column in (("Forecast", "forecast"), ("Seasonal naive", "naive"))])


# ---------- stock ----------

def as_channel(table):
    """Put the store in the channel column, so allocation.py and radar.py treat every store as a channel."""
    return table.assign(channel=table.store_id).drop(columns="store_id")


def as_store(table, channel_of):
    table = table.rename(columns={"channel": "store_id"})
    table.insert(1, "channel", table.store_id.map(channel_of))
    return table


def split_receipts(weekly, need):
    """Share each week's spring build receipts of a channel across its stores, in proportion to season need."""
    frames = []
    receipts = weekly[weekly.allocation_receipts > 0]
    groups = dict(list(receipts.groupby(KEY)))
    for pair, g in need.groupby(KEY):
        if pair not in groups:
            continue
        weight = g.need.to_numpy(dtype=float)
        mine = groups[pair].sort_values("week_start")
        sent = np.zeros(len(g), dtype=int)
        for week, running in zip(mine.week_start, mine.allocation_receipts.cumsum()):
            # Follow the running total, so rounding never builds up in one store.
            gap = np.maximum(weight * running / weight.sum() - sent, 0)
            units = allocation.whole_units(gap * (running - sent.sum()) / gap.sum(), running - sent.sum())
            sent += units
            frames.append(pd.DataFrame({"sku_id": pair[0], "channel": g.store_id.to_numpy(), "week_start": week,
                                        "units": units}))
    return pd.concat(frames, ignore_index=True)


def suggest_transfers(table, weekly):
    """Store-to-store moves inside one channel: from an overstocked store to one running short. Suggestions only.

    A store gives up only what it never needs: its lowest projected stock above safety stock from the week the
    units leave. Earliest shortages are served first, from the store with the most to spare.
    """
    stock = weekly.assign(spare=weekly.end_units - weekly.safety_stock_units)
    stock = {k: g.set_index("week_start").spare for k, g in stock.groupby(["sku_id", "store_id"])}
    given, rows = {}, []
    short = table[table.shortfall_units > 0].sort_values(["first_short_week", "shortfall_value"], ascending=[True, False])
    for r in short.itertuples():
        ship = r.first_short_week - TRANSFER_WEEKS * WEEK
        donors = table[(table.sku_id == r.sku_id) & (table.channel == r.channel) & table.overstock
                       & (table.store_id != r.store_id) & (table.shortfall_units == 0)]
        spare = {d: stock[(r.sku_id, d)].loc[ship:].min() - given.get((r.sku_id, d), 0) for d in donors.store_id}
        wanted = int(np.ceil(r.shortfall_units))
        for donor in sorted(spare, key=spare.get, reverse=True):
            units = min(wanted, int(np.floor(max(spare[donor], 0))))
            if units < 1 or ship < weekly.week_start.min():
                continue
            given[(r.sku_id, donor)] = given.get((r.sku_id, donor), 0) + units
            wanted -= units
            rows.append((r.sku_id, r.name, r.channel, donor, r.store_id, units, units * r.unit_cost, ship))
    return pd.DataFrame(rows, columns=["sku_id", "name", "channel", "from_store", "to_store", "units", "value", "ship_by"])


def run_radar(forecast, weekly_channel, channel_radar, tables, master):
    """(store radar, weekly store projection, transfers) for the channel projection passed in."""
    stores = tables["stores"].set_index("store_id")
    ours, stock, pos = (as_channel(t) for t in (forecast, tables["inventory"], tables["pos"]))
    need = as_store(allocation.season_need(ours, stock, pos), stores.channel)
    weekly = radar.project(ours, stock, pos, split_receipts(weekly_channel, need))
    history = radar.history_summary(as_channel(tables["sales"]), ours)
    tiny = weekly.end_units.between(-WHOLE_UNIT, 0, inclusive="neither")
    table = radar.summarise(weekly.assign(end_units=weekly.end_units.mask(tiny, 0.0)), master, history, forecast.week_start.min())
    table, weekly = as_store(table, stores.channel), as_store(weekly, stores.channel)
    table.insert(3, "store_name", table.store_id.map(stores.store_name))
    table["region"] = table.store_id.map(stores.region)
    safe = channel_radar[channel_radar.shortfall_units == 0].set_index(KEY).index
    table["hidden"] = (table.shortfall_units > 0) & pd.MultiIndex.from_frame(table[KEY]).isin(safe)
    moves = suggest_transfers(table, weekly)
    into = moves.groupby(["sku_id", "to_store"]).units.sum()
    table["transfer_in_units"] = [int(into.get(k, 0)) for k in zip(table.sku_id, table.store_id)]
    ship = moves.groupby(["sku_id", "to_store"]).ship_by.min()
    table["transfer_ship_by"] = pd.to_datetime([ship.get(k, pd.NaT) for k in zip(table.sku_id, table.store_id)])
    return table, weekly, moves


def main(out_dir=ROOT / "outputs", data_dir=ROOT / "data"):
    saved, out_dir = ROOT / "outputs", Path(out_dir)
    tables = load_stores(data_dir)
    master = allocation.load_supply(data_dir)["master"]
    family_of = master.set_index("sku_id").family.to_dict()
    read = {n: pd.read_parquet(saved / f"{n}.parquet") for n in ("forecast", "projection", "radar", "backtest")}
    forecast = last_year(split_forecast(read["forecast"], learn_shares(tables["sales"], family_of)), tables["sales"])
    table, weekly, moves = run_radar(forecast, read["projection"], read["radar"], tables, master)
    results = {"store_forecast": forecast, "store_radar": table, "store_projection": weekly,
               "store_transfers": moves, "store_accuracy": store_accuracy(read["backtest"], tables["sales"], family_of)}
    for name, result in results.items():
        result.to_parquet(out_dir / f"{name}.parquet", index=False)
    return results


if __name__ == "__main__":
    done = main()
    short = done["store_radar"].query("shortfall_units > 0").sort_values("first_short_week")
    print(short[["sku_id", "store_id", "first_short_week", "shortfall_units", "hidden", "transfer_in_units"]].to_string(index=False))
    print(done["store_radar"].query("overstock")[["sku_id", "store_id", "excess_units", "max_weeks_of_supply"]].to_string(index=False))
    print(done["store_transfers"].drop(columns="name").to_string(index=False))
    print(done["store_accuracy"].round(3).to_string(index=False))
