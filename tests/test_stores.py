"""Checks on the store split, store radar, transfers, sell-through and the Overview. Only tests may know the planted answers."""

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import generate_data  # noqa: E402
from pipeline import allocation, radar, service, stores, views  # noqa: E402

DATA, OUT = ROOT / "data", ROOT / "outputs"
KEY = ["sku_id", "channel"]
STORE = [*KEY, "store_id"]
WEEK = pd.Timedelta(weeks=1)
RUN_DATE = pd.Timestamp("2026-12-28")
SOUTH = {"HD-ATL", "HD-DAL", "LOW-CLT", "LOW-HOU", "WMT-ORL"}

# SHA-256 of the channel files and results before stores were added. These must never move.
BEFORE = {
    "data/dc_supply.csv": "cb176fdcdc37661dd7b0e3c414cd5bbd0a39fb30d8212ba2d9aedcee887c8fbc",
    "data/inventory.csv": "9e7540a5bbd056810ab288f63300ef11beb9ccb91dc2889e7399b823ca464809",
    "data/open_pos.csv": "cb3139637c82ba941ba28a1e46770f5a54d0b144b3e9f18d7245ebb45e0be3f7",
    "data/planner_adjustments.csv": "562c2889a2da321ab048043ff10d00457b845d9b59b621657abf907fde1174b5",
    "data/promo_calendar.csv": "1ed3b965a0915df02ccd48f26756b75fe36f137f7384cba7610bfb75291189e7",
    "data/sales_weekly.csv": "50707a35a61a92a5646e5742967d5ce2685ca2e0285a8462421e8430716e6c24",
    "data/sku_channel_terms.csv": "c11044da22d395f4143f58c7a29a39ba0479a70f6df800a3949b27c2c037f882",
    "data/sku_master.csv": "0fdc0af0366176e1033355731b395a4a538662c632a0686883127ad2de89c6ea",
    "outputs/accuracy.parquet": "9bebd177421ad9278afcca3897a3b146a2c09154ccd4970507281ea4b42858f5",
    "outputs/allocation.parquet": "4900094d4035b4e1f31183958f775072e27167afbb07183c2029989c0b0f8869",
    "outputs/forecast.parquet": "0436b05dc5ea48ad50651a2691cb84f803736bad66e580bfe119a9243f5f4f3a",
    "outputs/lift.parquet": "be40687ccbe19136e04da95e259dca50ebe9dcb557e486d4114175f62a60529b",
    "outputs/override_bias.parquet": "c8f8640893f3854d99e08fd7a0360494af6e53e46533582a6155ba283bfff5f6",
    "outputs/projection.parquet": "22f6cae3f165a000ffcf17893f712dd6bd621f61ca44db57a189888ba6183206",
    "outputs/radar.parquet": "c29a2d4b6bd62870696f5be1be218357e37cc43c793dd61f2cab18ebc226d58e",
}


@pytest.fixture(scope="module")
def tables():
    return stores.load_stores()


@pytest.fixture(scope="module")
def saved():
    names = ("forecast", "radar", "projection", "backtest", "accuracy", "store_forecast", "store_radar", "store_projection",
             "store_transfers", "store_accuracy")
    tables = {n: pd.read_parquet(OUT / f"{n}.parquet") for n in names}
    tables["conflicts"] = pd.read_parquet(OUT / "promo_conflicts.parquet")
    return tables


@pytest.fixture(scope="module")
def channels():
    return {"sales": pd.read_csv(DATA / "sales_weekly.csv", parse_dates=["week_start"]), **allocation.load_supply()}


# ---------- the split ----------

@pytest.mark.parametrize("name", BEFORE)
def test_channel_data_and_results_did_not_change(name):
    assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == BEFORE[name]


def test_stores(tables):
    table = tables["stores"]
    assert table.channel.value_counts().to_dict() == {"Home Depot": 4, "Lowe's": 4, "Walmart": 3}
    assert table.store_id.is_unique and not table.store_name.str.contains(r"\d").any()
    assert table.groupby("channel").region.nunique().eq(2).all() and not table.duplicated(["channel", "metro"]).any()


def test_store_rows_add_up_exactly_to_channel_rows(tables, channels):
    has_stores = set(tables["stores"].channel)

    def same(store_table, channel_table, key, columns):
        mine = channel_table[channel_table.channel.isin(has_stores)].set_index(key)[columns].sort_index()
        total = store_table.groupby(key)[columns].sum().sort_index()
        pd.testing.assert_frame_equal(total, mine, check_exact=True)
        assert (store_table[columns] >= 0).all().all() and all(pd.api.types.is_integer_dtype(t) for t in store_table[columns].dtypes)
    same(tables["sales"], channels["sales"], [*KEY, "week_start"], ["units_sold"])
    same(tables["inventory"], channels["inventory"], KEY, ["on_hand_units", "safety_stock_units"])
    same(tables["pos"], channels["pos"], ["po_id", *KEY, "expected_week"], ["qty"])
    assert not tables["sales"].duplicated([*STORE, "week_start"]).any()


def test_split_units_known_answer():
    units = generate_data.split_units([10, 7, 0], [[1, 1, 1], [5, 3, 2], [1, 2, 3]])
    assert units.tolist() == [[4, 3, 3], [4, 2, 1], [0, 0, 0]]
    rng = np.random.default_rng(0)
    totals = rng.integers(0, 5000, 2000)
    assert (generate_data.split_units(totals, rng.random((2000, 4))).sum(axis=1) == totals).all()


def test_southern_stores_sell_earlier_in_spring(tables, channels):
    """Week by which half of the March to July sales are sold, against the middle of the country's own timing."""
    family = channels["master"].set_index("sku_id").family
    sales = tables["sales"]
    sales = sales[(sales.sku_id.map(family) != "Storage bins") & sales.week_start.dt.month.between(2, 6)]
    weekly = sales.assign(day=sales.week_start.dt.day_of_year)
    middle = (weekly.day * weekly.units_sold).groupby(weekly.store_id).sum() / weekly.groupby("store_id").units_sold.sum()
    region = tables["stores"].set_index("store_id")
    for channel, ids in region.groupby("channel").groups.items():
        south = [i for i in ids if i in SOUTH]
        north = [i for i in ids if i not in SOUTH]
        assert middle[south].max() < middle[north].min() - 2, (channel, middle)
    shifts = {s[0]: s[5] for s in generate_data.STORES}
    assert all(-21 <= shifts[s] <= -14 for s in SOUTH) and all(v > 0 for k, v in shifts.items() if k not in SOUTH)
    shape = generate_data.store_shapes("Deck boxes", [-18, 0, 10])[:52]  # the planted peak weeks
    south, middle_week, north = shape.argmax(axis=0)
    assert 2 <= middle_week - south <= 3 and north > middle_week


# ---------- forecast ----------

def test_store_forecast_adds_up_to_the_channel_forecast(saved):
    total = saved["store_forecast"].groupby([*KEY, "week_start"])[["forecast", "baseline"]].sum()
    channel = saved["forecast"].set_index([*KEY, "week_start"])[["forecast", "baseline"]].reindex(total.index)
    assert np.allclose(total, channel)
    assert (saved["store_forecast"].groupby(STORE).size() == 26).all() and saved["store_forecast"].naive.notna().all()


def test_learned_shares_known_answer():
    weeks = pd.date_range("2024-01-01", periods=104, freq="W-MON")
    rows = [(s, "x", i, w, u) for s, split in (("A", (30, 10)), ("B", (20, 20))) for w in weeks for i, u in zip("pq", split)]
    sales = pd.DataFrame(rows, columns=[*STORE, "week_start", "units_sold"])
    shares = stores.learn_shares(sales, {"A": "F", "B": "F"})
    assert np.allclose(shares.groupby([*KEY, "week"]).share.sum(), 1)
    mean = shares.groupby(["sku_id", "store_id"]).share.mean()
    assert mean["A", "p"] == pytest.approx(0.75, abs=0.02) and mean["B", "p"] == pytest.approx(0.5, abs=0.02)


def test_shares_use_only_past_sales(saved, tables, channels):
    family = channels["master"].set_index("sku_id").family.to_dict()
    origin = saved["backtest"].origin.max()
    changed = tables["sales"].copy()
    later = changed.week_start >= origin
    changed.loc[later, "units_sold"] = np.random.default_rng(0).permutation(changed.units_sold[later])
    one = saved["backtest"][saved["backtest"].origin == origin]
    seen = []
    real = stores.learn_shares
    try:
        stores.learn_shares = lambda s, f: seen.append(s) or real(s, f)
        stores.store_accuracy(one, changed, family)
    finally:
        stores.learn_shares = real
    assert len(seen) == 1 and seen[0].week_start.max() < origin


def test_store_accuracy_is_next_to_channel_accuracy(saved):
    table = saved["store_accuracy"].set_index(["level", "channel", "model"]).drop("One store")
    for channel in ("Home Depot", "Lowe's", "Walmart"):
        ours = saved["accuracy"].set_index(["scope", "channel", "model"]).wape["By channel", channel, "Forecast"]
        assert table.wape["Channel", channel, "Forecast"] == pytest.approx(ours)
        assert table.actual_units["Store", channel, "Forecast"] == table.actual_units["Channel", channel, "Forecast"]
        assert table.wape["Store", channel, "Forecast"] >= ours  # splitting cannot make the same error smaller
        assert table.wape["Store", channel, "Forecast"] < table.wape["Store", channel, "Seasonal naive"]


# ---------- store radar ----------

def test_store_stock_adds_up_to_channel_stock(saved):
    columns = ["start_units", "allocation_receipts", "po_receipts", "forecast", "end_units"]
    total = saved["store_projection"].groupby([*KEY, "week_start"])[columns].sum()
    channel = saved["projection"].set_index([*KEY, "week_start"])[columns].reindex(total.index)
    assert np.allclose(total, channel)


def test_store_radar_uses_the_channel_logic(saved, channels):
    """Run the channel radar on one store's rows and compare."""
    weekly = saved["store_projection"].query("store_id == 'LOW-CMH'").drop(columns="store_id")
    history = pd.DataFrame({"average_week": 1.0, "growth": 1.0}, index=pd.MultiIndex.from_frame(weekly[KEY].drop_duplicates()))
    direct = radar.summarise(weekly, channels["master"], history, RUN_DATE).set_index("sku_id")
    ours = saved["store_radar"].query("store_id == 'LOW-CMH'").set_index("sku_id")
    columns = ["first_short_week", "shortfall_units", "shortfall_value", "order_by_week", "actionable", "overstock",
               "excess_units", "excess_value", "max_weeks_of_supply"]
    pd.testing.assert_frame_equal(direct[columns], ours[columns])


def test_no_shortage_smaller_than_one_unit(saved):
    short = saved["store_radar"].shortfall_units
    assert (short[short > 0] >= 1).all()


def test_hidden_stockouts(saved):
    table = saved["store_radar"]
    fine = set(map(tuple, saved["radar"].query("shortfall_units == 0")[KEY].to_numpy()))
    for r in table.itertuples():
        assert r.hidden == (r.shortfall_units > 0 and (r.sku_id, r.channel) in fine), (r.sku_id, r.store_id)
    hidden = table[table.hidden]
    assert set(map(tuple, hidden[KEY].to_numpy())) == set(generate_data.MISPLACED)
    for (sku, _), (short, over, _) in generate_data.MISPLACED.items():
        rows = table[table.sku_id == sku].set_index("store_id")
        assert rows.hidden[short] and rows.overstock[over]
        assert rows.shortfall_units[short] == rows.shortfall_units[rows.hidden].max()


def transfer_case(donor_end, short_end=(5, -10, -20)):
    weeks = pd.date_range("2027-05-03", periods=3, freq="W-MON")
    weekly = pd.DataFrame([("A", "x", s, w, e, 2) for s, ends in (("p", short_end), ("q", donor_end)) for w, e in zip(weeks, ends)],
                          columns=[*STORE, "week_start", "end_units", "safety_stock_units"])
    table = pd.DataFrame({
        "sku_id": "A", "name": "a", "channel": "x", "store_id": ["p", "q"], "shortfall_units": [20.0, 0.0],
        "shortfall_value": [40.0, 0.0], "unit_cost": 2.0, "overstock": [False, True],
        "first_short_week": [weeks[1], pd.NaT]})
    return stores.suggest_transfers(table, weekly)


def test_transfer_known_answer():
    move = transfer_case((90, 80, 70)).iloc[0]
    assert (move.from_store, move.to_store, move.units, move.value) == ("q", "p", 20, 40)
    assert move.ship_by == pd.Timestamp("2027-05-03")
    assert transfer_case((90, 80, 14)).units.tolist() == [12]  # the donor keeps its safety stock
    assert transfer_case((90, 1, 70)).empty  # spare now, but needed before the season ends


def test_suggested_transfers_never_leave_the_donor_short(saved, tables):
    moves, table = saved["store_transfers"], saved["store_radar"].set_index(["sku_id", "store_id"])
    assert len(moves) and (moves.units > 0).all() and (moves.ship_by >= RUN_DATE).all()
    channel = tables["stores"].set_index("store_id").channel
    assert (moves.from_store.map(channel) == moves.channel).all() and (moves.to_store.map(channel) == moves.channel).all()
    assert table.loc[list(zip(moves.sku_id, moves.from_store))].overstock.all()
    weekly = saved["store_projection"]
    for (sku, donor), g in moves.groupby(["sku_id", "from_store"]):
        mine = weekly[(weekly.sku_id == sku) & (weekly.store_id == donor)].set_index("week_start")
        sent = g.groupby("ship_by").units.sum().reindex(mine.index, fill_value=0).cumsum()
        left = (mine.end_units - sent)[sent > 0]
        assert (left >= mine.safety_stock_units[left.index] - 1e-9).all(), (sku, donor)
    into = moves.groupby(["sku_id", "to_store"]).units.sum()
    for pair, units in into.items():
        assert units <= np.ceil(table.shortfall_units[pair]) and table.transfer_in_units[pair] == units


def test_planted_stories(saved):
    """DB-04 at Home Depot: the South runs out first, Memorial Day week everywhere. SB-01 at Amazon: too late."""
    home_depot = saved["store_radar"].query("sku_id == 'DB-04' and channel == 'Home Depot'").set_index("store_id")
    week = home_depot.first_short_week
    assert week.notna().all() and not home_depot.hidden.any()
    assert week[["HD-ATL", "HD-DAL"]].max() < week[["HD-CHI", "HD-PHL"]].min()
    memorial = pd.Timestamp("2027-05-31")
    assert (week <= memorial).all() and (home_depot.actionable).all()
    weekly = saved["store_projection"].query("sku_id == 'DB-04' and channel == 'Home Depot' and week_start == @memorial")
    assert (weekly.end_units < 0).all()
    bins = saved["radar"].query("sku_id == 'SB-01' and channel == 'Amazon'").iloc[0]
    assert bins.shortfall_units > 0 and not bins.actionable and bins.order_by_week < RUN_DATE


def test_pipeline_never_opens_truth_and_store_outputs_are_up_to_date(tmp_path):
    for path in (ROOT / "pipeline").rglob("*.py"):
        assert "_truth" not in path.read_text() and "generate_data" not in path.read_text(), path
    assert "_truth" not in (ROOT / "app.py").read_text()
    code = f"""
import sys
opened = []
sys.addaudithook(lambda e, a: opened.append(str(a[0])) if e == "open" else None)
sys.path.insert(0, {str(ROOT)!r})
from pipeline import stores
stores.main({str(tmp_path)!r})
assert any("store_sales_weekly" in f for f in opened)
assert not [f for f in opened if "_truth" in f or "generate_data" in f]
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)
    for name in ("store_forecast", "store_radar", "store_projection", "store_transfers", "store_accuracy"):
        pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / f"{name}.parquet"), pd.read_parquet(OUT / f"{name}.parquet"))


# ---------- sell-through ----------

def small_weekly(forecast, start, po):
    weeks = pd.date_range("2027-01-04", periods=len(forecast), freq="W-MON")
    table = pd.DataFrame({"sku_id": "A", "channel": "x", "week_start": weeks, "forecast": np.array(forecast, dtype=float),
                          "po_receipts": po, "allocation_receipts": 0})
    end = start + (table.po_receipts - table.forecast).cumsum()
    return table.assign(start_units=end - table.po_receipts + table.forecast)


def test_sell_through_known_answer():
    plenty = small_weekly([10, 10, 10], 20, [0, 40, 0])
    assert views.sell_through(plenty, "channel").sell_through["x"] == pytest.approx(30 / 60)
    assert views.sell_through_curve(plenty).tolist() == pytest.approx([10 / 60, 20 / 60, 30 / 60])
    scarce = small_weekly([10, 10, 10], 15, [0, 0, 5])  # 20 units for 30 wanted
    row = views.sell_through(scarce, "channel").loc["x"]
    assert (row.start, row.receipts, row.sold, row.sell_through) == (15, 5, 20, 1)
    assert views.sold_to_date(scarce).tolist() == [10, 15, 20]


def test_sell_through_matches_supply(saved, channels):
    table = views.sell_through(saved["projection"], KEY)
    assert table.sell_through.between(0, 1).all()
    assert table.start.equals(channels["inventory"].set_index(KEY).on_hand_units.sort_index().astype(float).rename("start"))
    ended = saved["projection"].groupby(KEY).end_units.last().clip(lower=0)
    assert np.allclose(table.start + table.receipts - table.sold, ended)
    assert views.sell_through_curve(saved["projection"]).iloc[-1] == pytest.approx(
        table.sold.sum() / (table.start + table.receipts).sum())


# ---------- Overview ----------

def test_heat_steps():
    assert [views.heat_step(v) for v in (0, 1, 2499, 2500, 9999, 10000, 25000, 50000, 1e6)] == [0, 1, 1, 2, 2, 3, 4, 5, 5]


def test_heat_cells(saved, channels):
    family = channels["master"][["sku_id", "family"]]
    price = service.prices(channels["master"], channels["terms"])
    channel, store = (service.add_revenue(saved[n], price).merge(family, on="sku_id") for n in ("radar", "store_radar"))
    by_channel, by_store = views.heat_cells(channel, "channel"), views.store_cells(store, channel)
    assert by_channel.shortfall_value.sum() == pytest.approx(channel.shortfall_value.sum())
    assert by_channel.excess_value.sum() == pytest.approx(channel.excess_value.sum())
    late = by_store[by_store.too_late]
    assert list(zip(late.family, late["column"])) == [("Storage bins", "Amazon")]
    cell = by_store[(by_store["column"] == "HD-ATL") & (by_store.family == "Deck boxes")].iloc[0]
    assert cell.lines[0][0].startswith("Large Woodgrain") and round(cell.lines[0][2]) == 477 and cell.step == 4
    assert cell.lines[0][4] == pytest.approx(cell.lines[0][2] * price["DB-04", "Home Depot"])
    assert not set(by_store["column"]) & {"Home Depot", "Lowe's", "Walmart"}


def test_next_actions(saved, tables):
    names = tables["stores"].set_index("store_id").store_name
    table = views.next_actions(saved["radar"], saved["store_radar"], saved["store_transfers"], saved["projection"], saved["conflicts"],
                               names)
    assert table.act_by.is_monotonic_increasing and table.act_by.notna().all()
    assert table.kind.value_counts().to_dict() == {"Reorder": 5, "Expedite": 1, "Transfer": len(saved["store_transfers"]),
                                                   "Overstock": 2, "Promo": 8}
    assert (table.iloc[0].kind, table.iloc[0].sku_id) == ("Expedite", "SB-01")
    assert table[table.kind == "Transfer"].detail.str.startswith("Suggestion").all()
    deck = table[(table.sku_id == "DB-04") & (table.kind == "Reorder")].iloc[0]
    assert "Home Depot Atlanta and Home Depot Dallas, week of May 17" in deck.detail
    alone = saved["store_radar"].assign(transfer_in_units=0)
    without = views.next_actions(saved["radar"], alone, saved["store_transfers"].iloc[:0], saved["projection"],
                                 saved["conflicts"], names)
    assert (without.detail.str.startswith("Hidden")).sum() == saved["store_radar"].hidden.sum()


def open_page(page, **state):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    for name, value in {"page": page, **state}.items():
        app.session_state[name] = value
    app.run()
    assert not app.exception, [e.message for e in app.exception]
    return app


def html_of(app):
    return "".join(h.proto.body for h in app.get("html"))


def test_overview_shows_stores_actions_and_target():
    app = open_page("Overview")
    app.button(key="queue_toggle").click().run()  # show every action
    text = html_of(app)
    assert all(f">{kind}</span>" in text for kind in ("Reorder", "Expedite", "Transfer", "Overstock", "Promo"))
    assert "Too late" in text and "excess stock" in text
    figures = "".join(str(c.proto) for c in app.get("plotly_chart"))
    assert "85% target (assumption)" in figures and "Minneapolis" not in figures
    table = next(t.value for t in app.dataframe if "Channel total" in t.value)
    assert len(table) == 19 and table["Channel total"].map(list).map(lambda v: v[0]).value_counts()["Looks fine"] == 8
    app.segmented_control(key="heat_view").set_value("Stores").run()
    heat = str(app.get("plotly_chart")[1].proto)
    assert not app.exception and "Walmart Minneapolis" in heat and "Home Depot Atlanta" in heat


def test_supply_page_by_store():
    app = open_page("Supply: allocation and replenishment", sku="DB-03", channel="Lowe's")
    assert any("Hidden stockout" in w.value for w in app.warning)
    app.selectbox(key="supply_store_Lowe's").set_value("LOW-HOU").run()
    assert not app.exception and "Suggestion: move 232 units here" in html_of(app)
    assert "Sell-in (shipments to the store)" in str(app.get("plotly_chart")[0].proto)
    table = next(d.value for d in app.dataframe if "Season sell-through" in d.value)
    assert {"All stores", "Houston", "No store split"} <= set(table["Store"])
    app.session_state["rule_choice"] = "Margin first"
    app.run()
    assert not app.exception


def test_no_blue_anywhere():
    import re
    for path in (ROOT / "app.py", ROOT / ".streamlit" / "config.toml"):
        for code in re.findall(r"#([0-9A-Fa-f]{6})\b", path.read_text()):
            red, green, blue = (int(code[i:i + 2], 16) for i in (0, 2, 4))
            violet = code.upper() in ("5B3FD1", "EEEAFD")
            dark = code.upper() in ("1E2228", "2E333B", "A7ABB2")  # the requested sidebar grays
            assert violet or dark or blue <= max(red, green), code
