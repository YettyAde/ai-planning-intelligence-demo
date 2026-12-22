"""Checks on the spring build, the allocation and the radar. Only tests may read _truth.json."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import generate_data  # noqa: E402
from pipeline import allocation, radar  # noqa: E402

DATA, OUT = ROOT / "data", ROOT / "outputs"
KEY = ["sku_id", "channel"]
WEEK = pd.Timedelta(weeks=1)
RUN_DATE = pd.Timestamp("2026-12-28")
DB04 = ("DB-04", "Home Depot")

# SHA-256 of each file as it was before the spring build was added.
BEFORE = {
    "inventory.csv": "9e7540a5bbd056810ab288f63300ef11beb9ccb91dc2889e7399b823ca464809",
    "planner_adjustments.csv": "562c2889a2da321ab048043ff10d00457b845d9b59b621657abf907fde1174b5",
    "promo_calendar.csv": "1ed3b965a0915df02ccd48f26756b75fe36f137f7384cba7610bfb75291189e7",
    "sales_weekly.csv": "50707a35a61a92a5646e5742967d5ce2685ca2e0285a8462421e8430716e6c24",
    "sku_master.csv": "0fdc0af0366176e1033355731b395a4a538662c632a0686883127ad2de89c6ea",
}
TRUTH_BEFORE = "3451d61f97fcc1741174bcc96ae30b10b445e0101fc317f4d9acda041b5bb46b"


@pytest.fixture(scope="module")
def truth():
    return json.loads((DATA / "_truth.json").read_text())


@pytest.fixture(scope="module")
def supply():
    return allocation.load_supply()


@pytest.fixture(scope="module")
def forecast():
    return pd.read_parquet(OUT / "forecast.parquet")


@pytest.fixture(scope="module")
def lift():
    return pd.read_parquet(OUT / "lift.parquet")


@pytest.fixture(scope="module")
def allocated():
    return pd.read_parquet(OUT / "allocation.parquet")


@pytest.fixture(scope="module")
def weekly():
    return pd.read_parquet(OUT / "projection.parquet")


@pytest.fixture(scope="module")
def result():
    return pd.read_parquet(OUT / "radar.parquet").set_index(KEY)


def pairs(rows):
    return {(r["sku_id"], r["channel"]) for r in rows}


# ---------- data ----------

def test_earlier_tables_are_byte_identical(truth):
    """Only open_pos.csv was allowed to change. Everything already in _truth.json is unchanged too."""
    for name, digest in BEFORE.items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name
    old = {k: v for k, v in truth.items() if k not in ("short_builds", "overstock_pairs")}
    assert hashlib.sha256((json.dumps(old, indent=1) + "\n").encode()).hexdigest() == TRUTH_BEFORE


def test_changing_the_spring_build_leaves_other_tables_alone(monkeypatch):
    before, _ = generate_data.generate()
    monkeypatch.setattr(generate_data, "SPRING_BUILD", {"DB-04": 10})
    monkeypatch.setattr(generate_data, "BUILD_SHARE", (0.05, 0.06))
    after, _ = generate_data.generate()
    assert not before["open_pos"].equals(after["open_pos"])
    for name in ("sku_master", "sales_weekly", "promo_calendar", "inventory", "planner_adjustments"):
        pd.testing.assert_frame_equal(before[name], after[name])


def test_spring_build(supply, forecast, truth):
    dc = supply["dc"]
    assert dc.week_start.between("2027-01-01", "2027-03-31").all() and (dc.week_start.dt.day_of_week == 0).all()
    assert (dc.units_available > 0).all() and not dc.duplicated(["sku_id", "week_start"]).any()
    need = allocation.season_need(forecast, supply["inventory"], supply["pos"]).groupby("sku_id").need.sum()
    cover = dc.groupby("sku_id").units_available.sum() / need
    assert len(cover) == 15
    short = truth["short_builds"]
    assert "DB-04" in short and 2 <= len(short) <= 3
    assert cover[short].between(0.88, 0.92).all(), cover
    assert cover.drop(short).between(0.95, 1.10).all(), cover


def test_channel_terms(supply):
    terms = supply["terms"]
    assert set(map(tuple, terms[KEY].to_numpy())) == set(map(tuple, supply["inventory"][KEY].to_numpy()))
    direct = terms[terms.channel == "keter.com"].set_index("sku_id")
    retail = terms[terms.channel != "keter.com"]
    assert retail.committed_min_pct.between(0.80, 0.85).all() and (direct.committed_min_pct == 0).all()
    ratio = direct.margin_per_unit / retail.groupby("sku_id").margin_per_unit.mean().reindex(direct.index)
    assert ratio.between(1.95, 2.55).all(), ratio


# ---------- allocation ----------

def test_season_need_known_answer():
    forecast = pd.DataFrame({"sku_id": "A", "channel": ["x", "x", "y"], "forecast": [50.2, 50, 10]})
    stock = pd.DataFrame({"sku_id": "A", "channel": ["x", "y"], "on_hand_units": [20, 90],
                          "safety_stock_units": [5, 5]})
    pos = pd.DataFrame({"sku_id": ["A", "A"], "channel": ["x", "x"], "qty": [10, 15]})
    assert allocation.season_need(forecast, stock, pos).need.tolist() == [61, 0]


def test_rules_known_answer():
    need, minimum, margin = np.array([100, 100, 50]), np.array([80, 80, 0]), np.array([10.0, 12.0, 25.0])
    assert allocation.fair_share(need, 225).tolist() == [90, 90, 45]
    assert allocation.margin_first(need, 225, minimum, margin).tolist() == [80, 95, 50]
    assert allocation.margin_first(need, 80, minimum, margin).tolist() == [40, 40, 0]
    assert allocation.whole_units(np.array([1.5, 1.4, 1.1]), 4).tolist() == [2, 1, 1]


def test_allocation_totals(allocated, supply):
    build = supply["dc"].groupby("sku_id").units_available.sum()
    for (sku, rule), g in allocated.groupby(["sku_id", "rule"]):
        assert g.allocated.sum() == min(build[sku], g.need.sum()), (sku, rule)
        assert (rule == "full need") == (build[sku] >= g.need.sum())
        assert g.allocated.between(0, g.need).all()
    rules = allocated.groupby("sku_id").rule.unique().map(set)
    assert all(r in ({"full need"}, {"fair share", "margin first"}) for r in rules)
    assert (allocated.short == allocated.need - allocated.allocated).all()
    assert np.allclose(allocated.margin_earned, allocated.allocated * allocated.margin_per_unit)


def test_margin_first_respects_minimums_and_order(allocated):
    for sku, g in allocated[allocated.rule == "margin first"].groupby("sku_id"):
        assert (g.allocated >= g.committed_min).all(), sku
        g = g.sort_values("margin_per_unit", ascending=False)
        partly = np.flatnonzero(g.allocated < g.need)  # after the first unfilled channel, minimums only
        assert (g.allocated.iloc[partly[0] + 1 :] == g.committed_min.iloc[partly[0] + 1 :]).all(), sku
        fair = allocated[(allocated.sku_id == sku) & (allocated.rule == "fair share")]
        assert g.margin_earned.sum() >= fair.margin_earned.sum()


def test_fair_share_gives_equal_percentages(allocated):
    """Equal apart from rounding to whole units."""
    for sku, g in allocated[allocated.rule == "fair share"].groupby("sku_id"):
        exact = g.need * g.allocated.sum() / g.need.sum()
        assert ((g.allocated - exact).abs() < 1).all(), sku


def test_units_ship_the_week_after_the_dc_gets_them(allocated, supply):
    for rule in ("fair share", "margin first"):
        shipped = allocation.receipts(allocated, supply["dc"], rule)
        assert (shipped.units >= 0).all()
        chosen = allocated[allocated.rule.isin(["full need", rule])].set_index(KEY).allocated
        assert shipped.groupby(KEY).units.sum().equals(chosen.sort_index().rename("units"))
        arrived = supply["dc"].set_index(["sku_id", "week_start"]).units_available
        sent = shipped.groupby(["sku_id", "week_start"]).units.sum()
        for (sku, week), units in sent.items():
            assert units <= arrived[(sku, week - WEEK)] + 5, (sku, week)  # rounding across 5 channels
        for sku, g in sent.groupby("sku_id"):  # cumulatively never ahead of the DC
            received = arrived[sku].cumsum().to_numpy()
            assert (g.cumsum().to_numpy() <= received + 3).all(), sku


# ---------- radar ----------

def test_inventory_reconciles_every_week(weekly, supply, allocated):
    assert (weekly.groupby(KEY).size() == 26).all() and len(weekly) == 58 * 26
    moved = weekly.start_units + weekly.allocation_receipts + weekly.po_receipts - weekly.forecast
    assert np.allclose(weekly.end_units, moved)
    stock = supply["inventory"].set_index(KEY).on_hand_units
    for pair, g in weekly.groupby(KEY):
        assert g.start_units.iloc[0] == pytest.approx(stock[pair])
        assert np.allclose(g.start_units.iloc[1:], g.end_units.iloc[:-1])
    assert weekly.po_receipts.sum() == supply["pos"].qty.sum()
    assert weekly.allocation_receipts.sum() == allocated[allocated.rule != "margin first"].allocated.sum()


def small_case(forecast, stock, po=(), safety=5):
    weeks = pd.date_range("2027-05-03", periods=8, freq="W-MON")
    table = pd.DataFrame({"sku_id": "A", "channel": "x", "week_start": weeks, "forecast": forecast,
                          "baseline": forecast, "naive": forecast, "on_promo": 0}).astype({"forecast": float})
    inventory = pd.DataFrame({"sku_id": ["A"], "channel": ["x"], "on_hand_units": [stock],
                              "safety_stock_units": [safety]})
    pos = pd.DataFrame([("A", "x", q, weeks[w]) for w, q in po], columns=[*KEY, "qty", "expected_week"])
    pos = pos.astype({"qty": int, "expected_week": "datetime64[us]"})
    none = pd.DataFrame({"sku_id": ["A"], "channel": ["x"], "week_start": [weeks[0]], "units": [0]})
    weekly = radar.project(table, inventory, pos, none)
    master = pd.DataFrame({"sku_id": ["A"], "name": ["a"], "unit_cost": [2.0], "lead_time_weeks": [4]})
    history = pd.DataFrame({"average_week": [10.0], "growth": [1.2]},
                           index=pd.MultiIndex.from_tuples([("A", "x")]))
    return radar.summarise(weekly, master, history, pd.Timestamp("2027-04-26")).iloc[0]


def test_stockout_known_answer():
    row = small_case([10] * 8, stock=32, po=[(5, 60)])  # ends 22, 12, 2, -8, -18, 32, ...
    assert row.first_risk_week == pd.Timestamp("2027-05-17")
    assert row.first_short_week == pd.Timestamp("2027-05-24")
    assert (row.shortfall_units, row.shortfall_value) == (18, 36)
    assert row.order_by_week == pd.Timestamp("2027-04-26") and row.actionable
    assert row.driver == "trend" and not row.overstock


def test_overstock_known_answer():
    row = small_case([10] * 8, stock=85, po=[(7, 100)])  # ends at 105 units, 10.5 weeks of supply
    assert row.end_of_season_units == 105 and row.max_weeks_of_supply == pytest.approx(10.5)
    assert (row.excess_units, row.excess_value) == (65, 130)
    assert row.overstock and row.excess_driver == "oversized open PO"
    assert pd.isna(row.first_short_week) and not row.actionable and row.shortfall_units == 0
    early = small_case([10] * 4 + [40] * 4, stock=230)  # over 12 weeks early on, sold by season end
    assert early.max_weeks_of_supply == pytest.approx(220 / 17.5) and early.overstock
    assert early.end_of_season_units == 30 and early.excess_units == 0


def test_weeks_of_supply_looks_four_weeks_ahead():
    ahead = radar.average_ahead(np.array([1.0, 2, 3, 4, 5, 6]))
    assert ahead.tolist() == [3.5, 4.5, 4.5, 4.5, 4.5, 4.5]


def test_stockout_driver_known_answer():
    week = lambda promo, base: pd.Series({"on_promo": promo, "baseline": base})  # noqa: E731
    year = pd.Series({"average_week": 100.0, "growth": 1.1})
    assert radar.stockout_driver(week(1, 100), year) == "promo"
    assert radar.stockout_driver(week(0, 200), year) == "season"
    assert radar.stockout_driver(week(0, 90), year) == "trend"


def test_only_planted_shortages_are_flagged(result, truth):
    planted = {(p["sku_id"], p["channel"]): pd.Timestamp(p["first_short_week"]) for p in truth["shortage_pairs"]}
    flagged = result[result.shortfall_units > 0]
    assert set(flagged.index) == set(planted)
    for pair, week in planted.items():  # the forecast may move the week by one either way
        assert abs(flagged.first_short_week[pair] - week) <= WEEK, pair


def test_headline_shortages(result):
    home_depot, amazon = result.loc[DB04], result.loc[("SB-01", "Amazon")]
    assert home_depot.first_short_week == pd.Timestamp("2027-05-24") and home_depot.driver == "promo"
    assert home_depot.order_by_week == home_depot.first_short_week - 7 * WEEK and home_depot.actionable
    assert amazon.order_by_week < RUN_DATE and not amazon.actionable


def test_only_planted_overstock_is_flagged(result, truth):
    planted = pairs(truth["overstock_pairs"])
    assert len(planted) == 2 and not planted & pairs(truth["shortage_pairs"])
    assert set(result.index[result.overstock]) == planted
    flagged = result.loc[list(planted)]
    assert (flagged.excess_units > 0).all() and (flagged.excess_driver == "oversized open PO").all()


def test_planned_lift_scenario(result, lift):
    event = lift[(lift.event_id == "HD-MEM-2027") & (lift.sku_id == "DB-04")].iloc[0]
    row = result.loc[DB04]
    assert row.lift_event == "Memorial Day" and row.scenario_overstock
    assert row.scenario_excess_units == pytest.approx(event.lift_gap_units, rel=0.10)
    assert row.scenario_excess_units == pytest.approx(523, rel=0.10)
    assert (row.planned_lift, row.measured_lift, row.lift_gap_points) == pytest.approx(
        (event.planned_lift, event.measured_lift, event.lift_gap_points))
    assert (result.scenario_excess_units >= 0).all()


def test_pipeline_never_names_truth():
    for path in (ROOT / "pipeline").rglob("*.py"):
        assert "_truth" not in path.read_text(), path


def test_pipeline_never_opens_truth_and_outputs_are_up_to_date(tmp_path):
    """Rerun both stages while recording every file opened, then compare with the saved outputs."""
    code = f"""
import sys
opened = []
sys.addaudithook(lambda e, a: opened.append(str(a[0])) if e == "open" else None)
sys.path.insert(0, {str(ROOT)!r})
from pipeline import allocation, radar
allocation.main({str(tmp_path)!r})
radar.main({str(tmp_path)!r})
assert any("dc_supply" in f for f in opened)
assert not [f for f in opened if "_truth" in f]
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)
    for name in ("allocation", "radar", "projection"):
        pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / f"{name}.parquet"),
                                      pd.read_parquet(OUT / f"{name}.parquet"))
