"""Checks on the synthetic data in data/. Only tests may read _truth.json."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from generate_data import WEEKS, generate, seasonal_index  # noqa: E402

DATA = ROOT / "data"
KEY = ["sku_id", "channel"]
DIRECT = "keter.com"
WEEK = pd.Timedelta(weeks=1)
RUN_DATE = pd.Timestamp("2026-12-28")
HORIZON = pd.date_range(RUN_DATE, periods=26, freq="W-MON")
FILES = ["sku_master", "sales_weekly", "promo_calendar", "inventory", "open_pos", "planner_adjustments",
         "dc_supply", "sku_channel_terms", "stores", "store_sales_weekly", "store_inventory", "store_open_pos"]


def load(name, dates=()):
    return pd.read_csv(DATA / f"{name}.csv", parse_dates=list(dates))


@pytest.fixture(scope="module")
def sales():
    return load("sales_weekly", ["week_start"])


@pytest.fixture(scope="module")
def promos():
    return load("promo_calendar", ["start_week", "end_week"])


@pytest.fixture(scope="module")
def truth():
    return json.loads((DATA / "_truth.json").read_text())


@pytest.fixture(scope="module")
def promos_with_truth(promos, truth):
    merged = promos.merge(pd.DataFrame(truth["events"]), on=["event_id", *KEY], validate="1:1")
    assert len(merged) == len(promos)
    return merged


def test_same_seed_gives_identical_files(tmp_path):
    for run in ("a", "b"):
        subprocess.run([sys.executable, ROOT / "generate_data.py", tmp_path / run], check=True)
    for name in [f"{f}.csv" for f in FILES] + ["_truth.json"]:
        first = (tmp_path / "a" / name).read_bytes()
        assert first == (tmp_path / "b" / name).read_bytes(), name
        assert first == (DATA / name).read_bytes(), f"data/{name} is out of date"


def test_dimensions(sales):
    master = load("sku_master")
    assert master.family.value_counts().to_dict() == {
        "Deck boxes": 5, "Sheds": 3, "Patio furniture": 4, "Storage bins": 3}
    assert master.sku_id.is_unique and master.lead_time_weeks.between(4, 10).all()
    assert len(sales[KEY].drop_duplicates()) >= 45
    assert set(sales.channel) == {"Home Depot", "Lowe's", "Walmart", "Amazon", DIRECT}


def test_history_weeks_complete(sales):
    expected = list(pd.date_range("2024-01-01", "2026-12-21", freq="W-MON"))
    assert len(expected) == 156
    for pair, g in sales.groupby(KEY):
        assert list(g.week_start) == expected, pair


def test_units_are_whole_and_never_negative(sales):
    columns = [sales.units_sold, load("planner_adjustments").manual_override_units,
               load("inventory").on_hand_units, load("inventory").safety_stock_units,
               load("open_pos").qty]
    for c in columns:
        assert pd.api.types.is_integer_dtype(c) and (c >= 0).all(), c.name
    assert (load("open_pos").qty > 0).all()


def test_on_promo_matches_calendar(sales, promos):
    calendar = {
        (p.sku_id, p.channel, w)
        for p in promos.itertuples()
        for w in pd.date_range(p.start_week, p.end_week, freq="W-MON") if w < RUN_DATE
    }
    on = sales[sales.on_promo == 1]
    assert set(zip(on.sku_id, on.channel, on.week_start)) == calendar


def test_promo_calendar_rules(promos, promos_with_truth, truth):
    weeks = (promos.end_week - promos.start_week) / WEEK + 1
    assert weeks.isin([1, 2]).all()
    assert promos.discount_pct.between(0.10, 0.30).all()
    assert (promos.start_week.dt.day_of_week == 0).all() and (promos.end_week.dt.day_of_week == 0).all()
    per_year = promos[promos.end_week < RUN_DATE].groupby(
        ["channel", promos.start_week.dt.year]).event_id.nunique()
    assert len(per_year) == 15 and per_year.between(3, 5).all()
    future = promos[promos.end_week >= RUN_DATE]
    assert len(future) and future.start_week.isin(HORIZON).all() and future.end_week.isin(HORIZON).all()

    p = promos_with_truth
    site, retail = p[p.channel == DIRECT], p[p.channel != DIRECT]
    assert set(site.event_name) == {"Spring Sale", "Memorial Day", "Labor Day"}
    assert "Spring Sale" not in set(retail.event_name)
    assert retail.true_lift.between(0.25, 0.80).all() and retail.true_dip.between(0.05, 0.15).all()
    assert site.true_lift.between(0.20, 0.50).all() and (site.true_dip == 0).all()
    for group in (site, retail):
        assert group.true_lift.corr(group.discount_pct) > 0.9
    over = (p.sku_id == truth["over_planned"]["sku_id"]) & (p.channel == truth["over_planned"]["channel"])
    assert ((p.planned_lift - p.true_lift)[~over].abs() <= 0.151).all()


def test_holidays_fall_inside_their_events(promos):
    holidays = {"Memorial Day": ["2024-05-27", "2025-05-26", "2026-05-25", "2027-05-31"],
                "July 4th": ["2024-07-04", "2025-07-04", "2026-07-04"],
                "Labor Day": ["2024-09-02", "2025-09-01", "2026-09-07"]}
    for name, days in holidays.items():
        events = promos[promos.event_name == name]
        assert set(events.start_week.dt.year) == {int(d[:4]) for d in days}
        for day in pd.to_datetime(days):
            e = events[events.start_week.dt.year == day.year]
            assert ((e.start_week <= day) & (day < e.end_week + WEEK)).all(), (name, day)


def event_ratios(sales, promos):
    """Promo week and week after, each against plain weeks up to 4 weeks either side.

    The normal seasonal shape is divided out first, so that falling demand around
    Labor Day is not mistaken for a post-event dip.
    """
    family = load("sku_master").set_index("sku_id").family
    shape = {f: pd.Series(seasonal_index(f, 1.35 if f == "Storage bins" else 3.55), WEEKS)
             for f in family.unique()}
    past = promos[promos.end_week < RUN_DATE]
    by_pair = {k: g.set_index("week_start") for k, g in sales.groupby(KEY)}
    after = {k: set(g.end_week + WEEK) for k, g in past.groupby(KEY)}
    rows = []
    for p in past.itertuples():
        pair = (p.sku_id, p.channel)
        s = by_pair[pair]
        level = s.units_sold / shape[family[p.sku_id]].reindex(s.index)
        plain = level[(s.on_promo == 0) & ~s.index.isin(after[pair])]
        nearby = plain.loc[p.start_week - 4 * WEEK : p.end_week + 5 * WEEK].mean()
        rows.append((p.channel, level.loc[p.start_week : p.end_week].mean() / nearby,
                     level.loc[p.end_week + WEEK] / nearby))
    return pd.DataFrame(rows, columns=["channel", "promo", "after"])


def test_promo_lift_and_dip_visible(sales, promos):
    ratio = event_ratios(sales, promos).groupby("channel").mean()
    assert (ratio.promo > 1.2).all(), ratio
    assert (ratio.after.drop(DIRECT) < 0.95).all(), ratio


def test_direct_channel_has_no_dip(sales, promos):
    """Saved data: the week after is level with nearby weeks, within two standard errors."""
    after = event_ratios(sales, promos).groupby("channel").after
    mean, error = after.mean(), after.sem()
    assert mean[DIRECT] >= 1 - 2 * error[DIRECT], mean
    assert mean[DIRECT] > mean.drop(DIRECT).max() + 0.03, mean


def test_direct_channel_has_no_dip_across_seeds():
    """One dataset is noisy, so also average ten: no dip on keter.com, a clear one elsewhere."""
    runs = []
    for seed in range(1, 11):
        tables, _ = generate(seed)
        ratio = event_ratios(tables["sales_weekly"], tables["promo_calendar"])
        runs.append(ratio.groupby("channel").after.mean())
    mean = pd.DataFrame(runs).mean()
    assert mean[DIRECT] >= 0.98, mean
    assert (mean.drop(DIRECT) < 0.95).all(), mean


def test_direct_channel_volume(sales, truth):
    units = sales.pivot_table(index="sku_id", columns="channel", values="units_sold", aggfunc="sum")
    skus = units.index[units[DIRECT].notna()]
    assert sorted(skus) == sorted(truth["direct_channel"]["sku_ids"]) and 9 <= len(skus) <= 11
    shared = units.loc[skus].dropna(subset=["Home Depot"])
    assert len(shared) == len(skus)
    share = shared[DIRECT] / shared["Home Depot"]
    assert share.between(0.10, 0.20).all(), share


def test_over_planned_sku(promos_with_truth, truth):
    p = promos_with_truth
    over = p[(p.sku_id == truth["over_planned"]["sku_id"]) & (p.channel == truth["over_planned"]["channel"])]
    assert over.channel.eq("Home Depot").all() and over.sku_id.str.startswith("DB").all()
    assert (over.end_week < RUN_DATE).any() and (over.start_week >= RUN_DATE).any()
    assert (over.planned_lift >= 1.8 * over.true_lift).all()


def test_override_bias(sales, truth):
    merged = load("planner_adjustments", ["week_start"]).merge(sales, on=[*KEY, "week_start"], validate="1:1")
    assert merged.week_start.nunique() == 52 and merged.week_start.max() == RUN_DATE - WEEK
    assert len(merged) == 52 * len(sales[KEY].drop_duplicates())
    totals = merged.groupby("channel")[["manual_override_units", "units_sold"]].sum()
    bias = totals.manual_override_units / totals.units_sold - 1
    assert truth["biased_channel"]["channel"] == "Walmart"
    assert 0.10 <= bias["Walmart"] <= 0.20
    assert bias.drop("Walmart").abs().max() <= 0.05, bias


def test_seasonality(sales):
    s = sales.merge(load("sku_master")[["sku_id", "family"]], on="sku_id")
    month = s.week_start.dt.month
    peak = s[month.between(4, 7)].groupby("family").units_sold.mean()
    winter = s[month.isin([12, 1, 2])].groupby("family").units_sold.mean()
    ratio = peak / winter
    assert (ratio.drop("Storage bins") >= 2.5).all(), ratio
    assert ratio["Storage bins"] < 1.3
    bins = s[s.family == "Storage bins"].groupby(month).units_sold.mean()
    assert bins.idxmax() == 1


def test_intermittent_pairs(sales, truth):
    zero_share = sales.units_sold.eq(0).groupby([sales.sku_id, sales.channel]).mean()
    planted = {(p["sku_id"], p["channel"]) for p in truth["intermittent_pairs"]}
    assert len(planted) == 3 and {c for _, c in planted} == {"Amazon"}
    assert set(zero_share[zero_share > 0.1].index) == planted
    assert zero_share[list(planted)].between(0.35, 0.45).all()


def test_intended_pairs_run_short_under_true_demand(truth):
    """Stock plus deliveries plus the allocated spring build, minus true expected demand.

    Season need is based on the forecast, so a forecast that is too high or low moves the true
    first short week by up to two weeks. Where the forecast is too low a pair outside the
    planted list may also run short, but by no more than that forecast error.
    """
    stock = load("inventory").set_index(KEY)
    pos = load("open_pos", ["expected_week"])
    assert pos.expected_week.isin(HORIZON).all() and pos.po_id.is_unique
    projection = pd.read_parquet(ROOT / "outputs" / "projection.parquet")
    built = projection.pivot(index="week_start", columns=KEY, values="allocation_receipts")
    planned = projection.groupby(KEY).forecast.sum()
    intended = {(p["sku_id"], p["channel"]): p for p in truth["shortage_pairs"]}
    demand = {(d["sku_id"], d["channel"]): d["units"] for d in truth["expected_horizon_demand"]}
    assert set(demand) == set(stock.index)

    short = {}
    for pair, units in demand.items():
        mine = pos[(pos.sku_id == pair[0]) & (pos.channel == pair[1])]
        arrivals = mine.groupby("expected_week").qty.sum().reindex(HORIZON, fill_value=0)
        left = stock.on_hand_units[pair] + (arrivals + built[pair]).cumsum() - np.cumsum(units)
        if pair in intended:
            short[pair] = left[left < 0].index[0]
        elif (left < 0).any():
            assert -left.min() <= sum(units) - planned[pair], pair
    assert DIRECT in {channel for _, channel in short}
    weeks = {k: pd.Timestamp(v["first_short_week"]) for k, v in intended.items()}
    assert all(abs(short[k] - weeks[k]) <= 2 * WEEK for k in weeks), short
    assert short[("DB-04", "Home Depot")] == weeks[("DB-04", "Home Depot")]


def test_over_planned_sku_runs_short_during_memorial_day(promos, truth):
    over = truth["over_planned"]
    week = next(pd.Timestamp(p["first_short_week"]) for p in truth["shortage_pairs"]
                if (p["sku_id"], p["channel"]) == (over["sku_id"], over["channel"]))
    event = promos[(promos.event_id == "HD-MEM-2027") & (promos.sku_id == over["sku_id"])].iloc[0]
    assert event.start_week <= week <= event.end_week


def test_pipeline_never_reads_truth():
    for path in (ROOT / "pipeline").rglob("*.py"):
        assert "_truth" not in path.read_text(), path
