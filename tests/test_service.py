"""Checks on fill rate, revenue at risk, owners and promo conflicts."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import allocation, service, views  # noqa: E402

OUT = ROOT / "outputs"
KEY = ["sku_id", "channel"]
PAGES = ["Overview", "Demand and accuracy", "Supply: allocation and replenishment"]


@pytest.fixture(scope="module")
def saved():
    return {p.stem: pd.read_parquet(p) for p in OUT.glob("*.parquet")}


@pytest.fixture(scope="module")
def supply():
    return allocation.load_supply()


@pytest.fixture(scope="module")
def names():
    return pd.read_csv(ROOT / "data" / "stores.csv").set_index("store_id").store_name


def small_weekly(forecast, start, po, safety=5):
    weeks = pd.date_range("2027-05-03", periods=len(forecast), freq="W-MON")
    table = pd.DataFrame({"sku_id": "A", "channel": "x", "week_start": weeks, "forecast": np.array(forecast, dtype=float),
                          "po_receipts": po, "allocation_receipts": 0, "safety_stock_units": safety})
    end = start + (table.po_receipts - table.forecast).cumsum()
    return table.assign(end_units=end, start_units=end - table.po_receipts + table.forecast)


# ---------- A. fill rate ----------

def test_fill_rate_known_answer():
    assert service.fill_rate(small_weekly([10, 10], 50, [0, 0]), "channel").fill_rate["x"] == 1  # never above 100%
    late = small_weekly([10, 10, 10, 10], 15, [0, 0, 100, 0])  # 5 units of week 2 wait for the week 3 delivery
    assert service.filled(late).tolist() == [10, 5, 10, 10]
    assert service.fill_rate(late, "channel").fill_rate["x"] == pytest.approx(35 / 40)
    empty = small_weekly([10, 10, 10], 5, [0, 0, 12])  # the delivery goes to waiting demand first: 15 waiting, 12 arrive
    assert service.filled(empty).tolist() == [5, 0, 0]


def test_fill_rate_table(saved):
    table = saved["service"].set_index(["sku_id", "channel", "store_id"])
    assert table.index.is_unique and table.fill_rate.between(0, 1).all()
    assert (table.filled_units <= table.demand_units + 1e-9).all()
    flat = saved["service"]
    short = set(map(tuple, saved["radar"][saved["radar"].shortfall_units > 0][KEY].to_numpy()))
    pairs = flat[flat.store_id.isna() & (flat.sku_id != service.ALL_PRODUCTS)]
    assert set(map(tuple, pairs[pairs.fill_rate < 1 - 1e-9][KEY].to_numpy())) == short
    totals = flat[flat.store_id.isna() & (flat.sku_id == service.ALL_PRODUCTS)].set_index("channel")
    assert set(totals.index) == {"Home Depot", "Lowe's", "Walmart", "Amazon", "keter.com", "All channels"}
    assert totals.demand_units["All channels"] == pytest.approx(saved["forecast"].forecast.sum())
    assert totals.filled_units.drop("All channels").sum() == pytest.approx(totals.filled_units["All channels"])
    assert len(flat[(flat.sku_id == service.ALL_PRODUCTS) & flat.store_id.notna()]) == 11


# ---------- B. revenue at risk ----------

def test_selling_price_is_cost_plus_margin(supply):
    price = service.prices(supply["master"], supply["terms"])
    cost = supply["master"].set_index("sku_id").unit_cost
    assert len(price) == 58
    for t in supply["terms"].itertuples():
        assert price[t.sku_id, t.channel] == pytest.approx(cost[t.sku_id] + t.margin_per_unit)


def test_revenue_at_risk(saved, supply):
    price = service.prices(supply["master"], supply["terms"])
    for name in ("radar", "store_radar"):
        table = service.add_revenue(saved[name], price)
        assert np.allclose(table.shortfall_revenue, table.shortfall_units * table.selling_price)
        short = table[table.shortfall_units > 0]
        assert (short.shortfall_revenue > short.shortfall_value).all()
    assert "shortfall_revenue" not in saved["radar"]  # the channel results stay as they were
    total = saved["service"].query("sku_id == @service.ALL_PRODUCTS and channel == @service.ALL_CHANNELS").iloc[0]
    radar = service.add_revenue(saved["radar"], price)
    assert total.shortfall_revenue == pytest.approx(radar.shortfall_revenue.sum())
    assert total.shortfall_value == pytest.approx(radar.shortfall_value.sum())


# ---------- C. owners ----------

def test_owner_rules():
    assert service.owners("Reorder", "Walmart") == service.owners("Transfer", "Lowe's") == ["Supply", "Sales"]
    assert service.owners("Expedite", "Amazon") == ["Supply", "Sales"]
    assert service.owners("Reorder", "keter.com") == ["Supply"]  # no buyer to warn
    assert service.owners("Overstock", "Lowe's") == ["Supply", "Finance"]
    assert service.owners("Promo", "Home Depot") == ["Marketing", "Sales"]
    assert service.owners("Promo", "keter.com") == ["Marketing"]


def test_every_action_has_one_or_two_owners(saved, names):
    table = views.next_actions(saved["radar"], saved["store_radar"], saved["store_transfers"], saved["projection"],
                               saved["promo_conflicts"], names)
    assert table.owners.map(len).between(1, 2).all()
    assert set(table.owners.explode()) == {"Supply", "Sales", "Marketing", "Finance"}
    for r in table.itertuples():
        assert ("Marketing" in r.owners) == (r.kind == "Promo") and ("Finance" in r.owners) == (r.kind == "Overstock")


# ---------- D. promo conflicts ----------

def conflict_case(**stock):
    weekly = small_weekly([10, 10, 10, 10], **stock)
    weeks = weekly.week_start
    event = {"event_id": "E", "event_name": "Memorial Day", "sku_id": "A", "channel": "x", "is_future": True}
    lift = pd.DataFrame([{**event, "start_week": weeks[1], "end_week": weeks[2]},
                         {**event, "event_id": "OLD", "is_future": False, "start_week": weeks[3], "end_week": weeks[3]}])
    return service.promo_conflicts(lift, weekly, {"A": "a"}), weeks


def test_promo_conflict_known_answer():
    table, weeks = conflict_case(start=22, po=[0, 0, 0, 0])  # ends 12, 2, -8, -18; safety stock 5
    assert len(table) == 1  # the past event is left out
    row = table.iloc[0]
    assert (row.status, row.units_short, row.units_below_safety) == ("Short", 8, 13)
    assert (row.first_conflict_week, row.start_week, row.end_week) == (weeks[1], weeks[1], weeks[2])
    low, _ = conflict_case(start=32, po=[0, 0, 0, 0])  # ends 22, 12, 2, -8: short only after the promotion
    assert (low.status[0], low.units_short[0]) == ("Below safety stock", 0)
    assert conflict_case(start=90, po=[0, 0, 0, 0])[0].empty


def test_saved_conflicts_match_the_projections(saved):
    table = saved["promo_conflicts"]
    future = saved["lift"][saved["lift"].is_future].set_index(["event_id", "sku_id"])
    for r in table.itertuples():
        event = future.loc[(r.event_id, r.sku_id)]
        assert (event.start_week, event.end_week, event.channel) == (r.start_week, r.end_week, r.channel)
        weekly = saved["store_projection"].query("store_id == @r.store_id") if pd.notna(r.store_id) else saved["projection"]
        run = weekly[(weekly.sku_id == r.sku_id) & (weekly.channel == r.channel)
                     & weekly.week_start.between(r.start_week, r.end_week)]
        assert (run.end_units < run.safety_stock_units).any()
        assert (r.status == "Short") == (r.units_short > 0)
        assert r.units_short == (pytest.approx(-run.end_units.min()) if r.units_short else 0)


def test_db04_memorial_day_is_a_conflict(saved):
    table = saved["promo_conflicts"].query("event_id == 'HD-MEM-2027' and sku_id == 'DB-04'")
    assert len(table) == 5 and (table.status == "Short").all()  # Home Depot and its four stores
    channel = table[table.store_id.isna()].iloc[0]
    assert round(channel.units_short) == 1206 and channel.start_week == pd.Timestamp("2027-05-24")


def test_summary_adds_only_conflicts_the_channel_hides(saved):
    table = views.promo_summary(saved["promo_conflicts"])
    stores = table[table.store_id.notna()]
    assert set(zip(stores.sku_id, stores.store_id)) == {("SB-02", "WMT-ORL"), ("PF-03", "HD-DAL"), ("DB-03", "LOW-HOU")}
    assert table.store_id.isna().sum() == 5


# ---------- saved files and screens ----------

def test_outputs_are_up_to_date_without_truth(tmp_path):
    code = f"""
import sys
opened = []
sys.addaudithook(lambda e, a: opened.append(str(a[0])) if e == "open" else None)
sys.path.insert(0, {str(ROOT)!r})
from pipeline import service
service.main({str(tmp_path)!r})
assert any("sku_channel_terms" in f for f in opened)
assert not [f for f in opened if "_truth" in f]
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)
    for name in ("service", "promo_conflicts"):
        pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / f"{name}.parquet"), pd.read_parquet(OUT / f"{name}.parquet"))


def open_page(page, **state):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    for name, value in {"page": page, **state}.items():
        app.session_state[name] = value
    app.run()
    assert not app.exception, [e.message for e in app.exception]
    return app


def test_overview_screen():
    app = open_page(PAGES[0])
    body = "".join(h.proto.body for h in app.get("html"))
    assert "$205,018 at unit cost" in body and '<div class="big">$275,075</div>' in body
    captions = " ".join(c.value for c in app.caption)
    assert "Selling price is an assumption: unit cost plus Keter's margin" in captions
    assert "proxy for on-time-in-full (OTIF) and in-stock" in captions
    risk = [t.value for t in app.dataframe if "Units short" in t.value and "Sell-through" in t.value]
    assert len(risk) == 2 and all({"Cost short", "Revenue at risk", "Owner"} <= set(t) for t in risk)
    assert all(t["Owner"].map(len).gt(0).all() for t in (d.value for d in app.dataframe) if "Owner" in t)
    promo = next(t.value for t in app.dataframe if "Promotion" in t.value)
    assert len(promo) == 17 and ((promo["Where"] == "Home Depot") & promo["Product"].str.startswith("DB-04")).any()
    fill = next(t.value for t in app.dataframe if "Projected fill rate" in t.value)
    assert len(fill) == 16 and fill["Projected fill rate"].between(0, 100).all()
    figure = str(app.get("plotly_chart")[1].proto)
    assert "revenue at risk" in figure and "at cost" in figure
    body = "".join(h.proto.body for h in app.get("html"))
    assert all(f'owner">{o}</span>' in body for o in service.owners("Promo", "Walmart") + service.owners("Overstock", "Walmart"))


def test_demand_and_supply_screens():
    app = open_page(PAGES[1])
    promo = next(t.value for t in app.dataframe if "Promotion" in t.value)
    assert set(promo["Promotion"]) == {"Memorial Day"} and len(promo) == 5
    app = open_page(PAGES[1], sku="DB-01", channel="Walmart")
    assert any("No planned promotion overlaps" in i.value for i in app.info)
    app = open_page(PAGES[2])
    fill = next(t.value for t in app.dataframe if "Projected fill rate" in t.value).set_index(["Retailer", "Store"])
    assert round(fill["Projected fill rate"]["Home Depot", "All stores"], 1) == 81.2
    body = "".join(h.proto.body for h in app.get("html"))
    assert "$163,534 at selling price" in body and "Margin trade-off" in body


def test_every_overview_filter_renders():
    app = open_page(PAGES[0])
    for key in ("family_filter", "channel_filter"):
        for option in app.selectbox(key=key).options[::-1]:  # ends on "All", ready for the next filter
            app.selectbox(key=key).set_value(option).run()
            assert not app.exception, (option, [e.message for e in app.exception])
