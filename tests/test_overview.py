"""Checks on the rebuilt Overview: naming, panels, timeline, action queue and health cards."""

import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import briefing, overview, views  # noqa: E402

OUT = ROOT / "outputs"
PAGES = ["Overview", "Demand and accuracy", "Supply: allocation and replenishment", "AI briefing"]
START = pd.Timestamp("2026-12-28")


@pytest.fixture(scope="module")
def saved():
    names = ("radar", "store_radar", "store_transfers", "projection", "promo_conflicts", "lift")
    return {n: pd.read_parquet(OUT / f"{n}.parquet") for n in names}


@pytest.fixture(scope="module")
def built(saved):
    names = pd.read_csv(ROOT / "data" / "stores.csv").set_index("store_id").store_name
    actions = views.next_actions(saved["radar"], saved["store_radar"], saved["store_transfers"], saved["projection"],
                                 saved["promo_conflicts"], names)
    early = overview.store_dates(saved["radar"], saved["store_radar"])
    parts = overview.panels(saved["radar"], saved["store_radar"], saved["promo_conflicts"], actions, early, names)
    return {"actions": actions, "early": early, "parts": parts, "queue": overview.queue(actions, early, START),
            "timeline": overview.timeline(parts, saved["radar"], saved["projection"], saved["lift"], early)}


def open_page(page="Overview", **state):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    for name, value in {"page": page, **state}.items():
        app.session_state[name] = value
    return run(app)


def run(changed):
    """Run the app, given the app itself or a control that was just changed."""
    app = changed.run()
    assert not app.exception, [e.message for e in app.exception]
    return app


def html_of(app):
    return "".join(h.proto.body for h in app.get("html") if "<style" not in h.proto.body)


def everything(app):
    """All text sent to the browser: every element's content, labels, help and options, plus table cells."""
    parts = [str(app.main), str(app.sidebar)]

    def walk(block):
        for child in block.children.values():
            parts.append(str(getattr(child, "proto", "")))
            if hasattr(child, "children"):
                walk(child)
    walk(app.main)
    walk(app.sidebar)
    parts += [t.value.to_csv() for t in app.dataframe]
    return "\n".join(parts)


# ---------- naming ----------

@pytest.mark.parametrize("page", PAGES)
def test_the_word_pairs_is_never_shown(page):
    text = everything(open_page(page))
    assert "Keter" in text and len(text) > 2000
    assert not re.findall(r".{30}\bpairs?\b.{30}", text, re.I)


def test_the_briefing_never_says_pairs():
    text = json.dumps(json.loads((OUT / "briefing.json").read_text()))
    assert not re.search(r"\bpairs?\b", text, re.I)
    assert "SKU-locations" in briefing.SYSTEM and len(re.findall(r"\bpairs?\b", briefing.SYSTEM)) == 1  # the ban itself


# ---------- panels ----------

def test_panel_counts_match_the_radar(saved, built):
    parts, radar = built["parts"], saved["radar"]
    short = radar[radar.shortfall_units > 0]
    promo = parts["promo"]
    assert [len(parts["late"]), len(parts["fixable"]), len(parts["hidden"]), int((~promo.watch).sum()), len(parts["excess"])] == [
        1, 5, 8, 6, 2]
    assert len(parts["late"]) == (~short.actionable).sum() and len(parts["fixable"]) == short.actionable.sum()
    assert len(parts["hidden"]) == saved["store_radar"].hidden.sum() and parts["hidden"].covered.all()
    assert len(parts["excess"]) == radar.overstock.sum()
    assert parts["late"].value.sum() + parts["fixable"].value.sum() == pytest.approx(short.shortfall_value.sum())
    assert parts["excess"].value.sum() == pytest.approx(radar.excess_value.sum())
    assert (promo[~promo.watch].units >= 1).all() and (promo[promo.watch].units == 0).all()


def test_no_location_in_more_than_one_status_panel(built):
    parts = [built["parts"][k] for k in overview.STATUS_PANELS]
    for level in (overview.locations, lambda t: set(zip(t.sku_id, t.channel))):  # by store, and by whole channel
        sets = [level(p) for p in parts]
        assert len(set().union(*sets)) == sum(map(len, sets))


def test_panels_show_the_largest_first(built):
    parts = built["parts"]
    assert parts["fixable"].sku_id.head(3).tolist() == ["DB-04", "PF-02", "SH-01"]
    assert parts["hidden"]["where"].head(3).tolist() == ["Walmart Orlando", "Lowe's Houston", "Home Depot Dallas"]
    assert parts["promo"].sku_id.head(3).tolist() == ["PF-02", "DB-04", "SB-02"]
    dates = parts["fixable"].set_index("sku_id").week.dt.strftime("%m-%d").to_dict()
    assert dates == {"DB-04": "03-29", "PF-02": "03-22", "SH-01": "01-25", "DB-02": "03-29", "PF-01": "03-08"}
    assert parts["excess"].set_index("sku_id").week.dt.strftime("%m-%d").to_dict() == {"SH-02": "06-07", "SB-03": "02-22"}


def test_summary_sentence(built, saved):
    text = overview.summary(built["parts"], built["queue"], 275075.4)
    assert text == ("1 order date has already passed, 1 order is due in the next 4 weeks (by Jan 25), 6 products are running "
                    "out with $275,075 revenue at risk, 8 store stockouts are hidden by channel totals, and $159,484 of excess "
                    "stock is on order.")
    empty = {k: t.iloc[:0] for k, t in built["parts"].items()}
    assert overview.summary(empty, built["queue"].iloc[:0], 0).startswith("0 order dates have already passed, 0 orders are due")


# ---------- timeline ----------

def test_timeline_rows(built):
    table = built["timeline"].set_index("sku_id")
    assert len(table) == 8 and table.kind.value_counts().to_dict() == {"fixable": 5, "excess": 2, "late": 1}
    assert table.index[0] == "SB-01" and table.order_by["SB-01"] == pd.Timestamp("2026-11-16")
    deck = table.loc["DB-04"]
    assert [f"{d:%m-%d}" for d in (deck.store_order_by, deck.order_by, deck.store_start, deck.bar_start, deck.bar_end)] == [
        "03-29", "04-05", "05-17", "05-24", "06-14"]
    assert table.store_start.notna().sum() == 3 and pd.isna(table.store_order_by["PF-01"])
    assert [f"{d:%m-%d}" for d in table.loc["SH-02", ["bar_start", "bar_end"]]] == ["06-07", "06-28"]  # through Jun 21's week
    assert (table.bar_start < table.bar_end).all() and table.promos.map(len).ge(1).all()


def test_timeline_chart_on_screen():
    chart = json.loads(open_page().get("plotly_chart")[0].proto.spec)
    assert len(chart["layout"]["yaxis"]["ticktext"]) == 8
    notes = " ".join(n["text"] for n in chart["layout"]["annotations"])
    assert "order-by Nov 16 passed" in notes and "Today" in notes
    symbols = [t["marker"].get("symbol") for t in chart["data"] if t["type"] == "scatter"]
    assert (symbols.count("diamond"), symbols.count("diamond-open")) == (5, 3)
    dashed = [s for s in chart["layout"]["shapes"] if s.get("line", {}).get("dash") == "dash"]
    assert len(dashed) == 14


def test_clicking_a_timeline_row_opens_supply(monkeypatch):
    import streamlit as st
    from types import SimpleNamespace
    real, clicks = st.plotly_chart, {}

    def spy(*args, **options):  # AppTest cannot click a chart, so keep the app's own click handler
        clicks[options.get("key")] = options.get("on_select")
        return real(*args, **options)
    monkeypatch.setattr(st, "plotly_chart", spy)
    open_page()
    handler = clicks["timeline"]
    state = SimpleNamespace(timeline={"selection": {"points": [{"customdata": ["SH-02", "Lowe's"]}]}})
    monkeypatch.setitem(handler.__globals__, "state", state)
    handler()
    assert (state.sku, state.channel, state.page) == ("SH-02", "Lowe's", PAGES[2])
    state.timeline = {"selection": {"points": []}}
    handler()  # clearing the selection does nothing


# ---------- queue ----------

def test_queue_keeps_every_action_with_units(built):
    actions, queue = built["actions"], built["queue"]
    kept = actions[actions.units.round() > 0]
    assert len(actions) == 24 and len(queue) == len(kept) == 22
    key = ["kind", "sku_id", "where", "units", "value"]
    pd.testing.assert_frame_equal(queue[key].sort_values(key, ignore_index=True), kept[key].sort_values(key, ignore_index=True))
    assert queue.groupby("group", sort=False).size().to_dict() == {"Overdue": 1, "Next 4 weeks": 1, "Feb to Mar": 5, "Apr to Jun": 15}
    moved = queue[queue.channel_date.notna()]
    assert moved.sku_id.tolist() == ["SH-01", "PF-02", "DB-04"] and (moved.act_by < moved.channel_date).all()


@pytest.mark.parametrize("week, name", [("2026-12-21", "Overdue"), ("2026-12-28", "Next 4 weeks"), ("2027-01-25", "Next 4 weeks"),
                                        ("2027-02-01", "Feb to Mar"), ("2027-03-29", "Feb to Mar"), ("2027-04-05", "Apr to Jun")])
def test_queue_groups(week, name):
    assert overview.group(pd.Timestamp(week), START) == name


def test_show_all_and_view_filter():
    app = open_page()
    rows = lambda: html_of(app).count('<td class="d">')  # noqa: E731
    assert rows() == 8
    run(app.button(key="queue_toggle").click())
    assert rows() == 22
    run(app.button(key="queue_toggle").click())
    before = re.findall(r'<div class="big">([^<]+)', html_of(app))
    for view, count in (("Marketing", 6), ("Finance", 2), ("Supply", 8), ("Sales", 8)):
        run(app.segmented_control(key="view_filter").set_value(view))
        text = html_of(app)
        assert rows() == count and re.findall(r'<div class="big">([^<]+)', text) == before  # totals never move
        for tags in re.findall(r'<td class="o">(.*?)</td>', text):
            assert f">{view}<" in tags
        assert (f"Nothing here for {view}." in text) == (view in ("Marketing", "Finance", "Supply", "Sales"))


# ---------- health and completeness ----------

def test_health_cards_and_full_tables():
    app = open_page()
    text = html_of(app)
    for part in ("97.9%", "Proxy for OTIF", "$275,075", "$205,018 at unit cost, 4,327 units short", "Home Depot: $163,534, 59%",
                 "Selling price is an assumption", "96%", "85% target (assumption)", "16.5%", "21.0% repeating",
                 "Walmart planner overrides run 13.7% too high"):
        assert part in text, part
    rates = [float(v) for v in re.findall(r"<span>([\d.]+)%</span></div>", text)]
    assert len(rates) == 5 and rates == sorted(rates)
    assert [e.label for e in app.expander][-6:] == [
        "Products running out, ranked by first week short", "Stores running out", "Promo conflicts, by channel and by store",
        "Too much stock", "Projected fill rate by retailer and store", "Season sell-through, week by week"]
