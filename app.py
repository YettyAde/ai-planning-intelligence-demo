"""AI Planning Intelligence for Keter: Streamlit app. Start it with: bash start.sh"""

import html
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from pipeline import allocation, briefing, overview as overview_data, service, stores, views

ROOT = Path(__file__).resolve().parent
APP_NAME = "AI Planning Intelligence for Keter"
FOOTER = "Case study demo built on synthetic data. Not affiliated with Keter."
PAGES = ["Overview", "Demand and accuracy", "Supply: allocation and replenishment", "AI briefing"]
KEY = ["sku_id", "channel"]
CHANNELS = ["Home Depot", "Lowe's", "Walmart", "Amazon", "keter.com"]
INK, GRAY, LINE, PAGE = "#141413", "#6E6C67", "#E8E6E1", "#F6F5F2"
RAMP = ["#FDEBDD", "#FAD0B0", "#F5A877", "#EC7C3C", "#C2521A"]  # shortfall, light to dark
VIOLET, VIOLET_BG = "#5B3FD1", "#EEEAFD"  # overstock
RED, RED_BG, GREEN, GREEN_BG = "#DC3C3D", "#FCE5E5", "#006C10", "#E6F2E7"  # status, always with a label
SOLD = "Sell-through (POS units)"
CHIP = {"Reorder": "reorder", "Expedite": "bad", "Transfer": "move", "Overstock": "over", "Promo": "promo"}
OWNERS = ["Supply", "Sales", "Marketing", "Finance"]
PRICE_NOTE = ("Selling price is an assumption: unit cost plus Keter's margin per unit, for each product and channel. It is "
              "what Keter is paid, not the retailer's shelf price.")
FILL_NOTE = ("Projected fill rate = units available to sell / projected demand, week by week, Dec 28, 2026 to Jun 21, 2027. "
             "It is a proxy for on-time-in-full (OTIF) and in-stock, not a measured result. Demand met by a later delivery "
             "counts as missed.")
WEEK = pd.Timedelta(weeks=1)
HALF = pd.Timedelta(days=3.5)
WRAP = 66  # row height in pixels; table text only wraps above 64
DRIVERS = {"promo": "Promotion", "season": "Season", "trend": "Trend"}

st.set_page_config(page_title=APP_NAME, page_icon=":material/inventory_2:", layout="wide")
st.html("""<style>
[data-testid="stMainBlockContainer"]{padding:3rem 2rem 2rem;max-width:1360px}
[data-testid="stAppViewContainer"],[data-testid="stHeader"]{background:#F6F5F2}
[data-testid="stAppViewContainer"]{font-variant-numeric:tabular-nums}
[data-testid="stMetric"],[class*="st-key-card_"]{background:#FFF;border:1px solid #E8E6E1!important;border-radius:12px}
[data-testid="stSidebar"] [data-testid="stRadio"] label{width:100%;padding:8px 12px;border-radius:8px;margin:0}
[data-testid="stSidebar"] [data-testid="stRadio"] label p{color:#A7ABB2}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked){background:#2E333B}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p{color:#F4F3F0;font-weight:600}
[data-testid="stSidebar"] [data-testid="stRadio"] label>div>div:first-child:not(:has(p)){display:none}
[data-testid="stSidebar"] [data-testid="stRadio"],[data-testid="stSidebar"] [role="radiogroup"]{width:100%;align-items:stretch}
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has([role="radiogroup"]){width:100%!important}
.side{color:#A7ABB2;font-size:.875rem;line-height:1.6}.side b{color:#F4F3F0;font-weight:600}
.chip{display:inline-block;border-radius:999px;padding:2px 10px;margin:3px 6px 3px 0;font-size:.82rem;font-weight:500;white-space:nowrap}
.ok{background:#E6F2E7;color:#006C10}.bad{background:#FCE5E5;color:#DC3C3D}.warn,.reorder{background:#FDEBDD;color:#141413}
.move{background:#E8E6E1;color:#141413}.over{background:#EEEAFD;color:#5B3FD1}
.promo{background:#FAD0B0;color:#141413}.owner{background:#FFF;border:1px solid #A9A69F;color:#141413;margin:3px 4px 3px 0;padding:1px 8px;font-size:.78rem}
.card{background:#FFF;border:1px solid #E8E6E1;border-radius:12px;padding:16px 20px;margin-bottom:8px}
.card.risk{border-left:5px solid #C2521A}.card.late{border-left:5px solid #DC3C3D}.card.calm{border-left:5px solid #006C10}
.card.over{background:#FFF;color:#141413;border-left:5px solid #5B3FD1}
.card dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:12px 0 0!important;padding:0!important}
.card dl>div{margin:0;padding:0}
.card dt{color:#6E6C67;font-size:.8rem}.card dd{margin:0;font-weight:600}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;align-items:center;font-size:.82rem;color:#6E6C67}
.legend i{display:inline-block;width:18px;height:14px;border-radius:3px;border:1px solid #E8E6E1;margin-right:6px;vertical-align:-2px}
.legend .chip{margin:0 4px 0 0;font-size:.75rem;padding:1px 7px}.dot{color:#DC3C3D}
.acts table{width:100%;border-collapse:collapse;font-size:.875rem}
.acts th{position:sticky;top:0;background:#FFF;text-align:left;color:#6E6C67;font-weight:500;font-size:.8rem}
.acts th,.acts td{padding:8px 10px;border:0;border-bottom:1px solid #E8E6E1;vertical-align:top}
.acts .n{text-align:right;white-space:nowrap}.acts .d{white-space:nowrap}.acts small{color:#6E6C67;font-size:.8rem}
.summary{font-size:1.05rem;font-weight:500;padding:14px 20px;margin-bottom:0}
[class*="st-key-panel_"]{background:#FFF;border:1px solid #E8E6E1;border-top:5px solid #E8E6E1;border-radius:12px;padding:14px 14px 10px;gap:8px}
.st-key-panel_late{border-top-color:#DC3C3D}.st-key-panel_fixable{border-top-color:#C2521A}.st-key-panel_hidden{border-top-color:#F5A877}
.st-key-panel_promo{border-top-color:#FAD0B0}.st-key-panel_excess{border-top-color:#5B3FD1}
.st-key-panels [data-testid="stHorizontalBlock"],.st-key-act_and_money>[data-testid="stLayoutWrapper"]>[data-testid="stHorizontalBlock"],.st-key-health [data-testid="stHorizontalBlock"]{flex-wrap:wrap}
.st-key-act_and_money>[data-testid="stLayoutWrapper"]>[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{min-width:min(400px,100%)}.st-key-health [data-testid="stColumn"]{min-width:230px}
.st-key-panels [data-testid="stColumn"]{min-width:205px}
[class*="st-key-card_health"]{padding:16px}
.panel h3{font-size:.95rem!important;font-weight:600;margin:0!important;padding:0!important}
.panel .big{font-size:1.75rem;font-weight:600;line-height:1.3}.panel .what{font-size:.875rem;font-weight:500}
.panel small,.panel p{color:#6E6C67;font-size:.8rem;margin:6px 0 0}
.panel ul{list-style:none;margin:10px 0 0!important;padding:0!important}
.panel li{border-top:1px solid #E8E6E1;padding:7px 0!important;margin:0!important;font-size:.82rem}
.panel li div{display:flex;justify-content:space-between;gap:8px}.panel li b{font-weight:600}.panel li span{white-space:nowrap}
.panel .do{border-top:1px solid #E8E6E1;padding-top:8px;font-size:.82rem;font-weight:600}
.rate{display:grid;grid-template-columns:82px 1fr 46px;gap:8px;align-items:center;font-size:.8rem;margin-top:6px}
.rate i{height:8px;background:#E8E6E1;border-radius:4px;overflow:hidden}.rate i b{display:block;height:8px;background:#6E6C67}
.rate span:last-child{text-align:right}
.acts .g th{position:static;color:#141413;font-weight:600;font-size:.875rem;background:#F6F5F2}.acts .g.late th{color:#DC3C3D}
.acts .o .chip{display:block;width:max-content}
.acts small,.panel small,.panel p{line-height:1.4;display:inline-block}.legend .dia{font-size:1.15rem;line-height:1;vertical-align:-1px}
.foot{border-top:1px solid #E8E6E1;margin-top:32px;padding-top:12px;color:#6E6C67;font-size:.82rem}
</style>""")


# ---------- data ----------

def stamp():
    """Changes whenever a source file does, so the cache never shows old numbers."""
    return tuple(p.stat().st_mtime_ns for d in ("data", "outputs") for p in sorted((ROOT / d).glob("*.[cp]*"))
                 if p.suffix in (".csv", ".parquet"))


@st.cache_data(show_spinner=False)
def load(_version):
    out = ROOT / "outputs"
    tables = {n: pd.read_parquet(out / f"{n}.parquet") for n in (
        "radar", "projection", "forecast", "lift", "allocation", "accuracy", "override_bias", "store_radar",
        "store_projection", "store_forecast", "store_transfers", "store_accuracy", "service",
        "promo_conflicts")}
    tables["sales"] = pd.read_csv(ROOT / "data" / "sales_weekly.csv", parse_dates=["week_start"])
    supply = allocation.load_supply(ROOT / "data")
    families = supply["master"][["sku_id", "family"]]
    for name in ("radar", "store_radar", "projection", "store_projection", "store_transfers", "promo_conflicts"):
        tables[name] = tables[name].merge(families, on="sku_id")
    tables["price"] = service.prices(supply["master"], supply["terms"])
    for name in ("radar", "store_radar"):
        tables[name] = service.add_revenue(tables[name], tables["price"])
    tables["stores"] = stores.load_stores(ROOT / "data")
    return tables, supply


@st.cache_data(show_spinner=False)
def projection(_version, rule):
    tables, supply = load(_version)
    return views.project(tables, supply, rule)


@st.cache_data(show_spinner=False)
def store_projection(_version, rule):
    """(store radar, weekly store projection) when the channel build is split by this rule."""
    tables, supply = load(_version)
    if rule == allocation.FAIR:
        return tables["store_radar"], tables["store_projection"]
    radar, weekly = projection(_version, rule)
    table, by_store, _ = stores.run_radar(
        tables["store_forecast"], weekly, radar, tables["stores"], supply["master"])
    return table, by_store


def store_names(tables):
    return tables["stores"]["stores"].set_index("store_id").store_name


def day(value):
    return "None" if pd.isna(value) else f"{value:%b} {value.day}, {value.year}"


def money(value):
    return f"${value:,.0f}"


def short_money(value):
    return f"${value:,.0f}" if value < 1000 else f"${value / 1000:,.1f}k"


def card(key):
    return st.container(border=True, key=f"card_{key}")


def footer():
    st.html(f'<div class="foot">{FOOTER}</div>')


# ---------- shared state ----------

state = st.session_state
state.setdefault("sku", "DB-04")
state.setdefault("channel", "Home Depot")
state.setdefault("page", PAGES[0])


def open_location(sku, channel, page=None):
    state.sku, state.channel = sku, channel
    if page:
        state.page = page


def product_picker(names, prefix, spot=st):
    """Product picker that keeps the chosen product from page to page."""
    def picked():
        state.sku = state[f"{prefix}_sku"]

    skus = list(names)
    spot.selectbox("Product", skus, index=skus.index(state.sku), key=f"{prefix}_sku", on_change=picked,
                   format_func=lambda s: f"{s}  {names[s]}")
    return state.sku


def channel_picker(sold, prefix, spot=st):
    """Channel picker for the chosen product. Falls back to its first channel if it is not sold in the last one."""
    def picked():
        state.channel = state[f"{prefix}_channel"]

    options = [c for c in CHANNELS if (state.sku, c) in sold]
    if state.channel not in options:
        state.channel = options[0]
    if state.get(f"{prefix}_channel") not in options:
        state.pop(f"{prefix}_channel", None)
    spot.selectbox("Channel", options, index=options.index(state.channel), key=f"{prefix}_channel", on_change=picked)
    return state.channel


def style(fig, height, y_title, x_title="Week starting"):
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=36, b=8), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=LINE, font=dict(family="Inter, sans-serif", color=INK)),
        font=dict(family="Inter, sans-serif", color=INK, size=13), hovermode="x unified", colorway=[INK, RAMP[4], GRAY, VIOLET],
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title_text=""))
    fig.update_xaxes(title=x_title, automargin=True, ticks="", showgrid=False, linecolor=LINE, title_font=dict(color=GRAY, size=13), tickfont_color=GRAY)
    fig.update_yaxes(title=y_title, automargin=True, ticks="", ticklabelstandoff=6, gridcolor=LINE, zeroline=False, title_font=dict(color=GRAY, size=13), tickfont_color=GRAY)
    if y_title:
        fig.update_yaxes(tickformat=",")
    return fig


def chart(fig, key):
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False}, theme=None)


# ---------- page 1 ----------

def overview(tables, version):
    """Top to bottom: urgency, then timing, then who acts, then the slower health numbers."""
    st.title("Overview")
    families = list(dict.fromkeys(tables["radar"].sort_values("sku_id").family))
    left, middle, right = st.columns([2, 2, 4], vertical_alignment="bottom")
    family = left.selectbox("Product family", ["All families", *families], key="family_filter")
    channel = middle.selectbox("Channel", ["All channels", *CHANNELS], key="channel_filter")
    view = right.segmented_control("View", overview_data.VIEWS, default="All", key="view_filter",
                                   help="Shows only the items this team owns in the panel lists and the action queue. "
                                        "Totals and charts do not change.") or "All"
    chosen = (None if family == "All families" else family, None if channel == "All channels" else channel)
    cut = {t: views.only(tables[t], *chosen) for t in (
        "radar", "store_radar", "store_transfers", "projection", "store_projection", "promo_conflicts", "lift")}
    names, start = store_names(tables), tables["forecast"].week_start.min()
    risk = views.risk_rows(cut["radar"])
    actions = views.next_actions(cut["radar"], cut["store_radar"], cut["store_transfers"], cut["projection"],
                                 cut["promo_conflicts"], names)
    early = overview_data.store_dates(cut["radar"], cut["store_radar"])
    parts = overview_data.panels(cut["radar"], cut["store_radar"], cut["promo_conflicts"], actions, early, names)
    todo = overview_data.queue(actions, early, start)

    text = overview_data.summary(parts, todo, risk.shortfall_revenue.sum())
    st.html(f'<div class="card summary" role="status">{html.escape(text)}</div>')
    exception_panels(parts, view)
    risk_timeline(overview_data.timeline(parts, cut["radar"], cut["projection"], cut["lift"], early), start, names)
    with st.container(key="act_and_money"):  # the two stack when the window is narrow
        queue, heat = st.columns([58, 42])
    with queue:
        action_queue(overview_data.for_view(todo, view), start, view)
    with heat:
        heat_map(tables, families if family == "All families" else [family], chosen)
    plan_health(tables, cut, risk, chosen)
    details(tables, cut, risk, chosen)


# Panel: (title, color of the top border, what the big number counts, what to do)
PANEL_TEXT = {
    "late": ("Too late to reorder", RED, "past the order-by date", "Expedite the next delivery"),
    "fixable": ("Running out, still fixable", RAMP[4], "running out", "Reorder by the date shown"),
    "hidden": ("Hidden store stockouts", RAMP[2], "hidden by the channel total", "Transfer between stores"),
    "promo": ("Promos while short", RAMP[1], "on promotion with no stock", "Move or shrink the promotion"),
    "excess": ("Excess on order", VIOLET, "markdown exposure at unit cost", "Cut, delay or redirect the order"),
}


def panel_head(kind, rows):
    """(big number, label, small line) for one panel, before the View filter."""
    title, _, label, _ = PANEL_TEXT[kind]
    spots = len(overview_data.locations(rows))
    places = f"{spots} SKU-location{'' if spots == 1 else 's'}"
    if kind == "excess":
        return money(rows.value.sum()), label, f"{places} \u00b7 {rows.units.sum():,.0f} units at season end"
    if kind == "hidden":
        return str(len(rows)), f"store stockout{'' if len(rows) == 1 else 's'} {label}", (
            f"{places} \u00b7 {int(rows.covered.sum())} of {len(rows)} covered by suggested transfers")
    if kind == "promo":
        short = rows[~rows.watch]
        spots = len(overview_data.locations(short))
        count, watch = short.sku_id.nunique(), int(rows.watch.sum())
        return str(count), f"product{'' if count == 1 else 's'} {label}", (
            f"{spots} SKU-location{'' if spots == 1 else 's'} \u00b7 {watch} more below safety stock only")
    count = rows.sku_id.nunique()
    detail = f"{places} \u00b7 {money(rows.value.sum())} at cost"
    if kind == "late":
        detail = f"{places} \u00b7 {rows.units.sum():,.0f} units \u00b7 {money(rows.value.sum())} at cost"
    return str(count), f"product{'' if count == 1 else 's'} {label}", detail


def panel_row(kind, r):
    when = overview_data.date(r.week)
    amount = money(r.value) if kind not in ("hidden", "promo") else f"{r.units:,.0f} units"
    if kind == "late":
        note = f"Order-by {when} passed"
    elif kind == "fixable":
        note = f"Order by {when}" + (", protects the first stores" if r.protects_stores else "")
    elif kind == "hidden":
        note = f"First short week of {when}" + ("" if r.covered else ". No transfer covers it")
    elif kind == "promo":
        last = "" if r.end_week == r.week else f" to {overview_data.date(r.end_week)}"
        note = f"{r.event}, {when}{last}"
        if r.watch:
            amount = "Watch"
            note += ". Below safety stock only" + (
                f" in total, but {r.stores_short} of its stores run short" if r.stores_short and r.where == r.channel else "")
    else:
        note = f"Order lands week of {when}"
    return (f'<li><div><b>{html.escape(overview_data.short_name(r.name))}</b><span>{amount}</span></div>'
            f"<small>{html.escape(r.where)} \u00b7 {html.escape(note)}</small></li>")


def exception_panels(parts, view):
    with st.container(key="panels"):
        for spot, kind in zip(st.columns(5, gap="small"), overview_data.PANELS):
            title, _, _, action = PANEL_TEXT[kind]
            big, label, detail = panel_head(kind, parts[kind])
            rows = overview_data.for_view(parts[kind], view)
            main = rows[~rows.watch] if kind == "promo" else rows
            listed = "".join(panel_row(kind, r) for r in main.head(3).itertuples(index=False))
            if not listed:
                listed = ("<li><small>Nothing here for this family and channel.</small></li>" if parts[kind].empty else
                          "<li><small>Only items below safety stock. See the full list.</small></li>" if len(rows) else
                          f"<li><small>Nothing here for {view}.</small></li>")
            with spot, st.container(key=f"panel_{kind}", height="stretch"):
                st.html(f'<div class="panel"><h3>{title}</h3><div class="big">{big}</div><div class="what">{label}</div>'
                        f'<small>{detail}</small><ul>{listed}</ul><div class="do">{action}</div></div>')
                more, watch = max(len(main) - 3, 0), len(rows) - len(main)
                if more or watch:
                    words = [f"+{more} more"] * bool(more) + [f"{watch} to watch"] * bool(watch)
                    with st.expander(", ".join(words)):
                        st.html(f'<div class="panel"><ul>{"".join(panel_row(kind, r) for r in rows.itertuples(index=False))}</ul></div>')


def risk_timeline(rows, start, names):
    st.subheader("Risk timeline")
    if rows.empty:
        st.info("Nothing runs out or ends up overstocked for this family and channel.")
        return
    with card("timeline"):
        def row_clicked():
            points = state.timeline["selection"]["points"]
            spot = points[0].get("customdata") if points else None
            if spot:
                open_location(spot[0], spot[1], PAGES[2])

        st.plotly_chart(timeline_figure(rows, start, names), width="stretch", key="timeline", theme=None,
                        config={"displayModeBar": False}, on_select=row_clicked, selection_mode="points")
        st.html(timeline_legend())
        st.caption("Click a row to open it on the Supply page. Weeks start on Monday. Units and dollars (at unit cost) are in "
                   "the pop-up on each mark.")


def timeline_legend():
    def bar(color):
        return f'<i style="background:{color}"></i>'
    return ('<div class="legend">'
            f'<span><b class="dia" style="color:{INK}">&#9670;</b> Order-by date, channel</span>'
            f'<span><b class="dia" style="color:{INK}">&#9671;</b> Earlier order-by date that protects the first stores</span>'
            f"<span>{bar(RAMP[1])}First stores short, channel not yet</span>"
            f"<span>{bar(RAMP[3])}Channel short until the next planned delivery</span>"
            f"<span>{bar(VIOLET)}Excess, from the week the order lands to season end</span>"
            f'<span><i style="border:1.5px dashed {GRAY}"></i>Promotion</span>'
            f'<span><i style="background:{RED};width:3px;border:0"></i>Today, Dec 28, 2026</span></div>')


def timeline_figure(rows, start, names):
    """One row per SKU-location. Invisible points fill each row's free weeks, so the whole row can be hovered and clicked."""
    ms = 86_400_000
    end = start + 26 * WEEK
    fig = go.Figure()

    def bar(y, r, first, last, color, text):
        fig.add_bar(y=[y], x=[(last - first).days * ms], base=[first], orientation="h", width=0.42, marker_color=color,
                    marker_line_width=0, customdata=[[r.sku_id, r.channel]], hovertext=[text], hoverinfo="text",
                    selected_marker_opacity=1, unselected_marker_opacity=1)

    def diamond(y, r, week, symbol, text):
        fig.add_scatter(y=[y], x=[week], mode="markers", customdata=[[r.sku_id, r.channel]], hovertext=[text], hoverinfo="text",
                        marker=dict(symbol=symbol, size=13, color=INK, line=dict(color=INK, width=2 if "open" in symbol else 1)),
                        selected_marker_opacity=1, unselected_marker_opacity=1)

    marks = []
    for y, r in enumerate(rows.itertuples(index=False)):
        title = f"<b>{r.name}, {r.channel}</b>"
        size = f"{r.units:,.0f} units {'excess' if r.kind == 'excess' else 'short'}, {money(r.value)} at cost"
        promos = "".join(f"<br>{n}: {day(a)} to {day(b - WEEK)} (weeks of)" for n, a, b in r.promos)
        taken = [(r.bar_start, r.bar_end)]
        if r.kind == "excess":
            bar(y, r, r.bar_start, r.bar_end, VIOLET, f"{title}<br>Order lands the week of {day(r.bar_start)}<br>"
                f"{size}<br>at season end, {day(end - WEEK)}")
        else:
            until = (f"Next planned delivery: week of {day(r.bar_end)}" if r.delivery else "No delivery planned before season end")
            bar(y, r, r.bar_start, r.bar_end, RAMP[3], f"{title}<br>Short from the week of {day(r.bar_start)}<br>{until}<br>{size}")
        if pd.notna(r.store_start):
            first = " and ".join(sorted(names[i] for i in r.stores))
            taken.append((r.store_start, r.bar_start))
            bar(y, r, r.store_start, r.bar_start, RAMP[1], f"{title}<br>First stores short: {first}<br>from the week of "
                f"{day(r.store_start)}<br>The channel runs out the week of {day(r.bar_start)}<br>{size} for the channel")
        free = [w for w in pd.date_range(start, periods=26, freq="7D") if not any(a <= w < b for a, b in taken)]
        fig.add_scatter(y=[y] * len(free), x=[w + HALF for w in free], mode="markers", hoverinfo="text",
                        customdata=[[r.sku_id, r.channel]] * len(free), hovertext=[f"{title}<br>{size}{promos}"] * len(free),
                        marker=dict(symbol="square", size=26, color=INK, opacity=0),
                        selected_marker_opacity=0, unselected_marker_opacity=0)
        if pd.notna(r.order_by) and r.order_by >= start:
            diamond(y, r, r.order_by, "diamond", f"{title}<br>Order by the week of {day(r.order_by)}<br>{size}")
        elif pd.notna(r.order_by):
            marks.append(dict(x=start, y=y, xanchor="left", xshift=5, yshift=17, showarrow=False,
                              text=f"<b>order-by {overview_data.date(r.order_by)} passed</b>", font=dict(size=11, color=RED)))
        if pd.notna(r.store_order_by):
            diamond(y, r, r.store_order_by, "diamond-open", f"{title}<br>Order by the week of {day(r.store_order_by)} to protect "
                    f"{' and '.join(sorted(names[i] for i in r.stores))}<br>{size} for the channel")
        for _, a, b in r.promos:
            fig.add_shape(type="rect", x0=a, x1=b, y0=y - 0.36, y1=y + 0.36, layer="between", line=dict(color=GRAY, width=1.5, dash="dash"))
    fig.add_shape(type="line", x0=start, x1=start, y0=0, y1=1, yref="paper", line=dict(color=RED, width=2.5))
    marks.append(dict(x=start, y=1, yref="paper", yanchor="bottom", yshift=20, xanchor="left", showarrow=False,
                      text=f"<b>Today, {overview_data.date(start)}</b>", font=dict(size=12, color=RED)))
    marks.append(dict(x=end, y=1, yref="paper", yanchor="bottom", yshift=20, xanchor="right", showarrow=False,
                      text=f"Season end, {overview_data.date(end - WEEK)}", font=dict(size=12, color=GRAY)))
    style(fig, 60 + 46 * len(rows), "", "").update_layout(
        hovermode="closest", barmode="overlay", showlegend=False, annotations=marks, hoverlabel_align="left",
        margin=dict(l=8, r=16, t=44, b=8), dragmode=False)
    months = pd.date_range(start, end - WEEK, freq="MS")
    fig.update_xaxes(type="date", side="top", range=[start - pd.Timedelta(days=2), end], tickvals=list(months),
                     ticktext=[f"{m:%b}" + (f" {m.year}" if m.month == 1 else "") for m in months],
                     showgrid=True, gridcolor=LINE, showline=False)
    fig.update_yaxes(tickvals=list(range(len(rows))), range=[len(rows) - 0.5, -0.5], showgrid=False, tickformat="", tickfont=dict(
        color=INK, size=12), ticktext=[f"<b>{r.name}</b><br>{r.channel}" for r in rows.itertuples(index=False)])
    return fig


def heat_map(tables, families, chosen):
    st.subheader("Where the money is")
    with card("heat"):
        view = st.segmented_control("Show by", ["Stores", "Channels"], default="Channels", key="heat_view",
                                    label_visibility="collapsed") or "Channels"
        names = store_names(tables)
        channels = [chosen[1]] if chosen[1] else CHANNELS
        radar, by_store = (views.only(tables[t], *chosen) for t in ("radar", "store_radar"))
        if view == "Stores":
            of = tables["stores"]["stores"].set_index("store_id").channel
            columns = [(c, i) for c in channels for i in (of.index[of == c] if (of == c).any() else [c])]
            cells = views.store_cells(by_store, radar)
        else:
            columns, cells = [(c, c) for c in channels], views.heat_cells(radar, "channel")
        st.html(heat_legend())
        chart(heat_figure(cells, families, columns, names, view == "Stores"), "heat")
        st.caption("Color is the shortfall at unit cost. Hover a cell for products, units and dollars. "
                   + ("A store's shortfall is its own deepest point, so stores do not add up to the channel total."
                      if view == "Stores" else "Each shortfall is the deepest point of the shortage in that channel."))


def heat_legend():
    edges = [f"${v / 1000:g}k" for v in views.STEPS]
    words = [f"Under {edges[0]}", *(f"{a} to {b}" for a, b in zip(edges, edges[1:])), f"Over {edges[-1]}"]
    steps = "".join(f'<span><i style="background:{c}"></i>{w}</span>' for c, w in zip(RAMP, words))
    return (f'<div class="legend"><span><i style="background:{PAGE}"></i>No shortfall</span>{steps}'
            '<span><span class="chip over">+$</span>excess stock at season end</span>'
            '<span><span class="dot">&#9679;</span> Too late to reorder</span></div>')


def heat_figure(cells, families, columns, names, by_store):
    """One square per family and place. Color is a step of shortfall dollars; every number is also written out.

    Channels run across the top. Stores are listed down the side, as there are too many to fit across.
    """
    place = {c: i for i, (_, c) in enumerate(columns)}
    level = [[0] * len(columns) for _ in families]
    title = lambda c: names.get(c, c)  # noqa: E731
    hover = [[f"<b>{f}, {title(c)}</b><br>No shortfall or excess" for _, c in columns] for f in families]
    notes = []
    for r in cells.itertuples(index=False):
        x, y = place[r.column], families.index(r.family)
        level[y][x] = r.step
        hover[y][x] = f"<b>{r.family}, {title(r.column)}</b>" + "".join(
            f"<br>{name}: {units:,.0f} units {kind}, {money(value)} at cost"
            + ("" if revenue is None else f", {money(revenue)} revenue at risk") for name, kind, units, value, revenue in r.lines) + (
            "<br>Too late to reorder in time" if r.too_late else "")
        lines = []
        if r.shortfall_value > 0:
            lines.append(dict(text=f"<b>{short_money(r.shortfall_value)}</b>", font=dict(
                size=13, color="#FFFFFF" if r.step == 5 else INK)))
        if r.excess_value > 0:
            lines.append(dict(text=f"+${r.excess_value / 1000:,.0f}k", bgcolor=VIOLET_BG, borderpad=2,
                              font=dict(size=12, color=VIOLET)))
        if r.too_late:
            lines.append(dict(text=f'<span style="color:{RED}">\u25cf</span> Too late', bgcolor="#FFFFFF", borderpad=2,
                              font=dict(size=11, color=INK)))
        step = 19 if by_store else 22
        for i, line in enumerate(lines):
            notes.append(dict(x=y if by_store else x, y=x if by_store else y,
                              yshift=step / 2 * (len(lines) - 1) - step * i, showarrow=False, **line))
    if by_store:
        level, hover = ([list(row) for row in zip(*grid)] for grid in (level, hover))
    across = families if by_store else [title(c) for _, c in columns]
    down = [title(c) for _, c in columns] if by_store else families
    scale = [PAGE, *RAMP]
    fig = go.Figure(go.Heatmap(
        z=level, zmin=-0.5, zmax=5.5, xgap=4, ygap=4, showscale=False, hovertext=hover, hoverinfo="text",
        colorscale=[[(i + edge) / 6, color] for i, color in enumerate(scale) for edge in (0, 1)]))
    style(fig, 52 + (50 if by_store else 92) * len(down), "", "").update_layout(
        hovermode="closest", margin=dict(l=8, r=8, t=44, b=4), hoverlabel_align="left", annotations=notes)
    fig.update_yaxes(tickvals=list(range(len(down))), ticktext=down, autorange="reversed", tickfont=dict(color=INK, size=12),
                     showgrid=False, tickformat="")
    fig.update_xaxes(side="top", tickvals=list(range(len(across))), ticktext=[a.replace(" ", "<br>", 1) for a in across],
                     tickfont=dict(color=INK, size=12), tickangle=0, showline=False, zeroline=False)
    if by_store:  # a wider gap between retailers
        for i in range(1, len(columns)):
            if columns[i][0] != columns[i - 1][0]:
                fig.add_hline(y=i - 0.5, line_color="#FFFFFF", line_width=12)
    return fig


QUEUE_ROWS = 8


def action_queue(table, start, view):
    st.subheader("Action queue")
    if table.empty:
        st.info("Nothing to do for this family and channel." if view == "All" else f"Nothing to do for {view} here.")
        return
    with card("queue"):
        shown = table if state.get("queue_all") else table.head(QUEUE_ROWS)
        body = []
        for name, g in shown.groupby("group", sort=False):
            total = int((table.group == name).sum())
            body.append(f'<tr class="g{" late" if name == "Overdue" else ""}"><th colspan="3" scope="colgroup">{name} '
                        f"<small>{total} action{'' if total == 1 else 's'}</small></th></tr>")
            for r in g.itertuples(index=False):
                note = r.detail
                if pd.notna(r.channel_date):  # the earlier date is already the act-by date
                    note = note.split(". Order by ")[0] + f". The channel alone could wait until {overview_data.date(r.channel_date)}"
                body.append(
                    f'<tr><td class="d">{overview_data.date(r.act_by)}{"<br><small>passed</small>" if r.act_by < start else ""}</td>'
                    f'<td><span class="chip {CHIP[r.kind]}">{r.kind}</span><b>{html.escape(overview_data.short_name(r.name))}</b><br>'
                    f"<small>{html.escape(r.where)} \u00b7 {r.units:,.0f} units \u00b7 {money(r.value)} at cost<br>{html.escape(note)}</small></td>"
                    f'<td class="o">{owner_tags(r.owners)}</td></tr>')
        st.html('<div class="acts"><table><thead><tr><th>Act by</th><th>Action and product</th><th>Owner</th></tr></thead>'
                f"<tbody>{''.join(body)}</tbody></table></div>")
        if len(table) > QUEUE_ROWS:
            def flip():
                state.queue_all = not state.get("queue_all")
            st.button(f"Show first {QUEUE_ROWS}" if state.get("queue_all") else f"Show all {len(table)}", key="queue_toggle", on_click=flip)
        with st.expander("What the dates and owners mean"):
            st.caption("Act by is the week of. Reorder and Expedite: the last week an order still arrives in time; if some stores run "
                       "out before the channel, the earlier week that protects them. Transfer: the week the units leave, allowing "
                       "one week on the road; transfers are suggestions to agree with the retailer. Overstock: the week the "
                       "purchase order lands. Promo: the week the promotion starts.")
            st.caption("Owners: Supply orders, moves or cuts stock. Sales warns the buyer. Marketing moves or shrinks the "
                       "promotion. Finance signs off the overstock dollars.")


def owner_tags(names):
    return "".join(f'<span class="chip owner">{n}</span>' for n in names)


def owner_column(width):
    return st.column_config.MultiselectColumn(
        options=OWNERS, color=[LINE] * len(OWNERS), width=width,
        help="Supply orders, moves or cuts stock. Sales warns the buyer. Marketing owns the promotion. Finance owns the "
             "overstock dollars and the margin trade-off.")


def promo_table(rows, key, scope):
    if rows.empty:
        st.info(f"No planned promotion overlaps a week with low stock {scope}.")
        return
    st.dataframe(pd.DataFrame({
        "Promotion": rows.event_name, "Product": rows.sku_id + "  " + rows["name"], "Where": rows["where"],
        "Starts (week of)": rows.start_week.map(day), "Ends (week of)": rows.end_week.map(day),
        "Stock": [[s] for s in rows.status], "Units short": rows.units_short.round(),
        "Owner": [service.owners("Promo", c) for c in rows.channel],
    }), hide_index=True, width="stretch", row_height=WRAP, height="content" if len(rows) < 6 else 400, key=key, column_config={
        "Promotion": st.column_config.TextColumn(width=150), "Product": st.column_config.TextColumn(width=235),
        "Where": st.column_config.TextColumn(width=145), "Starts (week of)": st.column_config.TextColumn(width=118),
        "Ends (week of)": st.column_config.TextColumn(width=112),
        "Stock": st.column_config.MultiselectColumn(options=["Short", "Below safety stock"], color=[RED_BG, RAMP[0]], width=165),
        "Units short": st.column_config.NumberColumn(
            format="localized", width=90, help="Deepest shortage while the promotion runs"),
        "Owner": owner_column(110)})
    st.caption("Planned promotions that run in a week when stock is below safety stock or below zero. Units short is the worst "
               "week of the promotion, so it can be less than the shortage's deepest point.")


def plan_health(tables, cut, risk, chosen):
    """The slower numbers: fill rate, revenue at risk, sell-through and forecast error."""
    st.subheader("Plan health")
    with st.container(key="health"):
        spots = st.columns(4)
    weekly = cut["projection"]
    note = "n/a for this family and channel"
    if weekly.empty:
        rate = sold = None
    else:
        rate = service.fill_rate(weekly.assign(total="all"), "total").fill_rate.iloc[0]
        sold = views.sell_through_curve(weekly).iloc[-1]
    bars = ""
    if rate is not None:
        by = service.fill_rate(weekly, "channel").fill_rate.sort_values()
        bars = "".join(f'<div class="rate"><span>{c}</span><i><b style="width:{100 * v:.1f}%"></b></i><span>{v:.1%}</span></div>'
                       for c, v in by.items())
    health_card(spots[0], "fill", "Projected fill rate", "n/a" if rate is None else f"{rate:.1%}",
                "Proxy for OTIF and in-stock" if rate is not None else note, bars)
    total = risk.shortfall_revenue.sum()
    share = risk[risk.channel == "Home Depot"].shortfall_revenue.sum()
    lines = [f"{money(risk.shortfall_value.sum())} at unit cost, {risk.shortfall_units.sum():,.0f} units short"]
    if total and not chosen[1]:
        lines.append(f"Home Depot: {money(share)}, {share / total:.0%} of the total")
    health_card(spots[1], "revenue", "Revenue at risk", money(total), lines[0],
                "".join(f"<p>{t}</p>" for t in [*lines[1:], "Selling price is an assumption: unit cost plus Keter's margin per unit."]))
    target = f"{views.TARGET:.0%}"
    health_card(spots[2], "sold", "Season sell-through", "n/a" if sold is None else f"{sold:.0%}",
                f"Against an {target} target (assumption)" if sold is not None else note,
                "<p>Near 100% together with shortages means stock ran out, not that the plan is perfect.</p>" if sold is not None else "")
    k = views.kpis(risk, tables["accuracy"])
    walmart = tables["override_bias"].set_index("channel").bias["Walmart"]
    health_card(spots[3], "error", "Forecast error (WAPE)", f"{k['wape']:.1%}", f"Against {k['naive_wape']:.1%} repeating last year",
                f"<p>Walmart planner overrides run {abs(walmart):.1%} too {'high' if walmart > 0 else 'low'}.</p>"
                "<p>Last 26 weeks, 4 weeks ahead, all channels. Filters do not change this card.</p>")


def health_card(spot, key, title, big, line, extra):
    with spot, st.container(key=f"card_health_{key}", height="stretch"):
        st.html(f'<div class="panel health"><h3>{title}</h3><div class="big">{big}</div><div class="what">{line}</div>{extra}</div>')


def details(tables, cut, risk, chosen):
    """Every full table behind the page, closed until needed."""
    st.subheader("Full tables")
    sold = views.sell_through(tables["projection"], KEY).sell_through
    with st.expander("Products running out, ranked by first week short"):
        if risk.empty:
            st.info("No product runs out for this family and channel.")
        else:
            ranked_table(risk, sold)
            st.caption(PRICE_NOTE)
    with st.expander("Stores running out"):
        store_risks(tables, chosen)
    with st.expander("Promo conflicts, by channel and by store"):
        promo_table(cut["promo_conflicts"], "promo_table", "for this family and channel")
    with st.expander("Too much stock"):
        extra = views.overstock_rows(cut["radar"])
        if extra.empty:
            st.info("No product ends up with too much stock for this family and channel.")
        else:
            overstock_list(extra, sold)
    with st.expander("Projected fill rate by retailer and store"):
        fill_rates(tables, chosen)
    with st.expander("Season sell-through, week by week"):
        sell_through_chart(cut["projection"])


def fill_rates(tables, chosen):
    """Fill rate: each retailer, then its stores."""
    frames = [views.only(tables[t], *chosen) for t in ("projection", "store_projection", "radar", "store_radar")]
    if frames[0].empty:
        st.info("No product sold for this family and channel.")
        return
    fill_table(*(service.fill_rate(f, by) for f, by in zip(frames, ("channel", ["channel", "store_id"]))),
               frames[2].groupby("channel").shortfall_revenue.sum(),
               frames[3].groupby("store_id").shortfall_revenue.sum(), store_names(tables), "fill_table")


def fill_table(by_channel, by_store, revenue, store_revenue, names, key):
    rows = []
    split = set(by_store.index.get_level_values(0))
    for channel in [c for c in CHANNELS if c in by_channel.index]:
        rows.append((channel, "All stores" if channel in split else "No store split", by_channel.loc[channel], revenue[channel]))
        if channel in split:
            rows += [(channel, names[i].removeprefix(f"{channel} "), r, store_revenue[i])
                     for i, r in by_store.loc[channel].iterrows()]
    st.dataframe(pd.DataFrame([{
        "Retailer": channel, "Store": store, "Projected fill rate": 100 * r.fill_rate,
        "Units available to sell": round(r.filled_units), "Projected demand (units)": round(r.demand_units),
        "Revenue at risk": round(value)} for channel, store, r, value in rows]),
        hide_index=True, width="stretch", height="content", key=key, column_config={
            "Projected fill rate": st.column_config.NumberColumn(format="%.1f%%", help=FILL_NOTE),
            "Units available to sell": st.column_config.NumberColumn(
                format="localized", help="Counted up to each week's demand"),
            "Projected demand (units)": st.column_config.NumberColumn(format="localized"),
            "Revenue at risk": st.column_config.NumberColumn(format="$%,d", help=f"Shortfall at selling price. {PRICE_NOTE}")})
    st.caption(FILL_NOTE)


def sell_through_chart(weekly):
    if weekly.empty:
        st.info("No product sold for this family and channel.")
        return
    curve = 100 * views.sell_through_curve(weekly)
    target = 100 * views.TARGET
    with card("sold"):
        fig = go.Figure(go.Scatter(x=curve.index, y=curve, mode="lines", name="Projected sell-through",
                                   line=dict(color=RAMP[4], width=2.5), hovertemplate="%{y:.0f}%"))
        fig.add_hline(y=target, line=dict(color=GRAY, width=1.5, dash="dash"), annotation=dict(
            text=f"{target:.0f}% target (assumption)", font=dict(color=INK, size=13)), annotation_position="top left")
        fig.add_annotation(x=curve.index[-1], y=curve.iloc[-1], text=f"<b>{curve.iloc[-1]:.0f}%</b>", showarrow=False,
                           yshift=12, font=dict(color=INK, size=14))
        style(fig, 280, "% of season supply sold").update_layout(margin_t=12)
        fig.update_yaxes(range=[0, 112], tickvals=[0, 25, 50, 75, 100], ticksuffix="%")
        chart(fig, "sold_chart")
        st.caption(f"Units sold to shoppers so far, as a share of starting stock plus everything received by Jun 21, 2027. "
                   f"The {target:.0f}% target is an assumption made for this demo, not a Keter figure.")


def store_risks(tables, chosen):
    risk = views.risk_rows(tables["store_radar"], *chosen)
    if risk.empty:
        st.info("No store runs out for this family and channel. Amazon and keter.com are not split into stores.")
        return
    sold = views.sell_through(tables["store_projection"], ["sku_id", "store_id"]).sell_through
    st.dataframe(pd.DataFrame({
        "Store": risk.store_name, "Product": risk.sku_id + "  " + risk["name"],
        "First week short": risk.first_short_week.map(day), "Units short": risk.shortfall_units.round(),
        "Cost short": risk.shortfall_value.round(),
        "Channel total": [["Looks fine"] if h else ["Also short"] for h in risk.hidden],
        "Revenue at risk": risk.shortfall_revenue.round(), "Transfer in (units)": risk.transfer_in_units,
        "Owner": [service.owners("Transfer", c) for c in risk.channel],
        "Sell-through": [100 * sold[k] for k in zip(risk.sku_id, risk.store_id)],
    }), hide_index=True, width="stretch", row_height=WRAP, height=440, key="store_table", column_config={
        "Revenue at risk": REVENUE_COLUMN, "Owner": owner_column(84),
        "Store": st.column_config.TextColumn(width=108), "Product": st.column_config.TextColumn(width=190),
        "First week short": st.column_config.TextColumn(width=118),
        "Units short": st.column_config.NumberColumn(format="localized", width=90),
        "Cost short": st.column_config.NumberColumn(format="$%,d", help="At unit cost", width=92),
        "Channel total": st.column_config.MultiselectColumn(
            options=["Looks fine", "Also short"], color=[RED_BG, LINE], width=102,
            help="Looks fine: a hidden stockout. The channel never runs out in total, but this store does."),
        "Transfer in (units)": st.column_config.NumberColumn(
            format="localized", width=128, help="Suggested transfer from another store of the same retailer"),
        "Sell-through": SELL_THROUGH_COLUMN})
    hidden = risk[risk.hidden]
    st.caption(f"{len(risk)} stores and products run out. {len(hidden)} of them are hidden stockouts: the channel total looks "
               f"fine, but the store runs short. Suggested transfers cover {hidden.transfer_in_units.gt(0).sum()} of those.")


REVENUE_COLUMN = st.column_config.NumberColumn(format="$%,d", width=110, help=f"Shortfall at selling price. {PRICE_NOTE}")
SELL_THROUGH_COLUMN = st.column_config.NumberColumn(
    format="%.0f%%", width=94, help="Units sold to shoppers / (starting stock + receipts), Dec 28, 2026 to Jun 21, 2027")


def ranked_table(risk, sold):
    table = pd.DataFrame({
        "Product": risk.sku_id + "  " + risk["name"], "Channel": risk.channel,
        "First short": risk.first_short_week.map(day), "Order by": risk.order_by_week.map(day),
        "Driver": risk.driver.map(DRIVERS),
        "Status": [["Actionable"] if a else ["Too late"] for a in risk.actionable],
        "Units short": risk.shortfall_units.round(), "Cost short": risk.shortfall_value.round(),
        "Revenue at risk": risk.shortfall_revenue.round(),
        "Owner": [service.owners("Reorder", c) for c in risk.channel],
        "Sell-through": [100 * sold[k] for k in zip(risk.sku_id, risk.channel)]})
    pairs = list(zip(risk.sku_id, risk.channel))

    def row_clicked():
        rows = state.risk_table["selection"]["rows"]
        if rows and rows[0] < len(pairs):
            open_location(*pairs[rows[0]])
            state.risk_choice = pairs[rows[0]]

    st.dataframe(
        table, hide_index=True, width="stretch", row_height=WRAP, height="content", key="risk_table", on_select=row_clicked, selection_mode="single-row",
        column_config={
            "Product": st.column_config.TextColumn(width=162), "Channel": st.column_config.TextColumn(width=90),
            "Sell-through": SELL_THROUGH_COLUMN, "Owner": owner_column(84), "Revenue at risk": REVENUE_COLUMN,
            "First short": st.column_config.TextColumn(width=102, help="First week short"),
            "Order by": st.column_config.TextColumn(width=106),
            "Driver": st.column_config.TextColumn(width=90),
            "Units short": st.column_config.NumberColumn(format="localized", width=84),
            "Cost short": st.column_config.NumberColumn(format="$%,d", help="At unit cost", width=88),
            "Status": st.column_config.MultiselectColumn(
                options=["Actionable", "Too late"], color=[GREEN_BG, RED_BG], width=92,
                help="Too late: the order-by week is before the run date, Dec 28, 2026.")})

    names = dict(zip(risk.sku_id, risk["name"]))
    if state.get("risk_choice") not in pairs:
        state.risk_choice = (state.sku, state.channel) if (state.sku, state.channel) in pairs else pairs[0]
    pick, demand, supply = st.columns([4, 2, 2], vertical_alignment="bottom")
    chosen = pick.selectbox("Open a product (or click its row above)", pairs, key="risk_choice",
                            format_func=lambda p: f"{p[0]}  {names[p[0]]}, {p[1]}")
    demand.button("See demand", width="stretch", on_click=open_location, args=(*chosen, PAGES[1]), key="go_demand")
    supply.button("See supply", width="stretch", type="primary", on_click=open_location, args=(*chosen, PAGES[2]),
                  key="go_supply")


def why_text(why):
    return why.str.replace("oversized open PO", "Oversized purchase order already placed")


def sell_through_of(extra, sold):
    """Sell-through beside each projected overstock row; a scenario row has none."""
    return [100 * sold[(r.sku_id, r.channel)] if r.kind == "Projected" else None for r in extra.itertuples()]


def overstock_list(extra, sold):
    pairs = list(zip(extra.sku_id, extra.channel))

    def row_clicked():
        rows = state.overstock_table["selection"]["rows"]
        if rows and rows[0] < len(pairs):
            open_location(*pairs[rows[0]], PAGES[2])

    st.dataframe(
        pd.DataFrame({
            "Type": extra.kind, "Product": extra.sku_id + "  " + extra["name"], "Channel": extra.channel,
            "Excess (units)": extra.units.round(), "Excess value": extra.value.round(), "Why": why_text(extra.why),
            "Owner": [service.owners("Overstock", c) for c in extra.channel],
            "Sell-through": sell_through_of(extra, sold)}),
        hide_index=True, width="stretch", row_height=WRAP, key="overstock_table", on_select=row_clicked, selection_mode="single-row",
        column_config={
            "Sell-through": SELL_THROUGH_COLUMN,
            "Type": st.column_config.TextColumn(width=100), "Product": st.column_config.TextColumn(width=230), "Owner": owner_column(90),
            "Channel": st.column_config.TextColumn(width=95),
            "Excess (units)": st.column_config.NumberColumn(format="localized", width=105),
            "Excess value": st.column_config.NumberColumn(format="$%,d", help="At unit cost", width=100),
            "Why": st.column_config.TextColumn(width=230)})
    st.caption("Click a row to open it on the Supply page. Projected: excess at season end, Jun 21, 2027. Scenario only: "
               "what ordering to Sales' planned lift would add. It is not in the projection or the Excess on order panel.")


# ---------- page 2 ----------

def demand_page(tables, version):
    st.title("Demand and accuracy")
    st.caption("What has sold, what is forecast, and how far Sales' promotion plans are from what promotions deliver.")
    radar = tables["radar"]
    names = dict(sorted(zip(radar.sku_id, radar["name"])))
    left, right = st.columns([3, 2])
    sku = product_picker(names, "demand", left)
    channel = channel_picker(set(zip(radar.sku_id, radar.channel)), "demand", right)

    history = tables["sales"].query("sku_id == @sku and channel == @channel")
    ahead = tables["forecast"].query("sku_id == @sku and channel == @channel")
    events = views.event_rows(tables["lift"], sku, channel)
    span = st.segmented_control("History shown", ["1 year", "3 years"], default="1 year", key="span") or "1 year"
    if span == "1 year":
        history = history[history.week_start >= ahead.week_start.min() - 52 * WEEK]
    fig = go.Figure()
    first = history.week_start.min()
    for e in events[events.end_week >= first].itertuples():
        fig.add_vrect(x0=e.start_week - HALF, x1=e.end_week + HALF, fillcolor=RAMP[0], opacity=1, line_width=0,
                      layer="below")
    fig.add_scatter(x=history.week_start, y=history.units_sold, name=SOLD, line=dict(color=INK, width=2),
                    hovertemplate="%{y:,.0f}")
    fig.add_scatter(x=ahead.week_start, y=ahead.naive, name="Same week last year",
                    line=dict(color=GRAY, width=2, dash="dot"), hovertemplate="%{y:,.0f}")
    fig.add_scatter(x=ahead.week_start, y=ahead.forecast, name="Forecast", line=dict(color=RAMP[4], width=2.5),
                    hovertemplate="%{y:,.0f}")
    if len(events):
        fig.add_scatter(x=[None], y=[None], mode="markers", name="Promotion weeks",
                        marker=dict(symbol="square", size=12, color=RAMP[0]))
    style(fig, 400, "POS units per week").update_yaxes(rangemode="tozero")
    with card("demand"):
        chart(fig, "demand_chart")

    st.subheader("Promotions: planned against measured")
    if events.empty:
        st.info("This product does not take part in promotions in this channel.")
    else:
        st.dataframe(pd.DataFrame({
            "Event": events.event_name + " " + events.end_week.dt.year.astype(str),
            "First week": events.start_week.map(day), "Last week": events.end_week.map(day),
            "When": events.is_future.map({True: "Coming up", False: "Past"}),
            "Planned lift": 100 * events.planned_lift, "Measured lift": 100 * events.measured_lift,
            "Dip after": 100 * events.dip, "Gap (points)": events.lift_gap_points,
        }), hide_index=True, width="stretch", column_config={
            "Planned lift": st.column_config.NumberColumn(format="%.0f%%", help="Extra sales Sales expects"),
            "Measured lift": st.column_config.NumberColumn(
                format="%.0f%%", help="Average extra sales measured for this family and channel at this discount"),
            "Dip after": st.column_config.NumberColumn(format="%.0f%%", help="Drop in sales the week after"),
            "Gap (points)": st.column_config.NumberColumn(format="%+.0f", help="Planned minus measured")})
        st.caption("Lift and dip are % of a normal week's sales. The forecast uses measured lift, never planned lift.")

    st.markdown("**Promo conflicts**")
    promo_table(tables["promo_conflicts"].query("sku_id == @sku and channel == @channel"), "demand_promo_table",
                "for this product and channel")

    st.subheader("Forecast accuracy")
    table = tables["accuracy"].set_index(["scope", "channel", "model"]).sort_index()
    cards = st.columns(3)
    for spot, label, scope, column in (
            (cards[0], "Average error (WAPE)", "Overall", "wape"),
            (cards[1], "Average weekly error (MAPE)", "Overall", "mape"),
            (cards[2], "Promotion weeks error (WAPE)", "Promo weeks", "wape")):
        ours = table.loc[(scope, "All channels", "Forecast"), column]
        naive = table.loc[(scope, "All channels", "Seasonal naive"), column]
        spot.metric(label, f"{ours:.1%}", f"vs {naive:.1%} last-year repeat",
                    delta_color="green", delta_arrow="off", border=True)
    mine = table.wape.loc["By channel", channel]
    st.caption(f"All channels, last 26 weeks, forecasting 4 weeks ahead. Lower is better. At {channel} alone the average "
               f"error is {mine['Forecast']:.1%}, against {mine['Seasonal naive']:.1%} repeating last year.")

    store_accuracy(tables["store_accuracy"])

    st.subheader("Planner overrides: too high or too low")
    bias = tables["override_bias"].set_index("channel").bias.reindex(CHANNELS[::-1]) * 100
    fig = go.Figure(go.Bar(
        x=bias, y=bias.index, orientation="h", width=0.55, text=[f"{v:+.1f}%" for v in bias], textposition="outside",
        cliponaxis=False, marker_color=[RAMP[4] if abs(v) > 5 else "#A9A69F" for v in bias],
        hovertemplate="%{y}: %{x:+.1f}%<extra></extra>"))
    style(fig, 270, "", "Planner override compared with actual sales, %").update_layout(hovermode="closest", margin_t=8)
    fig.update_xaxes(range=[min(bias.min() * 1.3, -4), bias.max() * 1.2], zeroline=True, zerolinecolor=GRAY)
    fig.update_yaxes(tickfont_color=INK, showgrid=False)
    with card("bias"):
        chart(fig, "bias_chart")
    worst = bias.abs().idxmax()
    st.caption(f"Last 52 weeks. {worst} overrides run {abs(bias[worst]):.1f}% too "
               f"{'high' if bias[worst] > 0 else 'low'}. Orange marks a bias of more than 5%.")


def store_accuracy(table):
    """Store error next to channel error, on the same products and weeks."""
    st.markdown("**Store forecast against channel forecast**")
    wape = 100 * table[table.level != "One store"].pivot_table(index="channel", columns=["level", "model"], values="wape")
    wape = wape.reindex(["All retailers with stores", *[c for c in CHANNELS if c in wape.index]])
    st.dataframe(pd.DataFrame({
        "Retailer": wape.index, "Channel error (WAPE)": wape[("Channel", "Forecast")],
        "Store error (WAPE)": wape[("Store", "Forecast")],
        "Store error, last-year repeat": wape[("Store", "Seasonal naive")],
    }), hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.1f%%") for c in (
            "Channel error (WAPE)", "Store error (WAPE)", "Store error, last-year repeat")})
    st.caption("Same weeks as above. Store forecast: the channel forecast split by each store's usual share for that week of "
               "the year. Store error is higher because small numbers are noisier. Amazon and keter.com have no stores.")


# ---------- page 3 ----------

def supply_page(tables, version):
    st.title("Supply: allocation and replenishment")
    st.caption("Step 1 splits the spring build across channels. Step 2 follows stock week by week, by channel or by "
               "store. Step 3 shows how much of the supply sells, how much demand is met on time, and where there will be too much.")
    names = dict(sorted(zip(tables["radar"].sku_id, tables["radar"]["name"])))
    sku = product_picker(names, "supply")

    st.subheader("Step 1. Initial allocation of the spring build")
    labels = {"Fair share": allocation.FAIR, "Margin first": allocation.MARGIN}
    choice = st.segmented_control("How to split the build", list(labels), default="Fair share", key="rule_choice")
    choice = choice or "Fair share"
    rule = labels[choice]
    mine = tables["allocation"].query("sku_id == @sku")
    mine = mine[mine.rule.isin([rule, allocation.FULL])].set_index("channel")
    mine = mine.reindex([c for c in CHANNELS if c in mine.index])
    total = mine[["need", "committed_min", "allocated", "short", "margin_earned"]].sum()
    shown = pd.concat([mine, total.to_frame("Total").T])
    st.dataframe(pd.DataFrame({
        "Channel": shown.index, "Need (units)": shown.need.astype(float),
        "Minimum (units)": shown.committed_min.astype(float),
        "Allocated (units)": shown.allocated.astype(float), "Short (units)": shown.short.astype(float),
        "% of need": [100 * a / n if n else None for a, n in zip(shown.allocated, shown.need)],
        "Margin per unit": ["" if pd.isna(m) else f"${m:,.2f}" for m in shown.margin_per_unit], "Margin earned": shown.margin_earned.astype(float).round(),
    }), hide_index=True, width="stretch", column_config={
        **{c: st.column_config.NumberColumn(format="localized") for c in (
            "Need (units)", "Minimum (units)", "Allocated (units)", "Short (units)")},
        "% of need": st.column_config.NumberColumn(format="%.0f%%"),
        "Margin earned": st.column_config.NumberColumn(format="$%,d")})
    st.caption("Need is season forecast plus safety stock, minus stock on hand and open purchase orders. Minimum is the "
               "quantity committed to the retailer.")
    compared = views.compare_rules(tables["allocation"], sku)
    if compared is None:
        st.caption("The build covers every channel's full need, so both ways of splitting it give the same result.")
    else:
        def listing(units):
            return ", ".join(f"{c} {u:,.0f}" for c, u in units.items())
        st.markdown(
            f"**Margin first earns {money(compared['margin_gain'])} more ({compared['gain_share']:.1%})** by giving more "
            f"units to {listing(compared['winners'])} and fewer to {listing(compared['losers'])}.".replace("$", "\\$"))
        st.html(f"<small>Margin trade-off, owner: {owner_tags(['Finance', 'Supply'])}</small>")

    st.subheader("Step 2. Projected stock and replenishment")
    left, middle, right = st.columns([2, 2, 3], vertical_alignment="bottom")
    channel = channel_picker(set(zip(tables["radar"].sku_id, tables["radar"].channel)), "supply", left)
    table, weekly = projection(version, rule)
    store_table, store_weekly = store_projection(version, rule)
    weeks = weekly.query("sku_id == @sku and channel == @channel").reset_index(drop=True)
    row = table.query("sku_id == @sku and channel == @channel").iloc[0]
    by_store = store_table.query("sku_id == @sku and channel == @channel")
    title, where, shown_names = channel, "the retailer", store_names(tables)
    if len(by_store):
        store = middle.selectbox("Store", ["All stores", *by_store.store_id], key=f"supply_store_{channel}",
                                 format_func=lambda i: shown_names.get(i, i))
        if store != "All stores":
            weeks = store_weekly.query("sku_id == @sku and store_id == @store").reset_index(drop=True)
            row, title, where = by_store[by_store.store_id == store].iloc[0], shown_names[store], "the store"
    right.caption(f"{names[sku]} at {title}, with the build split by {choice.lower()}.")
    with card("stock"):
        chart(stock_figure(weeks, "stock moved to keter.com" if channel == "keter.com" else f"shipments to {where}"),
              "stock_chart")
        st.caption("Both panels are projections. When stock is below zero, the unmet demand is sold once the next delivery "
                   "lands, so sell-through drops and then jumps.")
    what_to_do(row, weeks, tables["price"][(sku, channel)])
    if len(by_store):
        hidden_note(by_store, channel, shown_names)

    st.subheader("Step 3. Sell-through, fill rate and too much stock")
    sell_through_table(sku, names[sku], weekly, store_weekly, shown_names)
    st.markdown(f"**Projected fill rate: {names[sku]}**")
    mine, by_mine = (service.add_revenue(t[t.sku_id == sku], tables["price"]) for t in (table, store_table))
    fill_table(service.fill_rate(weekly[weekly.sku_id == sku], "channel"),
               service.fill_rate(store_weekly[store_weekly.sku_id == sku], ["channel", "store_id"]),
               mine.set_index("channel").shortfall_revenue, by_mine.set_index("store_id").shortfall_revenue, shown_names,
               "supply_fill_table")
    st.markdown("**Too much stock, all products**")
    extra = views.overstock_rows(table)
    if extra.empty:
        st.info("No product ends the season with too much stock.")
    else:
        st.dataframe(pd.DataFrame({
            "Type": extra.kind, "Product": extra["name"], "Channel": extra.channel,
            "Excess (units)": extra.units.round(), "Excess value": extra.value.round(),
            "Why": why_text(extra.why),
            "Peak weeks": weeks_text(extra.max_weeks), "Weeks on Jun 21": weeks_text(extra.end_weeks),
            "Owner": [service.owners("Overstock", c) for c in extra.channel],
            "Sell-through": sell_through_of(extra, views.sell_through(weekly, KEY).sell_through),
        }), hide_index=True, width="stretch", row_height=WRAP, column_config={
            "Sell-through": SELL_THROUGH_COLUMN, "Owner": owner_column(84),
            "Type": st.column_config.TextColumn(width=85), "Product": st.column_config.TextColumn(width=170),
            "Channel": st.column_config.TextColumn(width=95),
            "Excess (units)": st.column_config.NumberColumn(format="localized", width=105),
            "Excess value": st.column_config.NumberColumn(format="$%,d", help="At unit cost", width=102),
            "Why": st.column_config.TextColumn(width=165),
            "Peak weeks": st.column_config.TextColumn(width=95, help="Most weeks of supply at any point"),
            "Weeks on Jun 21": st.column_config.TextColumn(width=125, help="Weeks of supply at season end, Jun 21, 2027")})
    st.caption("Projected: more than 12 weeks of supply at any point, or more than 4 at season end on "
               "Jun 21, 2027. Scenario only: what ordering to Sales' planned lift would add. It is not in the projection.")


def stock_figure(weeks, shipments):
    """Stock on top, weekly sell-in and sell-through below, on one time axis."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.09)
    for start, end in views.week_spans(weeks.week_start[weeks.end_units < 0]):
        for row in (1, 2):
            fig.add_vrect(x0=start - HALF, x1=end + HALF, fillcolor=RED_BG, opacity=1, line_width=0, layer="below",
                          row=row, col=1)
    sold = views.sold_to_date(weeks)
    for row, y, name, line in (
            (1, weeks.end_units, "Projected stock", dict(color=INK, width=2.5)),
            (1, weeks.safety_stock_units, "Safety stock", dict(color=GRAY, width=1.5, dash="dash")),
            (1, 12 * weeks.average_next_4_weeks, "12 weeks of supply (too much above)",
             dict(color=VIOLET, width=1.5, dash="dot")),
            (2, weeks.po_receipts + weeks.allocation_receipts, f"Sell-in ({shipments})", dict(color=GRAY, width=2)),
            (2, sold.diff().fillna(sold.iloc[0]), SOLD, dict(color=RAMP[4], width=2.5))):
        fig.add_scatter(x=weeks.week_start, y=y, name=name, line=line, hovertemplate="%{y:,.0f}", row=row, col=1)
    if (weeks.end_units < 0).any():
        fig.add_scatter(x=[None], y=[None], mode="markers", name="Weeks short",
                        marker=dict(symbol="square", size=12, color=RED_BG, line=dict(color=RED, width=1)), row=1, col=1)
    fig.add_hline(y=0, line_color=GRAY, line_width=1, row=1, col=1)
    style(fig, 560, "", "").update_layout(hoversubplots="axis")
    fig.update_xaxes(title_text="Week starting", row=2, col=1)
    fig.update_yaxes(title_text="Units at end of week", tickformat=",", row=1, col=1)
    fig.update_yaxes(title_text="Units per week", tickformat=",", rangemode="tozero", row=2, col=1)
    return fig


def hidden_note(by_store, channel, names):
    """Says which stores run short, and flags the ones the channel total hides."""
    short = by_store[by_store.shortfall_units > 0].sort_values("first_short_week")
    if short.empty:
        return
    listing = ", ".join(f"{names[r.store_id].removeprefix(f'{channel} ')} from {day(r.first_short_week)}"
                        for r in short.itertuples())
    if short.hidden.any():
        st.warning(f"**Hidden stockout.** The {channel} total looks fine, but these stores run short: {listing}.")
    else:
        st.caption(f"Stores running short, earliest first: {listing}.")


def sell_through_table(sku, name, weekly, store_weekly, names):
    """Season sell-through of one product, each channel followed by its stores."""
    by_channel = views.sell_through(weekly[weekly.sku_id == sku], "channel")
    by_store = views.sell_through(store_weekly[store_weekly.sku_id == sku], ["channel", "store_id"])
    rows = []
    for channel in [c for c in CHANNELS if c in by_channel.index]:
        rows.append((channel, "All stores" if channel in by_store.index.get_level_values(0) else "No store split",
                     by_channel.loc[channel]))
        if channel in by_store.index.get_level_values(0):
            rows += [(channel, names[i].removeprefix(f"{channel} "), r) for i, r in by_store.loc[channel].iterrows()]
    st.markdown(f"**Season sell-through: {name}**")
    st.dataframe(pd.DataFrame([{
        "Channel": channel, "Store": store, "Starting stock": r.start, "Sell-in (receipts)": r.receipts,
        SOLD: round(r.sold), "Season sell-through": 100 * r.sell_through,
        "Against target": ["On target"] if r.sell_through >= views.TARGET else ["Below target"],
    } for channel, store, r in rows]), hide_index=True, width="stretch", key="sell_through_table", column_config={
        **{c: st.column_config.NumberColumn(format="localized") for c in ("Starting stock", "Sell-in (receipts)", SOLD)},
        "Season sell-through": st.column_config.NumberColumn(format="%.0f%%"),
        "Against target": st.column_config.MultiselectColumn(
            options=["On target", "Below target"], color=[GREEN_BG, RED_BG],
            help=f"{views.TARGET:.0%} is an assumption made for this demo, not a Keter figure.")})
    st.caption(f"Season sell-through = units sold / (starting stock + receipts), Dec 28, 2026 to Jun 21, 2027. The "
               f"{views.TARGET:.0%} target is an assumption made for this demo. Close to 100% together with a shortage means stock "
               "ran out, not that the season went to plan.")


def weeks_text(values):
    return ["n/a" if pd.isna(v) else f"{v:.1f}" for v in values]


def what_to_do(row, weeks, price):
    lead = f"{row.lead_time_weeks} weeks"
    if pd.isna(row.first_short_week):
        upcoming = views.next_delivery(weeks, weeks.week_start.iloc[0])
        title, kind = "Nothing to reorder", "calm"
        advice = "Stock stays above zero for all 26 weeks."
        if row.overstock:
            owner = " and ".join(service.owners("Overstock", row.channel))
            title, advice = "Too much stock coming", "Ask to cut, delay or redirect the open purchase order."
            kind = "over"
        facts = {"First week short": "None", "Next delivery": delivery(upcoming), "Lead time": lead,
                 "Order by": "Not needed", "Shortfall": "0 units"}
        if row.overstock:
            facts["Owner"] = owner
    else:
        upcoming = views.next_delivery(weeks, row.first_short_week)
        units = f"{row.shortfall_units:,.0f} units"
        kind = "risk"
        if row.actionable:
            title = f"Order at least {units} by the week of {day(row.order_by_week)}"
            advice = "That covers the shortage. Add safety stock on top, or bring the next delivery forward."
        else:
            kind = "late"
            title = "Too late to reorder"
            advice = f"Move at least {units} from another channel, or pay to speed up the next delivery."
        if row.get("transfer_in_units", 0) > 0:
            title = f"Suggestion: move {row.transfer_in_units:,.0f} units here by the week of {day(row.transfer_ship_by)}"
            advice = "Another store of this retailer has more than it needs. Agree the transfer with the retailer."
        facts = {"First week short": day(row.first_short_week), "Next delivery after that": delivery(upcoming),
                 "Lead time": lead, "Order by": day(row.order_by_week),
                 "Shortfall": f"{units} ({money(row.shortfall_value)} at unit cost)",
                 "Revenue at risk": f"{money(row.shortfall_units * price)} at selling price",
                 "Owner": " and ".join(service.owners("Reorder", row.channel))}
    body = "".join(f"<div><dt>{k}</dt><dd>{html.escape(v)}</dd></div>" for k, v in facts.items())
    st.html(f'<div class="card {kind}"><div style="color:{GRAY};font-size:.8rem">What to do</div>'
            f'<div style="font-size:1.1rem;font-weight:600">{title}</div><div>{advice}</div><dl>{body}</dl></div>')


def delivery(found):
    return "None planned" if found is None else f"{day(found[0])}, {found[1]:,.0f} units"


# ---------- page 4 ----------

MONEY_FIELDS = ("value", "revenue", "margin_earned", "margin_per_unit", "unit_cost")


def show_value(claim, value):
    """A cited or stored value with its unit, in planner language."""
    if value is None:
        return "no such figure"
    if (date := briefing.read_date(value)) is not None:
        return day(date)
    if isinstance(value, bool):
        return "yes" if value else "no"
    number, field = briefing.read_number(value), claim["field"]
    if number is None:
        return DRIVERS.get(str(value), str(value))
    text = f"{number[0]:,.{number[1]}f}"
    if field.endswith(MONEY_FIELDS):
        return f"${text}"
    if field.endswith(("lift", "wape", "mape", "bias", "rate")):
        return f"{text}%"
    if field.endswith("points"):
        return f"{text} points"
    return f"{text} weeks" if "weeks" in field else f"{text} units"


def chip(claim):
    """The checked value only; the sentence around it is in the briefing above."""
    cited, correct = (html.escape(show_value(claim, v)) for v in (claim["value"], claim["correct_value"]))
    if claim["verified"]:
        return f'<span class="chip ok">&#10003; {cited}</span>'
    return f'<span class="chip bad">&#10007; says {cited}, correct value {correct}</span>'


def chips(item):
    """One chip per different value in an item, then the numbers no claim backs up."""
    unchecked = (f'<span class="chip warn">Not checked: {html.escape(n)}</span>' for n in item["uncited"])
    return "".join(dict.fromkeys([*map(chip, item["claims"]), *unchecked]))


def missing_risks(coverage):
    """One line per stockout or overstock SKU-location the briefing leaves out."""
    lines = [f"- {r.name} at {r.channel}: {r.shortfall_units:,.0f} units short ({money(r.shortfall_value)}) from "
             f"{day(r.first_short_week)}"
             for r in coverage["stockouts"]["missing"].itertuples(index=False)]
    return lines + [f"- {r.name} at {r.channel}: {r.excess_units:,.0f} excess units ({money(r.excess_value)}) at season end"
                    for r in coverage["overstock"]["missing"].itertuples(index=False)]


def briefing_page(tables, version):
    st.title("AI briefing")
    st.caption("Claude writes the briefing. Every number it cites is then looked up in the planning tables.")
    ready = briefing.can_generate()
    if not ready:
        st.warning(briefing.CLI_UNAVAILABLE)
    if st.button("Generate briefing", type="primary", disabled=not ready, key="generate"):
        try:
            with st.spinner("Claude is writing the briefing (about 30 seconds)"):
                briefing.generate(ROOT / "outputs")
        except briefing.BriefingError as error:
            st.error(str(error))
    saved = briefing.load_saved(ROOT / "outputs")
    if saved is None:
        st.info("No briefing saved yet. Generate one to see it here.")
        return

    testing = st.toggle("Test the checker: change one number", key="test_switch",
                        help="Changes one number on this screen only, so you can watch the checker catch it.")
    shown = saved
    if testing:
        shown, change = briefing.change_one_number(saved, tables)
        if change:
            st.warning(f"Test mode: \"{change['text']}\" was changed on purpose from {change['before']} to "
                       f"{change['after']}. The saved briefing is not affected.", icon=":material/science:")
    checked = briefing.verify(shown, tables)
    coverage = views.risk_coverage(checked["items"], tables["radar"])
    parts = coverage.values()
    cards = st.columns([3, 3, 3, 4])
    cards[0].metric("Claims verified", checked["verified"], border=True,
                    help="Every claim is counted. A value cited twice in one item shows as one chip.")
    cards[1].metric("Claims corrected", checked["failed"], border=True)
    cards[2].metric("Numbers without a claim", checked["uncited"], border=True,
                    help="Numbers in the writing that Claude did not back up with a claim, so they were not checked.")
    cards[3].metric("Risks covered", f"{sum(p['covered'] for p in parts)} of {sum(p['total'] for p in parts)}", border=True,
                    delta=", ".join(f"{p['covered']} of {p['total']} {kind}" for kind, p in coverage.items()),
                    delta_color="off", delta_arrow="off",
                    help="SKU-locations (a product in a channel) running out or overstocked that the briefing mentions.")
    if missing := missing_risks(coverage):
        st.warning("\n".join(["**Not in the briefing, see Overview**", "", *missing]).replace("$", "\\$"))
    written = datetime.fromisoformat(checked["created_at"])
    st.caption(f"Written by: {briefing.model_line(checked['model'])}")
    st.caption(f"Briefing saved {day(written)} at {written:%H:%M} UTC.")
    for number, item in enumerate(checked["items"]):
        with card(f"item_{number}"):
            st.subheader(item["headline"].replace("$", "\\$"))
            st.markdown(item["paragraph"].replace("$", "\\$"))
            st.markdown(f"**Suggested action:** {item['action']}".replace("$", "\\$"))
            st.html(chips(item) or '<span class="chip warn">No numbers cited</span>')


# ---------- frame ----------

def main():
    with st.sidebar:
        st.markdown(f"## {APP_NAME}")
        st.html('<div class="side">Run date: <b>Dec 28, 2026</b><br>Horizon: 26 weeks, to <b>Jun 21, 2027</b></div>')
        st.radio("Page", PAGES, key="page", label_visibility="collapsed")
    version = stamp()
    tables, _ = load(version)
    page = {PAGES[0]: overview, PAGES[1]: demand_page, PAGES[2]: supply_page, PAGES[3]: briefing_page}[state.page]
    page(tables, version)
    footer()


main()
