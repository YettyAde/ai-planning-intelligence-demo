"""Draw history, baseline, forecast and last year's sales for one SKU x channel."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
SKU, CHANNEL = "DB-04", "Home Depot"
FROM = pd.Timestamp("2025-01-06")
INK, MUTED, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#e7e7e7"
HISTORY, FORECAST, BASELINE, NAIVE = "#257de0", "#f47230", "#00b894", "#666666"


def main():
    pick = lambda d: d[(d.sku_id == SKU) & (d.channel == CHANNEL)]
    sales = pick(pd.read_csv(ROOT / "data/sales_weekly.csv", parse_dates=["week_start"]))
    name = pd.read_csv(ROOT / "data/sku_master.csv").set_index("sku_id").name[SKU]
    ahead = pick(pd.read_parquet(ROOT / "outputs/forecast.parquet"))
    events = pick(pd.read_parquet(ROOT / "outputs/lift.parquet"))
    sales, events = sales[sales.week_start >= FROM], events[events.start_week >= FROM]

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(14, 6.5), dpi=150)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.80, bottom=0.13)
    top = max(sales.units_sold.max(), ahead.forecast.max()) * 1.2
    half = pd.Timedelta(days=3.5)
    for e in events.itertuples():
        ax.axvspan(e.start_week - half, e.end_week + half, color=SHADE, lw=0)
        ax.text(e.start_week + (e.end_week - e.start_week) / 2, top * 0.985,
                e.event_name.replace("Spring Black Friday", "Spring BF").replace(" ", "\n"),
                ha="center", va="top", fontsize=8.5, color=MUTED)
    start = ahead.week_start.min() - half
    ax.axvline(start, color=MUTED, lw=1)
    ax.text(start, top * 0.80, " Forecast starts\n 28 Dec 2026", fontsize=9, color=MUTED, va="top")

    ax.plot(ahead.week_start, ahead.naive, color=NAIVE, lw=1.5, ls=(0, (4, 2)))
    ax.plot(sales.week_start, sales.units_sold, color=HISTORY, lw=2)
    ax.plot(ahead.week_start, ahead.forecast, color=FORECAST, lw=2.5)
    ax.plot(ahead.week_start, ahead.baseline, color=BASELINE, lw=2)

    ax.set_ylim(0, top)
    ax.set_xlim(FROM - 2 * half, ahead.week_start.max() + 2 * half)
    ax.set_ylabel("Units per week", color=MUTED)
    ax.set_xlabel("Week starting (Monday)", color=MUTED)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    fig.legend(handles=[
        Line2D([], [], color=HISTORY, lw=2, label="Units sold"),
        Line2D([], [], color=FORECAST, lw=2.5, label="Forecast"),
        Line2D([], [], color=BASELINE, lw=2, label="Baseline without promotions"),
        Line2D([], [], color=NAIVE, lw=1.5, ls=(0, (4, 2)), label="Same week last year"),
        Patch(color=SHADE, label="Promo weeks"),
    ], loc="upper left", bbox_to_anchor=(0.052, 0.875), ncols=5, frameon=False, fontsize=10,
        labelcolor=MUTED)
    fig.text(0.06, 0.945, f"{name} ({SKU}) at {CHANNEL}", fontsize=15, color=INK, weight="bold")
    fig.text(0.06, 0.895, "Units per week: sales from January 2025, forecast to the week of 21 June 2027",
             fontsize=10.5, color=MUTED)
    fig.text(0.06, 0.02, "Case study demo built on synthetic data. Not affiliated with Keter.",
             fontsize=8.5, color=MUTED)
    fig.savefig(ROOT / "outputs/check_forecast_DB-04_HomeDepot.png", facecolor="white")


if __name__ == "__main__":
    main()
