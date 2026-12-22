"""Draw weekly units for one SKU x channel with promo weeks shaded."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SKU, CHANNEL = "DB-04", "Home Depot"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LINE, SHADE = "#257de0", "#f47230"
SHORT = {"Spring Black Friday": "Spring\nBF", "Memorial Day": "Mem.\nDay",
         "July 4th": "July\n4th", "Labor Day": "Labor\nDay"}


def main():
    sales = pd.read_csv(ROOT / "data/sales_weekly.csv", parse_dates=["week_start"])
    promos = pd.read_csv(ROOT / "data/promo_calendar.csv", parse_dates=["start_week", "end_week"])
    names = pd.read_csv(ROOT / "data/sku_master.csv").set_index("sku_id").name
    s = sales[(sales.sku_id == SKU) & (sales.channel == CHANNEL)]
    events = promos[(promos.sku_id == SKU) & (promos.channel == CHANNEL)
                    & (promos.end_week <= s.week_start.max())]

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(14, 6), dpi=150)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.83, bottom=0.14)
    top = s.units_sold.max() * 1.2
    half = pd.Timedelta(days=3.5)  # points sit on the Monday; shade half a week either side
    for e in events.itertuples():
        ax.axvspan(e.start_week - half, e.end_week + half, color=SHADE, alpha=0.22, lw=0)
        ax.text(e.start_week + (e.end_week - e.start_week) / 2, top * 0.985, SHORT[e.event_name],
                ha="center", va="top", fontsize=8, color=MUTED)
    ax.plot(s.week_start, s.units_sold, color=LINE, lw=2, solid_joinstyle="round")

    ax.set_ylim(0, top)
    ax.set_xlim(s.week_start.min() - 2 * half, s.week_start.max() + 2 * half)
    ax.set_ylabel("Units sold per week", color=MUTED)
    ax.set_xlabel("Week starting (Monday)", color=MUTED)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)

    fig.text(0.06, 0.94, f"{names[SKU]} ({SKU}) at {CHANNEL}", fontsize=15, color=INK, weight="bold")
    fig.text(0.06, 0.885, "Units sold per week, January 2024 to December 2026. Shaded weeks are promotions.",
             fontsize=10.5, color=MUTED)
    fig.text(0.06, 0.02, "Case study demo built on synthetic data. Not affiliated with Keter.",
             fontsize=8.5, color=MUTED)
    (ROOT / "outputs").mkdir(exist_ok=True)
    fig.savefig(ROOT / "outputs/check_seasonality.png", facecolor="white")


if __name__ == "__main__":
    main()
