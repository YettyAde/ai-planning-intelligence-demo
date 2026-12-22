"""Forecast weekly units for every SKU x channel over the 26-week horizon.

Forecast = baseline x measured promo lift, with the measured dip in the week after.
The lift Sales planned is carried along for comparison only.

Usage: python pipeline/forecast.py
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

ROOT = Path(__file__).resolve().parents[1]
KEY = ["sku_id", "channel"]
WEEK = pd.Timedelta(weeks=1)
SEASON = 52
HORIZON = 26
NEARBY_WEEKS = 8  # plain weeks either side of an event used to set its baseline level
CROSTON_ZERO_SHARE = 0.30
NO_DIP_CHANNELS = {"keter.com"}  # project rule: shoppers there do not stock up


def load_inputs(data_dir=ROOT / "data"):
    data_dir = Path(data_dir)
    sales = pd.read_csv(data_dir / "sales_weekly.csv", parse_dates=["week_start"])
    promos = pd.read_csv(data_dir / "promo_calendar.csv", parse_dates=["start_week", "end_week"])
    master = pd.read_csv(data_dir / "sku_master.csv")
    return sales, promos.merge(master[["sku_id", "family"]], on="sku_id"), master


# ---------- cleaning the history ----------

def week_flags(weeks, events):
    """Return (promo week, week after an event) flags for one pair."""
    promo = np.zeros(len(weeks), dtype=bool)
    for e in events.itertuples():
        promo |= (weeks >= e.start_week) & (weeks <= e.end_week)
    after = weeks.isin(events.end_week + WEEK) & ~promo
    return promo, after


def fourier(weeks, waves=6):
    angle = 2 * np.pi * (weeks.day_of_year.to_numpy() + 3)[:, None] / 365.25 * np.arange(1, waves + 1)
    return np.hstack([np.sin(angle), np.cos(angle)])


def seasonal_curves(units, plain, family_of):
    """Smooth yearly shape per family, learned from plain weeks only.

    units and plain are tables with one row per week and one column per pair.
    """
    waves = fourier(units.index)
    curves = {}
    for family in dict.fromkeys(family_of.values()):
        xs, ys = [], []
        for pair in units.columns:
            if family_of[pair[0]] != family:
                continue
            use = (plain[pair] & (units[pair] > 0)).to_numpy()
            x, y = waves[use], np.log(units[pair].to_numpy()[use])
            xs.append(x - x.mean(axis=0))
            ys.append(y - y.mean())
        coef = np.linalg.lstsq(np.vstack(xs), np.concatenate(ys), rcond=None)[0]
        curves[family] = coef
    return curves


def curve_at(coef, weeks):
    return np.exp(fourier(weeks) @ coef)


def clean_series(actual, plain, season):
    """Replace promo and after-event weeks with nearby plain-week level x seasonal shape."""
    level = np.where(plain, actual / season, np.nan)
    cleaned = actual.astype(float).copy()
    for i in np.flatnonzero(~plain):
        reach = NEARBY_WEEKS
        while np.isnan(window := level[max(0, i - reach) : i + reach + 1]).all():
            reach *= 2
        cleaned[i] = np.nanmean(window) * season[i]
    return cleaned


# ---------- baseline ----------

def croston(units, steps, alpha=0.1):
    """Croston's method: smoothed sale size divided by smoothed gap between sales."""
    sold = np.flatnonzero(units > 0)
    if len(sold) == 0:
        return np.zeros(steps)
    size = units[sold].mean()
    gap = len(units) / len(sold)
    previous = -1
    for i in sold:
        size += alpha * (units[i] - size)
        gap += alpha * ((i - previous) - gap)
        previous = i
    return np.full(steps, size / gap)


def seasonal_croston(units, steps, season_past, season_next):
    """Croston's flat rate x the family seasonal index.

    The index averages 1.0 over a year, so a full year still totals 52 x the flat rate.
    The rate is measured with the season taken out; otherwise a December starting point
    would carry the winter low into spring.
    """
    year_average = season_past[-SEASON:].mean()
    rate = croston(units / (season_past / year_average), steps)
    return rate * season_next / year_average


def holt_winters(y, steps, seasonal):
    model = ExponentialSmoothing(
        y, trend="add", damped_trend=True, seasonal=seasonal, seasonal_periods=SEASON,
        initialization_method="heuristic",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = model.fit()
    out = np.asarray(fit.forecast(steps))
    if not np.isfinite(out).all() or out.max() > 3 * y.max() or (seasonal == "mul" and out.min() <= 0):
        raise ValueError("unusable forecast values")
    if not fit.mle_retvals.success:
        raise ValueError("did not converge")
    return np.maximum(out, 0)


def baseline_forecast(cleaned, raw, steps, season_past, season_next):
    """Return (baseline, method, reason). Reason is empty for the standard method."""
    zero_share = (raw == 0).mean()
    if zero_share > CROSTON_ZERO_SHARE:
        return (seasonal_croston(cleaned, steps, season_past, season_next), "Seasonal Croston",
                f"{zero_share:.0%} of weeks had zero sales")
    reason = "some weeks had zero sales" if (cleaned <= 0).any() else ""
    if not reason:
        try:
            return holt_winters(cleaned, steps, "mul"), "Holt-Winters", ""
        except (ValueError, np.linalg.LinAlgError) as error:
            reason = f"standard fit failed: {error}"
    try:
        return holt_winters(cleaned, steps, "add"), "Holt-Winters, additive seasons", reason
    except (ValueError, np.linalg.LinAlgError):
        level = cleaned[-13:].sum() / season_past[-13:].sum()
        return level * season_next, "Recent level x family seasonal shape", reason


# ---------- promo lift ----------

def measure_events(events, actual, cleaned):
    """Lift, dip and net units for each past event with sales in hand."""
    rows = []
    for e in events.itertuples():
        pair = (e.sku_id, e.channel)
        a, b = actual[pair], cleaned[pair]
        if e.end_week not in a.index:
            continue
        a_promo, b_promo = a.loc[e.start_week : e.end_week].sum(), b.loc[e.start_week : e.end_week].sum()
        after = e.end_week + WEEK
        has_after = after in a.index
        dip = 1 - a.loc[after] / b.loc[after] if has_after else np.nan
        lost = b.loc[after] - a.loc[after] if has_after else np.nan
        rows.append({
            "event_id": e.event_id, "sku_id": e.sku_id, "channel": e.channel, "family": e.family,
            "discount_pct": e.discount_pct, "baseline_units": b_promo,
            "measured_lift": a_promo / b_promo - 1, "dip": dip,
            "net_lift_units": a_promo - b_promo - lost,
        })
    return pd.DataFrame(rows)


def fit_lift(measured):
    """Straight line of lift against discount for each family x channel, and dip per channel."""
    lines = {}
    for group, g in measured.groupby(["family", "channel"]):
        if g.discount_pct.nunique() > 1:
            slope, start = np.polyfit(g.discount_pct, g.measured_lift, 1)
        else:
            slope, start = 0.0, g.measured_lift.mean()
        lines[group] = (float(start), float(slope))
    return lines, measured.groupby("channel").dip.mean().to_dict()


def typical_lift(lines, family, channel, discount):
    start, slope = lines[(family, channel)]
    return max(start + slope * discount, 0.0)


# ---------- putting it together ----------

def run(sales, promos, master, origin, steps):
    """Forecast `steps` weeks from `origin`, using only sales before `origin`."""
    sales = sales[sales.week_start < origin]
    family_of = master.set_index("sku_id").family.to_dict()
    units = sales.pivot(index="week_start", columns=KEY, values="units_sold")
    past_weeks = units.index
    next_weeks = pd.date_range(origin, periods=steps, freq="W-MON")
    by_pair = dict(list(promos.groupby(KEY)))
    none = promos.iloc[:0]

    plain = pd.DataFrame({
        pair: ~np.logical_or(*week_flags(past_weeks, by_pair.get(pair, none))) for pair in units.columns
    }, index=past_weeks)
    plain.columns = units.columns
    curves = seasonal_curves(units, plain, family_of)
    cleaned = pd.DataFrame({
        pair: clean_series(units[pair].to_numpy(), plain[pair].to_numpy(),
                           curve_at(curves[family_of[pair[0]]], past_weeks))
        for pair in units.columns
    }, index=past_weeks)
    cleaned.columns = units.columns

    measured = measure_events(promos, units, cleaned)
    lines, dips = fit_lift(measured)

    frames, methods = [], []
    for pair in units.columns:
        sku, channel = pair
        coef = curves[family_of[sku]]
        base, method, reason = baseline_forecast(
            cleaned[pair].to_numpy(), units[pair].to_numpy(), steps,
            curve_at(coef, past_weeks), curve_at(coef, next_weeks))
        methods.append({"sku_id": sku, "channel": channel, "method": method, "reason": reason})

        events = by_pair.get(pair, none)
        on_promo, after = week_flags(next_weeks, events)
        factor = np.ones(steps)
        for e in events.itertuples():
            live = (next_weeks >= e.start_week) & (next_weeks <= e.end_week)
            if live.any():
                factor[live] = 1 + typical_lift(lines, e.family, channel, e.discount_pct)
        if channel not in NO_DIP_CHANNELS:
            factor[after] = 1 - dips.get(channel, 0.0)
        frames.append(pd.DataFrame({
            "sku_id": sku, "channel": channel, "week_start": next_weeks, "baseline": base,
            "forecast": base * factor,
            "naive": units[pair].reindex(next_weeks - SEASON * WEEK).to_numpy(dtype=float),
            "on_promo": on_promo.astype(int),
        }))
    return {
        "forecast": pd.concat(frames, ignore_index=True), "methods": pd.DataFrame(methods),
        "measured": measured, "lines": lines, "dips": dips, "cleaned": cleaned,
    }


def lift_table(promos, result):
    """One row per past and future event per pair: planned lift against measured lift.

    measured_lift and dip are the averages the forecast relies on: lift by family x channel
    at that discount, dip by channel. One event alone is noisy, so what each past event did
    by itself is kept separately in event_lift and event_dip (empty for future events).
    """
    past = result["measured"].rename(columns={"measured_lift": "event_lift", "dip": "event_dip"})
    out = promos.merge(past.drop(columns=["family", "discount_pct"]), on=["event_id", *KEY], how="left")
    out["is_future"] = out.event_lift.isna()
    out["measured_lift"] = [typical_lift(result["lines"], e.family, e.channel, e.discount_pct)
                            for e in out.itertuples()]
    out["dip"] = out.channel.map(result["dips"])
    forecast = result["forecast"].set_index([*KEY, "week_start"]).baseline.sort_index()
    for i, e in out[out.is_future].iterrows():
        base = forecast.loc[(e.sku_id, e.channel)]
        promo_units = base.loc[e.start_week : e.end_week].sum()
        dip = 0.0 if e.channel in NO_DIP_CHANNELS else e.dip
        out.loc[i, "baseline_units"] = promo_units
        out.loc[i, "net_lift_units"] = (
            promo_units * e.measured_lift - base.get(e.end_week + WEEK, np.nan) * dip)
    gap = out.planned_lift - out.measured_lift
    out["lift_gap_points"] = 100 * gap
    out["lift_gap_units"] = gap * out.baseline_units
    return out[["event_id", *KEY, "family", "event_name", "start_week", "end_week", "is_future",
                "discount_pct", "planned_lift", "measured_lift", "dip", "lift_gap_points",
                "lift_gap_units", "baseline_units", "net_lift_units", "event_lift", "event_dip"]]


def main(out_dir=ROOT / "outputs"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sales, promos, master = load_inputs()
    result = run(sales, promos, master, sales.week_start.max() + WEEK, HORIZON)
    result["forecast"].to_parquet(out_dir / "forecast.parquet", index=False)
    lift_table(promos, result).to_parquet(out_dir / "lift.parquet", index=False)
    methods = result["methods"]
    methods[methods.method != "Holt-Winters"].to_csv(out_dir / "fallbacks.csv", index=False)
    return result


if __name__ == "__main__":
    print(main()["methods"].method.value_counts().to_string())
