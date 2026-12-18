"""
GridWatch tools: data access, forecasting and analysis functions for the Texas (ERCOT) grid.

Used by app.py (smolagents agent + Gradio dashboard). Works in two modes:
  * live:   pulls the latest EIA hourly data and an Open-Meteo weather forecast, then forecasts ahead;
  * replay: treats any past date as "now" (e.g. the record day 2026-07-22) using saved data only.
If the internet or the EIA key is unavailable, live mode falls back to replay at the last saved hour.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

try:
    from . import texas_zones as tzones          # imported as part of a package
except ImportError:
    import texas_zones as tzones                 # app.py runs from this folder

PROJECT = Path(os.environ.get("GRIDWATCH_DIR", Path(__file__).resolve().parent))
DATA, MODELS, RESULTS, CHARTS = PROJECT / "data", PROJECT / "models", PROJECT / "results", PROJECT / "charts"
CHARTS.mkdir(exist_ok=True)
TZ = "America/Chicago"
BA = "ERCO"
ORIGIN_HOUR = 10
CITIES = {  # name: (lat, lon, renewable-proxy roles) — the weather points of notebook 2
    "Houston": (29.76, -95.37, ()), "Dallas": (32.78, -96.80, ()),
    "San Antonio": (29.42, -98.49, ("solar",)), "Austin": (30.27, -97.74, ("solar",)),
    "Midland": (31.99, -102.08, ("wind", "solar")), "Corpus Christi": (27.80, -97.40, ("wind",)),
    "Abilene": (32.45, -99.73, ("wind", "solar")), "Amarillo": (35.22, -101.83, ("wind",)),
    "Wichita Falls": (33.91, -98.49, ()), "Tyler": (32.35, -95.30, ()),
}
# Each ERCOT weather zone is represented by one or two points and weighted by its share of ERCOT's actual load
# the year before (EIA-930 weather-zone data); notebook 2 saves both in models/model_meta.json.
DEFAULT_ZONE_POINTS = {
    "Coast": ["Houston"], "North Central": ["Dallas"], "South Central": ["Austin", "San Antonio"],
    "Southern": ["Corpus Christi"], "Far West": ["Midland"], "West": ["Abilene"],
    "North": ["Wichita Falls"], "East": ["Tyler"],
}
FUEL_NAMES = {"NG": "Natural gas", "COL": "Coal", "NUC": "Nuclear", "WND": "Wind", "SUN": "Solar",
              "WAT": "Hydro", "BAT": "Battery storage", "OTH": "Other", "OIL": "Oil", "UNK": "Unknown"}
CO2_KG_PER_MWH = {"COL": 1000, "NG": 420, "OIL": 800}   # rough factors, for ranking hours only

LAST_CHARTS: list[str] = []      # charts made during the latest agent/dashboard call
STATE: dict = {}                 # loaded data, models and the current "now"
_ZONES: dict = {}                # zone points and weights from models/model_meta.json


# ----------------------------------------------------------------------------- helpers
def _eia_key() -> str | None:
    key = os.environ.get("EIA_API_KEY", "").strip()
    for f in (".eia_api_key", ".eia_api_key.txt", "eia_api_key.txt"):
        p = PROJECT / f
        if not key and p.exists():
            key = p.read_text(encoding="utf-8-sig").strip()
    return key or None


def _get_json(url, params, timeout=60):
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(3 * (attempt + 1)); continue
            raise RuntimeError(f"HTTP {r.status_code}")
        except requests.RequestException:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"request to {url} failed")


def _save_chart(fig, name):
    path = CHARTS / f"{name}_{int(time.time() * 1000)}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    LAST_CHARTS.append(str(path))
    return str(path)


def _style(ax, title, timeaxis=False):
    ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
    if timeaxis:
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %b %d\n%H:%M"))
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _fmt_gw(mw):
    return f"{mw / 1000:.1f} GW"


def _md_table(df, floatfmt="{:,.1f}"):
    df = df.copy()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        cells = [("" if np.isnan(v) else floatfmt.format(v)) if isinstance(v, (float, np.floating)) else str(v)
                 for v in row]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- data
def load(mode: str = "live", as_of: str | None = None, verbose: bool = True) -> dict:
    """Load saved data + models; optionally refresh with live EIA/Open-Meteo data. Sets the current 'now'."""
    # notebook 2 saves the hourly data with the zone-weighted temperature as ercot_hourly_zone_weighted.csv.gz
    names = ("ercot_hourly_zone_weighted.csv.gz", "ercot_hourly.csv.gz", "ercot_hourly.csv")
    src = next((DATA / n for n in names if (DATA / n).exists()), DATA / names[-1])
    h = pd.read_csv(src, dtype={"event": str}, low_memory=False)
    h["time_utc"] = pd.to_datetime(h["time_utc"], utc=True)
    h = h.set_index("time_utc").sort_index()
    keep = ["demand_mw", "op_forecast_mw", "temp_f", "wind_mph", "solar_wm2"] + [c for c in h if c.startswith("gen_")]
    h = h[keep]
    weather_fc = None
    status = "replay"
    if mode == "live":
        try:
            h, weather_fc = _refresh_live(h)
            status = "live"
        except Exception as e:  # no internet / key: fall back to saved data
            status = f"replay (live refresh failed: {str(e)[:80]})"
    try:
        gbm = joblib.load(MODELS / "gbm_models.joblib")
    except (ModuleNotFoundError, AttributeError, ImportError) as e:
        import sklearn
        raise RuntimeError(
            f"The saved model was trained with scikit-learn 1.6.1 and cannot be loaded with scikit-learn "
            f"{sklearn.__version__}. Install the pinned versions with `pip install -r requirements.txt` "
            f"(this needs Python 3.10-3.13).") from e
    now = h["demand_mw"].last_valid_index()
    if not as_of and status.startswith("replay (live refresh failed"):
        # No live data (no EIA key or no internet): replay 10:00 Texas time three days before the end of the
        # saved data, so the saved weather still covers the next days and every tool has something to show.
        why = status[len("replay (live refresh failed: "):-1]
        as_of = (pd.Timestamp(now).tz_convert(TZ).normalize() - pd.Timedelta(days=3)
                 + pd.Timedelta(hours=10)).strftime("%Y-%m-%d %H:%M")
    else:
        why = None
    if as_of:
        now = pd.Timestamp(as_of).tz_localize(TZ).tz_convert("UTC") if pd.Timestamp(as_of).tzinfo is None \
            else pd.Timestamp(as_of).tz_convert("UTC")
        status = f"replay as of {pd.Timestamp(now).tz_convert(TZ):%Y-%m-%d %H:%M} Texas time"
        if why:
            status += f" (live data unavailable: {why})"
    STATE.update(h=h, gbm=gbm, now=now, status=status, weather_fc=weather_fc)
    if verbose:
        print(f"GridWatch data ready: {status}; latest demand hour used = {pd.Timestamp(now).tz_convert(TZ):%Y-%m-%d %H:%M} CT")
    return STATE


def _refresh_live(h: pd.DataFrame):
    key = _eia_key()
    if not key:
        raise RuntimeError("no EIA key")
    start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=21)).strftime("%Y-%m-%dT%H")

    def eia(route, facet_name, facet_vals, sort2):
        rows, offset = [], 0
        while True:
            params = [("api_key", key), ("frequency", "hourly"), ("data[0]", "value"), ("facets[respondent][]", BA),
                      ("start", start), ("sort[0][column]", "period"), ("sort[0][direction]", "asc"),
                      ("sort[1][column]", sort2), ("sort[1][direction]", "asc"), ("offset", offset), ("length", 5000)]
            params += [(f"facets[{facet_name}][]", v) for v in facet_vals]
            resp = _get_json(f"https://api.eia.gov/v2/electricity/rto/{route}/data/", params)["response"]
            rows += resp.get("data", [])
            offset += 5000
            if not resp.get("data") or offset >= int(resp.get("total", 0)):
                return pd.DataFrame(rows)

    reg = eia("region-data", "type", ["D", "DF"], "type")
    reg["t"] = pd.to_datetime(reg["period"], format="%Y-%m-%dT%H", utc=True)
    reg["value"] = pd.to_numeric(reg["value"], errors="coerce")
    live = reg.pivot_table(index="t", columns="type", values="value").rename(columns={"D": "demand_mw", "DF": "op_forecast_mw"})
    fu = eia("fuel-type-data", "fueltype", [], "fueltype")
    fu["t"] = pd.to_datetime(fu["period"], format="%Y-%m-%dT%H", utc=True)
    fu["value"] = pd.to_numeric(fu["value"], errors="coerce")
    gen = fu.pivot_table(index="t", columns="fueltype", values="value").add_prefix("gen_").add_suffix("_mw")
    live = live.join(gen, how="outer")

    # weather: recent past + 8 days ahead from the Open-Meteo forecast API
    params = {"latitude": ",".join(str(v[0]) for v in CITIES.values()),
              "longitude": ",".join(str(v[1]) for v in CITIES.values()),
              "hourly": "temperature_2m,wind_speed_100m,shortwave_radiation", "temperature_unit": "fahrenheit",
              "wind_speed_unit": "mph", "timezone": "GMT", "past_days": 21, "forecast_days": 8}
    js = _get_json("https://api.open-meteo.com/v1/forecast", params)
    js = js if isinstance(js, list) else [js]
    wx = _weather_from_locations(js)

    idx = pd.date_range(min(h.index.min(), live.index.min()), max(live.index.max(), wx.index.max()), freq="h", tz="UTC")
    out = h.reindex(idx)
    live = live.reindex(idx)
    for c in live.columns:
        if c in out:
            out[c] = live[c].combine_first(out[c])
        else:
            out[c] = live[c]
    for c in ["temp_f", "wind_mph", "solar_wm2"]:
        out[c] = wx[c].reindex(idx).combine_first(out[c])
    return out, wx


def _weather_from_locations(js):
    frames = []
    for city, loc in zip(CITIES, js):
        d = pd.DataFrame(loc["hourly"]); d["city"] = city
        frames.append(d)
    w = pd.concat(frames)
    w["t"] = pd.to_datetime(w["time"], utc=True)
    temp = w.pivot_table(index="t", columns="city", values="temperature_2m")
    out = pd.DataFrame({"temp_f": zone_weighted_temp(temp)})
    out["wind_mph"] = w[w["city"].isin([c for c, v in CITIES.items() if "wind" in v[2]])].groupby("t")["wind_speed_100m"].mean()
    out["solar_wm2"] = w[w["city"].isin([c for c, v in CITIES.items() if "solar" in v[2]])].groupby("t")["shortwave_radiation"].mean()
    return out


def _zone_weights() -> tuple[dict, dict]:
    """Weather points per ERCOT zone and each forecast year's zone weights, as saved by notebook 2."""
    S = _ZONES
    if not S:
        meta = json.loads((MODELS / "model_meta.json").read_text())
        S["points"] = meta.get("zone_points", DEFAULT_ZONE_POINTS)
        S["by_year"] = {int(y): w for y, w in meta["zone_weights"].items()}
    return S["points"], S["by_year"]


def zone_weighted_temp(temp_by_city: pd.DataFrame) -> pd.Series:
    """One Texas temperature, blended exactly as in notebook 2: each zone's point(s) averaged, zones weighted
    by their share of ERCOT's load in the previous year (the latest saved year for later dates)."""
    points, by_year = _zone_weights()
    zones = list(points)
    zt = pd.DataFrame({z: temp_by_city.reindex(columns=points[z]).mean(axis=1) for z in zones})
    latest = max(by_year)
    years = temp_by_city.index.tz_convert(TZ).year
    W = np.array([[by_year.get(int(y), by_year[latest])[z] for z in zones] for y in years], dtype=float)
    W = np.where(zt.notna().to_numpy(), W, 0.0)
    den = W.sum(axis=1)
    val = np.nansum(zt.to_numpy() * W, axis=1) / np.where(den > 0, den, 1)
    return pd.Series(np.where(den > 0, val, np.nan), index=temp_by_city.index)


def _ensure():
    if not STATE:
        load(mode=os.environ.get("GRIDWATCH_MODE", "live"), as_of=os.environ.get("GRIDWATCH_AS_OF") or None, verbose=False)
    return STATE


# ----------------------------------------------------------------------------- forecasting core
def _calendar(idx):
    loc = idx.tz_convert(TZ)
    from pandas.tseries.holiday import USFederalHolidayCalendar
    hol = USFederalHolidayCalendar().holidays(start=str(loc.min().date()), end=str(loc.max().date()))
    d = pd.DataFrame(index=idx)
    d["local_date"] = pd.to_datetime(pd.Series(loc.date, index=idx))
    d["hour"], d["dow"], d["month"] = loc.hour, loc.dayofweek, loc.month
    doy = loc.dayofyear
    d["doy_sin"], d["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    d["is_holiday"] = d["local_date"].isin(hol).astype(int)
    return d


def forecast_frame(start_utc, end_utc, temp_delta: float = 0.0, now=None) -> pd.DataFrame:
    """Hourly p10/p50/p90 demand forecasts for [start, end], made with information up to `now`.
    Days are forecast in order; once actual demand runs out, earlier predictions fill the lags (recursive)."""
    S = _ensure()
    h, gbm = S["h"], S["gbm"]
    now = S["now"] if now is None else now
    models, feats, cqr = gbm["gbm"], gbm["features"], float(gbm.get("cqr_q", 0.0))
    start_utc, end_utc = pd.Timestamp(start_utc), pd.Timestamp(end_utc)
    hist_start = start_utc - pd.Timedelta(days=400)
    idx = pd.date_range(hist_start, end_utc, freq="h", tz="UTC")
    w = h.reindex(idx)
    demand = w["demand_mw"].where(w.index <= now).interpolate(limit_area="inside", limit=6)
    cal = _calendar(idx)
    temp = w["temp_f"].interpolate(limit_area="inside", limit=6)
    if temp_delta:
        temp = temp.where(temp.index < start_utc, temp + temp_delta)
    solar = w["solar_wm2"].fillna(0)
    out = []
    target_days = sorted(cal.loc[(idx >= start_utc), "local_date"].unique())
    for day in target_days:
        rows = cal.index[(cal["local_date"] == day) & (cal.index >= start_utc) & (cal.index <= end_utc)]
        if len(rows) == 0:
            continue
        daily = demand.groupby(cal["local_date"]).mean()
        level = daily.loc[day - pd.Timedelta(days=366): day - pd.Timedelta(days=2)].mean()
        prev = day - pd.Timedelta(days=1)
        pm = cal["local_date"] == prev
        yday_morning = demand[pm & (cal["hour"] <= ORIGIN_HOUR - 1)].mean()
        yday_9 = demand[pm & (cal["hour"] == ORIGIN_HOUR - 1)].mean()
        tday = temp[cal["local_date"] == day]
        X = pd.DataFrame(index=rows)
        X["hour"], X["dow"], X["month"] = cal.loc[rows, "hour"], cal.loc[rows, "dow"], cal.loc[rows, "month"]
        X["doy_sin"], X["doy_cos"], X["is_holiday"] = cal.loc[rows, "doy_sin"], cal.loc[rows, "doy_cos"], cal.loc[rows, "is_holiday"]
        X["temp_f"] = temp.loc[rows]
        X["cdh"], X["hdh"] = (X["temp_f"] - 65).clip(lower=0), (65 - X["temp_f"]).clip(lower=0)
        X["tmax_day"], X["tmin_day"] = tday.max(), tday.min()
        X["tmean_prev"] = temp[pm].mean()
        X["solar_wm2"] = solar.loc[rows]
        X["lag48_r"] = demand.shift(48).loc[rows] / level
        X["lag168_r"] = demand.shift(168).loc[rows] / level
        X["yday_morning_r"], X["yday_9am_r"] = yday_morning / level, yday_9 / level
        p50 = models["p50"].predict(X[feats]) * level
        p10 = (models["p10"].predict(X[feats]) - cqr) * level
        p90 = (models["p90"].predict(X[feats]) + cqr) * level
        res = pd.DataFrame({"p10": np.minimum(p10, p50), "p50": p50, "p90": np.maximum(p90, p50),
                            "temp_f": X["temp_f"], "solar_wm2": X["solar_wm2"]}, index=rows)
        out.append(res)
        fill = demand.loc[rows].isna()
        demand.loc[rows[fill.to_numpy()]] = p50[fill.to_numpy()]          # recursive: predictions feed later lags
    fc = pd.concat(out)
    fc["actual"] = h["demand_mw"].reindex(fc.index).where(fc.index <= now)
    fc["ercot_forecast"] = h["op_forecast_mw"].reindex(fc.index)
    fc["local_time"] = fc.index.tz_convert(TZ).tz_localize(None)
    return fc


def _record_so_far():
    S = _ensure()
    d = S["h"].loc[:S["now"], "demand_mw"].dropna()
    return d.max(), d.idxmax()


def _now_local():
    return pd.Timestamp(_ensure()["now"]).tz_convert(TZ)


def _sigma(fc):
    return ((fc["p90"] - fc["p10"]) / 2.563).clip(lower=1.0)


# ----------------------------------------------------------------------------- tools (plain functions)
def status() -> str:
    S = _ensure()
    h, now = S["h"], S["now"]
    last = h.loc[:now, "demand_mw"].dropna()
    rec_mw, rec_t = _record_so_far()
    return (f"Mode: {S['status']}. Latest demand: {_fmt_gw(last.iloc[-1])} at "
            f"{last.index[-1].tz_convert(TZ):%a %b %d %H:%M} Texas time. "
            f"Record so far (since 2019): {_fmt_gw(rec_mw)} on {rec_t.tz_convert(TZ):%b %d, %Y %H:%M}.")


def _hourly_window(fc: pd.DataFrame, hour_from: int, hour_to: int, max_rows: int = 72) -> str:
    """Hour-by-hour table for local hours hour_from..hour_to (wraps past midnight if hour_to < hour_from)."""
    hour_from = int(max(0, min(hour_from, 23)))
    hour_to = hour_from if hour_to is None or int(hour_to) < 0 else int(max(0, min(hour_to, 23)))
    hrs = fc["local_time"].dt.hour
    sel = (hrs >= hour_from) & (hrs <= hour_to) if hour_from <= hour_to else (hrs >= hour_from) | (hrs <= hour_to)
    w = fc[sel]
    if w.empty:
        return f"\nNo forecast hours fall between {hour_from:02d}:00 and {hour_to:02d}:00 in this horizon."
    t = pd.DataFrame({
        "forecast_GW": w["p50"] / 1000,
        "range_low_GW": w["p10"] / 1000,
        "range_high_GW": w["p90"] / 1000,
        "ERCOT_dayahead_GW": w["ercot_forecast"] / 1000,
        "temp_F": w["temp_f"],
    })
    t.index = w["local_time"].dt.strftime("%a %b %d %H:00")
    t.index.name = "hour (Texas time)"
    if t["ERCOT_dayahead_GW"].isna().all():
        t = t.drop(columns="ERCOT_dayahead_GW")
    note = ""
    if len(t) > max_rows:
        note = f"\n(Showing the first {max_rows} of {len(t)} hours; ask for a narrower window or fewer days for the rest.)"
        t = t.iloc[:max_rows]
    return (f"\nHour by hour, {hour_from:02d}:00-{hour_to:02d}:00 Texas time (range = 80% range"
            + ("; ERCOT_dayahead_GW is blank where ERCOT has not published yet" if "ERCOT_dayahead_GW" in t else "")
            + "):\n" + _md_table(t) + note)


def _train_temp_range() -> dict:
    """Load-weighted temperatures the gradient-boosting model was trained on (2019-2025)."""
    S = _ensure()
    if "temp_range" not in S:
        t = S["h"]["temp_f"].loc[:"2025-12-31 23:00"].dropna()
        S["temp_range"] = {"min": float(t.min()), "max": float(t.max()),
                           "lo": float(t.quantile(0.001)), "hi": float(t.quantile(0.999))}
    return S["temp_range"]


def _days(local_times) -> str:
    days = sorted(set(pd.to_datetime(pd.Series(local_times)).dt.normalize()))
    return ", ".join(f"{d:%a %b %d}" for d in days)


def extreme_weather_note(fc: pd.DataFrame) -> str:
    """Warn when forecast temperatures leave (or nearly leave) the range the model was trained on.
    Gradient boosting cannot extrapolate: beyond its training range the demand forecast stops rising."""
    if fc is None or "temp_f" not in fc or fc["temp_f"].dropna().empty:
        return ""
    r = _train_temp_range()
    t = fc["temp_f"]
    lt = fc["local_time"]
    hot_out, cold_out = t > r["max"], t < r["min"]
    hot_rare, cold_rare = (t > r["hi"]) & ~hot_out, (t < r["lo"]) & ~cold_out
    notes = []
    if hot_out.any():
        notes.append(f"temperatures reach {t.max():.0f} °F ({_days(lt[hot_out])}), hotter than anything in "
                     f"GridWatch's 2019-2025 training data (highest {r['max']:.0f} °F)")
    if cold_out.any():
        notes.append(f"temperatures fall to {t.min():.0f} °F ({_days(lt[cold_out])}), colder than anything in "
                     f"GridWatch's 2019-2025 training data (lowest {r['min']:.0f} °F)")
    if notes:
        return ("\nEXTREME WEATHER WARNING: " + "; ".join(notes) + ". The gradient-boosting model cannot extrapolate "
                "beyond the conditions it was trained on, so its demand forecast for these hours is probably too LOW "
                "and the 80% range too narrow. Treat it as a lower bound; ERCOT's own forecast (ercot_forecast) is a "
                "better guide where published.")
    rare = []
    if hot_rare.any():
        rare.append(f"up to {t[hot_rare].max():.1f} °F on {_days(lt[hot_rare])} (above {r['hi']:.1f} °F)")
    if cold_rare.any():
        rare.append(f"down to {t[cold_rare].min():.1f} °F on {_days(lt[cold_rare])} (below {r['lo']:.1f} °F)")
    if rare:
        return ("\nEXTREME WEATHER CAUTION: forecast temperatures " + " and ".join(rare)
                + " are in the most extreme 0.1% of GridWatch's 2019-2025 training hours. The model has very few "
                "examples like this, so demand for these hours may be underestimated and the 80% range is less reliable.")
    return ""


def forecast_demand(days_ahead: int = 2, hour_from: int = -1, hour_to: int = -1) -> str:
    days_ahead = int(max(1, min(days_ahead, 7)))
    now = _ensure()["now"]
    start = now + pd.Timedelta(hours=1)
    end = (_now_local().normalize() + pd.Timedelta(days=days_ahead + 1) - pd.Timedelta(hours=1)).tz_convert("UTC")
    fc = forecast_frame(start, end)
    have_temp = fc["temp_f"].notna().mean()
    fc = fc[fc["temp_f"].notna()]
    hist = _ensure()["h"].loc[now - pd.Timedelta(days=2): now, "demand_mw"]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(hist.index.tz_convert(TZ).tz_localize(None), hist / 1000, color="black", lw=2, label="Actual (last 48 h)")
    ax.plot(fc["local_time"], fc["p50"] / 1000, color="#e08214", lw=2, label="GridWatch forecast")
    ax.fill_between(fc["local_time"], fc["p10"] / 1000, fc["p90"] / 1000, color="#e08214", alpha=0.2, label="80% range")
    if fc["ercot_forecast"].notna().any():
        ax.plot(fc["local_time"], fc["ercot_forecast"] / 1000, color="#2166ac", lw=1.3, ls="--", label="ERCOT day-ahead")
    ax.set_ylabel("GW"); ax.legend(frameon=False, fontsize=8, ncol=2)
    _style(ax, f"Texas demand forecast, next {days_ahead} day(s)", timeaxis=True)
    _save_chart(fig, "forecast")
    daily = fc.groupby(fc["local_time"].dt.date).agg(peak_GW=("p50", lambda x: x.max() / 1000),
                                                    peak_hour=("p50", lambda x: fc.loc[x.idxmax(), "local_time"].hour),
                                                    low_GW=("p50", lambda x: x.min() / 1000),
                                                    peak_range_GW=("p90", lambda x: x.max() / 1000),
                                                    max_temp_F=("temp_f", "max"))
    daily.index.name = "date"
    daily["peak_hour"] = daily["peak_hour"].astype(int).map(lambda x: f"{x:02d}:00")
    note = "" if have_temp > 0.99 else " (Weather forecast didn't cover every hour; hours without temperature were skipped.)"
    hourly = _hourly_window(fc, hour_from, hour_to) if hour_from is not None and int(hour_from) >= 0 else ""
    return (f"Forecast made with data up to {_now_local():%a %b %d %H:%M} CT ({_ensure()['status']}).{note}\n"
            + _md_table(daily) + "\n(peak_range_GW = upper end of the 80% range.)" + hourly
            + extreme_weather_note(fc) + "\nChart saved.")


def _fetch_ercot_dayahead() -> int:
    """Pull ERCOT's latest day-ahead demand forecast (EIA-930 type DF) and merge it into the loaded data."""
    S = _ensure()
    key = _eia_key()
    if not key:
        raise RuntimeError("no EIA key")
    start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=2)).strftime("%Y-%m-%dT%H")
    params = [("api_key", key), ("frequency", "hourly"), ("data[0]", "value"), ("facets[respondent][]", BA),
              ("facets[type][]", "DF"), ("start", start), ("sort[0][column]", "period"),
              ("sort[0][direction]", "asc"), ("length", 5000)]
    data = _get_json("https://api.eia.gov/v2/electricity/rto/region-data/data/", params)["response"].get("data", [])
    if not data:
        return 0
    d = pd.DataFrame(data)
    s = pd.Series(pd.to_numeric(d["value"], errors="coerce").to_numpy(),
                  index=pd.to_datetime(d["period"], format="%Y-%m-%dT%H", utc=True)).dropna()
    s = s[~s.index.duplicated(keep="last")]
    h = S["h"]
    if not s.index.isin(h.index).all():
        h = h.reindex(h.index.union(s.index))
    h.loc[s.index, "op_forecast_mw"] = s
    S["h"] = h
    return len(s)


def ercot_forecast(days_ahead: int = 1, hour_from: int = 0, hour_to: int = 23) -> str:
    """ERCOT's own day-ahead forecast for the requested future hours, checked live from EIA (live mode).
    Clearly flags hours ERCOT has not published, so the caller can fall back to forecast_demand."""
    days_ahead = int(max(1, min(days_ahead, 7)))
    S = _ensure()
    if str(S["status"]).startswith("live"):
        try:
            _fetch_ercot_dayahead()
            source = "checked with EIA just now"
        except Exception as e:
            source = f"EIA could not be reached just now ({str(e)[:60]}), so this uses the data loaded at startup"
    else:
        source = f"from the saved data ({S['status']})"
    now = S["now"]
    start = now + pd.Timedelta(hours=1)
    end = (_now_local().normalize() + pd.Timedelta(days=days_ahead + 1) - pd.Timedelta(hours=1)).tz_convert("UTC")
    idx = pd.date_range(start, end, freq="h", tz="UTC")
    loc = idx.tz_convert(TZ)
    hf = int(max(0, min(hour_from, 23)))
    ht = hf if hour_to is None or int(hour_to) < 0 else int(max(0, min(hour_to, 23)))
    sel = (loc.hour >= hf) & (loc.hour <= ht) if hf <= ht else (loc.hour >= hf) | (loc.hour <= ht)
    idx, loc = idx[sel], loc[sel]
    if len(idx) == 0:
        return f"No future hours between {hf:02d}:00 and {ht:02d}:00 Texas time in this horizon."
    published = S["h"]["op_forecast_mw"]
    if not str(S["status"]).startswith("live"):
        # replay: ERCOT's day-ahead forecast is treated as known through the end of tomorrow, no further (no look-ahead)
        cap = (_now_local().normalize() + pd.Timedelta(days=2) - pd.Timedelta(hours=1)).tz_convert("UTC")
        published = published.where(published.index <= cap)
    op = published.reindex(idx)
    op = op.where(op.index > now)  # only hours still ahead
    last = published.last_valid_index()
    reach = f"{pd.Timestamp(last).tz_convert(TZ):%a %b %d %H:%M}" if last is not None else "nowhere"
    head = (f"ERCOT's official day-ahead demand forecast ({source}). "
            f"ERCOT's published forecast currently runs through {reach} Texas time. "
            f"Requested: {hf:02d}:00-{ht:02d}:00 Texas time, from {loc[0]:%a %b %d %H:00} to {loc[-1]:%a %b %d %H:00}.")
    have = op.notna()
    if not have.any():
        return (head + "\nNOT AVAILABLE: ERCOT has not published a forecast for any of the requested hours yet. "
                "Use forecast_demand (GridWatch's own model) with the same days and hours instead.")
    df = pd.DataFrame({"local": loc.tz_localize(None), "mw": op.to_numpy()})
    df["date"] = df["local"].dt.date
    rows = []
    for day, g in df.groupby("date"):
        gp = g.dropna(subset=["mw"])
        rows.append({"date": day, "hours_requested": len(g), "hours_published": len(gp),
                     "peak_GW": gp["mw"].max() / 1000 if len(gp) else np.nan,
                     "peak_hour": f"{gp.loc[gp['mw'].idxmax(), 'local'].hour:02d}:00" if len(gp) else "-",
                     "low_GW": gp["mw"].min() / 1000 if len(gp) else np.nan})
    daily = pd.DataFrame(rows).set_index("date")
    out = head + "\n" + _md_table(daily)
    whole_day = hf == 0 and ht == 23
    if not whole_day or len(df) <= 30:
        t = pd.DataFrame({"ERCOT_forecast_GW": df["mw"].to_numpy() / 1000},
                         index=df["local"].dt.strftime("%a %b %d %H:00"))
        t.index.name = "hour (Texas time)"
        t = t.iloc[:72]
        out += "\nHour by hour (blank = not published yet):\n" + _md_table(t)
    missing = int((~have).sum())
    if missing:
        miss_days = ", ".join(f"{d:%a %b %d}" for d in sorted(df.loc[df["mw"].isna(), "date"].unique()))
        out += (f"\nMISSING: ERCOT has not published {missing} of the {len(df)} requested hours yet ({miss_days}). "
                "For those hours, use forecast_demand (GridWatch's own model) and label them as GridWatch's forecast.")
    return out


def beat_the_operator(days: int = 7) -> str:
    days = int(max(1, min(days, 60)))
    S = _ensure(); h, now = S["h"], S["now"]
    last_full = (_now_local().normalize() - pd.Timedelta(days=1))
    rows = []
    frames = []
    for k in range(days, 0, -1):
        d = last_full - pd.Timedelta(days=k - 1)
        origin = (d - pd.Timedelta(days=1) + pd.Timedelta(hours=ORIGIN_HOUR)).tz_convert("UTC")
        s, e = d.tz_convert("UTC"), (d + pd.Timedelta(days=1) - pd.Timedelta(hours=1)).tz_convert("UTC")
        fc = forecast_frame(s, e, now=origin)
        fc["actual"] = h["demand_mw"].reindex(fc.index)
        fc = fc.dropna(subset=["actual", "ercot_forecast", "p50"])
        if len(fc) == 0:
            continue
        frames.append(fc)
        rows.append({"date": f"{d:%a %b %d}",
                     "GridWatch MAPE %": (fc["p50"] - fc["actual"]).abs().div(fc["actual"]).mean() * 100,
                     "ERCOT MAPE %": (fc["ercot_forecast"] - fc["actual"]).abs().div(fc["actual"]).mean() * 100,
                     "actual peak GW": fc["actual"].max() / 1000})
    if not rows:
        return "Not enough recent data to compare."
    t = pd.DataFrame(rows).set_index("date")
    t["winner"] = np.where(t["GridWatch MAPE %"] < t["ERCOT MAPE %"], "GridWatch", "ERCOT")
    allfc = pd.concat(frames)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(allfc["local_time"], allfc["actual"] / 1000, color="black", lw=2, label="Actual")
    ax.plot(allfc["local_time"], allfc["ercot_forecast"] / 1000, color="#2166ac", lw=1.3, ls="--", label="ERCOT day-ahead")
    ax.plot(allfc["local_time"], allfc["p50"] / 1000, color="#e08214", lw=1.5, label="GridWatch (made 10am the day before)")
    ax.set_ylabel("GW"); ax.legend(frameon=False, fontsize=8)
    _style(ax, f"GridWatch vs ERCOT, last {len(t)} days", timeaxis=True)
    _save_chart(fig, "beat_operator")
    gw, er = t["GridWatch MAPE %"].mean(), t["ERCOT MAPE %"].mean()
    return (_md_table(t) + f"\n\nAverage MAPE: GridWatch {gw:.2f}% vs ERCOT {er:.2f}% "
            f"(GridWatch won {int((t['winner'] == 'GridWatch').sum())} of {len(t)} days). "
            "Note: GridWatch used observed temperatures here, ERCOT used weather forecasts, so this flatters GridWatch slightly.")


def heatwave_scenario(degrees_f: float = 5.0, days_ahead: int = 2) -> str:
    degrees_f = float(max(-20, min(degrees_f, 20)))
    days_ahead = int(max(1, min(days_ahead, 7)))
    now = _ensure()["now"]
    start = now + pd.Timedelta(hours=1)
    end = (_now_local().normalize() + pd.Timedelta(days=days_ahead + 1) - pd.Timedelta(hours=1)).tz_convert("UTC")
    base = forecast_frame(start, end).dropna(subset=["temp_f"])
    hot = forecast_frame(start, end, temp_delta=degrees_f).dropna(subset=["temp_f"])
    record = _record_so_far()[0]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(base["local_time"], base["p50"] / 1000, color="#e08214", lw=2, label="Base forecast")
    ax.plot(hot["local_time"], hot["p50"] / 1000, color="#b2182b", lw=2, label=f"{degrees_f:+.0f} °F scenario")
    ax.axhline(record / 1000, color="black", ls=":", lw=1, label=f"Record {record/1000:.1f} GW")
    ax.set_ylabel("GW"); ax.legend(frameon=False, fontsize=8)
    _style(ax, f"Heat-wave scenario: {degrees_f:+.0f} °F", timeaxis=True)
    _save_chart(fig, "heatwave")
    dates = base["local_time"].dt.date
    t = pd.DataFrame({"base peak GW": base.groupby(dates)["p50"].max() / 1000,
                      "scenario peak GW": hot.groupby(hot["local_time"].dt.date)["p50"].max() / 1000})
    t["change GW"] = t["scenario peak GW"] - t["base peak GW"]
    t.index.name = "date"
    over = t[t["scenario peak GW"] * 1000 > record]
    msg = (f" The scenario would set a new record on {', '.join(map(str, over.index))}." if len(over)
           else f" Neither path exceeds the record of {record/1000:.1f} GW.")
    return (_md_table(t) + "\n" + msg + " (Model-based what-if.)"
            + extreme_weather_note(hot).replace("forecast temperatures", "scenario temperatures"))


def peak_risk(threshold_gw: float = 0.0, days_ahead: int = 3) -> str:
    days_ahead = int(max(1, min(days_ahead, 7)))
    S = _ensure()
    record = _record_so_far()[0]
    thr = threshold_gw * 1000 if threshold_gw and threshold_gw > 0 else record
    now = S["now"]
    start = now + pd.Timedelta(hours=1)
    end = (_now_local().normalize() + pd.Timedelta(days=days_ahead + 1) - pd.Timedelta(hours=1)).tz_convert("UTC")
    fc = forecast_frame(start, end).dropna(subset=["temp_f"])
    fc["z"] = (thr - fc["p50"]) / _sigma(fc)
    rows = []
    for d, g in fc.groupby(fc["local_time"].dt.date):
        # forecast errors within a day move together (weather-driven), so P(peak > T) = P(Z > min_h z_h)
        p = 1 - 0.5 * (1 + math.erf(g["z"].min() / math.sqrt(2)))
        rows.append({"date": str(d), "forecast peak GW": g["p50"].max() / 1000, "upper 80% GW": g["p90"].max() / 1000,
                     "P(peak > threshold) %": 100 * p})
    t = pd.DataFrame(rows).set_index("date")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(t.index, t["P(peak > threshold) %"], color="#b2182b")
    ax.set_ylim(0, 100); ax.set_ylabel("%")
    _style(ax, f"Chance the daily peak exceeds {thr/1000:.1f} GW")
    _save_chart(fig, "peak_risk")
    label = "the record so far" if thr == record else f"{thr/1000:.1f} GW"
    return (f"Threshold: {label} ({thr/1000:.1f} GW).\n" + _md_table(t)
            + "\nProbabilities come from the calibrated 80% forecast range (≈87% coverage in the 2026 backtest)."
            + extreme_weather_note(fc))


def generation_mix(hours: int = 24) -> str:
    hours = int(max(1, min(hours, 24 * 14)))
    S = _ensure(); h, now = S["h"], S["now"]
    gcols = [c for c in h if c.startswith("gen_")]
    # EIA publishes generation by fuel later than demand (often about a day behind), so the window
    # ends at the latest hour that has fuel data rather than at the latest demand hour.
    g_all = h.loc[:now, gcols].clip(lower=0).dropna(how="all").dropna(axis=1, how="all")
    if g_all.empty:
        return "No generation data available yet."
    end = g_all.index.max()
    g = g_all.loc[end - pd.Timedelta(hours=hours - 1): end]
    lag_h = int(round((now - end) / pd.Timedelta(hours=1)))
    lag_note = (f"(EIA's generation-by-fuel data runs {lag_h} hours behind demand, so this window ends "
                f"{end.tz_convert(TZ):%a %b %d %H:%M} CT.)\n") if lag_h >= 2 else ""
    share = (g.sum() / g.sum().sum() * 100).sort_values(ascending=False)
    share.index = [FUEL_NAMES.get(c[4:-3], c[4:-3]) for c in share.index]
    latest = g.iloc[-1].clip(lower=0)
    latest_share = latest / latest.sum() * 100
    latest_share.index = [FUEL_NAMES.get(c[4:-3], c[4:-3]) for c in latest_share.index]
    t = pd.DataFrame({f"share last {hours} h %": share, "share latest hour %": latest_share.reindex(share.index)})
    t = t[t.iloc[:, 0] > 0.05]
    t.index.name = "fuel"
    fig, ax = plt.subplots(figsize=(10, 4))
    gl = g.copy(); gl.index = gl.index.tz_convert(TZ).tz_localize(None)
    gl.columns = [FUEL_NAMES.get(c[4:-3], c[4:-3]) for c in gl.columns]
    order = [c for c in ["Nuclear", "Coal", "Natural gas", "Hydro", "Wind", "Solar", "Battery storage", "Other"] if c in gl]
    colors = {"Nuclear": "#8073ac", "Coal": "#4d4d4d", "Natural gas": "#e08214", "Hydro": "#2166ac", "Wind": "#4393c3",
              "Solar": "#f4c542", "Battery storage": "#1b7837", "Other": "#bababa"}
    ax.stackplot(gl.index, [gl[c] / 1000 for c in order], labels=order, colors=[colors[c] for c in order], lw=0)
    ax.set_ylabel("GW"); ax.legend(frameon=False, fontsize=7, ncol=4, loc="upper left")
    _style(ax, f"What's powering Texas, last {hours} hours", timeaxis=True)
    _save_chart(fig, "generation_mix")
    ren = sum(latest_share.get(k, 0) for k in ["Wind", "Solar", "Hydro"])
    return (lag_note + f"Latest hour {g.index[-1].tz_convert(TZ):%a %H:%M} CT: wind + solar + hydro = {ren:.0f}% of generation.\n"
            + _md_table(t))


def best_time_to_charge(hours_needed: int = 4, within_hours: int = 24) -> str:
    hours_needed = int(max(1, min(hours_needed, 12)))
    within_hours = int(max(hours_needed, min(within_hours, 72)))
    S = _ensure(); h, now = S["h"], S["now"]
    start, end = now + pd.Timedelta(hours=1), now + pd.Timedelta(hours=within_hours)
    fc = forecast_frame(start, end).dropna(subset=["temp_f"])
    # simple renewable models fitted on the last 30 days: wind output vs 100 m wind speed, solar output vs radiation
    hist = h.loc[now - pd.Timedelta(days=30): now].dropna(subset=["gen_WND_mw", "gen_SUN_mw", "wind_mph", "solar_wm2"])
    wfit = np.polyfit(hist["wind_mph"], hist["gen_WND_mw"].clip(lower=0), 2)
    sfit = np.polyfit(hist["solar_wm2"], hist["gen_SUN_mw"].clip(lower=0), 1)
    wind_fc = h["wind_mph"].reindex(fc.index).interpolate(limit_area="inside")
    fc["wind_mw"] = np.clip(np.polyval(wfit, wind_fc), 0, hist["gen_WND_mw"].max())
    fc["solar_mw"] = np.clip(np.polyval(sfit, fc["solar_wm2"].fillna(0)), 0, hist["gen_SUN_mw"].max())
    fc["renew_share"] = ((fc["wind_mw"] + fc["solar_mw"]) / fc["p50"]).clip(upper=1) * 100
    fc = fc.dropna(subset=["renew_share"])
    roll = fc["renew_share"].rolling(hours_needed).mean()
    best_end = roll.idxmax()
    best = fc.loc[:best_end].tail(hours_needed)
    worst_end = roll.idxmin()
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(fc["local_time"], fc["renew_share"], color="#1b7837", lw=2, label="Forecast wind + solar share of demand")
    ax.axvspan(best["local_time"].iloc[0], best["local_time"].iloc[-1] + pd.Timedelta(hours=1), color="#1b7837", alpha=0.2,
               label="Best charging window")
    ax.set_ylabel("%"); ax.set_ylim(0, 100); ax.legend(frameon=False, fontsize=8)
    _style(ax, f"Cleanest {hours_needed}-hour window in the next {within_hours} h", timeaxis=True)
    _save_chart(fig, "charge")
    return (f"Best {hours_needed}-hour window: {best['local_time'].iloc[0]:%a %H:%M}–"
            f"{(best['local_time'].iloc[-1] + pd.Timedelta(hours=1)):%H:%M} CT, with wind + solar covering about "
            f"{best['renew_share'].mean():.0f}% of forecast demand (vs about {fc.loc[:worst_end].tail(hours_needed)['renew_share'].mean():.0f}% "
            f"in the worst window, ending {fc.loc[worst_end, 'local_time']:%a %H:%M}). "
            "Wind/solar output is estimated from the weather forecast with simple 30-day fits, so treat it as a guide.")


def backtest(month: int = 0, min_temp_f: float = -100.0, hour_from: int = 0, hour_to: int = 23) -> str:
    f = RESULTS / "test_forecasts_2026.csv"
    if not f.exists():
        return "Backtest results not found — run notebook 2 first."
    p = pd.read_csv(f, index_col=0)
    p.index = pd.to_datetime(p.index, utc=True)
    loc = p.index.tz_convert(TZ)
    h = _ensure()["h"]
    temp = h["temp_f"].reindex(p.index)
    models = [c for c in ["ERCOT day-ahead", "Gradient boosting", "Chronos-2 + temperature", "Weather regression",
                          "Chronos-2 (no covariates)", "Seasonal naive"] if c in p]
    m = p["actual"].notna() & p[models].notna().all(axis=1)
    if month:
        m &= loc.month == int(month)
    m &= (temp >= min_temp_f).to_numpy() & (loc.hour >= int(hour_from)) & (loc.hour <= int(hour_to))
    q = p[m]
    if len(q) < 24:
        return "Too few test hours match those filters."
    t = pd.DataFrame({"MAPE %": {c: (q[c] - q["actual"]).abs().div(q["actual"]).mean() * 100 for c in models}}).sort_values("MAPE %")
    t.index.name = "model"
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.barh(t.index[::-1], t["MAPE %"][::-1], color=["#2166ac" if i == "ERCOT day-ahead" else "#e08214" for i in t.index[::-1]])
    ax.set_xlabel("MAPE %")
    _style(ax, f"2026 backtest ({len(q):,} hours)")
    _save_chart(fig, "backtest")
    desc = []
    if month: desc.append(f"month {month}")
    if min_temp_f > -100: desc.append(f"temperature ≥ {min_temp_f:.0f} °F")
    if hour_from or hour_to != 23: desc.append(f"hours {hour_from}–{hour_to}")
    return f"2026 day-ahead backtest ({', '.join(desc) or 'all hours'}; {len(q):,} hours):\n" + _md_table(t, "{:.2f}")


# ----------------------------------------------------------------------------- history
EARLY_CACHE = "ercot_demand_eia_2015_2018.csv.gz"   # EIA hourly demand before the saved data starts


def _clean_demand(d: pd.Series) -> pd.Series:
    """Same rule as notebook 1: drop readings at or below zero or outside 50–160% of the 7-day median."""
    d = d.where(d > 0)
    med = d.rolling("7D", min_periods=24).median()
    return d.where((d >= 0.5 * med) & (d <= 1.6 * med) | med.isna())


def _early_demand(first_saved: pd.Timestamp) -> tuple[pd.Series, str]:
    """ERCOT hourly demand from July 2015 (the start of EIA-930) to the saved data. EIA's API serves hourly data only
    from 2019, so earlier years come from EIA's public six-month files (no key needed), cached after one download."""
    cache = DATA / EARLY_CACHE
    if cache.exists():
        s = pd.read_csv(cache, index_col=0)["demand_mw"]
        s.index = pd.to_datetime(s.index, utc=True)
        if len(s) and s.index.min() <= pd.Timestamp("2015-07-02", tz="UTC"):
            return s, ""
    import io
    keep = ("Balancing Authority", "UTC Time at End of Hour", "Demand (MW)", "Demand (MW) (Adjusted)")
    parts = []
    for year, half in [(2015, "Jul_Dec"), (2016, "Jan_Jun"), (2016, "Jul_Dec"), (2017, "Jan_Jun"),
                       (2017, "Jul_Dec"), (2018, "Jan_Jun"), (2018, "Jul_Dec")]:
        url = f"https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_{year}_{half}.csv"
        try:
            r = requests.get(url, timeout=180)
            r.raise_for_status()
            df = pd.read_csv(io.BytesIO(r.content), usecols=lambda c: c in keep, thousands=",", low_memory=False)
        except Exception as e:
            return pd.Series(dtype=float), f"could not download EIA's {year} {half.replace('_', '–')} file ({str(e)[:60]})"
        df = df[df["Balancing Authority"] == BA]
        col = "Demand (MW) (Adjusted)" if df.get("Demand (MW) (Adjusted)", pd.Series(dtype=float)).notna().any() else "Demand (MW)"
        # labelled by the end of the hour, like EIA's API data (ERCOT's 2018 peak then falls at 17:00, as ERCOT reports)
        t = pd.to_datetime(df["UTC Time at End of Hour"], format="%m/%d/%Y %I:%M:%S %p", utc=True)
        parts.append(pd.Series(pd.to_numeric(df[col], errors="coerce").to_numpy(), index=t, name="demand_mw"))
    s = pd.concat(parts)
    s = s[~s.index.duplicated()].sort_index()
    s = s[s.index < first_saved]
    try:
        s.to_frame().to_csv(cache)
    except OSError:
        pass
    return s, ""


def demand_history(start_year: int = 2015, end_year: int = 0) -> str:
    """ERCOT electricity use by year: total TWh, average and peak GW, and growth over the year before."""
    S = _ensure(); h, now = S["h"], S["now"]
    now_year = pd.Timestamp(now).tz_convert(TZ).year
    end_year = now_year if not end_year or int(end_year) > now_year else int(end_year)
    start_year = int(min(max(int(start_year or 2015), 2015), end_year))
    saved = h["demand_mw"].loc[:now].dropna()
    notes = []
    d = saved
    if start_year < saved.index.min().tz_convert(TZ).year or start_year <= 2018:
        early, why = _early_demand(saved.index.min())
        if why:
            notes.append(why)
        if len(early):
            d = pd.concat([early[early.index < saved.index.min()], saved]).sort_index()
    d = _clean_demand(d.astype(float)).dropna()
    loc_year = d.index.tz_convert(TZ).year
    d = d[(loc_year >= start_year) & (loc_year <= end_year)]
    if d.empty:
        return "No demand data for those years. " + "; ".join(notes)
    years = d.index.tz_convert(TZ).year
    rows = {}
    for y, s in d.groupby(years):
        hours_in_year = (pd.Timestamp(f"{y + 1}-01-01", tz=TZ) - pd.Timestamp(f"{y}-01-01", tz=TZ)) / pd.Timedelta(hours=1)
        coverage = len(s) / hours_in_year
        peak_t = s.idxmax().tz_convert(TZ)
        first, last = s.index.min().tz_convert(TZ), s.index.max().tz_convert(TZ)
        rows[y] = {"total TWh": s.sum() / 1e6, "average GW": s.mean() / 1000, "peak GW": s.max() / 1000,
                   "peak date": f"{peak_t:%b %d} {peak_t:%H:%M}", "coverage": coverage,
                   "period": "" if coverage >= 0.97 else f"{first:%b %d}–{last:%b %d}"}
    t = pd.DataFrame.from_dict(rows, orient="index")
    t = t[t["coverage"] >= 0.05]   # drop slivers, such as the first hours of a year before the data start
    # growth on average hourly demand, so missing hours and leap years do not distort it;
    # only between years that each cover at least 90% of their hours
    full = t["coverage"] >= 0.9
    prev = t["average GW"].shift(1)
    t["growth vs prior year %"] = np.where(full & full.shift(1, fill_value=False), (t["average GW"] / prev - 1) * 100, np.nan)
    show = pd.DataFrame({
        "total TWh": [f"{v:,.1f}" + (" (partial)" if p else "") for v, p in zip(t["total TWh"], t["period"])],
        "average GW": t["average GW"].round(1), "peak GW": t["peak GW"].round(1), "peak (CT)": t["peak date"],
        "growth vs prior year %": t["growth vs prior year %"].round(1),
        "data covers": [p or "full year" for p in t["period"]]}, index=t.index)
    show.index.name = "year"

    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ["#2166ac" if c >= 0.9 else "#9ecae1" for c in t["coverage"]]
    ax.bar(t.index.astype(str), t["average GW"], color=colors)
    for x, (v, g) in enumerate(zip(t["average GW"], t["growth vs prior year %"])):
        ax.text(x, v + 0.4, f"{v:.1f}" + ("" if np.isnan(g) else f"\n{g:+.1f}%"), ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("average demand, GW"); ax.set_ylim(0, t["average GW"].max() * 1.2)
    _style(ax, "ERCOT average demand by year (light bars = partial year)")
    _save_chart(fig, "demand_history")

    g = t["growth vs prior year %"].dropna()
    lines = [f"ERCOT electricity use by year, {t.index.min()}–{t.index.max()} (Texas time; EIA hourly demand"
             + (", years before 2019 downloaded from EIA" if t.index.min() < 2019 else "") + ")."]
    if len(g):
        full_years = t[t["coverage"] >= 0.97]
        if len(full_years) >= 2:
            y0, y1 = full_years.index.min(), full_years.index.max()
            cagr = ((full_years.loc[y1, "average GW"] / full_years.loc[y0, "average GW"]) ** (1 / (y1 - y0)) - 1) * 100
            lines.append(f"Average demand grew {cagr:.1f}% a year from {y0} to {y1} "
                         f"({full_years.loc[y0, 'average GW']:.1f} → {full_years.loc[y1, 'average GW']:.1f} GW).")
    lines.append(_md_table(show))
    lines.append("Growth compares average hourly demand, so missing hours and leap years don't distort it; it is left "
                 "blank when either year has less than 90% of its hours (EIA's ERCOT data start in July 2015, and the "
                 "latest year runs only to the latest data). Totals marked partial cover only part of the year.")
    if notes:
        lines.append("Note: " + "; ".join(notes) + ".")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- weather zones
ZONE_SHARE_DAYS = 28
ZONE_COLORS = {"Coast": "#2166ac", "North Central": "#b2182b", "South Central": "#e08214", "Southern": "#1b7837",
               "Far West": "#8c510a", "West": "#762a83", "North": "#4d4d4d", "East": "#35978f"}


def _fetch_zone_load(start_utc, end_utc) -> pd.DataFrame:
    """Hourly load (MW) of ERCOT's eight weather zones from EIA-930 (route region-sub-ba-data), UTC index."""
    key = _eia_key()
    if not key:
        raise RuntimeError("no EIA key")
    rows, offset = [], 0
    while True:
        params = [("api_key", key), ("frequency", "hourly"), ("data[0]", "value"), ("facets[parent][]", BA),
                  ("start", pd.Timestamp(start_utc).strftime("%Y-%m-%dT%H")),
                  ("end", pd.Timestamp(end_utc).strftime("%Y-%m-%dT%H")),
                  ("sort[0][column]", "period"), ("sort[0][direction]", "asc"),
                  ("sort[1][column]", "subba"), ("sort[1][direction]", "asc"), ("offset", offset), ("length", 5000)]
        resp = _get_json("https://api.eia.gov/v2/electricity/rto/region-sub-ba-data/data/", params)["response"]
        rows += resp.get("data", [])
        offset += 5000
        if not resp.get("data") or offset >= int(resp.get("total", 0)):
            break
    if not rows:
        raise RuntimeError("EIA returned no weather-zone data")
    df = pd.DataFrame(rows)
    df["t"] = pd.to_datetime(df["period"], format="%Y-%m-%dT%H", utc=True)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["zone"] = df["subba"].map(tzones.EIA_SUBBA)
    return df.dropna(subset=["zone"]).pivot_table(index="t", columns="zone", values="value", aggfunc="sum")


def _zone_shares() -> dict:
    """Each zone's share of ERCOT load by local hour and weekday/weekend over the last 28 days (EIA weather-zone
    data); without live data, each zone's share of the previous year's load (saved by notebook 2)."""
    S = _ensure()
    now = S["now"]
    cached = S.get("zone_shares")
    if cached and cached["now"] == now:
        return cached
    try:
        load = _fetch_zone_load(now - pd.Timedelta(days=ZONE_SHARE_DAYS), now).reindex(columns=tzones.ZONES)
        full = load.dropna()
        full = full[(full > 0).all(axis=1)]
        if len(full) < 24 * 7:
            raise RuntimeError(f"only {len(full)} complete hours of zone data")
        share = full.div(full.sum(axis=1), axis=0)
        loc = share.index.tz_convert(TZ)
        by_hour = share.groupby([np.asarray(loc.dayofweek >= 5), np.asarray(loc.hour)]).mean()
        first, last = full.index.min().tz_convert(TZ), full.index.max().tz_convert(TZ)
        out = {"now": now, "by_hour": by_hour, "recent": load,
               "source": f"EIA weather-zone data, {first:%b %d}–{last:%b %d %H:00} CT, by hour and weekday/weekend"}
    except Exception as e:
        _, by_year = _zone_weights()
        year = pd.Timestamp(now).tz_convert(TZ).year
        use = year if year in by_year else max(by_year)
        out = {"now": now, "flat": by_year[use], "recent": None,
               "source": f"each zone's share of ERCOT load in {use - 1}, the same every hour; "
                         f"live zone data unavailable: {str(e)[:80]}"}
    S["zone_shares"] = out
    return out


def _share_series(index_utc, shares: dict, zone: str) -> np.ndarray:
    if "by_hour" in shares:
        loc = index_utc.tz_convert(TZ)
        keys = pd.MultiIndex.from_arrays([np.asarray(loc.dayofweek >= 5), np.asarray(loc.hour)])
        col = shares["by_hour"][zone]
        s = col.reindex(keys).to_numpy(dtype=float)
        return np.where(np.isnan(s), float(col.mean()), s)
    return np.full(len(index_utc), float(shares["flat"][zone]))


def _place_text(r: dict) -> str:
    zone = r.get("zone")
    if r["kind"] == "zone":
        return (f"ERCOT's {zone} weather zone ({tzones.ZONE_AREA[zone]}; counties include "
                f"{', '.join(tzones.counties_in(zone, 6))}).")
    where = f"{r['name']} is in {r['county']} County" if r["kind"] == "city" else f"{r['county']} County"
    text = f"{where}, which is in ERCOT's {zone} weather zone ({tzones.ZONE_AREA[zone]})." if r["kind"] == "city" \
        else f"{where} is in ERCOT's {zone} weather zone ({tzones.ZONE_AREA[zone]})."
    if r.get("matched_from"):
        text = f"(Read '{r['matched_from']}' as {r['name']}.) " + text
    if r.get("border"):
        text += (" It sits on a zone edge or is only partly on the ERCOT grid, so some of it may belong to a "
                 "neighbouring zone or another grid.")
    return text + (" The forecast below is for the whole zone: there is no public hourly data for single counties.")


def zone_forecast(place: str = "all", days_ahead: int = 1) -> str:
    """Demand forecast for an ERCOT weather zone, found from a zone, county or city name ('all' = every zone):
    GridWatch's Texas forecast times the zone's recent share of ERCOT load at that hour."""
    r = tzones.resolve(place)
    if r["kind"] == "unknown":
        return (f"I couldn't match '{place}' to an ERCOT weather zone, a Texas county or a larger Texas city. "
                f"Zones: {', '.join(tzones.ZONES)}. Try a county name such as 'Travis County', or 'all'.")
    if r["kind"] != "all" and r["zone"] is None:
        name = r["name"] if r["kind"] == "city" else f"{r['county']} County"
        extra = f" ({r['county']} County)" if r["kind"] == "city" else ""
        part = " Parts of it may still be on the ERCOT grid." if r.get("border") else ""
        return (f"{name}{extra} is served by {r['outside']}, so GridWatch has no forecast for it: GridWatch only "
                f"covers the ERCOT grid.{part}")
    days_ahead = int(max(1, min(days_ahead, 7)))
    S = _ensure()
    now = S["now"]
    start = now + pd.Timedelta(hours=1)
    end = (_now_local().normalize() + pd.Timedelta(days=days_ahead + 1) - pd.Timedelta(hours=1)).tz_convert("UTC")
    fc = forecast_frame(start, end)
    fc = fc[fc["temp_f"].notna()]
    shares = _zone_shares()
    method = (f"Method: GridWatch's Texas forecast × the zone's share of ERCOT load at that hour ({shares['source']}). "
              "This is an estimate: GridWatch has no separate model for each zone, and the 80% range only carries "
              "the statewide forecast's uncertainty, so the zone's true range is wider. County-to-zone matches are "
              "approximate: ERCOT assigns customers to zones by ZIP code.")
    head = f"Forecast made with data up to {_now_local():%a %b %d %H:%M} CT ({S['status']})."

    if r["kind"] == "all":
        rows, fig = {}, None
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for z in tzones.ZONES:
            sh = _share_series(fc.index, shares, z)
            p50 = fc["p50"].to_numpy() * sh
            i = int(np.argmax(p50))
            rows[z] = {"peak GW": p50[i] / 1000, "peak time": f"{fc['local_time'].iloc[i]:%a %H:00}",
                       "average GW": p50.mean() / 1000, "share of Texas %": sh.mean() * 100,
                       "main cities": tzones.ZONE_AREA[z]}
            ax.plot(fc["local_time"], p50 / 1000, lw=1.8, color=ZONE_COLORS[z], label=z)
        ax.set_ylabel("GW"); ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
        _style(ax, f"Estimated demand by ERCOT weather zone, next {days_ahead} day(s)", timeaxis=True)
        _save_chart(fig, "zones")
        t = pd.DataFrame.from_dict(rows, orient="index").sort_values("peak GW", ascending=False)
        t.index.name = "weather zone"
        return (f"{head}\nEstimated demand in each of ERCOT's eight weather zones over the next {days_ahead} day(s):\n"
                + _md_table(t) + "\n" + method + extreme_weather_note(fc) + "\nChart saved.")

    zone = r["zone"]
    sh = _share_series(fc.index, shares, zone)
    z = pd.DataFrame({"p10": fc["p10"] * sh, "p50": fc["p50"] * sh, "p90": fc["p90"] * sh, "share": sh,
                      "local_time": fc["local_time"], "temp_f": fc["temp_f"]}, index=fc.index)
    fig, ax = plt.subplots(figsize=(10, 4))
    recent = shares.get("recent")
    if recent is not None and zone in recent:
        past = recent[zone].loc[now - pd.Timedelta(days=2): now].dropna()
        if len(past):
            ax.plot(past.index.tz_convert(TZ).tz_localize(None), past / 1000, color="black", lw=2,
                    label="Actual zone load (last 48 h)")
    ax.plot(z["local_time"], z["p50"] / 1000, color=ZONE_COLORS[zone], lw=2, label=f"{zone} estimate")
    ax.fill_between(z["local_time"], z["p10"] / 1000, z["p90"] / 1000, color=ZONE_COLORS[zone], alpha=0.2,
                    label="80% range (statewide uncertainty only)")
    ax.set_ylabel("GW"); ax.legend(frameon=False, fontsize=8)
    _style(ax, f"{zone} weather zone demand estimate, next {days_ahead} day(s)", timeaxis=True)
    _save_chart(fig, f"zone_{zone.replace(' ', '_').lower()}")
    daily = z.groupby(z["local_time"].dt.date).agg(
        peak_GW=("p50", lambda x: x.max() / 1000),
        peak_hour=("p50", lambda x: z.loc[x.idxmax(), "local_time"].hour),
        low_GW=("p50", lambda x: x.min() / 1000),
        peak_range_GW=("p90", lambda x: x.max() / 1000),
        share_of_Texas_pct=("share", lambda x: x.mean() * 100))
    daily.index.name = "date"
    daily["peak_hour"] = daily["peak_hour"].astype(int).map(lambda x: f"{x:02d}:00")
    return (f"{head}\n{_place_text(r)}\n" + _md_table(daily)
            + "\n(peak_range_GW = upper end of the 80% range; share_of_Texas_pct = the zone's average share of ERCOT "
              "load over the day.)\n" + method + extreme_weather_note(fc) + "\nChart saved.")

