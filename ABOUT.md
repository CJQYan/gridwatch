## About GridWatch

**What it does.** GridWatch forecasts hourly electricity demand on the Texas grid (ERCOT) and answers questions about it. An AI agent (smolagents `CodeAgent`) reads your question, decides which analysis tools to call, runs them, and explains the result in plain language with charts.

**Forecasting model.** Gradient boosting (scikit-learn `HistGradientBoostingRegressor`) trained on hourly EIA demand and Open-Meteo weather, 2019–2025. Its temperature input blends ten weather points, one or two for each of ERCOT's eight weather zones, with each zone weighted by its share of ERCOT's actual load the year before. It predicts demand relative to a trailing 365-day level, so Texas's 4–5% yearly load growth carries forward. The 80% range comes from quantile models, widened with conformal calibration on held-out 2025 data.

**How good is it?** On the 2026 out-of-sample test (day-ahead forecasts made at 10:00 the day before):

| Model | MAPE |
|---|---|
| ERCOT's own day-ahead forecast | 1.71% |
| GridWatch gradient boosting | 2.17% |
| Chronos-2 zero-shot + temperature | 2.48% |
| Weather regression | 3.07% |
| Same hour last week | 7.71% |

These model scores use observed temperatures. With the weather forecasts that really existed the day before, gradient boosting (retrained on forecasts) scores 2.49% and Chronos-2 2.69%, against ERCOT's 1.71%.

**Tools the agent can use**

| Tool | What it answers |
|---|---|
| `grid_status` | What's happening now? |
| `ercot_forecast` | ERCOT's official forecast, checked live with EIA; flags hours not published yet. The agent checks this first. |
| `forecast_demand` | GridWatch's own hourly forecast with an 80% range, up to 7 days, for any hours or days (the fallback when ERCOT hasn't published) |
| `beat_the_operator` | GridWatch vs ERCOT's forecast on recent days |
| `heatwave_scenario` | What if it's X °F hotter? |
| `peak_risk` | Chance each day's peak beats a threshold or the record |
| `generation_mix` | What's powering Texas (gas, wind, solar…) |
| `best_time_to_charge` | Cleanest hours for EV charging |
| `backtest` | Model accuracy on the 2026 test, filtered by month, temperature or hour |
| `demand_history` | Electricity use by year since July 2015: total TWh, average and peak GW, growth over the year before |
| `zone_forecast` | Estimated demand for one of ERCOT's eight weather zones, or all of them. Accepts a zone, a Texas county or a city and says which zone it is in (or that it is outside ERCOT). Estimate = GridWatch's Texas forecast × the zone's share of ERCOT load at that hour over the last 28 days (EIA weather-zone data). County-to-zone matches are approximate: ERCOT assigns customers by ZIP code. |

**Data:** U.S. EIA Hourly Electric Grid Monitor (Form EIA-930) via the EIA API; Open-Meteo historical and forecast weather.

**Modes:** *Live* pulls the latest EIA hours and a 7-day weather forecast. *Replay* treats a past moment as "now", for example the run-up to the 91.1 GW record on July 22, 2026.

**Limitations:** Wind and solar output in the charging tool come from simple 30-day fits to the weather forecast. The gradient-boosting model cannot extrapolate beyond the temperatures it was trained on (about 7–104 °F load-weighted, 2019–2025), so its forecast stops rising in heat or cold beyond that range; the app shows an EXTREME WEATHER WARNING or CAUTION whenever a forecast or scenario reaches it. ERCOT's forecast was made with weather forecasts, whereas GridWatch's backtest uses observed temperatures, which flatters GridWatch slightly.

*CSCI E-116 Dynamic Modeling and Forecasting in Big Data, Harvard Extension School, Fall 2026.*
