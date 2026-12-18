# Forecasting the Texas Power Grid: Comparing Traditional Data Science Techniques, Chronos-2, and ERCOT

Final project for CSCI E-116, *Dynamic Modeling and Forecasting in Big Data* (Harvard Extension School, Fall 2026), by Charlie Yan.

The project forecasts tomorrow's hourly electricity demand on the Texas grid (ERCOT) three ways, on the same unseen year (2026) and with the same information:

- **Traditional data science techniques:** a seasonal-naive baseline, a weather regression and gradient boosting
- **Chronos-2:** Amazon's pretrained AI forecasting model, used zero-shot
- **ERCOT:** the grid operator's own published day-ahead forecast, the professional benchmark

This repository holds **GridWatch ⚡**, the app built from the project. You ask questions about the Texas grid in plain English, and an AI agent (Hugging Face smolagents with an OpenAI model) answers by calling eleven tested forecasting and analysis tools, so every number comes from a model rather than from the language model. The app runs on your own computer.

## What it does

- **Ask GridWatch:** ask questions like "Will Texas set a demand record this week?", "What will demand be from 5 to 8 pm tomorrow?" or "When should I charge my EV?"
- **ERCOT first, GridWatch as fallback:** for future demand, the agent first checks ERCOT's official forecast live from EIA, then uses GridWatch's own model for any hours ERCOT has not published yet. It labels which numbers are whose.
- **Agent steps:** shows what the agent wrote before each action, the code it ran, what the tools returned, and the time and tokens used.
- **Dashboard:** the same tools behind buttons and sliders. It needs no AI key.
- **Extreme-weather warnings:** the model cannot extrapolate beyond the temperatures it was trained on (about 7–104 °F, load-weighted), so the app warns when a forecast or scenario goes there.
- **Replay mode:** rewind to any past moment, such as the morning before the July 22, 2026 record, with no look-ahead.

## Run it on your computer

You need **Python 3.10–3.13**. The saved model needs scikit-learn 1.6.1, which has no packages for newer Python versions.

1. **Get the code:** `git clone https://github.com/CJQYan/gridwatch.git`, or use **Code → Download ZIP** and unzip it.
2. **Add your keys:** copy `.env.example` to `.env` and fill in:
   - `OPENAI_API_KEY`: for the chat agent (about 1–3 cents per question). Without it, only the Dashboard works.
   - `EIA_API_KEY`: free from [EIA Open Data](https://www.eia.gov/opendata/register.php), for live grid data. Without it, the app replays the saved data.

   `.env` is listed in `.gitignore`, so your keys are never committed.
3. **Start it:**
   - Windows: double-click `run_gridwatch.bat`.
   - macOS / Linux: run `./run_gridwatch.sh` in a terminal.

   The first start creates a virtual environment in `.venv` and installs the packages, which takes a few minutes. Later starts take a few seconds. The app opens at <http://127.0.0.1:7860> and is only reachable from your own computer.

Manual setup instead of the scripts:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python app.py
```

With Anaconda: `conda create -n gridwatch python=3.12`, `conda activate gridwatch`, `pip install -r requirements.txt`, `python app.py`.

## How it works

| Tool | What it answers |
|---|---|
| `grid_status` | What is happening on the grid right now? |
| `ercot_forecast` | ERCOT's official forecast, checked live with EIA; flags hours not yet published |
| `forecast_demand` | GridWatch's own hourly forecast with an 80% range, for whole days or a chosen hour window |
| `peak_risk` | Chance that a day's peak beats the record, or any threshold |
| `heatwave_scenario` | What if it is X °F hotter or colder than forecast? |
| `beat_the_operator` | How did GridWatch compare with ERCOT over recent days? |
| `generation_mix` | What is powering Texas (gas, wind, solar, coal, nuclear, batteries)? |
| `best_time_to_charge` | The cleanest hours to charge an EV, based on forecast wind and solar |
| `backtest` | How accurate each model was in 2026, by month, temperature or hour |
| `demand_history` | Electricity use by year since July 2015: total TWh, average and peak GW, growth over the year before |
| `zone_forecast` | Estimated demand in a weather zone, county or city (or all eight zones): the Texas forecast split by each zone's recent share of load |

**Model.** A gradient-boosting model (scikit-learn `HistGradientBoostingRegressor`) trained on 2019–2025 hourly ERCOT demand. Its inputs are a load-weighted Texas temperature (ten weather points standing in for ERCOT's eight weather zones, each zone weighted by its share of ERCOT's actual load the year before, from EIA-930 weather-zone data), sunshine, the calendar, and demand two and seven days earlier. It predicts demand relative to the trailing one-year level, so it keeps up with load growth. Its 80% ranges are calibrated with conformalized quantile regression. Each forecast uses only data available at 10:00 the day before.

**Agent.** A smolagents `CodeAgent` running OpenAI's GPT-6.1 Terra (change it with `GRIDWATCH_OPENAI_MODEL`). It writes short Python that calls the tools above, then explains the results.

## Results (2026 out-of-sample test, 345 days)

| Forecast | Error (MAPE), actual temperatures | Error (MAPE), real day-ahead weather forecasts |
|---|---|---|
| ERCOT day-ahead (benchmark) | 1.71% | 1.71% |
| Gradient boosting (this app) | 2.17% | 2.49% (retrained on forecast weather) |
| Chronos-2 + temperature (zero-shot foundation model) | 2.48% | 2.69% |
| Weather regression | 3.07% | 3.98% |
| Best blend with ERCOT | 1.49% (p < 0.001) | 1.67% (p = 0.13, not significant) |

ERCOT's own forecast stays the most accurate. Better weather information explains at most about two-fifths of its lead over GridWatch: even with perfect weather, GridWatch would still trail by 0.46 points. With real weather forecasts, gradient boosting and Chronos-2 are statistically tied (each better on about half of the days).

## Files

```
app.py                 agent, tools for the agent, Gradio interface
grid_tools.py          data loading, live EIA/Open-Meteo refresh, forecasting tools, charts
texas_zones.py         Texas counties and cities -> ERCOT weather zones (approximate; ERCOT maps by ZIP code)
ABOUT.md               the About tab
data/                  hourly ERCOT demand, forecast, generation and weather, 2019-2026
models/                trained gradient-boosting models (scikit-learn 1.6.1)
results/               2026 backtest forecasts (used by the backtest tool)
run_gridwatch.bat/.sh  one-click setup and start
.env.example           template for your API keys
```

The training notebooks (data download, model training, Chronos-2 and the backtests) are part of the course submission and are not in this repository.

## Data and credits

- Grid data: U.S. Energy Information Administration, [Hourly Electric Grid Monitor (EIA-930)](https://www.eia.gov/electricity/gridmonitor/), via the [EIA Open Data API](https://www.eia.gov/opendata/).
- Weather: [Open-Meteo](https://open-meteo.com/) historical, forecast and previous-runs APIs (CC BY 4.0).
- Agent: [smolagents](https://github.com/huggingface/smolagents); interface: [Gradio](https://www.gradio.app/).

## Limitations

- GridWatch forecasts demand, not supply. It knows nothing about plant outages, frozen equipment, hurricane damage or blackouts.
- It cannot extrapolate beyond its training temperatures; the app warns when that happens.
- EIA publishes demand data a couple of hours late, so "now" in the app is the latest published hour.
- This is a student project, not an official ERCOT or EIA product.
