"""
GridWatch — an AI agent for the Texas power grid (CSCI E-116 final project).

Two tabs:
  * Ask GridWatch: a smolagents CodeAgent that answers questions by calling the forecasting tools below.
  * Dashboard: the same tools behind buttons and sliders (works without any LLM key).

Environment variables:
  OPENAI_API_KEY    OpenAI API key for the agent's language model (used first if set).
  GRIDWATCH_OPENAI_MODEL  OpenAI model id (default gpt-6.1-terra).
  HF_TOKEN          alternative: Hugging Face token (Inference Providers, paid credits).
  GRIDWATCH_LLM     Hugging Face model id (default Qwen/Qwen2.5-Coder-32B-Instruct).
  EIA_API_KEY       optional; otherwise read from eia_api_key.txt in this folder.
  GRIDWATCH_MODE    "live" (default) or "replay".   GRIDWATCH_AS_OF  e.g. "2026-07-21 10:00" for replay.

Any of these can also go in a file named .env next to this file (KEY=value, one per line); see .env.example.
Run locally with:  python app.py   (opens http://127.0.0.1:7860)
"""
import os


def _load_dotenv(path):
    """Read KEY=value lines from a local .env file into the environment (existing variables win)."""
    try:
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key, value = key.strip(), value.strip().strip('"').strip("'")
                if key and value and key not in os.environ:
                    os.environ[key] = value
    except FileNotFoundError:
        pass


_load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

import gradio as gr
import grid_tools as gt

try:
    from smolagents import CodeAgent, tool, InferenceClientModel, OpenAIServerModel
    HAVE_SMOLAGENTS = True
except Exception:  # pragma: no cover
    HAVE_SMOLAGENTS = False

gt.load(mode=os.environ.get("GRIDWATCH_MODE", "live"), as_of=os.environ.get("GRIDWATCH_AS_OF") or None)

# ---------------------------------------------------------------- agent tools (thin wrappers with docstrings)
if HAVE_SMOLAGENTS:
    @tool
    def grid_status() -> str:
        """Report the data mode (live or replay), the latest Texas (ERCOT) demand reading and the record peak so far.
        Call this first when the user asks what is happening on the grid right now."""
        return gt.status()

    @tool
    def ercot_forecast(days_ahead: int, hour_from: int = 0, hour_to: int = 23) -> str:
        """ERCOT's own official day-ahead demand forecast for the rest of today and the next days, checked live
        with EIA on every call. Call this FIRST for any question about expected future demand. It reports the
        daily peak and low of ERCOT's forecast, hour-by-hour values for a chosen window, and flags every requested
        hour ERCOT has not published yet (NOT AVAILABLE or MISSING). ERCOT's published forecast often does not
        reach past tomorrow; for the missing hours, call forecast_demand.

        Args:
            days_ahead: days ahead, from 1 to 7 (1 = rest of today and tomorrow).
            hour_from: first Texas local hour (0-23) to include; 0 for whole days.
            hour_to: last Texas local hour (0-23) to include; 23 for whole days. If it is smaller than hour_from, the window runs past midnight.
        """
        return gt.ercot_forecast(days_ahead, hour_from, hour_to)

    @tool
    def forecast_demand(days_ahead: int, hour_from: int = -1, hour_to: int = -1) -> str:
        """GridWatch's own demand forecast: a gradient-boosting model run on the weather forecast and recent
        demand, so it does not need ERCOT's forecast. Use it for hours that ercot_forecast reports as not
        published, or when the user asks for GridWatch's forecast or its 80% range. Covers the rest of today and
        the next days. Always returns a table of daily peak, peak hour, low and max temperature, and saves a chart.
        For particular hours ("at 3 pm tomorrow", "between 6 and 9 pm"), set hour_from and hour_to: the answer then
        also lists every forecast hour in that window, on each day, with GridWatch's forecast, its 80% range,
        ERCOT's day-ahead forecast where published, and the temperature.

        Args:
            days_ahead: days ahead to forecast, from 1 to 7 (1 = rest of today and tomorrow).
            hour_from: first Texas local hour (0-23) to list hour by hour; -1 for the daily table only.
            hour_to: last Texas local hour (0-23) to list; -1 means the same as hour_from. If it is smaller than hour_from, the window runs past midnight.
        """
        return gt.forecast_demand(days_ahead, hour_from, hour_to)

    @tool
    def beat_the_operator(days: int) -> str:
        """Compare GridWatch's day-ahead forecasts with ERCOT's official day-ahead forecast over recent days,
        scored against actual demand (MAPE). Saves a chart.

        Args:
            days: how many recent complete days to compare, from 1 to 60.
        """
        return gt.beat_the_operator(days)

    @tool
    def heatwave_scenario(degrees_f: float, days_ahead: int) -> str:
        """What-if analysis: re-forecast demand with temperatures shifted by a number of degrees Fahrenheit
        (positive = hotter), and report how much the daily peaks change and whether a record would be set.

        Args:
            degrees_f: temperature shift in °F, between -20 and 20.
            days_ahead: number of days to analyze, from 1 to 7.
        """
        return gt.heatwave_scenario(degrees_f, days_ahead)

    @tool
    def peak_risk(threshold_gw: float, days_ahead: int) -> str:
        """Probability that each upcoming day's peak demand exceeds a threshold. Use threshold_gw = 0 to test
        against the record so far (highest demand since 2019 up to now).

        Args:
            threshold_gw: demand threshold in gigawatts, or 0 for the record peak.
            days_ahead: number of days to check, from 1 to 7.
        """
        return gt.peak_risk(threshold_gw, days_ahead)

    @tool
    def generation_mix(hours: int) -> str:
        """Show what is powering Texas: share of generation by fuel (gas, wind, solar, coal, nuclear, batteries)
        over the last N hours and in the latest hour. Saves a chart.

        Args:
            hours: look-back window in hours, from 1 to 336.
        """
        return gt.generation_mix(hours)

    @tool
    def best_time_to_charge(hours_needed: int, within_hours: int) -> str:
        """Find the cleanest window to charge an electric vehicle or run flexible load: the block of hours
        when forecast wind + solar cover the largest share of demand.

        Args:
            hours_needed: length of the charging window in hours, from 1 to 12.
            within_hours: how far ahead to search, from hours_needed to 72.
        """
        return gt.best_time_to_charge(hours_needed, within_hours)

    @tool
    def backtest(month: int, min_temp_f: float, hour_from: int, hour_to: int) -> str:
        """Accuracy of every model (ERCOT, gradient boosting, Chronos-2, regression, seasonal naive) on the 2026
        out-of-sample test, optionally filtered. Use 0 / -100 / 0 / 23 for no filtering.

        Args:
            month: month number 1-12, or 0 for all months.
            min_temp_f: only hours at or above this temperature in °F (-100 for no filter).
            hour_from: first local hour to include, 0-23.
            hour_to: last local hour to include, 0-23.
        """
        return gt.backtest(month, min_temp_f, hour_from, hour_to)

    @tool
    def demand_history(start_year: int, end_year: int) -> str:
        """Past ERCOT electricity use by year: total use (TWh), average and peak demand (GW), the date of each
        year's peak, and growth over the previous year, with a chart. Use it for any question about historical
        demand, annual usage or load growth. Data: EIA hourly demand from July 2015 (when EIA's ERCOT data
        start) to the latest hour.

        Args:
            start_year: first year, 2015 or later.
            end_year: last year, or 0 for the current year.
        """
        return gt.demand_history(start_year, end_year)

    @tool
    def zone_forecast(place: str, days_ahead: int) -> str:
        """Demand forecast for one of ERCOT's eight weather zones (Coast, East, Far West, North, North Central,
        South Central, Southern, West), or for all of them. Accepts a zone, a Texas county (e.g. 'Travis County')
        or a larger Texas city (e.g. 'Lubbock'): it says which weather zone the county is in, or that it is
        outside ERCOT. The zone forecast is an estimate: GridWatch's Texas forecast times the zone's recent share
        of ERCOT load at each hour. Use it for any question about a region, county or city.

        Args:
            place: a weather zone, Texas county or city, or 'all' for every zone.
            days_ahead: days to forecast, 1-7.
        """
        return gt.zone_forecast(place, days_ahead)

    AGENT_TOOLS = [grid_status, ercot_forecast, forecast_demand, beat_the_operator, heatwave_scenario, peak_risk,
                   generation_mix, best_time_to_charge, backtest, demand_history, zone_forecast]

INSTRUCTIONS = (
    "You are GridWatch, an assistant for the Texas (ERCOT) electricity grid. Always answer by calling the tools; "
    "never invent numbers. Use at most 3 tool calls per question. Work in two steps: first call the tools and "
    "print() their output; then, after reading it, call final_answer with your own words. Never pass a tool's "
    "output straight to final_answer. For any question about expected future demand, first call ercot_forecast "
    "(ERCOT's official forecast, the most accurate: 1.71% average error in 2026). If it reports hours as NOT "
    "AVAILABLE or MISSING, then call forecast_demand with the same days and hours, and say clearly which numbers "
    "are ERCOT's and which are GridWatch's own forecast. If the user asks for GridWatch's forecast or its range, "
    "call forecast_demand directly. For particular hours, pass hour_from and hour_to (Texas local time) and quote "
    "the hourly rows, not the daily peak. For past demand, annual usage or growth by year, call demand_history. For a region, county or city of Texas, call zone_forecast; say which weather zone the place is in, that the numbers are for the whole zone, and that they are an estimate (Texas forecast times the zone's share of load). If a tool's output contains an EXTREME WEATHER WARNING or CAUTION, "
    "always tell the user in plain words that the temperatures are beyond (or at the edge of) what GridWatch was "
    "trained on and that its forecast is probably too low there. "
    "The final answer is a short string: start with a direct one-sentence answer "
    "to the question (yes or no when it is a yes/no question), then 2-4 sentences that quote the key numbers with "
    "units and dates, mention uncertainty (the 80% range or probabilities) for forecasts, and say when a chart was "
    "produced."
)


INSTR_IN_AGENT = False


if HAVE_SMOLAGENTS:
    class GridOpenAIModel(OpenAIServerModel):
        """OpenAI model that also works with models that refuse the `stop` parameter:
        on that error it retries without it and cuts the reply at the first stop sequence itself."""
        _no_stop = False

        def generate(self, messages, stop_sequences=None, **kwargs):
            if stop_sequences and not self._no_stop:
                try:
                    return super().generate(messages, stop_sequences=stop_sequences, **kwargs)
                except Exception as e:
                    if "stop" not in str(e).lower():
                        raise
                    type(self)._no_stop = True
            msg = super().generate(messages, stop_sequences=None, **kwargs)
            text = getattr(msg, "content", None)
            if stop_sequences and isinstance(text, str):
                cuts = [i for i in (text.find(s) for s in stop_sequences) if i >= 0]
                if cuts:
                    msg.content = text[:min(cuts)]
            return msg


def make_model():
    """The agent's language model: OpenAI if OPENAI_API_KEY is set, else Hugging Face if HF_TOKEN is set."""
    if not HAVE_SMOLAGENTS:
        return None
    if os.environ.get("OPENAI_API_KEY"):
        return GridOpenAIModel(model_id=os.environ.get("GRIDWATCH_OPENAI_MODEL", "gpt-6.1-terra"),
                               api_key=os.environ["OPENAI_API_KEY"])
    if os.environ.get("HF_TOKEN"):
        return InferenceClientModel(model_id=os.environ.get("GRIDWATCH_LLM", "Qwen/Qwen2.5-Coder-32B-Instruct"),
                                    token=os.environ["HF_TOKEN"])
    return None


def build_agent():
    model = make_model()
    if model is None:
        return None
    global INSTR_IN_AGENT
    try:
        agent = CodeAgent(tools=AGENT_TOOLS, model=model, max_steps=6, instructions=INSTRUCTIONS)
        INSTR_IN_AGENT = True
    except TypeError:  # older smolagents without `instructions`
        agent = CodeAgent(tools=AGENT_TOOLS, model=model, max_steps=6)
    return agent


AGENT = build_agent()


def _clip(text, n=2500):
    text = str(text or "").strip()
    return text if len(text) <= n else text[:n] + f"\n... ({len(text) - n:,} more characters)"


def _thought(model_output):
    """The agent's own notes before its code (smolagents CodeAgent writes 'Thought: ...' then a code block)."""
    text = str(model_output or "")
    cut = [i for i in (text.find(m) for m in ("<code>", "```", "Code:")) if i >= 0]
    text = text[:min(cut)] if cut else text
    return text.replace("Thought:", "").strip()


def agent_trace():
    """Step-by-step record of the agent's latest question: its notes, the code it ran and what the tools returned."""
    if AGENT is None:
        return "The chat agent is off (no OPENAI_API_KEY)."
    steps = list(getattr(AGENT.memory, "steps", []))
    starts = [i for i, st in enumerate(steps) if type(st).__name__ == "TaskStep"]
    if not starts:
        return "Ask a question on the **Ask GridWatch** tab; the agent's steps for it will appear here."
    task = getattr(steps[starts[-1]], "task", "") or ""
    task = task.split("User question:")[-1].strip()
    out = [f"**Question:** {task}",
           "_What the agent wrote before each action, the code it ran and what the tools returned. "
           "Any hidden reasoning inside the language model itself is not shown._"]
    total_s, tok_in, tok_out, n = 0.0, 0, 0, 0
    for st in steps[starts[-1] + 1:]:
        if type(st).__name__ != "ActionStep":
            continue
        n += 1
        timing = getattr(st, "timing", None)
        dur = getattr(timing, "duration", None) if timing is not None else None
        usage = getattr(st, "token_usage", None)
        ti, to = (getattr(usage, "input_tokens", 0) or 0), (getattr(usage, "output_tokens", 0) or 0)
        total_s += dur or 0; tok_in += ti; tok_out += to
        head = f"### Step {n}"
        if dur:
            head += f" · {dur:.1f} s"
        if ti or to:
            head += f" · {ti:,} tokens in / {to:,} out"
        block = [head]
        thought = _thought(getattr(st, "model_output", ""))
        if thought:
            block.append("**Thinking**\n\n" + thought)
        code = (getattr(st, "code_action", None) or "").strip()
        if code:
            block.append("**Code it ran**\n```python\n" + code + "\n```")
        obs = getattr(st, "observations", None)
        if obs:
            block.append("**What the tools returned**\n```text\n" + _clip(obs) + "\n```")
        err = getattr(st, "error", None)
        if err:
            block.append("**Error (the agent sees this and tries again)**\n```text\n" + _clip(err, 800) + "\n```")
        if getattr(st, "is_final_answer", False):
            block.append("_This step gave the final answer._")
        out.append("\n\n".join(block))
    head = out[:2]
    if n:
        head.insert(1, f"**{n} steps**, {total_s:.1f} s" + (f", {tok_in:,} tokens in / {tok_out:,} out" if tok_in else ""))
    return "\n\n".join(head) + "\n\n---\n\n" + "\n\n---\n\n".join(out[2:])


def ask(message, history):
    history = history or []
    if AGENT is None:
        reply = ("The chat agent needs a language-model key (set OPENAI_API_KEY). The Dashboard tab works without it.")
        return history + [{"role": "user", "content": message}, {"role": "assistant", "content": reply}], [], ""
    gt.LAST_CHARTS.clear()
    first = not history
    task = message if (INSTR_IN_AGENT or not first) else INSTRUCTIONS + "\n\nUser question: " + message
    try:
        answer = AGENT.run(task, reset=first)          # keeps memory within a conversation
    except Exception as e:
        answer = f"Sorry, the agent hit an error: {e}"
    history = history + [{"role": "user", "content": message}, {"role": "assistant", "content": str(answer)}]
    return history, _charts_update(list(gt.LAST_CHARTS)), agent_trace()


def run_tool(fn, *args):
    gt.LAST_CHARTS.clear()
    try:
        text = fn(*args)
    except Exception as e:
        text = f"Error: {e}"
    return text, (gt.LAST_CHARTS[-1] if gt.LAST_CHARTS else None)


def reload_data(mode, as_of):
    gt.STATE.clear()
    gt.load(mode="replay" if mode.startswith("Replay") else "live", as_of=as_of if mode.startswith("Replay") else None)
    if AGENT is not None:
        AGENT.memory.reset() if hasattr(AGENT.memory, "reset") else None
    return gt.status()


def _charts_update(charts):
    """Show the answer's charts in preview mode: one large chart, thumbnails below."""
    try:
        return gr.Gallery(value=charts, preview=True, selected_index=0 if charts else None)
    except TypeError:
        return charts


def _gallery(**kw):
    try:
        return gr.Gallery(object_fit="contain", **kw)   # show whole charts, not cropped
    except TypeError:
        return gr.Gallery(**kw)


def _chatbot(**kw):
    try:
        return gr.Chatbot(type="messages", **kw)
    except TypeError:          # newer Gradio: messages format is the default
        return gr.Chatbot(**kw)


with gr.Blocks(title="GridWatch — Texas grid AI") as demo:
    gr.Markdown("# ⚡ GridWatch\n**AI forecasting for the Texas power grid (ERCOT).** "
                "Ask a question, or use the dashboard. Forecasts come from a gradient-boosting model trained on "
                "2019–2025 hourly data; the agent picks the tools and explains the results.")
    status_md = gr.Markdown(gt.status())
    with gr.Tab("Ask GridWatch"):
        if AGENT is None:
            gr.Markdown("⚠️ Chat agent disabled: set **OPENAI_API_KEY** to enable it. The Dashboard tab still works.")
        chat = _chatbot(height=560, label="GridWatch agent")
        box = gr.Textbox(placeholder="e.g. Will Texas set a demand record this week?", label="Your question")
        gallery = _gallery(label="Charts from this answer", height=520, columns=1)
        gr.Markdown("_See the **Agent steps** tab for how the agent reached its answer._")

    with gr.Tab("Agent steps"):
        steps_md = gr.Markdown("Ask a question on the **Ask GridWatch** tab; the agent's steps for it will appear here.")
    box.submit(ask, [box, chat], [chat, gallery, steps_md]).then(lambda: "", None, box)

    with gr.Tab("Dashboard"):
        with gr.Row():
            mode = gr.Radio(["Live data", "Replay a past moment"], value="Live data", label="Data")
            as_of = gr.Textbox(value="2026-07-21 10:00", label="Replay 'now' (Texas time)")
            reload_btn = gr.Button("Reload data")
        reload_btn.click(reload_data, [mode, as_of], status_md)
        with gr.Row():
            with gr.Column(scale=1):
                with gr.Accordion("Forecast", open=True):
                    d1 = gr.Slider(1, 7, value=2, step=1, label="Days ahead"); b1 = gr.Button("Forecast demand")
                with gr.Accordion("Beat the operator", open=False):
                    d2 = gr.Slider(1, 60, value=7, step=1, label="Recent days"); b2 = gr.Button("Compare with ERCOT")
                with gr.Accordion("Heat-wave scenario", open=False):
                    dt = gr.Slider(-15, 15, value=5, step=1, label="Temperature shift (°F)")
                    d3 = gr.Slider(1, 7, value=2, step=1, label="Days ahead"); b3 = gr.Button("Run scenario")
                with gr.Accordion("Peak risk", open=False):
                    th = gr.Number(value=0, label="Threshold GW (0 = record)")
                    d4 = gr.Slider(1, 7, value=3, step=1, label="Days ahead"); b4 = gr.Button("Estimate risk")
                with gr.Accordion("Generation mix", open=False):
                    hh = gr.Slider(1, 336, value=24, step=1, label="Hours back"); b5 = gr.Button("Show mix")
                with gr.Accordion("Best time to charge", open=False):
                    hn = gr.Slider(1, 12, value=4, step=1, label="Hours needed")
                    hw = gr.Slider(4, 72, value=24, step=1, label="Search window (h)"); b6 = gr.Button("Find window")
                with gr.Accordion("Backtest (2026)", open=False):
                    mo = gr.Slider(0, 12, value=0, step=1, label="Month (0 = all)")
                    mt = gr.Slider(-100, 105, value=-100, step=1, label="Min temperature °F (-100 = all)")
                    hf = gr.Slider(0, 23, value=0, step=1, label="From hour"); ht = gr.Slider(0, 23, value=23, step=1, label="To hour")
                    b7 = gr.Button("Score models")
                with gr.Accordion("Weather zone or county", open=False):
                    zp = gr.Textbox(value="all", label="Zone, county or city (all = every zone)")
                    d8 = gr.Slider(1, 7, value=1, step=1, label="Days ahead"); b8 = gr.Button("Forecast zone")
            with gr.Column(scale=2):
                out_md = gr.Markdown()
                out_img = gr.Image(label="Chart", type="filepath")
        b1.click(lambda d: run_tool(gt.forecast_demand, d), d1, [out_md, out_img])
        b2.click(lambda d: run_tool(gt.beat_the_operator, d), d2, [out_md, out_img])
        b3.click(lambda t, d: run_tool(gt.heatwave_scenario, t, d), [dt, d3], [out_md, out_img])
        b4.click(lambda t, d: run_tool(gt.peak_risk, t, d), [th, d4], [out_md, out_img])
        b5.click(lambda x: run_tool(gt.generation_mix, x), hh, [out_md, out_img])
        b6.click(lambda a, b: run_tool(gt.best_time_to_charge, a, b), [hn, hw], [out_md, out_img])
        b7.click(lambda a, b, c, d: run_tool(gt.backtest, a, b, c, d), [mo, mt, hf, ht], [out_md, out_img])
        b8.click(lambda p, d: run_tool(gt.zone_forecast, p, d), [zp, d8], [out_md, out_img])

    with gr.Tab("About"):
        gr.Markdown(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ABOUT.md"), encoding="utf-8").read()
                    if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ABOUT.md")) else "")

if __name__ == "__main__":
    # Runs on this computer only (http://127.0.0.1:7860) and opens it in the browser.
    demo.launch(server_name="127.0.0.1", inbrowser=True)
