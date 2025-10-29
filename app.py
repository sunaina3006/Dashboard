#!/usr/bin/env python3
import os, math
from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from dash import Dash, html, dcc, Input, Output, State, clientside_callback, no_update
from dash.exceptions import PreventUpdate

# ---------------- PATHS ----------------
BASE_DIR = os.path.dirname(__file__)
DATA_DIR  = os.path.join(BASE_DIR, "data")
VIDEO_SRC = "/assets/runner_output_single_h264.mp4"  # Dash serves ./assets automatically

FILES = {
    "frames":  "runner_frames.csv",
    "steps":   "runner_steps_single (1).csv",
    "summary": "runner_summary_single (1).csv",
    "events":  "contact_events.csv",
}

# -------------- LOAD DATA --------------
def safe_read_csv(path, **kw):
    if not os.path.exists(path):
        print(f"[load] missing: {path}", flush=True)
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, **kw)
        print(f"[load] {os.path.basename(path)} -> {df.shape}", flush=True)
        return df
    except Exception as ex:
        print(f"[load] failed {path}: {ex}", flush=True)
        return pd.DataFrame()

def load_data():
    df_frames  = safe_read_csv(os.path.join(DATA_DIR, FILES["frames"]))
    df_steps   = safe_read_csv(os.path.join(DATA_DIR, FILES["steps"]))
    df_summary = safe_read_csv(os.path.join(DATA_DIR, FILES["summary"]))
    df_events  = safe_read_csv(os.path.join(DATA_DIR, FILES["events"]))

    # normalize names
    df_frames = df_frames.rename(columns={
        "time":"time_s","time_sec":"time_s",
        "knee_flexion":"knee_flexion_deg",
        "pelvic_drop":"pelvic_drop_deg",
        "foot_strike_angle":"foot_strike_angle_deg",
        "foot_strike":"foot_strike_type",
    })
    for c in ["time_s","knee_flexion_deg","pelvic_drop_deg","foot_strike_angle_deg"]:
        if c not in df_frames.columns: df_frames[c] = np.nan

    df_steps = df_steps.rename(columns={
        "time":"time_s","cadence":"cadence_spm",
        "stride_length":"stride_length_m","stride_len_m":"stride_length_m",
    })
    for c in ["time_s","cadence_spm","stride_length_m"]:
        if c not in df_steps.columns: df_steps[c] = np.nan

    df_summary = df_summary.rename(columns={
        "avg_cadence":"avg_cadence_spm",
        "avg_pelvic_drop":"avg_pelvic_drop_deg",
        "avg_foot_strike_angle":"avg_foot_strike_angle_deg",
        "avg_stride_length":"avg_stride_length_m",
        "avg_knee_flexion":"avg_knee_flexion_deg",
    })

    df_events = df_events.rename(columns={
        "time":"time_s","type":"event_type","label":"note","annotation":"note",
    })
    for c in ["time_s","event_type"]:
        if c not in df_events.columns: df_events[c] = np.nan
    if "note" not in df_events.columns: df_events["note"] = ""

    # numeric coercion
    for df, cols in [(df_frames,["time_s","knee_flexion_deg","pelvic_drop_deg","foot_strike_angle_deg"]),
                     (df_steps, ["time_s","cadence_spm","stride_length_m"]),
                     (df_events,["time_s"])]:
        for c in cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

    if "time_s" in df_frames: df_frames = df_frames.dropna(subset=["time_s"]).sort_values("time_s")
    if "time_s" in df_steps:  df_steps  = df_steps.dropna(subset=["time_s"]).sort_values("time_s")
    if "time_s" in df_events: df_events = df_events.dropna(subset=["time_s"]).sort_values("time_s")

    duration = 0.0
    if not df_frames.empty and "time_s" in df_frames: duration = float(df_frames["time_s"].max())
    if not df_steps.empty  and "time_s" in df_steps:  duration = max(duration, float(df_steps["time_s"].max()))
    return df_frames, df_steps, df_summary, df_events, float(duration or 0.0)

FRAMES, STEPS, SUMMARY, EVENTS, DURATION = load_data()

# -------------- HELPERS --------------
def sec_to_mmss(sec):
    if not isinstance(sec,(int,float)) or math.isnan(sec): return "00:00"
    m, s = divmod(max(0,int(sec)), 60)
    return f"{m:02d}:{s:02d}"

def _series(df, col):
    return df[col] if (not df.empty and col in df.columns) else []

def spark(x, y, title):
    fig = go.Figure()
    if isinstance(x, (list, np.ndarray, pd.Series)) and isinstance(y, (list, np.ndarray, pd.Series)) and len(x) and len(y):
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines"))
    fig.update_layout(height=90, margin=dict(l=2,r=2,t=18,b=2),
                      xaxis=dict(visible=False), yaxis=dict(visible=False),
                      showlegend=False, title=title)
    return fig

def timeline_fig(t_now, events_df):
    fig = go.Figure()
    if not STEPS.empty and "cadence_spm" in STEPS:
        fig.add_trace(go.Scatter(x=STEPS["time_s"], y=STEPS["cadence_spm"],
                                 mode="lines+markers", name="Cadence (spm)", yaxis="y1"))
    if not STEPS.empty and "stride_length_m" in STEPS:
        fig.add_trace(go.Scatter(x=STEPS["time_s"], y=STEPS["stride_length_m"],
                                 mode="lines+markers", name="Stride Length (m)", yaxis="y2"))
    if events_df is not None and not events_df.empty and "time_s" in events_df:
        for _, r in events_df.iterrows():
            fig.add_vline(x=float(r["time_s"]), line_color="#888", line_width=2, opacity=0.9)

    xmax = 0.0
    if "time_s" in STEPS:  xmax = max(xmax, float(STEPS["time_s"].max()))
    if "time_s" in FRAMES: xmax = max(xmax, float(FRAMES["time_s"].max()))
    xmax = max(xmax, DURATION)
    fig.add_vline(x=float(t_now or 0.0), line_color="#3b82f6", line_width=4, opacity=0.7)

    fig.update_layout(margin=dict(l=10,r=10,t=10,b=30), height=280,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                      xaxis=dict(title="Time (s)", range=[0, (xmax or 1.0)+0.5]),
                      yaxis=dict(title="Cadence (spm)"),
                      yaxis2=dict(title="Stride Length (m)", overlaying="y", side="right"))
    return fig

# ============ DASH APP ============
app = Dash(__name__)
app.title = "Run Analysis"

app.layout = html.Div([
    dcc.Store(id="events-store", data=EVENTS.to_dict("records")),
    dcc.Store(id="current-time", data=0.0),

    dcc.Interval(id="poll-video", interval=250, n_intervals=0),

    html.H3("Run Analysis", className="h3"),

    dcc.Slider(0, max(1.0, DURATION), value=0.0, step=0.04, id="time-slider"),

    html.Div([
        html.Div([
            html.Video(id="video", src=VIDEO_SRC, controls=True, className="video"),
            html.Div([
                html.Button("⏪ -10s", id="back10", n_clicks=0, className="btn"),
                html.Div("Use the video controls to play/pause. Drag the slider or use ±10s.",
                         className="hint"),
                html.Button("+10s ⏩", id="fwd10", n_clicks=0, className="btn"),
            ], className="row"),
            html.Div(["Time: ", html.Span(id="time-readout", children="00:00")],
                     className="time")
        ], className="col col-3"),

        html.Div([
            html.H4("Parameters", className="h4"),
            dcc.Graph(id="knee-spark", config={"displayModeBar": False}, className="card"),
            dcc.Graph(id="pelvic-spark", config={"displayModeBar": False}, className="card"),
            dcc.Graph(id="foot-spark", config={"displayModeBar": False}, className="card"),
        ], className="col col-1")
    ], className="grid"),

    html.H4("Timeline", className="h4"),
    dcc.Graph(id="timeline", config={"displayModeBar": True}, className="card"),

    html.Div([
        html.Div([
            html.H4("Add Event", className="h4"),
            dcc.Dropdown(
                id="ev-type",
                options=[{"label":x,"value":x} for x in
                         ["knee_irregularity","pelvic_irregularity","foot_irregularity","note"]],
                value="note", className="dropdown"
            ),
            dcc.Input(id="ev-note", type="text", placeholder="Note (optional)", className="input"),
            html.Button("Add Event at Current Time", id="add-ev", n_clicks=0, className="btn primary"),
        ], className="col"),

        html.Div([
            html.H4("Key Events", className="h4"),
            dcc.Loading(dcc.Graph(id="events-table", config={"displayModeBar": False}, className="card"))
        ], className="col")
    ], className="grid"),

    html.Div(id="summary-cards", className="kpi-grid"),

    # dummy outputs to avoid duplicate-output errors
    html.Div(id="noop-1", style={"display":"none"}),
    html.Div(id="noop-2", style={"display":"none"}),
], className="page")

# -------- clientside: poll <video> -> current time store
clientside_callback(
    """
    function(n, prev) {
      const v = document.getElementById('video');
      if (!v) { return window.dash_clientside.no_update; }
      return v.currentTime || 0.0;
    }
    """,
    Output("current-time","data"),
    Input("poll-video","n_intervals"),
    State("current-time","data"),
)

# clientside: slider -> set video currentTime (no readout here)
clientside_callback(
    """
    function(t) {
      const v = document.getElementById('video');
      if (!v) { return ""; }
      try { v.currentTime = t || 0.0; } catch(e) {}
      return "";
    }
    """,
    Output("noop-1","children"),   # dummy output
    Input("time-slider","value"),
)

# clientside: buttons adjust video time (writes to dummy)
clientside_callback(
    """
    function(n1, n2) {
      const v = document.getElementById('video');
      if (!v) return "";
      if (window._lastBack !== n1) {
        window._lastBack = n1;
        v.currentTime = Math.max(0, (v.currentTime||0) - 10.0);
      }
      if (window._lastFwd !== n2) {
        window._lastFwd = n2;
        v.currentTime = (v.currentTime||0) + 10.0;
      }
      return "";
    }
    """,
    Output("noop-2","children"),   # dummy output
    Input("back10","n_clicks"),
    Input("fwd10","n_clicks"),
)

# server: keep slider near video time (no duplication)
@app.callback(
    Output("time-slider","value"),
    Input("current-time","data"),
    State("time-slider","value"),
)
def sync_slider(t_now, slider_val):
    if t_now is None:
        return no_update
    if slider_val is None or abs((t_now or 0) - (slider_val or 0)) < 1.0:
        return float(t_now)
    return no_update

# server: main render + time readout
@app.callback(
    Output("knee-spark","figure"),
    Output("pelvic-spark","figure"),
    Output("foot-spark","figure"),
    Output("timeline","figure"),
    Output("events-table","figure"),
    Output("time-readout","children"),
    Input("current-time","data"),
    Input("events-store","data"),
)
def update_all(t_now, events_records):
    t = float(t_now or 0.0)
    events_df = pd.DataFrame(events_records or [], columns=["time_s","event_type","note"])

    x = _series(FRAMES, "time_s")
    knee_fig   = spark(x, _series(FRAMES, "knee_flexion_deg"),    "Knee Flexion")
    pelvic_fig = spark(x, _series(FRAMES, "pelvic_drop_deg"),     "Pelvic Drop")
    foot_fig   = spark(x, _series(FRAMES, "foot_strike_angle_deg"), "Foot Strike Angle")
    tl = timeline_fig(t, events_df)

    if not events_df.empty:
        disp = events_df.copy()
        disp["When"]  = disp["time_s"].map(lambda s: sec_to_mmss(float(s)))
        disp["Event"] = disp["event_type"].map(lambda e: {"knee_irregularity":"Irregular knee flexion",
                                                          "pelvic_irregularity":"Imbalanced (pelvic drop)",
                                                          "foot_irregularity":"Irregular foot strike",
                                                          "note":"Note"}.get(str(e),"Note"))
        disp = disp[["When","Event","note","time_s"]].sort_values("time_s")
        table = go.Figure(data=[go.Table(
            header=dict(values=["When","Event","Note","time_s"]),
            cells=dict(values=[disp[c] for c in ["When","Event","note","time_s"]])
        )])
        table.update_layout(height=220, margin=dict(l=4,r=4,t=10,b=4))
    else:
        table = go.Figure(data=[go.Table(header=dict(values=["When","Event","Note","time_s"]),
                                         cells=dict(values=[[],[],[],[]]))])
        table.update_layout(height=120, margin=dict(l=4,r=4,t=10,b=4))

    return knee_fig, pelvic_fig, foot_fig, tl, table, sec_to_mmss(t)

@app.callback(
    Output("events-store","data", allow_duplicate=True),
    Input("add-ev","n_clicks"),
    State("ev-type","value"),
    State("ev-note","value"),
    State("current-time","data"),
    State("events-store","data"),
    prevent_initial_call=True
)
def add_event(n, typ, note, t_now, records):
    if not n:
        raise PreventUpdate
    recs = list(records or [])
    recs.append({"time_s": float(t_now or 0.0), "event_type": typ or "note", "note": note or ""})
    recs = sorted(recs, key=lambda r: r["time_s"])
    return recs

@app.callback(
    Output("summary-cards","children"),
    Input("current-time","data"),
)
def render_summary(_):
    def avg(col, unit=""):
        if SUMMARY.empty or col not in SUMMARY: return "–"
        v = SUMMARY[col].iloc[0]
        return "–" if pd.isna(v) else f"{float(v):.2f}{unit}"
    items = [
        ("Average Cadence",       avg("avg_cadence_spm"),              "steps/min"),
        ("Average Pelvic Drop",   avg("avg_pelvic_drop_deg","°"),      ""),
        ("Average Foot Strike",   avg("avg_foot_strike_angle_deg","°"),""),
        ("Average Stride Length", avg("avg_stride_length_m"," m"),     ""),
        ("Average Knee Flexion",  avg("avg_knee_flexion_deg","°"),     ""),
    ]
    cards = []
    for title, big, sub in items:
        cards.append(html.Div([
            html.Div(title, className="kpi-title"),
            html.Div(big,   className="kpi-value"),
            html.Div(sub,   className="kpi-sub"),
        ], className="card"))
    return cards

if __name__ == "__main__":
    print("Starting Dash on http://127.0.0.1:8050 …")
    app.run(debug=True, port=8050)
