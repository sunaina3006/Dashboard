#!/usr/bin/env python3
import os, io, math
from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from dash import Dash, html, dcc, Input, Output, State, Patch, clientside_callback, no_update

BASE_DIR = os.path.dirname(__file__)
DATA_DIR  = os.path.join(BASE_DIR, "data")
VIDEO_SRC = "/assets/runner_output_single_h264.mp4"  # Dash serves ./assets automatically

FILES = {
    "frames":  "runner_frames.csv",
    "steps":   "runner_steps_single (1).csv",
    "summary": "runner_summary_single (1).csv",
    "events":  "contact_events.csv",
}

def safe_read_csv(path, **kw):
    if not os.path.exists(path): return pd.DataFrame()
    try: return pd.read_csv(path, **kw)
    except Exception: return pd.DataFrame()

def load_data():
    df_frames  = safe_read_csv(os.path.join(DATA_DIR, FILES["frames"]))
    df_steps   = safe_read_csv(os.path.join(DATA_DIR, FILES["steps"]))
    df_summary = safe_read_csv(os.path.join(DATA_DIR, FILES["summary"]))
    df_events  = safe_read_csv(os.path.join(DATA_DIR, FILES["events"]))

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

    # numeric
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

def sec_to_mmss(sec):
    if not isinstance(sec,(int,float)) or math.isnan(sec): return "00:00"
    m, s = divmod(max(0,int(sec)), 60);  return f"{m:02d}:{s:02d}"

def classify_foot(angle):
    if pd.isna(angle): return "Unknown"
    if angle <= 5: return "Forefoot"
    if angle <=15: return "Midfoot"
    return "Heel"

COLOR = {
    "foot_irregularity":"#e11d48",
    "knee_irregularity":"#16a34a",
    "pelvic_irregularity":"#f59e0b",
    "note":"#6b7280",
}
EVENT_NAME = {
    "foot_irregularity":"Irregular foot strike",
    "knee_irregularity":"Irregular knee flexion",
    "pelvic_irregularity":"Imbalanced (pelvic drop)",
    "note":"Note",
}

def spark(x, y, title):
    if x is None or y is None or len(x)==0 or len(y)==0:
        fig = go.Figure();  fig.update_layout(height=90, margin=dict(l=2,r=2,t=18,b=2),
                                              xaxis=dict(visible=False), yaxis=dict(visible=False),
                                              showlegend=False, title=title)
        return fig
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines"))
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
    if not events_df.empty:
        for _, r in events_df.iterrows():
            fig.add_vline(x=float(r["time_s"]),
                          line_color=COLOR.get(str(r.get("event_type","note")), "#6b7280"),
                          line_width=2, opacity=0.9)
    fig.add_vline(x=float(t_now or 0.0), line_color="#2563eb", line_width=4, opacity=0.7)

    xmax = 0.0
    if "time_s" in STEPS:  xmax = max(xmax, float(STEPS["time_s"].max()))
    if "time_s" in FRAMES: xmax = max(xmax, float(FRAMES["time_s"].max()))
    xmax = max(xmax, DURATION)
    fig.update_layout(margin=dict(l=10,r=10,t=10,b=30), height=280,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                      xaxis=dict(title="Time (s)", range=[0, (xmax or 1.0)+0.5]),
                      yaxis=dict(title="Cadence (spm)"),
                      yaxis2=dict(title="Stride Length (m)", overlaying="y", side="right"))
    return fig

# ============== DASH APP ==============
app = Dash(__name__)
app.title = "Run Analysis"

# Stores
app.layout = html.Div([
    dcc.Store(id="events-store", data=EVENTS.to_dict("records")),
    dcc.Store(id="current-time", data=0.0),        # updated from <video> in the browser
    dcc.Interval(id="poll-video", interval=250, n_intervals=0),  # 4 Hz poll

    html.H3("Run Analysis  ", style={"margin":"16px 0"}),
    dcc.Slider(0, max(1.0, DURATION), value=0.0, step=0.04, id="time-slider"),

    html.Div([
        html.Div([
            html.Video(id="video", src=VIDEO_SRC, controls=True,
                       style={"width":"100%","height":"380px","background":"#111"}),
            html.Div([
                html.Button("⏪ -10s", id="back10", n_clicks=0),
                html.Div("Use the video controls to play/pause. Drag the slider or use ±10s.", 
                         style={"display":"inline-block","margin":"0 12px", "opacity":0.7}),
                html.Button("+10s ⏩", id="fwd10", n_clicks=0),
            ], style={"display":"flex","alignItems":"center","gap":"12px","marginTop":"8px"}),
            html.Div(["Time: ", html.Span(id="time-readout", children="00:00")],
                     style={"marginTop":"6px","opacity":0.8})
        ], style={"flex":"3"}),

        html.Div([
            html.H4("Parameters"),
            dcc.Graph(id="knee-spark", config={"displayModeBar": False}),
            dcc.Graph(id="pelvic-spark", config={"displayModeBar": False}),
            dcc.Graph(id="foot-spark", config={"displayModeBar": False}),
        ], style={"flex":"1","marginLeft":"16px"})
    ], style={"display":"flex","gap":"16px","marginTop":"12px"}),

    html.H4("Timeline"),
    dcc.Graph(id="timeline", config={"displayModeBar": True}),

    html.Div([
        html.Div([
            html.H4("Add Event"),
            dcc.Dropdown(
                id="ev-type",
                options=[
                    {"label":"knee_irregularity","value":"knee_irregularity"},
                    {"label":"pelvic_irregularity","value":"pelvic_irregularity"},
                    {"label":"foot_irregularity","value":"foot_irregularity"},
                    {"label":"note","value":"note"},
                ],
                value="note"
            ),
            dcc.Input(id="ev-note", type="text", placeholder="Note (optional)", style={"width":"100%","marginTop":"6px"}),
            html.Button("Add Event at Current Time", id="add-ev", n_clicks=0, style={"marginTop":"8px"}),
        ], style={"flex":"1"}),

        html.Div([
            html.H4("Key Events"),
            dcc.Loading(dcc.Graph(id="events-table", config={"displayModeBar": False}))
        ], style={"flex":"1","marginLeft":"16px"}),
    ], style={"display":"flex","gap":"16px","marginTop":"12px"}),

    html.Div(id="summary-cards", style={"display":"grid","gridTemplateColumns":"repeat(5,1fr)","gap":"12px","marginTop":"12px"})
], style={"padding":"12px 16px"})

# ---------------- Clientside JS ----------------
# 1) Poll video.currentTime -> current-time store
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

# 2) Keep slider synced to current-time (but allow user drag)
@app.callback(
    Output("time-slider","value"),
    Input("current-time","data"),
    State("time-slider","value"),
    prevent_initial_call=False
)
def sync_slider(t_now, slider_val):
    # Only move slider when we are near its current value (user not dragging far)
    if t_now is None: return no_update
    if slider_val is None or abs((t_now or 0) - (slider_val or 0)) < 1.0:
        return float(t_now)
    return no_update

# 3) When slider changes (user drag), seek the video in the browser
clientside_callback(
    """
    function(t) {
      const v = document.getElementById('video');
      if (!v) { return; }
      try { v.currentTime = t || 0.0; } catch(e) {}
      return;
    }
    """,
    Output("poll-video","disabled"),   # dummy output
    Input("time-slider","value"),
)

# 4) Buttons ±10s -> seek video
clientside_callback(
    """
    function(n1, n2) {
      const v = document.getElementById('video');
      if (!v) return;
      const backClicks = n1 || 0, fwdClicks = n2 || 0;
      // dash passes all inputs every time; compute net delta since load:
      // We cannot track previous values easily here, so just read currentTime and add/sub.
      // Buttons trigger separately, so only one will increment at a time.
      if (window._lastBack !== backClicks) {
        window._lastBack = backClicks;
        v.currentTime = Math.max(0, (v.currentTime||0) - 10.0);
      }
      if (window._lastFwd !== fwdClicks) {
        window._lastFwd = fwdClicks;
        v.currentTime = (v.currentTime||0) + 10.0;
      }
      return;
    }
    """,
    Output("time-readout","children"),   # dummy (readout is updated elsewhere)
    Input("back10","n_clicks"),
    Input("fwd10","n_clicks"),
)

# 5) KPIs, sparklines, timeline, events table, time readout
@app.callback(
    Output("knee-spark","figure"),
    Output("pelvic-spark","figure"),
    Output("foot-spark","figure"),
    Output("timeline","figure"),
    Output("events-table","figure"),
    Output("time-readout","children"),
    Input("current-time","data"),
    Input("events-store","data"),
    prevent_initial_call=False
)
def update_all(t_now, events_records):
    t = float(t_now or 0.0)
    events_df = pd.DataFrame(events_records or [], columns=["time_s","event_type","note"])

    # nearest frame row
    row = pd.Series(dtype=float)
    if not FRAMES.empty and "time_s" in FRAMES:
        idx = (FRAMES["time_s"] - t).abs().idxmin()
        row = FRAMES.loc[idx]

    # KPIs (unused text here—sparklines convey the trend)
    x = FRAMES["time_s"] if "time_s" in FRAMES else []
    knee_fig   = spark(x, FRAMES.get("knee_flexion_deg", []), "Knee Flexion")
    pelvic_fig = spark(x, FRAMES.get("pelvic_drop_deg", []), "Pelvic Drop")
    foot_fig   = spark(x, FRAMES.get("foot_strike_angle_deg", []), "Foot Strike Angle")

    tl = timeline_fig(t, events_df)

    # events table as heatmap-like table for simplicity
    if not events_df.empty:
        disp = events_df.copy()
        disp["When"]  = disp["time_s"].map(lambda s: sec_to_mmss(float(s)))
        disp["Event"] = disp["event_type"].map(lambda e: EVENT_NAME.get(str(e),"Note"))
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

# 6) Add event at current time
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
    if not n: raise dash.exceptions.PreventUpdate
    recs = list(records or [])
    recs.append({"time_s": float(t_now or 0.0), "event_type": typ or "note", "note": note or ""})
    recs = sorted(recs, key=lambda r: r["time_s"])
    return recs

# 7) Summary cards (static from SUMMARY)
@app.callback(
    Output("summary-cards","children"),
    Input("current-time","data"),  # just to render once
    prevent_initial_call=False
)
def render_summary(_):
    def avg(col, unit=""):
        if SUMMARY.empty or col not in SUMMARY: return "–"
        v = SUMMARY[col].iloc[0]
        return "–" if pd.isna(v) else f"{float(v):.2f}{unit}"
    cards = []
    items = [
        ("Average Cadence",         avg("avg_cadence_spm"),            "steps/min"),
        ("Average Pelvic Drop",     avg("avg_pelvic_drop_deg","°"),    ""),
        ("Average Foot Strike",     avg("avg_foot_strike_angle_deg","°"), ""),
        ("Average Stride Length",   avg("avg_stride_length_m"," m"),   ""),
        ("Average Knee Flexion",    avg("avg_knee_flexion_deg","°"),   ""),
    ]
    for title, big, sub in items:
        cards.append(html.Div([
            html.Div(title, style={"fontSize":"12px","opacity":0.7}),
            html.Div(big,   style={"fontSize":"22px","fontWeight":"600"}),
            html.Div(sub,   style={"fontSize":"12px","opacity":0.7}),
        ], style={"border":"1px solid #e5e7eb","borderRadius":"12px","padding":"12px","textAlign":"center"}))
    return cards

if __name__ == "__main__":
    from dash import dash  # just to avoid NameError on PreventUpdate
    app.run(debug=True, port=8050)
