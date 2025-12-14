import os, math, re
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from dash import Dash, html, dcc, Input, Output, State, clientside_callback
from dash.exceptions import PreventUpdate
from flask import request, Response, send_file, abort

BASE_DIR   = os.path.dirname(__file__)
DATA_DIR   = os.path.join(BASE_DIR, "data")
VIDEO_PATH = os.path.join(BASE_DIR, "assets", "runner_output_single_h264.mp4")
VIDEO_SRC  = "/video?v=3"

FILES = {
    "frames":  "runner_frames.csv",
    "steps":   "runner_steps_single (1).csv",
    "summary": "runner_summary_single (1).csv",
    "events":  "contact_events.csv",
}

KNOWN_ALIASES = {

    "time_s": ["time", "time_sec", "t", "sec", "timestamp", "Time", "Time (s)"],

    "knee_flexion_deg": [
        "knee_flexion", "knee_angle", "knee_angle_deg",
        "knee_flex_deg", "knee flexion (deg)", "knee_flexion (deg)",
        "knee_R_deg", "knee_L_deg"
    ],
    "pelvic_drop_deg": [
        "pelvic_drop", "pelvis_drop", "pelvic_tilt", "pelvis_tilt_deg",
        "pelvic drop (deg)", "pelvic_drop (deg)",
        "pelvic_stability_sd_deg_live", "hip_tilt_deg"
    ],
    "foot_strike_angle_deg": [
        "foot_strike_angle", "foot_angle", "fs_angle_deg",
        "foot strike angle (deg)", "foot_strike_angle (deg)",
        "strike_angle_R_at_contact_deg", "strike_angle_L_at_contact_deg"
    ],
    "foot_strike_type": ["foot_strike", "fs_type", "strike_type", "strike_type_live"],

    "cadence_spm": ["cadence", "cadence_spm", "Cadence", "Cadence (spm)"],
    "stride_length_m": ["stride_length", "stride_len", "stride_len_m", "Stride length (m)"],

    "avg_cadence_spm": ["avg_cadence", "cadence_spm"],
    "avg_pelvic_drop_deg": ["avg_pelvic_drop"],
    "avg_foot_strike_angle_deg": ["avg_foot_strike_angle"],
    "avg_stride_length_m": ["avg_stride_length", "avg_stride_len_m", "avg_stride_len"],
    "avg_knee_flexion_deg": ["avg_knee_flexion"],

    "event_type": ["type"],
    "note": ["label", "annotation", "comment"],
}

def _apply_aliases(df: pd.DataFrame, alias_map: dict):
    if df.empty:
        return df
    ren = {}
    cols = set(df.columns)
    for canonical, alts in alias_map.items():
        if canonical not in cols:
            for a in alts:
                if a in cols:
                    ren[a] = canonical
                    break
    return df.rename(columns=ren)


def _coerce_num(s):
    if pd.isna(s): return np.nan
    if isinstance(s, (int, float, np.number)): return float(s)
    s = str(s).strip()
    s = s.replace(",", ".")
    s = re.sub(r"[^0-9.+-eE]", "", s)
    try:
        return float(s) if s else np.nan
    except Exception:
        return np.nan

def _first_nonempty_col(df: pd.DataFrame, candidates):
    for c in candidates:
        if c in df.columns and pd.to_numeric(df[c], errors="coerce").notna().any():
            return c
    return None

def _ensure_series(df: pd.DataFrame, out_col: str, candidates, agg="mean"):
    """Create/overwrite df[out_col] from the first non-empty candidate.
       If L/R pairs exist, aggregate them."""
    if out_col in df.columns and pd.to_numeric(df[out_col], errors="coerce").notna().any():
        return out_col

    pick = _first_nonempty_col(df, candidates)
    if pick:
        df[out_col] = pd.to_numeric(df[pick], errors="coerce")
        return out_col

    pairs = [
        ("knee_L_deg", "knee_R_deg"),
        ("strike_angle_L_at_contact_deg", "strike_angle_R_at_contact_deg"),
    ]
    for l, r in pairs:
        if (l in candidates or r in candidates) and (l in df.columns or r in df.columns):
            a = pd.to_numeric(df[l], errors="coerce") if l in df.columns else pd.Series(np.nan, index=df.index)
            b = pd.to_numeric(df[r], errors="coerce") if r in df.columns else pd.Series(np.nan, index=df.index)
            if a.notna().any() or b.notna().any():
                if agg == "max":
                    df[out_col] = pd.concat([a, b], axis=1).max(axis=1)
                else:
                    df[out_col] = pd.concat([a, b], axis=1).mean(axis=1)
                return out_col

    df[out_col] = np.nan
    return out_col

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

    df_frames  = _apply_aliases(df_frames,  KNOWN_ALIASES)
    df_steps   = _apply_aliases(df_steps,   KNOWN_ALIASES)
    df_summary = _apply_aliases(df_summary, KNOWN_ALIASES)
    df_events  = _apply_aliases(df_events,  KNOWN_ALIASES)

    for c in ["time_s","knee_flexion_deg","pelvic_drop_deg","foot_strike_angle_deg"]:
        if c not in df_frames.columns: df_frames[c] = np.nan
    for c in ["time_s","cadence_spm","stride_length_m"]:
        if c not in df_steps.columns: df_steps[c] = np.nan
    for c in ["time_s","event_type"]:
        if c not in df_events.columns: df_events[c] = np.nan
    if "note" not in df_events.columns: df_events["note"] = ""

    for df, cols in [
        (df_frames, ["time_s","knee_flexion_deg","pelvic_drop_deg","foot_strike_angle_deg",
                     "knee_L_deg","knee_R_deg","pelvic_stability_sd_deg_live",
                     "strike_angle_L_at_contact_deg","strike_angle_R_at_contact_deg",
                     "cadence_spm_live","stride_length_m_live","hip_tilt_deg"]),
        (df_steps,  ["time_s","contact_time_s","cadence_spm","stride_length_m"]),
        (df_events, ["time_s"])
    ]:
        for c in cols:
            if c in df.columns:
                df[c] = df[c].map(_coerce_num)

    _ensure_series(df_frames, "knee_flexion_deg",
                   ["knee_flexion_deg", "knee_R_deg", "knee_L_deg"])
    _ensure_series(df_frames, "pelvic_drop_deg",
                   ["pelvic_drop_deg", "pelvic_stability_sd_deg_live", "hip_tilt_deg"])
    _ensure_series(df_frames, "foot_strike_angle_deg",
                   ["foot_strike_angle_deg", "strike_angle_R_at_contact_deg", "strike_angle_L_at_contact_deg"])

    if not pd.to_numeric(df_steps.get("time_s", pd.Series(dtype=float)), errors="coerce").notna().any():
        if "contact_time_s" in df_steps.columns:
            df_steps["time_s"] = df_steps["contact_time_s"]

    if not pd.to_numeric(df_steps.get("cadence_spm", pd.Series(dtype=float)), errors="coerce").notna().any():
        if "cadence_spm_live" in df_frames.columns and df_frames["cadence_spm_live"].notna().any():
            t_dst = pd.to_numeric(df_steps["time_s"], errors="coerce").fillna(0)
            t_src = pd.to_numeric(df_frames["time_s"], errors="coerce").fillna(0)
            y_src = pd.to_numeric(df_frames["cadence_spm_live"], errors="coerce").fillna(method="pad").fillna(0)
            df_steps["cadence_spm"] = np.interp(t_dst, t_src, y_src)
        else:
            df_steps["cadence_spm"] = np.nan

    if not pd.to_numeric(df_steps.get("stride_length_m", pd.Series(dtype=float)), errors="coerce").notna().any():
        if "stride_length_m_live" in df_frames.columns and df_frames["stride_length_m_live"].notna().any():
            t_dst = pd.to_numeric(df_steps["time_s"], errors="coerce").fillna(0)
            t_src = pd.to_numeric(df_frames["time_s"], errors="coerce").fillna(0)
            y_src = pd.to_numeric(df_frames["stride_length_m_live"], errors="coerce").fillna(method="pad")
            df_steps["stride_length_m"] = np.interp(t_dst, t_src, y_src.fillna(method="pad").fillna(0))
        else:
            df_steps["stride_length_m"] = np.nan

    if "time_s" in df_frames: df_frames = df_frames.dropna(subset=["time_s"]).sort_values("time_s")
    if "time_s" in df_steps:  df_steps  = df_steps.dropna(subset=["time_s"]).sort_values("time_s")
    if "time_s" in df_events: df_events = df_events.dropna(subset=["time_s"]).sort_values("time_s")

    duration = 0.0
    if not df_frames.empty and "time_s" in df_frames: duration = float(df_frames["time_s"].max())
    if not df_steps.empty  and "time_s" in df_steps:  duration = max(duration, float(df_steps["time_s"].max()))

    def nn(df, c): return int(df[c].notna().sum()) if c in df.columns else 0
    print("[columns] FRAMES:", list(df_frames.columns))
    print("  non-null counts:",
          "time_s", nn(df_frames,"time_s"),
          "| knee", nn(df_frames,"knee_flexion_deg"),
          "| pelvic", nn(df_frames,"pelvic_drop_deg"),
          "| foot", nn(df_frames,"foot_strike_angle_deg"), flush=True)
    print("[columns] STEPS :", list(df_steps.columns))
    print("  non-null counts:",
          "time_s", nn(df_steps,"time_s"),
          "| cadence", nn(df_steps,"cadence_spm"),
          "| stride", nn(df_steps,"stride_length_m"), flush=True)
    print("[columns] SUMMARY:", list(df_summary.columns))
    print("[columns] EVENTS:", list(df_events.columns), "rows:", len(df_events), flush=True)

    print("  selected sources:",
          "knee->", _first_nonempty_col(df_frames, ["knee_flexion_deg","knee_R_deg","knee_L_deg"]),
          "| pelvic->", _first_nonempty_col(df_frames, ["pelvic_drop_deg","pelvic_stability_sd_deg_live","hip_tilt_deg"]),
          "| foot->", _first_nonempty_col(df_frames, ["foot_strike_angle_deg","strike_angle_R_at_contact_deg","strike_angle_L_at_contact_deg"]),
          flush=True)

    return df_frames, df_steps, df_summary, df_events, float(duration or 0.0)

FRAMES, STEPS, SUMMARY, EVENTS, DURATION = load_data()

def sec_to_mmss(sec):
    if not isinstance(sec,(int,float)) or (isinstance(sec,float) and math.isnan(sec)): return "00:00"
    m, s = divmod(max(0,int(sec)), 60)
    return f"{m:02d}:{s:02d}"

def srs(df, col):
    return df[col] if (hasattr(df,"empty") and not df.empty and col in df.columns) else pd.Series(dtype=float)

def _clean_xy(x, y):
    if len(x)==0 or len(y)==0:
        return [], []
    xs = pd.to_numeric(pd.Series(x), errors="coerce")
    ys = pd.to_numeric(pd.Series(y), errors="coerce")
    m = xs.notna() & ys.notna()
    xs, ys = xs[m], ys[m]
    return xs.tolist(), ys.tolist()

def _annotated_empty_fig(title, h=120):
    fig = go.Figure()
    fig.add_annotation(text="No data found for this series",
                       xref="paper", yref="paper", x=0.01, y=0.5,
                       showarrow=False, font=dict(size=12, color="#6b7280"))
    fig.update_layout(template="plotly_white", height=h,
                      margin=dict(l=8,r=8,t=34,b=8),
                      title=dict(text=title, x=0.01, font=dict(size=14, color="#111")),
                      xaxis=dict(visible=False), yaxis=dict(visible=False), showlegend=False)
    return fig

def spark(x, y, title, t_now=None, height=120):
    x, y = _clean_xy(x, y)
    if not x:
        print(f"[spark] empty series for '{title}'. Check aliases / numeric parsing.", flush=True)
        return _annotated_empty_fig(title, h=height)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=title))
    if t_now is not None:
        fig.add_vline(x=float(t_now), line_color="#3b82f6", line_width=3, opacity=0.7)
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white", plot_bgcolor="white",
        height=height,
        margin=dict(l=8,r=8,t=34,b=8),
        xaxis=dict(visible=False),
        yaxis=dict(visible=True),
        showlegend=False,
        title=dict(text=title, x=0.01, font=dict(size=14, color="#111"))
    )
    return fig

def percent_from_time(t):
    if DURATION <= 0: return 0.0
    return max(0.0, min(100.0, (float(t or 0.0) / float(DURATION)) * 100.0))

app = Dash(__name__)
server = app.server
app.title = "Run Analysis"
app.config.suppress_callback_exceptions = True

@server.route("/video")
def serve_video():
    path = VIDEO_PATH
    if not os.path.exists(path):
        abort(404)

    file_size = os.path.getsize(path)
    range_header = request.headers.get("Range")

    if not range_header:
        resp = send_file(path, mimetype="video/mp4", conditional=True)
        resp.headers["Accept-Ranges"] = "bytes"
        return resp

    m = re.match(r"bytes=(\d+)-(\d*)", range_header)
    if not m:
        resp = send_file(path, mimetype="video/mp4", conditional=True)
        resp.headers["Accept-Ranges"] = "bytes"
        return resp

    start = int(m.group(1))
    end_s = m.group(2)
    end = int(end_s) if end_s else file_size - 1
    start = max(0, min(start, file_size - 1))
    end   = max(start, min(end, file_size - 1))
    length = end - start + 1

    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(length)

    rv = Response(data, 206, mimetype="video/mp4", direct_passthrough=True)
    rv.headers["Content-Range"] = f"bytes {start}-{end}/{file_size}"
    rv.headers["Accept-Ranges"] = "bytes"
    rv.headers["Content-Length"] = str(length)
    rv.headers["Cache-Control"] = "public, max-age=3600"
    return rv

    app.layout = html.Div([
    dcc.Store(id="events-store", data=EVENTS.to_dict("records")),
    dcc.Store(id="current-time", data=0.0),
    dcc.Interval(id="poll-video", interval=250, n_intervals=0),

    html.H3("Run Analysis", className="h3"),

    html.Div([
        html.Div([
            html.Video(id="video", src=VIDEO_SRC, controls=True, className="video"),
            html.Div([
                html.Button("⏪ -10s", id="back10", n_clicks=0, className="btn"),
                html.Div("Use the video controls to play/pause. Use ±10s to nudge.", className="hint"),
                html.Button("+10s ⏩", id="fwd10", n_clicks=0, className="btn"),
            ], className="row"),
            html.Div(["Time: ", html.Span(id="time-readout", children="00:00")], className="time")
        ], className="col col-3"),

        html.Div([
            html.H4("Parameters", className="h4"),
            dcc.Graph(id="knee-spark",   config={"displayModeBar": False}, className="card"),
            dcc.Graph(id="pelvic-spark", config={"displayModeBar": False}, className="card"),
            dcc.Graph(id="foot-spark",   config={"displayModeBar": False}, className="card"),
        ], className="col col-1")
    ], className="grid"),

    html.H4("Timeline", className="h4"),
    html.Div(id="timeline-box", className="timeline card"),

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
], className="page")

# ---------- CLIENTSIDE (poll currentTime)
clientside_callback(
    """
    function(n, prev) {
      const v = document.getElementById('video');
      if (!v) return (typeof prev === 'number') ? prev : 0.0;
      const t = (typeof v.currentTime === 'number') ? v.currentTime : 0.0;
      return t;
    }
    """,
    Output("current-time","data"),
    Input("poll-video","n_intervals"),
    State("current-time","data"),
)

# ---------- CLIENTSIDE (±10s)
clientside_callback(
    """
    function(n1, n2) {
      const v = document.getElementById('video');
      if (!v) return "";
      if (window._lastBack !== n1) { window._lastBack = n1; v.currentTime = Math.max(0,(v.currentTime||0)-10.0); }
      if (window._lastFwd !== n2)  { window._lastFwd  = n2; v.currentTime = (v.currentTime||0)+10.0; }
      return "ok";
    }
    """,
    Output("video","title"),   # harmless write target
    Input("back10","n_clicks"),
    Input("fwd10","n_clicks"),
)

# ---------- SERVER: graphs + table + readout + html timeline
@app.callback(
    Output("knee-spark","figure"),
    Output("pelvic-spark","figure"),
    Output("foot-spark","figure"),
    Output("events-table","figure"),
    Output("time-readout","children"),
    Output("timeline-box","children"),
    Input("current-time","data"),
    Input("events-store","data"),
)
def update_all(t_now, events_records):
    try:
        t = float(t_now or 0.0)
        events_df = pd.DataFrame(events_records or [])
        if not events_df.empty:
            events_df = _apply_aliases(events_df, KNOWN_ALIASES)
            if "time_s" in events_df:
                events_df["time_s"] = events_df["time_s"].map(_coerce_num)
                events_df = events_df.dropna(subset=["time_s"])

        # graphs (titles + cleaned data)
        x = srs(FRAMES, "time_s")
        knee_fig   = spark(x, srs(FRAMES, "knee_flexion_deg"),      "Knee Flexion (°)",        t_now=t)
        pelvic_fig = spark(x, srs(FRAMES, "pelvic_drop_deg"),       "Pelvic Drop (°)",         t_now=t)
        foot_fig   = spark(x, srs(FRAMES, "foot_strike_angle_deg"), "Foot Strike Angle (°)",   t_now=t)

        # events table (window around current time; fallback cap)
        if not events_df.empty and "time_s" in events_df:
            win = events_df[(events_df["time_s"] >= t - 12.0) & (events_df["time_s"] <= t + 12.0)]
            disp = win if not win.empty else events_df.head(120)
            disp = disp.copy()
            disp["When"]  = disp["time_s"].map(lambda s: sec_to_mmss(float(s)))
            disp["Event"] = disp.get("event_type", pd.Series(["note"]*len(disp))).map(
                lambda e: {"knee_irregularity":"Irregular knee flexion",
                           "pelvic_irregularity":"Imbalanced (pelvic drop)",
                           "foot_irregularity":"Irregular foot strike",
                           "note":"Note"}.get(str(e),"Note")
            )
            disp = disp[["When","Event","note","time_s"]].sort_values("time_s")
            table = go.Figure(data=[go.Table(
                header=dict(values=["When","Event","Note","time (s)"], align="left"),
                cells=dict(values=[disp[c] for c in ["When","Event","note","time_s"]],
                           align="left", height=24)
            )])
            table.update_layout(height=240, margin=dict(l=6,r=6,t=6,b=6))
        else:
            table = go.Figure(data=[go.Table(
                header=dict(values=["When","Event","Note","time (s)"], align="left"),
                cells=dict(values=[[],[],[],[]], align="left", height=24)
            )])
            table.update_layout(height=140, margin=dict(l=6,r=6,t=6,b=6))

        # HTML timeline (not a graph)
        def percent_from_time_local(val):
            if DURATION <= 0: return 0.0
            return max(0.0, min(100.0, (float(val or 0.0) / float(DURATION)) * 100.0))

        pct = percent_from_time_local(t)
        ticks = []
        if not events_df.empty and DURATION > 0:
            for _, r in events_df.iterrows():
                left = (float(r["time_s"]) / DURATION) * 100.0
                label = str(r.get("event_type",""))
                ticks.append(html.Div(className="tl-tick", style={"left": f"{left:.4f}%"},
                                      title=f'{label} @ {sec_to_mmss(r["time_s"])}'))
        timeline_children = html.Div([
            html.Div(className="tl-track"),
            html.Div(className="tl-cursor", style={"left": f"{pct:.4f}%"}),
            html.Div(className="tl-ticks", children=ticks)
        ], className="tl-wrapper")

        return knee_fig, pelvic_fig, foot_fig, table, sec_to_mmss(t), timeline_children

    except Exception as e:
        print("[update_all] ERROR:", e, flush=True)
        blank = go.Figure(); blank.update_layout(height=120, margin=dict(l=8,r=8,t=34,b=8))
        tbl = go.Figure(); tbl.update_layout(height=140, margin=dict(l=6,r=6,t=6,b=6))
        timeline_children = html.Div([html.Div(className="tl-track")], className="tl-wrapper")
        return blank, blank, blank, tbl, "00:00", timeline_children

# ---------- ADD EVENT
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
    recs = sorted(recs, key=lambda r: (r.get("time_s") or 0.0))
    return recs

# ---------- SUMMARY KPIs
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
