import os
import math
from datetime import timedelta

import numpy as np
import pandas as pd

# Plotly (friendly error if missing)
try:
    import plotly.graph_objects as go  # type: ignore
except ModuleNotFoundError as e:
    raise SystemExit(
        "Missing dependency: plotly\nInstall with:\n  python -m pip install plotly"
    ) from e

import gradio as gr

# =========================
# CONFIG
# =========================
BASE_DIR = os.path.dirname(__file__)
LOCAL_DATA_DIR = os.path.join(BASE_DIR, "data")
DATA_DIR = LOCAL_DATA_DIR if os.path.isdir(LOCAL_DATA_DIR) else "/data"

# <<< SET THIS TO YOUR ACTUAL VIDEO FILE >>>
VIDEO_PATH = os.path.join(BASE_DIR, "runner_output_single.mp4")

FILES = {
    "frames": "runner_frames.csv",
    "steps": "runner_steps_single (1).csv",
    "tracks": "runner_tracks_single (1).csv",   # optional in v1
    "summary": "runner_summary_single (1).csv",
    "events": "contact_events.csv",
}

# =========================
# DATA LOADING + HARMONIZE
# =========================
def safe_read_csv(path, **kwargs):
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path, **kwargs)
    except Exception:
        return pd.read_csv(path, encoding_errors="ignore", **kwargs)

def load_data():
    df_frames = safe_read_csv(os.path.join(DATA_DIR, FILES["frames"]))
    df_steps  = safe_read_csv(os.path.join(DATA_DIR, FILES["steps"]))
    df_summary = safe_read_csv(os.path.join(DATA_DIR, FILES["summary"]))
    df_events = safe_read_csv(os.path.join(DATA_DIR, FILES["events"]))

    # Normalize column names
    df_frames = df_frames.rename(columns={
        "time": "time_s",
        "time_sec": "time_s",
        "knee_flexion": "knee_flexion_deg",
        "pelvic_drop": "pelvic_drop_deg",
        "foot_strike_angle": "foot_strike_angle_deg",
        "foot_strike": "foot_strike_type",
    })
    for col in ["time_s", "knee_flexion_deg", "pelvic_drop_deg", "foot_strike_angle_deg"]:
        if col not in df_frames.columns:
            df_frames[col] = np.nan

    df_steps = df_steps.rename(columns={
        "time": "time_s",
        "cadence": "cadence_spm",
        "stride_length": "stride_length_m",
        "stride_len_m": "stride_length_m",
    })
    for col in ["time_s", "cadence_spm", "stride_length_m"]:
        if col not in df_steps.columns:
            df_steps[col] = np.nan

    df_summary = df_summary.rename(columns={
        "avg_cadence": "avg_cadence_spm",
        "avg_pelvic_drop": "avg_pelvic_drop_deg",
        "avg_foot_strike_angle": "avg_foot_strike_angle_deg",
        "avg_stride_length": "avg_stride_length_m",
        "avg_knee_flexion": "avg_knee_flexion_deg",
    })

    df_events = df_events.rename(columns={
        "time": "time_s",
        "type": "event_type",
        "label": "note",
        "annotation": "note",
    })
    for col in ["time_s", "event_type"]:
        if col not in df_events.columns:
            df_events[col] = np.nan
    if "note" not in df_events.columns:
        df_events["note"] = ""

    # numeric coercion
    for df, cols in [
        (df_frames, ["time_s", "knee_flexion_deg", "pelvic_drop_deg", "foot_strike_angle_deg"]),
        (df_steps, ["time_s", "cadence_spm", "stride_length_m"]),
        (df_events, ["time_s"]),
    ]:
        for c in cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

    # clean & order
    df_frames = df_frames.dropna(subset=["time_s"]).sort_values("time_s")
    df_steps  = df_steps.dropna(subset=["time_s"]).sort_values("time_s")
    df_events = df_events.dropna(subset=["time_s"]).sort_values("time_s")

    # duration fallback
    duration = 0.0
    if not df_frames.empty:
        duration = float(df_frames["time_s"].max())
    if not df_steps.empty:
        duration = max(duration, float(df_steps["time_s"].max()))

    return df_frames, df_steps, df_summary, df_events, duration

FRAMES, STEPS, SUMMARY, EVENTS, DURATION = load_data()

# =========================
# HELPERS
# =========================
def sec_to_mmss(sec: float) -> str:
    if not isinstance(sec, (int, float)) or math.isnan(sec):
        return "00:00"
    td = timedelta(seconds=max(0, sec))
    m = int(td.total_seconds() // 60)
    s = int(td.total_seconds() % 60)
    return f"{m:02d}:{s:02d}"

def nearest_row(df: pd.DataFrame, t: float, col="time_s") -> pd.Series:
    if df.empty or col not in df.columns:
        return pd.Series(dtype=float)
    idx = (df[col] - t).abs().idxmin()
    return df.loc[idx]

def classify_foot_strike(angle_deg: float) -> str:
    if pd.isna(angle_deg):
        return "Unknown"
    if angle_deg <= 5:
        return "Forefoot"
    elif angle_deg <= 15:
        return "Midfoot"
    else:
        return "Heel"

COLOR_MAP = {
    "foot_irregularity": "#e11d48",   # red
    "knee_irregularity": "#16a34a",   # green
    "pelvic_irregularity": "#f59e0b", # yellow
    "note": "#6b7280",                # gray
}
EVENT_NAME = {
    "foot_irregularity": "Irregular foot strike",
    "knee_irregularity": "Irregular knee flexion",
    "pelvic_irregularity": "Imbalanced (pelvic drop)",
    "note": "Note",
}

# =========================
# PLOTS
# =========================
def small_sparkline(series_x, series_y, title=None):
    fig = go.Figure(go.Scatter(x=series_x, y=series_y, mode="lines"))
    fig.update_layout(
        height=90,
        margin=dict(l=2, r=2, t=18, b=2),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        showlegend=False,
        title=title,
    )
    return fig

def timeline_figure(current_t: float, events_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    if not STEPS.empty and "cadence_spm" in STEPS.columns:
        fig.add_trace(go.Scatter(
            x=STEPS["time_s"], y=STEPS["cadence_spm"],
            mode="lines+markers", name="Cadence (spm)", yaxis="y1"
        ))

    if not STEPS.empty and "stride_length_m" in STEPS.columns:
        fig.add_trace(go.Scatter(
            x=STEPS["time_s"], y=STEPS["stride_length_m"],
            mode="lines+markers", name="Stride Length (m)", yaxis="y2"
        ))

    # vertical event lines
    if events_df is not None and not events_df.empty and "time_s" in events_df.columns:
        for _, row in events_df.iterrows():
            et = row["event_type"] if pd.notna(row["event_type"]) else "note"
            color = COLOR_MAP.get(str(et), "#6b7280")
            ts = float(row["time_s"])
            fig.add_vline(x=ts, line_color=color, line_width=2, opacity=0.9)

    # current time marker
    if current_t is not None:
        fig.add_vline(x=float(current_t), line_color="#2563eb", line_width=4, opacity=0.7)

    xmax = 0.0
    if not STEPS.empty and "time_s" in STEPS.columns:
        xmax = max(xmax, float(STEPS["time_s"].max()))
    if not FRAMES.empty and "time_s" in FRAMES.columns:
        xmax = max(xmax, float(FRAMES["time_s"].max()))
    xmax = max(xmax, DURATION)

    fig.update_layout(
        margin=dict(l=10, r=10, t=10, b=30),
        height=280,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(title="Time (s)", range=[0, xmax + 0.5]),
        yaxis=dict(title="Cadence (spm)"),
        yaxis2=dict(title="Stride Length (m)", overlaying="y", side="right"),
    )
    return fig

# =========================
# CALLBACKS (no lambdas)
# =========================
def update_all(current_t, events_df_json):
    """Update parameter readouts, mini charts, main timeline, key events table."""
    # events from state
    if isinstance(events_df_json, str) and len(events_df_json):
        events_df = pd.read_json(events_df_json)
    else:
        events_df = EVENTS.copy()

    # nearest values
    row = nearest_row(FRAMES, current_t, "time_s")
    knee = float(row.get("knee_flexion_deg", np.nan)) if not row.empty else np.nan
    pelvic = float(row.get("pelvic_drop_deg", np.nan)) if not row.empty else np.nan
    fs_angle = float(row.get("foot_strike_angle_deg", np.nan)) if not row.empty else np.nan
    fs_type = row.get("foot_strike_type", None)
    if pd.isna(fs_type) or not isinstance(fs_type, str):
        fs_type = classify_foot_strike(fs_angle)

    # mini charts
    knee_fig  = small_sparkline(FRAMES.get("time_s", []), FRAMES.get("knee_flexion_deg", []), "Knee Flexion")
    pelvic_fig = small_sparkline(FRAMES.get("time_s", []), FRAMES.get("pelvic_drop_deg", []), "Pelvic Drop")
    fs_fig     = small_sparkline(FRAMES.get("time_s", []), FRAMES.get("foot_strike_angle_deg", []), "Foot Strike Angle")

    # timeline
    tl_fig = timeline_figure(current_t, events_df)

    # key events table
    if not events_df.empty:
        display = events_df.copy()
        display["When"] = display["time_s"].map(lambda t: sec_to_mmss(t))
        display["Event"] = display["event_type"].map(lambda t: EVENT_NAME.get(str(t), "Note"))
        display["Note"] = display.get("note", "")
        display = display[["When", "Event", "Note", "time_s"]].sort_values("time_s")
    else:
        display = pd.DataFrame(columns=["When", "Event", "Note", "time_s"])

    # KPI strings
    knee_txt = f"{knee:.1f}°" if not math.isnan(knee) else "–"
    pelvic_txt = f"{pelvic:.1f}°" if not math.isnan(pelvic) else "–"
    fs_txt = f"{fs_type} ({fs_angle:.1f}°)" if not math.isnan(fs_angle) else fs_type

    return knee_txt, pelvic_txt, fs_txt, knee_fig, pelvic_fig, fs_fig, tl_fig, display

def jump(current_t, delta):
    new_t = max(0.0, min(float(current_t) + float(delta), max(0.0, DURATION)))
    return new_t, sec_to_mmss(new_t)

def jump_back(current_t):
    return jump(current_t, -10)

def jump_forward(current_t):
    return jump(current_t, 10)

def add_event(current_t, event_type, note, events_df_json):
    if isinstance(events_df_json, str) and len(events_df_json):
        events_df = pd.read_json(events_df_json)
    else:
        events_df = EVENTS.copy()
    new = pd.DataFrame([{"time_s": float(current_t), "event_type": event_type, "note": note}])
    events_df = pd.concat([events_df, new], ignore_index=True).sort_values("time_s")
    return events_df.to_json()

def add_reflection(current_t, text, reflections_df_json):
    if isinstance(reflections_df_json, str) and len(reflections_df_json):
        refl_df = pd.read_json(reflections_df_json)
    else:
        refl_df = pd.DataFrame(columns=["time_s", "text"])
    new = pd.DataFrame([{"time_s": float(current_t), "text": text}])
    refl_df = pd.concat([refl_df, new], ignore_index=True).sort_values("time_s")
    return refl_df.to_json()

def tables_for_reflections(reflections_df_json):
    if isinstance(reflections_df_json, str) and len(reflections_df_json):
        df = pd.read_json(reflections_df_json)
        if "time_s" in df.columns:
            view = df.copy()
            view["When"] = view["time_s"].map(lambda t: sec_to_mmss(t))
            return view[["When", "text", "time_s"]]
    return pd.DataFrame(columns=["When", "text", "time_s"])

def averages_md():
    def get_avg(series_name, unit=""):
        if SUMMARY.empty or series_name not in SUMMARY.columns:
            return "–"
        v = SUMMARY[series_name].iloc[0]
        if pd.isna(v):
            return "–"
        return f"{float(v):.2f}{unit}"

    return f"""
<style>
/* compact, scrollable tables for Gradio v5 */
.tbl-compact .gr-dataframe table {{ max-height: 180px; overflow:auto; display:block; }}
.tbl-compact .gr-dataframe thead, .tbl-compact .gr-dataframe tbody tr {{ display: table; width:100%; table-layout: fixed; }}
</style>
<div style='display:grid;grid-template-columns:repeat(5,1fr);gap:16px;'>
  <div style='padding:12px;border:1px solid #e5e7eb;border-radius:12px;text-align:center;'>
    <div style='font-size:12px;color:#6b7280;'>Average Cadence</div>
    <div style='font-size:22px;font-weight:600;'>{get_avg("avg_cadence_spm")}</div>
    <div style='font-size:12px;color:#6b7280;'>steps/min</div>
  </div>
  <div style='padding:12px;border:1px solid #e5e7eb;border-radius:12px;text-align:center;'>
    <div style='font-size:12px;color:#6b7280;'>Average Pelvic Drop</div>
    <div style='font-size:22px;font-weight:600;'>{get_avg("avg_pelvic_drop_deg","°")}</div>
  </div>
  <div style='padding:12px;border:1px solid #e5e7eb;border-radius:12px;text-align:center;'>
    <div style='font-size:12px;color:#6b7280;'>Average Foot Strike Angle</div>
    <div style='font-size:22px;font-weight:600;'>{get_avg("avg_foot_strike_angle_deg","°")}</div>
  </div>
  <div style='padding:12px;border:1px solid #e5e7eb;border-radius:12px;text-align:center;'>
    <div style='font-size:12px;color:#6b7280;'>Average Stride Length</div>
    <div style='font-size:22px;font-weight:600;'>{get_avg("avg_stride_length_m"," m")}</div>
  </div>
  <div style='padding:12px;border:1px solid #e5e7eb;border-radius:12px;text-align:center;'>
    <div style='font-size:12px;color:#6b7280;'>Average Knee Flexion</div>
    <div style='font-size:22px;font-weight:600;'>{get_avg("avg_knee_flexion_deg","°")}</div>
  </div>
</div>
"""

def init_on_load(ev_json):
    # Start UI at t=0 with whatever events are in state
    return update_all(0.0, ev_json)

# =========================
# BUILD UI (Gradio v5)
# =========================
with gr.Blocks(theme=gr.themes.Soft(), fill_height=True, title="Run Analysis") as demo:
    gr.Markdown("### Run Analysis &nbsp;&nbsp; <span style='color:#6b7280'>Session: from pre-recorded video</span>")

    # App state
    events_state = gr.State(value=EVENTS.to_json())
    reflections_state = gr.State(value=pd.DataFrame(columns=["time_s", "text"]).to_json())

    # Slider is source of truth for time (video → slider sync is limited in Gradio)
    current_time = gr.Slider(0, max(1.0, DURATION), value=0.0, step=0.04, label="Current time (s)")

    with gr.Row():
        with gr.Column(scale=3):
            video = gr.Video(value=VIDEO_PATH, show_label=False, height=380)
            with gr.Row():
                back10 = gr.Button("⏪ -10s")
                gr.Markdown("Use the video controls to play/pause. Drag the **Current time** slider or use **±10s** to scrub.")
                fwd10 = gr.Button("+10s ⏩")
            with gr.Row():
                t_display = gr.Textbox(label="Time", value=sec_to_mmss(0), interactive=False)

        with gr.Column(scale=1):
            gr.Markdown("**Parameters**")
            knee_val = gr.Textbox(label="Knee Flexion", value="–", interactive=False)
            knee_spark = gr.Plot(show_label=False)
            pelvic_val = gr.Textbox(label="Pelvic Drop", value="–", interactive=False)
            pelvic_spark = gr.Plot(show_label=False)
            foot_val = gr.Textbox(label="Foot Strike", value="–", interactive=False)
            foot_spark = gr.Plot(show_label=False)

    gr.Markdown("### Timeline")
    timeline_plot = gr.Plot()

    with gr.Row():
        with gr.Column():
            gr.Markdown("**Add Event**")
            ev_type = gr.Dropdown(
                ["knee_irregularity", "pelvic_irregularity", "foot_irregularity", "note"],
                value="note", label="Type"
            )
            ev_note = gr.Textbox(label="Note (optional)")
            ev_add = gr.Button("Add Event at Current Time")
        with gr.Column():
            gr.Markdown("**Add Reflection**")
            refl_text = gr.Textbox(label="Your observation")
            refl_add = gr.Button("Save Note")

    with gr.Row():
        key_events_table = gr.Dataframe(
            value=pd.DataFrame(columns=["When", "Event", "Note", "time_s"]),
            interactive=False,
            elem_classes=["tbl-compact"],
        )
        reflections_table = gr.Dataframe(
            value=pd.DataFrame(columns=["When", "text", "time_s"]),
            interactive=False,
            elem_classes=["tbl-compact"],
        )

    gr.Markdown("### Summary")
    avgs = gr.HTML(averages_md())

    # --------- WIRES ----------
    def on_time_change(t, ev_json):
        t_disp = sec_to_mmss(t)
        (knee_txt, pelvic_txt, fs_txt,
         knee_fig, pelvic_fig, fs_fig,
         tl_fig, key_tab) = update_all(t, ev_json)
        return (
            t_disp,
            knee_txt, knee_spark.update(knee_fig),
            pelvic_txt, pelvic_spark.update(pelvic_fig),
            fs_txt, foot_spark.update(fs_fig),
            timeline_plot.update(tl_fig), key_tab
        )

    current_time.change(
        on_time_change,
        inputs=[current_time, events_state],
        outputs=[t_display,
                 knee_val, knee_spark,
                 pelvic_val, pelvic_spark,
                 foot_val, foot_spark,
                 timeline_plot, key_events_table]
    )

    back10.click(jump_back, inputs=[current_time], outputs=[current_time, t_display])
    fwd10.click(jump_forward, inputs=[current_time], outputs=[current_time, t_display])

    ev_add.click(
        add_event, inputs=[current_time, ev_type, ev_note, events_state], outputs=[events_state]
    ).then(
        on_time_change, inputs=[current_time, events_state],
        outputs=[t_display,
                 knee_val, knee_spark,
                 pelvic_val, pelvic_spark,
                 foot_val, foot_spark,
                 timeline_plot, key_events_table]
    )

    refl_add.click(
        add_reflection, inputs=[current_time, refl_text, reflections_state], outputs=[reflections_state]
    ).then(
        tables_for_reflections, inputs=[reflections_state], outputs=[reflections_table]
    )

    demo.load(
        fn=init_on_load,
        inputs=[events_state],
        outputs=[t_display,
                 knee_val, knee_spark,
                 pelvic_val, pelvic_spark,
                 foot_val, foot_spark,
                 timeline_plot, key_events_table]
    ).then(
        tables_for_reflections, inputs=[reflections_state], outputs=[reflections_table]
    )

if __name__ == "__main__":
    demo.launch()
