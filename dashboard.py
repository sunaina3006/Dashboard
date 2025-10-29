#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run Analysis dashboard (Gradio 5.49.1)

- Safe, defensive callbacks (no red 'Error' bubbles)
- Video auto-detection and helpful console logs
- Plotly figures returned directly (no .update)
"""

import os, io, math, traceback
from datetime import timedelta

import numpy as np
import pandas as pd

# ---- Plotly (friendly error if missing) ----
try:
    import plotly.graph_objects as go
except ModuleNotFoundError as e:
    raise SystemExit("Missing dependency: plotly\nInstall with:\n  python -m pip install plotly") from e

import gradio as gr

# =========================
# PATHS / CONFIG
# =========================
BASE_DIR = os.path.dirname(__file__)

# Prefer ./data, then project root, then ./Data, then /data (docker-ish)
POSSIBLE_DATA_DIRS = [
    os.path.join(BASE_DIR, "data"),
    BASE_DIR,
    os.path.join(BASE_DIR, "Data"),
    "/data",
]

def first_existing_dir(paths):
    for p in paths:
        if os.path.isdir(p):
            return p
    return BASE_DIR

DATA_DIR = first_existing_dir(POSSIBLE_DATA_DIRS)

# Try H.264 re-encoded video first; then fall back to common names
VIDEO_CANDIDATES = [
    os.path.join(BASE_DIR, "runner_output_single_h264.mp4"),
    os.path.join(DATA_DIR, "runner_output_single_h264.mp4"),
    os.path.join(BASE_DIR, "runner_output_single.mp4"),
    os.path.join(DATA_DIR, "runner_output_single.mp4"),
    os.path.join(BASE_DIR, "video.mp4"),
    os.path.join(DATA_DIR, "video.mp4"),
]
VIDEO_PATH = next((p for p in VIDEO_CANDIDATES if os.path.exists(p)), None)

FILES = {
    "frames": "runner_frames.csv",
    "steps": "runner_steps_single (1).csv",
    "summary": "runner_summary_single (1).csv",
    "events": "contact_events.csv",
}

# =========================
# LOAD + HARMONIZE
# =========================
def safe_read_csv(path, **kwargs) -> pd.DataFrame:
    if not os.path.exists(path):
        print(f"[load] missing: {path}", flush=True)
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, **kwargs)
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

    # ---- Normalize column names ----
    df_frames = df_frames.rename(columns={
        "time": "time_s",
        "time_sec": "time_s",
        "knee_flexion": "knee_flexion_deg",
        "pelvic_drop": "pelvic_drop_deg",
        "foot_strike_angle": "foot_strike_angle_deg",
        "foot_strike": "foot_strike_type",
    })
    for c in ["time_s", "knee_flexion_deg", "pelvic_drop_deg", "foot_strike_angle_deg"]:
        if c not in df_frames.columns:
            df_frames[c] = np.nan

    df_steps = df_steps.rename(columns={
        "time": "time_s",
        "cadence": "cadence_spm",
        "stride_length": "stride_length_m",
        "stride_len_m": "stride_length_m",
    })
    for c in ["time_s", "cadence_spm", "stride_length_m"]:
        if c not in df_steps.columns:
            df_steps[c] = np.nan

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
    for c in ["time_s", "event_type"]:
        if c not in df_events.columns:
            df_events[c] = np.nan
    if "note" not in df_events.columns:
        df_events["note"] = ""

    # ---- Numeric coercion ----
    for df, cols in [
        (df_frames, ["time_s", "knee_flexion_deg", "pelvic_drop_deg", "foot_strike_angle_deg"]),
        (df_steps,  ["time_s", "cadence_spm", "stride_length_m"]),
        (df_events, ["time_s"]),
    ]:
        for c in cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

    # ---- Clean & order ----
    if "time_s" in df_frames:
        df_frames = df_frames.dropna(subset=["time_s"]).sort_values("time_s")
    if "time_s" in df_steps:
        df_steps  = df_steps.dropna(subset=["time_s"]).sort_values("time_s")
    if "time_s" in df_events:
        df_events = df_events.dropna(subset=["time_s"]).sort_values("time_s")

    # ---- Duration ----
    duration = 0.0
    if not df_frames.empty and "time_s" in df_frames:
        duration = float(df_frames["time_s"].max())
    if not df_steps.empty and "time_s" in df_steps:
        duration = max(duration, float(df_steps["time_s"].max()))

    return df_frames, df_steps, df_summary, df_events, float(duration or 0.0)

FRAMES, STEPS, SUMMARY, EVENTS, DURATION = load_data()
print(f"[data] dir: {DATA_DIR}", flush=True)
print(f"[video] using: {VIDEO_PATH} exists? {bool(VIDEO_PATH and os.path.exists(VIDEO_PATH))}", flush=True)

# =========================
# HELPERS
# =========================
def sec_to_mmss(sec: float) -> str:
    if not isinstance(sec, (int, float)) or math.isnan(sec):
        return "00:00"
    m, s = divmod(max(0, int(sec)), 60)
    return f"{m:02d}:{s:02d}"

def nearest_row(df: pd.DataFrame, t: float, col="time_s") -> pd.Series:
    if df.empty or col not in df.columns:
        return pd.Series(dtype=float)
    return df.loc[(df[col] - t).abs().idxmin()]

def classify_foot_strike(angle: float) -> str:
    if pd.isna(angle):
        return "Unknown"
    if angle <= 5:
        return "Forefoot"
    if angle <= 15:
        return "Midfoot"
    return "Heel"

COLOR_MAP = {
    "foot_irregularity": "#e11d48",
    "knee_irregularity": "#16a34a",
    "pelvic_irregularity": "#f59e0b",
    "note": "#6b7280",
}
EVENT_NAME = {
    "foot_irregularity": "Irregular foot strike",
    "knee_irregularity": "Irregular knee flexion",
    "pelvic_irregularity": "Imbalanced (pelvic drop)",
    "note": "Note",
}

def empty_fig(title=None, h=100) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        height=h,
        margin=dict(l=2, r=2, t=18, b=2),
        title=title,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        showlegend=False,
    )
    return fig

def small_sparkline(x, y, title=None) -> go.Figure:
    # Return an empty fig if no data; prevents callback failure
    if x is None or y is None:
        return empty_fig(title, 90)
    try:
        if len(x) == 0 or len(y) == 0:
            return empty_fig(title, 90)
    except Exception:
        return empty_fig(title, 90)

    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines"))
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

    if events_df is not None and not events_df.empty and "time_s" in events_df.columns:
        for _, row in events_df.iterrows():
            color = COLOR_MAP.get(str(row.get("event_type", "note")), "#6b7280")
            fig.add_vline(x=float(row["time_s"]), line_color=color, line_width=2, opacity=0.9)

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
        xaxis=dict(title="Time (s)", range=[0, (xmax or 1.0) + 0.5]),
        yaxis=dict(title="Cadence (spm)"),
        yaxis2=dict(title="Stride Length (m)", overlaying="y", side="right"),
    )
    return fig

def _read_json_df(json_str: str, fallback_df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(json_str, str) and json_str.strip():
        try:
            return pd.read_json(io.StringIO(json_str))
        except Exception as ex:
            print("[json] read failed:", ex, flush=True)
            return fallback_df.copy()
    return fallback_df.copy()

# =========================
# CORE UPDATE
# =========================
def update_all(current_t, events_df_json):
    """Returns KPI texts, mini-charts, timeline, and key events table."""
    try:
        events_df = _read_json_df(events_df_json, EVENTS)

        row = nearest_row(FRAMES, float(current_t), "time_s")
        knee   = float(row.get("knee_flexion_deg", np.nan)) if not row.empty else np.nan
        pelvic = float(row.get("pelvic_drop_deg", np.nan))  if not row.empty else np.nan
        fs_ang = float(row.get("foot_strike_angle_deg", np.nan)) if not row.empty else np.nan
        fs_typ = row.get("foot_strike_type", None)
        if pd.isna(fs_typ) or not isinstance(fs_typ, str):
            fs_typ = classify_foot_strike(fs_ang)

        x = FRAMES["time_s"] if "time_s" in FRAMES else []
        knee_fig   = small_sparkline(x, FRAMES["knee_flexion_deg"] if "knee_flexion_deg" in FRAMES else [], "Knee Flexion")
        pelvic_fig = small_sparkline(x, FRAMES["pelvic_drop_deg"]   if "pelvic_drop_deg"   in FRAMES else [], "Pelvic Drop")
        fs_fig     = small_sparkline(x, FRAMES["foot_strike_angle_deg"] if "foot_strike_angle_deg" in FRAMES else [], "Foot Strike Angle")

        tl_fig = timeline_figure(float(current_t), events_df)

        if not events_df.empty and "time_s" in events_df.columns:
            display = events_df.copy()
            display["When"]  = display["time_s"].map(sec_to_mmss)
            display["Event"] = display["event_type"].map(lambda t: EVENT_NAME.get(str(t), "Note"))
            display["Note"]  = display.get("note", "")
            display = display[["When", "Event", "Note", "time_s"]].sort_values("time_s")
        else:
            display = pd.DataFrame(columns=["When", "Event", "Note", "time_s"])

        knee_txt   = f"{knee:.1f}°"   if not math.isnan(knee)   else "–"
        pelvic_txt = f"{pelvic:.1f}°" if not math.isnan(pelvic) else "–"
        fs_txt     = f"{fs_typ} ({fs_ang:.1f}°)" if not math.isnan(fs_ang) else fs_typ

        return knee_txt, pelvic_txt, fs_txt, knee_fig, pelvic_fig, fs_fig, tl_fig, display

    except Exception as ex:
        print("[update_all] error:", ex, flush=True)
        traceback.print_exc()
        # Return safe placeholders so the UI never fails
        return (
            "–", "–", "–",
            empty_fig("Knee Flexion", 90),
            empty_fig("Pelvic Drop", 90),
            empty_fig("Foot Strike Angle", 90),
            empty_fig("Timeline", 280),
            pd.DataFrame(columns=["When", "Event", "Note", "time_s"]),
        )

# =========================
# WRAPPED CALLBACKS (no red 'Error')
# =========================
def _safe_placeholders():
    return (
        "00:00",                        # t_display
        "–", empty_fig("Knee Flexion", 90),
        "–", empty_fig("Pelvic Drop", 90),
        "–", empty_fig("Foot Strike Angle", 90),
        empty_fig("Timeline", 280),
        pd.DataFrame(columns=["When", "Event", "Note", "time_s"]),
    )

def on_time_change(t, ev_json):
    try:
        t_disp = sec_to_mmss(t)
        (knee_txt, pelvic_txt, fs_txt,
         knee_fig,  pelvic_fig,  fs_fig,
         tl_fig,    key_tab) = update_all(t, ev_json)
        return (t_disp, knee_txt, knee_fig, pelvic_txt, pelvic_fig, fs_txt, fs_fig, tl_fig, key_tab)
    except Exception as ex:
        print("[on_time_change] error:", ex, flush=True)
        traceback.print_exc()
        return _safe_placeholders()

def init_on_load(ev_json):
    try:
        (knee_txt, pelvic_txt, fs_txt,
         knee_fig,  pelvic_fig,  fs_fig,
         tl_fig,    key_tab) = update_all(0.0, ev_json)
        return (sec_to_mmss(0.0), knee_txt, knee_fig, pelvic_txt, pelvic_fig, fs_txt, fs_fig, tl_fig, key_tab)
    except Exception as ex:
        print("[init_on_load] error:", ex, flush=True)
        traceback.print_exc()
        return _safe_placeholders()

def jump(current_t, delta):
    new_t = max(0.0, min(float(current_t) + float(delta), max(0.0, DURATION)))
    return new_t, sec_to_mmss(new_t)

def jump_back(t):    return jump(t, -10)
def jump_forward(t): return jump(t, +10)

def add_event(current_t, event_type, note, events_df_json):
    try:
        events_df = _read_json_df(events_df_json, EVENTS)
        new = pd.DataFrame([{"time_s": float(current_t), "event_type": event_type, "note": note}])
        events_df = pd.concat([events_df, new], ignore_index=True).sort_values("time_s")
        return events_df.to_json()
    except Exception as ex:
        print("[add_event] error:", ex, flush=True)
        traceback.print_exc()
        return EVENTS.to_json()

def add_reflection(current_t, text, reflections_df_json):
    try:
        base = pd.DataFrame(columns=["time_s", "text"])
        refl_df = _read_json_df(reflections_df_json, base)
        new = pd.DataFrame([{"time_s": float(current_t), "text": text}])
        refl_df = pd.concat([refl_df, new], ignore_index=True).sort_values("time_s")
        return refl_df.to_json()
    except Exception as ex:
        print("[add_reflection] error:", ex, flush=True)
        traceback.print_exc()
        return pd.DataFrame(columns=["time_s", "text"]).to_json()

def tables_for_reflections(reflections_df_json):
    try:
        base = pd.DataFrame(columns=["time_s", "text"])
        df = _read_json_df(reflections_df_json, base)
        if "time_s" in df.columns:
            view = df.copy()
            view["When"] = view["time_s"].map(sec_to_mmss)
            return view[["When", "text", "time_s"]]
        return base
    except Exception as ex:
        print("[tables_for_reflections] error:", ex, flush=True)
        traceback.print_exc()
        return pd.DataFrame(columns=["When", "text", "time_s"])

def averages_md():
    def get_avg(col, unit=""):
        if SUMMARY.empty or col not in SUMMARY.columns:
            return "–"
        v = SUMMARY[col].iloc[0]
        return "–" if pd.isna(v) else f"{float(v):.2f}{unit}"
    return f"""
<style>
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

# =========================
# BUILD UI (Gradio 5.49.1)
# =========================
with gr.Blocks(theme=gr.themes.Soft(), fill_height=True, title="Run Analysis") as demo:
    gr.Markdown("### Run Analysis &nbsp;&nbsp; <span style='color:#6b7280'>Session: from pre-recorded video</span>")

    # Helpful warnings in the UI if something is missing
    if not VIDEO_PATH:
        gr.Markdown("> ⚠️ No local video found. Place an H.264 MP4 named `runner_output_single_h264.mp4` "
                    "in the project root or `data/` folder. See console for searched paths.")
    for key, fname in FILES.items():
        p = os.path.join(DATA_DIR, fname)
        if not os.path.exists(p):
            gr.Markdown(f"> ⚠️ Missing data file: **{fname}** in **{DATA_DIR}**")

    # App state
    events_state = gr.State(value=EVENTS.to_json())
    reflections_state = gr.State(value=pd.DataFrame(columns=["time_s", "text"]).to_json())

    # Slider is source of truth for time
    current_time = gr.Slider(0, max(1.0, DURATION), value=0.0, step=0.04, label="Current time (s)")

    with gr.Row():
        with gr.Column(scale=3):
            video = gr.Video(value=VIDEO_PATH if VIDEO_PATH else None, show_label=False, height=380)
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
    current_time.change(
        on_time_change,
        inputs=[current_time, events_state],
        outputs=[t_display,
                 knee_val, knee_spark,
                 pelvic_val, pelvic_spark,
                 foot_val, foot_spark,
                 timeline_plot, key_events_table],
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
                 timeline_plot, key_events_table],
    )

    refl_add.click(
        add_reflection, inputs=[current_time, refl_text, reflections_state], outputs=[reflections_state]
    ).then(
        tables_for_reflections, inputs=[reflections_state], outputs=[reflections_table],
    )

    demo.load(
        fn=init_on_load,
        inputs=[events_state],
        outputs=[t_display,
                 knee_val, knee_spark,
                 pelvic_val, pelvic_spark,
                 foot_val, foot_spark,
                 timeline_plot, key_events_table],
    ).then(
        tables_for_reflections, inputs=[reflections_state], outputs=[reflections_table],
    )

if __name__ == "__main__":
    # No .queue() -> avoids "processing..." hang on v5 for this lightweight app
    demo.launch()
