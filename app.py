"""LaneTrack web app: upload a driving video and get it back with the lane lines drawn."""

import tempfile
from pathlib import Path

import streamlit as st

from lane_detector import MAX_SECONDS, LaneTrackError, Settings, process_video

ASSETS = Path(__file__).parent / "assets"
SAMPLE, SAVED_OUTPUT = ASSETS / "sample.mp4", ASSETS / "output.mp4"

STYLE = """
<style>
.block-container { max-width: 1200px; padding-top: 5rem; }
.hero { background: #24282e; color: #d5d9de; border-radius: 12px; padding: 32px 40px 26px;
        border-left: 10px solid #e3202f; }
.hero h1 { color: #fff; font-size: 2.5rem; font-weight: 750; letter-spacing: -0.02em;
           margin: 0 0 4px; padding: 0; }
.hero p { font-size: 1.1rem; margin: 0 0 20px; }
.hero ol { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
           gap: 8px 32px; margin: 0; padding: 18px 0 0 18px; border-top: 3px dashed #6b727b; }
.hero b { color: #fff; }
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
         gap: 12px; margin: 0 !important; padding: 0 !important; }
.stats div { border: 1px solid #d5d9de; border-radius: 8px; padding: 12px; }
.stats dt { font-size: 0.85rem; opacity: 0.75; }
.stats dd { font-size: 1.2rem; font-weight: 650; line-height: 1.25; margin: 2px 0 0 !important; }
</style>
"""

HERO = f"""
<section class="hero">
  <h1>LaneTrack</h1>
  <p>Upload a driving video and get it back with your lane lines traced on the road.</p>
  <ol>
    <li><b>Upload</b> a daytime windscreen clip of up to {MAX_SECONDS} seconds.</li>
    <li><b>Track</b>: it finds the paint, fits a curve to each line and follows it.</li>
    <li><b>Compare</b> the two videos, check the numbers and download the result.</li>
  </ol>
</section>
"""


def controls():
    """Show the upload and settings, and return the video to process, if any, with its settings."""
    upload = st.file_uploader(f"Your video (up to {MAX_SECONDS} seconds)", ["mp4", "mov", "webm"])
    color = st.color_picker("Line colour", "#ff0000")
    thickness = st.slider("Line thickness (pixels)", 4, 24, 10)
    fill_lane = st.checkbox("Fill the lane area")
    track = st.button("Track lanes", type="primary", disabled=upload is None, width="stretch")
    try_sample = st.button("Try sample video", width="stretch")

    settings = Settings(tuple(bytes.fromhex(color[1:])), thickness, fill_lane)
    if try_sample:
        return SAMPLE.read_bytes(), settings
    return (upload.getvalue() if track else None), settings


def track_lanes(video, settings):
    """Process the video in a temporary folder, which is deleted afterwards."""
    bar = st.progress(0.0, "Tracking lane lines")

    def show_progress(done):
        bar.progress(done, f"Tracking lane lines: {done:.0%}")

    try:
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "input", Path(folder) / "output.mp4"
            source.write_bytes(video)
            stats = process_video(source, target, settings, show_progress)
            return {"original": video, "processed": target.read_bytes(), "stats": stats}
    finally:
        bar.empty()


def show_result(result):
    original, processed = st.columns(2)
    original.markdown("**Original**")
    original.video(result["original"], format="video/mp4", autoplay=True, loop=True, muted=True)
    processed.markdown("**Processed**")
    processed.video(result["processed"], format="video/mp4", autoplay=True, loop=True, muted=True)
    if result["stats"]:
        st.html(stats_cards(result["stats"]))
    else:
        st.caption("This is the saved result for the sample video.")
    st.download_button("Download processed video", result["processed"], "lanetrack_result.mp4",
                       "video/mp4", on_click="ignore")


def stats_cards(stats):
    values = {
        "Frames processed": stats.frames,
        "Left line detected": f"{stats.left_rate:.0%}",
        "Right line detected": f"{stats.right_rate:.0%}",
        "Processing speed": f"{stats.fps:.1f} FPS",
        "Road direction": stats.direction,
    }
    cards = "".join(f"<div><dt>{name}</dt><dd>{value}</dd></div>" for name, value in values.items())
    return f'<dl class="stats">{cards}</dl>'


st.set_page_config("LaneTrack", "🛣️", layout="wide")
st.html(STYLE + HERO)
left, right = st.columns([1, 2.6], gap="large")
with left:
    video, settings = controls()
with right:
    if video is not None:
        try:
            st.session_state.result = track_lanes(video, settings)
        except LaneTrackError as error:
            st.session_state.pop("result", None)
            st.error(str(error))
    show_result(st.session_state.get("result") or {
        "original": SAMPLE.read_bytes(), "processed": SAVED_OUTPUT.read_bytes(), "stats": None})
