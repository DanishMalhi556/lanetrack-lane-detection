"""LaneTrack web app: draw the lane lines on a driving video with one method or both."""

import tempfile
from functools import partial
from pathlib import Path

import streamlit as st

from canny_detector import process_canny
from lane_detector import (MAX_SECONDS, MIN_DETECTION_RATE, LaneTrackError, Result, Settings,
                           open_video, process_video)

ASSETS = Path(__file__).parent / "assets"
SAMPLE = ASSETS / "sample.mp4"

POLYNOMIAL, CANNY, COMPARE = "Polynomial fitting", "Canny + Hough", "Compare both"
CHOICES = {
    POLYNOMIAL: "Finds paint by colour, looks from above and fits a curve to each line.",
    CANNY: "Finds edges in grey and averages them into one straight line per side.",
    COMPARE: "Runs both methods, one after the other, on the same video.",
}
COLORS = {POLYNOMIAL: "#ff0000", CANNY: "#0040ff"}
SAVED = {POLYNOMIAL: ASSETS / "output.mp4", CANNY: ASSETS / "output_canny.mp4"}
FILE_NAMES = {POLYNOMIAL: "lanetrack_polynomial.mp4", CANNY: "lanetrack_canny.mp4"}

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
    <li><b>Upload</b> a daytime windscreen clip of up to {MAX_SECONDS} seconds,
        or use the sample.</li>
    <li><b>Choose</b> a detection method, or compare both.</li>
    <li><b>Process</b> it, check the numbers and download the result.</li>
  </ol>
</section>
"""


def request_run():
    st.session_state.run = True


def controls(running):
    """Show the upload and settings, locked during a run, and return their values."""
    upload = st.file_uploader(f"Your video (up to {MAX_SECONDS} seconds)", ["mp4", "mov", "webm"],
                              disabled=running)
    st.caption(f"**Process** will use {'your video' if upload else 'the sample video'}.")
    choice = st.radio("Detection method", CHOICES, captions=CHOICES.values(), disabled=running)
    methods = [POLYNOMIAL, CANNY] if choice == COMPARE else [choice]
    colors = {method: st.color_picker(f"Line colour: {method}", COLORS[method], disabled=running)
              for method in methods}
    thickness = st.slider("Line thickness (pixels)", 4, 24, 10, disabled=running)
    fill_lane = choice == POLYNOMIAL and st.checkbox("Fill the lane area", disabled=running)
    st.button("Process", type="primary", on_click=request_run, disabled=running, width="stretch")
    settings = {method: Settings(tuple(bytes.fromhex(color[1:])), thickness, fill_lane)
                for method, color in colors.items()}
    return upload, settings


def check_video(path):
    """Stop with a clear message if the video is unreadable or too long."""
    capture, _, _ = open_video(path)
    readable, _ = capture.read()
    capture.release()
    if not readable:
        raise LaneTrackError("No frames could be read from this video.")


def run_method(method, source, target, settings, progress):
    if method == POLYNOMIAL:
        return process_video(source, target, settings, progress)
    rates = process_canny(source, target, settings.color[::-1], settings.thickness, progress)
    stats = Result(**rates, direction=None)
    if max(stats.left_rate, stats.right_rate) < MIN_DETECTION_RATE:
        raise LaneTrackError("No visible lane lines were found in this video.")
    return stats


def show_progress(bar, method, done):
    bar.progress(done, f"{method}: {done:.0%}")


def process(video, settings):
    """Run each chosen method in turn, in a temporary folder that is deleted afterwards."""
    bars = {method: st.progress(0.0, f"{method}: waiting") for method in settings}
    outputs, problems = {}, {}
    with tempfile.TemporaryDirectory() as folder:
        source, target = Path(folder) / "input", Path(folder) / "output.mp4"
        source.write_bytes(video)
        check_video(source)
        for method, bar in bars.items():
            progress = partial(show_progress, bar, method)
            try:
                stats = run_method(method, source, target, settings[method], progress)
                outputs[method] = target.read_bytes(), stats
            except LaneTrackError as error:
                problems[method] = str(error)
    if not outputs:
        raise LaneTrackError(problems.popitem()[1])
    original = video if len(settings) == 1 else None
    return {"original": original, "outputs": outputs, "problems": problems}


def saved_result():
    outputs = {method: (path.read_bytes(), None) for method, path in SAVED.items()}
    return {"original": None, "outputs": outputs, "problems": {}}


def show_video(column, title, video):
    column.markdown(f"**{title}**")
    column.video(video, format="video/mp4", autoplay=True, loop=True, muted=True)


def show_result(result):
    """Show one method beside the original video, or both methods side by side."""
    first, second = st.columns(2)
    columns = {POLYNOMIAL: first, CANNY: second}
    if result["original"]:
        show_video(first, "Original", result["original"])
        columns = dict.fromkeys(columns, second)
    for method, (video, _) in result["outputs"].items():
        show_video(columns[method], method, video)
        columns[method].download_button(f"Download {method} video", video, FILE_NAMES[method],
                                        "video/mp4", on_click="ignore")
    for method, problem in result["problems"].items():
        columns[method].markdown(f"**{method}**")
        columns[method].error(problem)

    stats = {method: stats for method, (_, stats) in result["outputs"].items() if stats}
    if not stats:
        st.caption("These are the saved results for the sample video.")
    elif result["original"]:
        st.html(stats_cards(*stats.values()))
    else:
        st.markdown(stats_table(stats))


def stats_cards(stats):
    values = {
        "Frames processed": stats.frames,
        "Left line detected": f"{stats.left_rate:.0%}",
        "Right line detected": f"{stats.right_rate:.0%}",
        "Processing speed": f"{stats.fps:.1f} FPS",
    }
    if stats.direction:
        values["Road direction"] = stats.direction
    cards = "".join(f"<div><dt>{name}</dt><dd>{value}</dd></div>" for name, value in values.items())
    return f'<dl class="stats">{cards}</dl>'


def stats_table(stats):
    rows = [f"| {method} | {one.left_rate:.0%} | {one.right_rate:.0%} | {one.fps:.1f} FPS |"
            for method, one in stats.items()]
    return "\n".join(["| Method | Left line detected | Right line detected | Processing speed |",
                      "| --- | --- | --- | --- |", *rows])


st.set_page_config("LaneTrack", "🛣️", layout="wide")
st.html(STYLE + HERO)
running = st.session_state.pop("run", False)
if running:
    st.session_state.pop("error", None)
left, right = st.columns([1, 2.6], gap="large")
with left:
    upload, settings = controls(running)
with right:
    status = st.container()
    if "error" in st.session_state:
        status.error(st.session_state.error)
    show_result(st.session_state.get("result") or saved_result())

if running:
    try:
        with status:
            st.session_state.result = process(upload.getvalue() if upload else SAMPLE.read_bytes(),
                                              settings)
    except LaneTrackError as error:
        st.session_state.pop("result", None)
        st.session_state.error = str(error)
    st.rerun()
