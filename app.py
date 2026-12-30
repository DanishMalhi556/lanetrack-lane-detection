"""LaneTrack web app: upload a driving video and get it back with the lane lines drawn."""

import re
import shutil
import tempfile
from pathlib import Path

import gradio as gr

from lane_detector import MAX_SECONDS, LaneTrackError, Settings, process_video

SAMPLE = Path(__file__).parent / "assets" / "sample_video.mp4"
SESSIONS = Path(tempfile.gettempdir()) / "lanetrack"

HERO = f"""
<section class="hero">
  <h1>LaneTrack</h1>
  <p>Upload a driving video and get it back with your lane lines traced on the road.</p>
  <ol>
    <li><b>Upload</b> a daytime clip filmed through the windscreen, up to {MAX_SECONDS} seconds.</li>
    <li><b>Choose</b> the line colour, the thickness and whether to fill the lane.</li>
    <li><b>Compare</b> the two videos, check the numbers and download the result.</li>
  </ol>
</section>
"""

CSS = """
.gradio-container { width: 100% !important; max-width: 1120px !important; margin: 0 auto !important; }
.hero { background: #24282e; color: #f4f5f6; border-radius: 12px; padding: 40px 44px 32px;
        border-left: 10px solid #e3202f; }
.hero h1 { color: #fff; font-size: 2.6rem; font-weight: 750; margin: 0 0 6px;
           letter-spacing: -0.02em; }
.hero p { color: #d5d9de; font-size: 1.15rem; margin: 0 0 24px; max-width: 46ch; }
.hero ol { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 24px;
           margin: 0; padding: 20px 0 0 18px; border-top: 3px dashed #6b727b; color: #d5d9de; }
.hero li { color: #d5d9de !important; list-style: decimal; }
.hero b { color: #fff !important; }
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 0; }
.stats div { background: var(--block-background-fill); border: 1px solid var(--border-color-primary);
             border-radius: 8px; padding: 14px 16px; }
.stats dt { color: var(--body-text-color-subdued); font-size: 0.85rem; }
.stats dd { color: var(--body-text-color); font-size: 1.45rem; font-weight: 650; margin: 2px 0 0;
            font-variant-numeric: tabular-nums; }
"""


def parse_color(value):
    """The colour picker returns '#rrggbb' or 'rgba(r, g, b, a)'."""
    if value.startswith("#"):
        return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5))
    return tuple(round(float(number)) for number in re.findall(r"[\d.]+", value)[:3])


def stats_html(result):
    stats = {
        "Frames processed": result.frames,
        "Left line detected": f"{result.left_rate:.0%}",
        "Right line detected": f"{result.right_rate:.0%}",
        "Processing speed": f"{result.fps:.1f} FPS",
        "Road direction": result.direction,
    }
    cards = "".join(f"<div><dt>{name}</dt><dd>{value}</dd></div>" for name, value in stats.items())
    return f'<dl class="stats">{cards}</dl>'


def session_folder(request):
    return SESSIONS / request.session_hash


def run(video, color, thickness, fill_lane, request: gr.Request, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video first, or try the sample.")
    folder = session_folder(request)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "lanetrack_result.mp4"
    settings = Settings(parse_color(color), int(thickness), fill_lane)
    try:
        result = process_video(video, target, settings,
                               lambda done: progress(done, desc="Tracking lane lines"))
    except LaneTrackError as error:
        raise gr.Error(str(error))
    return str(target), gr.DownloadButton(value=str(target), interactive=True), stats_html(result)


def clear_results():
    return None, gr.DownloadButton(value=None, interactive=False), ""


def delete_session(request: gr.Request):
    shutil.rmtree(session_folder(request), ignore_errors=True)


with gr.Blocks(title="LaneTrack") as demo:
    gr.HTML(HERO)
    with gr.Row():
        source = gr.Video(label="Original video", sources=["upload"], min_width=280)
        output = gr.Video(label="Processed video", interactive=False, min_width=280)
    with gr.Row():
        color = gr.ColorPicker(label="Line colour", value="#ff0000")
        thickness = gr.Slider(4, 24, value=10, step=1, label="Line thickness (pixels)")
        fill_lane = gr.Checkbox(label="Fill the lane area")
    with gr.Row():
        sample_button = gr.Button("Try sample video")
        run_button = gr.Button("Track lanes", variant="primary")
        download = gr.DownloadButton("Download result", interactive=False)
    stats = gr.HTML()

    inputs = [source, color, thickness, fill_lane]
    outputs = [output, download, stats]
    run_button.click(clear_results, None, outputs).then(run, inputs, outputs)
    sample_button.click(clear_results, None, outputs).then(
        lambda: str(SAMPLE), None, source).then(run, inputs, outputs)
    demo.unload(delete_session)


def launch(**options):
    theme = gr.themes.Base(primary_hue="red", neutral_hue="slate")
    return demo.queue().launch(
        theme=theme, css=CSS, max_file_size="300mb", allowed_paths=[str(SAMPLE)], **options)


if __name__ == "__main__":
    launch()
