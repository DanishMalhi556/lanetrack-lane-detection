# LaneTrack

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DanishMalhi556/lanetrack-lane-detection/blob/main/LaneTrack.ipynb)

**Live app:** _link to be added after deployment_

LaneTrack finds the painted lines on both sides of the car's lane in a driving video, follows them from a straight road into a curve, and draws them as solid red lines on top of the paint. It uses classical computer vision (OpenCV and NumPy) with no model training.

![Both lane lines followed into a curve](assets/frames/5_curve.jpg)

| Straight road | Curve begins | End of the clip |
| --- | --- | --- |
| ![Straight](assets/frames/2_straight.jpg) | ![Curve begins](assets/frames/4_curve_begins.jpg) | ![End](assets/frames/7_curve_end.jpg) |

## How it works

1. **Resize** each frame to at most 1280 pixels wide.
2. **Threshold**: keep narrow stripes that are whiter or yellower than the road around them (LAB colour space) and sit next to a strong gradient.
3. **Region of interest**: keep only the road ahead, defined as ratios of the frame size.
4. **Bird's-eye view**: warp the road to a top-down view, and drop blobs too short to be a line.
5. **Search**: find each line with sliding windows, then search around the previous curve in later frames.
6. **Fit** a second-degree polynomial to each line. A RANSAC vote ignores pixels that are not part of the stripe.
7. **Smooth**: fit each line to the paint of recent frames, with older paint fading out. This bridges the gaps between dashes. Older paint fades faster when the road really moves, and small sudden bends on a straight road are treated as camera bounce.
8. **Check**: reject lines that cross or are an implausible distance apart. Hold a lost line for 10 frames, then hide it.
9. **Draw** the curves back on the original frame and export an H.264 MP4 with the original frame rate and aspect ratio.

An image of each stage is in [`assets/stages`](assets/stages), and [`DEMO_GUIDE.md`](DEMO_GUIDE.md) explains them one by one.

## Result on the sample video

| Frames | Left line found | Right line found | Road direction |
| --- | --- | --- | --- |
| 300 | 100% | 100% | Straight, then right curve |

These rates count the frames where a line was found, not how accurately it was placed. Placement was checked by eye on frames from the whole clip. Measured against the detected paint, 95% of points were within about 4 pixels in a 1280 pixel wide frame.

## Run it

**In Colab:** click the badge above, then choose **Runtime → Run all**. A free CPU runtime is enough.

**The web app on your computer** (Python 3.11 or newer):

```bash
git clone https://github.com/DanishMalhi556/lanetrack-lane-detection.git
cd lanetrack-lane-detection
pip install -r requirements.txt
streamlit run app.py
```

## Files

| File | Purpose |
| --- | --- |
| `LaneTrack.ipynb` | Colab notebook with the detection code and the output video |
| `lane_detector.py` | The same detection code as a module |
| `app.py` | Streamlit web app |
| `requirements.txt`, `packages.txt`, `.streamlit/` | App setup for Streamlit Community Cloud |
| `DEMO_GUIDE.md` | Presentation script and likely questions |
| `assets/` | Sample video, output video, stage images and output frames |

## Limitations

- It expects a daytime video from a forward-facing camera in a car. Night, rain, snow and heavy glare are not handled.
- The camera angle is assumed, not measured, so a camera that points much higher or lower than usual gives poor results.
- After a strong bump the lines can sit on the edge of the paint for a few frames. This happens at 6 seconds in the sample, where the car drives onto a bridge.
- A line is lost where the paint is worn away or covered. A second-degree curve cannot follow hairpins or S-bends.
- The app accepts videos of up to 30 seconds and 50 MB. Audio is not kept.

## Sample video

`assets/sample.mp4` is a continuous 12 second section (16.3 s to 28.3 s) of the project's input video. The input file is identical, byte for byte, to `project_video.mp4` in Udacity's [CarND-Advanced-Lane-Lines](https://github.com/udacity/CarND-Advanced-Lane-Lines) repository, which is published under the MIT License. The licence text is in [`assets/SAMPLE_VIDEO_LICENSE.txt`](assets/SAMPLE_VIDEO_LICENSE.txt).
