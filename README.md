# LaneTrack

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DanishMalhi556/lanetrack-lane-detection/blob/main/LaneTrack.ipynb)

**Live app:** <https://lanetrack-lane-detection.streamlit.app/>

LaneTrack finds the painted lines on both sides of the car's lane in a driving video, follows them from a straight road into a curve, and draws them as solid red lines on top of the paint. It uses classical computer vision (OpenCV and NumPy) with no model training. A second method, Canny + Hough, is included for comparison.

![Both lane lines followed into a curve](assets/frames/5_curve.jpg)

| Straight road | Curve begins | End of the clip |
| --- | --- | --- |
| ![Straight](assets/frames/2_straight.jpg) | ![Curve begins](assets/frames/4_curve_begins.jpg) | ![End](assets/frames/7_curve_end.jpg) |

## How it works

These are the steps of the main method, polynomial fitting. The second method is described under [Comparison with Canny + Hough](#comparison-with-canny--hough).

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

These rates count the frames where a line was found, not how accurately it was placed. Placement was checked by eye on frames from the whole clip. Measured evenly down the picture, 95% of points were within about 7 pixels of the detected paint in a 1280 pixel wide frame.

## Comparison with Canny + Hough

`canny_detector.py` is a second, simpler method, run on the same sample video.

- **Canny + Hough (blue):** turn the frame grey, blur it, find edges with Canny, keep the road area, find straight segments with the Hough transform, and average them into one straight line per side.
- **Polynomial fitting (red):** the method described above. It uses colour, a bird's-eye view and a curve for each line.

| | Canny + Hough | Polynomial fitting |
| --- | --- | --- |
| Entering the curve, 8.6 s | ![Blue line left of the yellow paint](assets/frames/compare_canny_8.6s.jpg) | ![Red line on the yellow paint](assets/frames/compare_polynomial_8.6s.jpg) |
| In the curve, 10.4 s | ![Straight blue lines close to the paint](assets/frames/compare_canny_10.4s.jpg) | ![Red lines bending with the paint](assets/frames/compare_polynomial_10.4s.jpg) |

Each cell gives the left line, then the right line. The error is the distance to the paint that 95% of points stay within, in pixels.

| Part of the sample | Canny + Hough: found | Canny + Hough: error | Polynomial: found | Polynomial: error |
| --- | --- | --- | --- | --- |
| Straight, dark asphalt (0 to 5.6 s) | 100%, 100% | 5, 7 | 100%, 100% | 6, 4 |
| Straight, pale bridge (5.6 to 8 s) | 48%, 100% | 31, 23 | 100%, 100% | 9, 9 |
| Entering the curve (8 to 9.4 s) | 97%, 100% | 37, 13 | 100%, 100% | 9, 6 |
| In the curve (9.4 to 12 s) | 100%, 100% | 8, 5 | 100%, 100% | 4, 2 |

- **Straight road:** on dark asphalt both methods work equally well. On the pale bridge, Canny often loses the yellow line. In grey, that paint is only about 25 levels brighter than the concrete, compared with about 124 on asphalt.
- **Entering the curve:** the blue line is clearly beside the yellow paint. At the end of the bridge it followed marks on the concrete, and the smoothing makes it return slowly.
- **In the curve:** the blue line is close again, but it stays straight, so it misses the bend at the far end by about 4 pixels on the left. The red line bends with the paint. This curve is gentle, so the difference is small.
- **Fairness:** the Canny settings were chosen by comparing more than a thousand combinations on this video. The paint positions used for the error come from the colour mask of the polynomial method, which may favour that method slightly.

## The web app

The app opens with the saved results of both methods on the sample video. Upload your own clip or keep the sample, choose a **Detection method**, and press **Process**:

| Choice | What you get |
| --- | --- |
| Polynomial fitting (default) | The original and the processed video, detection rates, speed and road direction. The lane area can be filled. |
| Canny + Hough | The original and the processed video, detection rates and speed. |
| Compare both | Both processed videos side by side, a download button for each, and a table with detection rates and speed. The methods run one after the other. |

You can set the line thickness, and a colour for each method (red and blue by default). A result stays on screen until you press **Process** again. The settings are locked while a video is being processed.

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
| `LaneTrack.ipynb` | Colab notebook with the code and output video of both methods |
| `lane_detector.py` | Polynomial fitting method |
| `canny_detector.py` | Canny + Hough method |
| `app.py` | Streamlit web app, which uses both methods |
| `requirements.txt`, `packages.txt`, `.streamlit/` | App setup for Streamlit Community Cloud |
| `DEMO_GUIDE.md` | Presentation script and likely questions |
| `assets/` | Sample video, both output videos, stage images and output frames |

## Limitations

- It expects a daytime video from a forward-facing camera in a car. Night, rain, snow and heavy glare are not handled.
- The camera angle is assumed, not measured, so a camera that points much higher or lower than usual gives poor results.
- After a strong bump the lines can sit on the edge of the paint for a few frames. This happens at 6 seconds in the sample, where the car drives onto a bridge.
- A line is lost where the paint is worn away or covered. A second-degree curve cannot follow hairpins or S-bends.
- The app accepts videos of up to 30 seconds and 50 MB. Audio is not kept.

## Sample video

`assets/sample.mp4` is a continuous 12 second section (16.3 s to 28.3 s) of the project's input video. The input file is identical, byte for byte, to `project_video.mp4` in Udacity's [CarND-Advanced-Lane-Lines](https://github.com/udacity/CarND-Advanced-Lane-Lines) repository, which is published under the MIT License. The licence text is in [`assets/SAMPLE_VIDEO_LICENSE.txt`](assets/SAMPLE_VIDEO_LICENSE.txt).
