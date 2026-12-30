# LaneTrack

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DanishMalhi556/lanetrack-lane-detection/blob/main/LaneTrack.ipynb)

LaneTrack finds the painted lines on both sides of the car's lane in a driving video, follows them around curves and draws them as solid lines on top of the paint. It uses classical computer vision (OpenCV and NumPy) with no model training, and comes with a small Gradio web app.

![Both lane lines traced through a bend](assets/result_curve.jpg)

| Start of the clip | End of the clip | Highway with a dashed line |
| --- | --- | --- |
| ![Start](assets/result_start.jpg) | ![End](assets/result_end.jpg) | ![Highway](assets/result_highway.jpg) |

## How it works

1. **Resize** each frame to at most 1280 pixels wide.
2. **Threshold**: keep narrow stripes that are whiter or yellower than the road around them (LAB colour space) and sit next to a strong horizontal gradient.
3. **Region of interest**: keep only the road ahead, defined as ratios of the frame size.
4. **Bird's-eye view**: warp the road to a top-down view and drop blobs too short to be a line. The horizon is estimated once per video, and used only if it finds lanes in more frames than the default.
5. **Search**: find each line with sliding windows, then search around the previous fit in later frames.
6. **Fit** a second-degree polynomial to each line. A RANSAC vote picks the starting curve, so grass and dirt beside the line do not pull it away.
7. **Track**: smooth the fits over time, reject pairs that cross or have an implausible lane width, hold a lost line for 10 frames, then hide it.
8. **Draw** the curves back on the original frame and export an H.264 MP4 with the original frame rate and aspect ratio.

## Results

| Video | Frames | Left line found | Right line found |
| --- | --- | --- | --- |
| Forest road (`assets/sample_video.mp4`) | 289 | 100% | 99% |
| Highway (Udacity `project_video.mp4`) | 1260 | 100% | 99% |

These rates count the frames where a line was found. They do not measure how accurately it was placed, which was checked by eye on frames from across the forest clip and samples of the highway clip.

## Run it

**In Colab:** click the badge above, then choose **Runtime → Run all**. A CPU runtime is enough. The last code cell prints a public link to the app.

**On your computer** (Python 3.10 or newer):

```bash
git clone https://github.com/DanishMalhi556/lanetrack-lane-detection.git
cd lanetrack-lane-detection
pip install -r requirements.txt
python app.py
```

**From Python:**

```python
from lane_detector import Settings, process_video

result = process_video("input.mp4", "output.mp4", Settings(color=(255, 0, 0), thickness=10))
print(result)
```

## Files

| File | Purpose |
| --- | --- |
| `lane_detector.py` | Detection and tracking pipeline |
| `app.py` | Gradio web app |
| `LaneTrack.ipynb` | Colab notebook that shows every stage |
| `assets/` | Sample video, reference image and result screenshots |

## Limitations

- It expects a forward-facing daytime video filmed from a car. Night, rain, snow and heavy glare are not handled.
- A line is lost where the paint is worn away or covered, for example by fallen leaves.
- A second-degree curve cannot follow hairpins or S-bends within a single view.
- One camera angle is estimated per video. In a test with a drone clip, the lines were followed while the drone flew low and lost once it climbed.
- Videos are limited to 60 seconds, and audio is not kept.

## Sample video

`assets/sample_video.mp4` is an 11.6 second excerpt of `harder_challenge_video.mp4` from Udacity's [CarND-Advanced-Lane-Lines](https://github.com/udacity/CarND-Advanced-Lane-Lines) repository, which is published under the MIT License (copyright 2016-2018 Udacity, Inc.). The licence text is in [`assets/SAMPLE_VIDEO_LICENSE.txt`](assets/SAMPLE_VIDEO_LICENSE.txt).
