# Demo guide

## Before class

- Open the live app about 10 minutes early. A free Streamlit app goes to sleep when nobody uses it and needs a minute to wake up.
- Open the Colab notebook in a second tab. The output video is already saved in it.
- Copy the project folder to your laptop, so you can present without internet.

## 3-minute script

**0:00 - The problem (30 seconds).** "Driver assistance systems need to know where the lane is. LaneTrack takes a normal driving video and marks both lane lines. It uses classical computer vision, so there is no trained model."

**0:30 - The result (40 seconds).** Show the live app. The saved results of both methods are already playing side by side. Point to the red one, polynomial fitting, which is the main method. "The left line is solid yellow and the right line is dashed white. On the straight road the lines are straight. When the road bends, they bend with it, and they reach down to the bonnet of the car."

**1:10 - How it works (60 seconds).** Open the images in `assets/stages` one by one and say one sentence for each, using the table below.

**2:10 - Live run (35 seconds).** Leave **Polynomial fitting** selected and click **Process**. It uses the sample video when nothing is uploaded. While it runs: "Every frame goes through the same steps, one at a time." When it finishes, point to the detection rates and the road direction. In a test on the live app this took about 10 seconds. A busy server can be slower, so start talking about the code if you have to wait. The saved results stay on screen meanwhile.

**2:45 - Limits (15 seconds).** "It needs daylight and visible paint. Night, rain and very sharp bends would need more work or a trained model."

## The pipeline, step by step

| Step | Simple explanation | Image |
| --- | --- | --- |
| 1. Input frame | One picture from the video, at most 1280 pixels wide. | [1_input.jpg](assets/stages/1_input.jpg) |
| 2. Threshold mask | Keep only narrow stripes that are whiter or yellower than the road beside them and have sharp edges. Trees also pass, which is why step 3 is needed. | [2_threshold_mask.jpg](assets/stages/2_threshold_mask.jpg) |
| 3. Region of interest | Ignore everything except the road ahead. | [3_region_of_interest.jpg](assets/stages/3_region_of_interest.jpg) |
| 4. Bird's-eye view | Look at the road from above. Lines that seem to meet in the distance become almost parallel. Small specks are removed. | [4_birds_eye_view.jpg](assets/stages/4_birds_eye_view.jpg) |
| 5. Curve fit | Collect the pixels of each line and fit the curve x = ay² + by + c. | [5_curve_fit.jpg](assets/stages/5_curve_fit.jpg) |
| 6. Final overlay | Warp the curves back to the camera view and draw them on the paint. | [6_final_overlay.jpg](assets/stages/6_final_overlay.jpg) |

## Comparing the two methods

The project also contains a simpler method, Canny + Hough, which draws blue lines. There are three ways to show both results side by side:

- **App, without waiting:** open the app. The saved results of both methods are the first thing you see.
- **App, live:** choose **Compare both** and click **Process**. The methods run one after the other, each with its own progress bar. This took 17 seconds in a test on the live app, so start it before you explain the table below. Afterwards the app shows a table with the detection rates and speed of each method.
- **Notebook:** the last cell plays both results in one video, so they always stay in step.

| | Canny + Hough (blue) | Polynomial fitting (red) |
| --- | --- | --- |
| How it works | Finds edges in a grey picture, finds straight segments, and averages them into one straight line per side. | Finds paint by colour, looks at the road from above, and fits a curve to each line. |
| Straight, dark asphalt (0 to 5.6 s) | Very good. Both lines are on the paint. | Very good. Both lines are on the paint. |
| Straight, pale bridge (5.6 to 8 s) | Finds the yellow line in only 48% of frames. In between, the old line is held. | Finds both lines in every frame. The bump moves them to the edge of the paint for a moment. |
| Entering the curve (8 to 9.4 s) | The left line is beside the paint. It followed marks on the bridge and returns slowly. | Both lines are on the paint. |
| In the curve (9.4 to 12 s) | Close to the paint, but straight, so it misses the bend at the far end. | The lines bend with the paint. |

**What to say:** "On dark, straight road the simple method is just as good. It has trouble on the pale bridge, and it cannot bend in the curve." Pause the notebook's side-by-side video at about 8.6 seconds and point to the yellow line. Then pause at about 10.4 seconds and point to the far end of the lines.

| Canny + Hough step | Image |
| --- | --- |
| Canny edges | [canny_edges.jpg](assets/stages/canny_edges.jpg) |
| Hough segments and the averaged lines | [hough_lines.jpg](assets/stages/hough_lines.jpg) |

## 10 likely questions

1. **Why did you not use deep learning?** The task allowed no training. Classical methods need no dataset or GPU, and every step can be explained and checked.
2. **Why LAB colour space and not RGB?** LAB separates brightness from colour. White paint stands out in the brightness channel and yellow paint in the blue-yellow channel, even when the light changes.
3. **Why do you need the bird's-eye view?** In the camera view, parallel lines meet at the horizon, which hides the real shape of the road. From above, a curve is a simple curve.
4. **Why a second-degree polynomial?** It is the simplest curve that can bend. A straight line cannot follow a curve, and a higher degree starts to follow noise.
5. **What is a sliding window search?** Start at the bottom, where the mask has the most line pixels. Collect the pixels in a small window, move the window to their centre, and repeat upwards. Later frames search near the previous curve, which is faster.
6. **How do you handle the gaps in a dashed line?** Each line is fitted to the paint of the last few frames, not only the current one. A dash that just passed still holds the near end of the line in place.
7. **How do you stop flicker without the lines lagging behind?** Older paint fades out gradually. If both lines move the same way, the road has really moved, so older paint fades faster. If they move in opposite directions, the camera has only bounced.
8. **What is RANSAC?** It draws curves through three random pixels many times and keeps the curve that most other pixels agree with. Stray pixels cannot pull the line away.
9. **What happens when a line is not visible?** The last good curve is held for 10 frames and then hidden. Pairs that cross or are too close or too far apart are rejected.
10. **How accurate is it?** Both lines were found in all 300 frames of the sample. That only counts detections, so I also checked the frames by eye. The weakest moment is the bump onto the bridge at 6 seconds, where the lines sit on the edge of the paint for a few frames.

## 3 questions about Canny and Hough

1. **What does Canny do, and why are there two thresholds?** Canny marks places where the brightness changes sharply. Changes above the high threshold (150) are edges. Changes between the low (50) and high thresholds count only if they touch a strong edge, which removes noise but keeps lines connected.
2. **How does the Hough transform find a line?** Every edge pixel votes for all the straight lines that could pass through it. Lines with many votes are real lines in the picture. `cv2.HoughLinesP` returns them as segments with a start and an end.
3. **Why does Canny + Hough do worse here?** There are two reasons. It works in grey, so it often loses the yellow paint on the pale bridge and follows other marks, and this error is still visible when the curve starts. It also gives one straight line per side, and a straight line cannot bend.

## If the internet fails

1. Open `assets/output.mp4` and `assets/output_canny.mp4` from the project folder. They play in any video player.
2. Use the images in `assets/stages` and `assets/frames` to explain the steps.
3. The app also shows both saved results without processing anything. To run it offline, run these commands in the project folder. Do the first one at home, because it needs internet:

   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```

4. If only the live app fails, open the Colab notebook. If Colab is slow, show the notebook's saved output without running it.
