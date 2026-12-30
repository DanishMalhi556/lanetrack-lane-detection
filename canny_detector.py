"""Straight lane lines from Canny edges and the Hough transform, for comparison."""

import time

import cv2
import imageio_ffmpeg
import numpy as np

BLUE = (255, 64, 0)  # BGR
LINE_THICKNESS = 10
WIDEST_FRAME = 1280

# The road area, as ratios of the frame size.
ROAD_TOP, ROAD_BOTTOM = 0.635, 0.955
ROAD_TOP_X = (0.41, 0.59)
ROAD_BOTTOM_X = (0.08, 0.92)

BLUR_SIZE = 5
CANNY_LOW, CANNY_HIGH = 50, 150
HOUGH_VOTES = 30
MIN_LENGTH = 70
MAX_GAP = 120  # joins the dashes of a broken line
MIN_SLOPE, MAX_SLOPE = 0.5, 3  # flatter segments are walls, shadows and other lanes
NEW_SHARE = 0.2  # how much of the new line is mixed into the smoothed line
KEEP_FRAMES = 10


def shrink(frame):
    """Make wide frames smaller and keep both sides even, which H.264 needs."""
    height, width = frame.shape[:2]
    scale = min(1, WIDEST_FRAME / width)
    size = int(width * scale) // 2 * 2, int(height * scale) // 2 * 2
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def canny_edges(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (BLUR_SIZE, BLUR_SIZE), 0)
    return cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)


def mask_road(edges):
    height, width = edges.shape
    (top_left, top_right), (bottom_left, bottom_right) = ROAD_TOP_X, ROAD_BOTTOM_X
    corners = [(bottom_left, ROAD_BOTTOM), (top_left, ROAD_TOP),
               (top_right, ROAD_TOP), (bottom_right, ROAD_BOTTOM)]
    road = np.zeros_like(edges)
    cv2.fillPoly(road, [np.int32([(x * width, y * height) for x, y in corners])], 255)
    return cv2.bitwise_and(edges, road)


def hough_segments(edges):
    found = cv2.HoughLinesP(edges, 1, np.pi / 180, HOUGH_VOTES,
                            minLineLength=MIN_LENGTH, maxLineGap=MAX_GAP)
    return np.zeros((0, 4)) if found is None else found.reshape(-1, 4).astype(float)


def split_sides(segments, width):
    """Left lines lean right and right lines lean left; ignore near-horizontal segments."""
    x1, y1, x2, y2 = segments.T
    slope = (y2 - y1) / np.where(x2 == x1, 1e-6, x2 - x1)
    steep = (np.abs(slope) > MIN_SLOPE) & (np.abs(slope) < MAX_SLOPE)
    middle = (x1 + x2) / 2
    return (segments[steep & (slope < 0) & (middle < width / 2)],
            segments[steep & (slope > 0) & (middle > width / 2)])


def average_line(segments, rows):
    """Extend every segment to the same two rows and average there; longer ones count more."""
    x1, y1, x2, y2 = segments.T
    weights = (x2 - x1) ** 2 + (y2 - y1) ** 2
    return np.array([np.average(x1 + (row - y1) * (x2 - x1) / (y2 - y1), weights=weights)
                     for row in rows])


class StraightLine:
    """One lane line, stored as its x position at the top and bottom of the road area."""

    def __init__(self):
        self.ends = None
        self.missed = 0

    def follow(self, segments, rows):
        """Mix in the new line, or keep the old one for a few frames when nothing is found."""
        if len(segments):
            new = average_line(segments, rows)
            old = new if self.ends is None else self.ends
            self.ends = NEW_SHARE * new + (1 - NEW_SHARE) * old
            self.missed = 0
        else:
            self.missed += 1
            if self.missed > KEEP_FRAMES:
                self.ends = None
        return len(segments) > 0


def track_straight(frame, lines, color=BLUE, thickness=LINE_THICKNESS):
    """Update both lines from one frame, draw them, and tell which were found."""
    height, width = frame.shape[:2]
    rows = ROAD_TOP * height, ROAD_BOTTOM * height
    sides = split_sides(hough_segments(mask_road(canny_edges(frame))), width)
    found = [line.follow(segments, rows) for line, segments in zip(lines, sides)]
    output = frame.copy()
    for line in lines:
        if line.ends is not None:
            top, bottom = np.int32(np.round(np.column_stack([line.ends, rows]))).tolist()
            cv2.line(output, top, bottom, color, thickness, cv2.LINE_AA)
    return output, found


def canny_writer(path, size, fps):
    writer = imageio_ffmpeg.write_frames(
        str(path), size, fps=fps, pix_fmt_in="bgr24", codec="libx264", macro_block_size=2,
        output_params=["-crf", "21", "-preset", "veryfast", "-movflags", "+faststart"],
    )
    writer.send(None)
    return writer


def process_canny(source, target, color=BLUE, thickness=LINE_THICKNESS, progress=None):
    """Save a copy of the video with straight lines; return the detection rates and speed."""
    capture = cv2.VideoCapture(str(source))
    fps, total = capture.get(cv2.CAP_PROP_FPS), capture.get(cv2.CAP_PROP_FRAME_COUNT)
    lines, hits, writer = (StraightLine(), StraightLine()), [], None
    start = time.perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame = shrink(frame)
            if writer is None:
                writer = canny_writer(target, frame.shape[1::-1], fps)
            output, found = track_straight(frame, lines, color, thickness)
            writer.send(output)
            hits.append(found)
            if progress:
                progress(min(len(hits) / total, 1))
    finally:
        capture.release()
        if writer:
            writer.close()
    left_rate, right_rate = np.mean(hits, axis=0).tolist()
    return {"frames": len(hits), "left_rate": left_rate, "right_rate": right_rate,
            "fps": len(hits) / (time.perf_counter() - start)}
