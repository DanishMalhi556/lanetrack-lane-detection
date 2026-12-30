"""LaneTrack: lane line detection and tracking with OpenCV and NumPy."""

import time
from collections import Counter, deque
from dataclasses import dataclass

import cv2
import imageio_ffmpeg
import numpy as np

MAX_WIDTH = 1280
MAX_SECONDS = 30
MIN_DETECTION_RATE = 0.1

# The road starts at the horizon. Both are ratios, so any frame size works.
HORIZON = 0.59
FAR = 0.11  # top of the bird's-eye view: 0 is the horizon, 1 is the bottom of the frame

# Bird's-eye view: the lane becomes a rectangle between these two columns.
BIRD_W, BIRD_H = 640, 720
LANE_LEFT, LANE_RIGHT = 192, 448
LANE_WIDTH = LANE_RIGHT - LANE_LEFT

WINDOWS = 12
MARGIN = 35  # search distance around a line
STRIPE = 15  # paint lies this close to its fitted curve
MIN_PIXELS = 150
FADE = 0.6  # share of the older paint dropped when a whole line is visible
SETTLE = 3  # sideways movement, in bird's-eye pixels, that makes older paint out of date
STEADY = 0.1  # how strongly the bend of a nearly straight road is held steady
GENTLE = 0.2  # a bend this small, in lane widths, counts as nearly straight
HOLD_FRAMES = 10
SPAN_FRAMES = 20
CURVE_THRESHOLD = 0.04


class LaneTrackError(Exception):
    """A problem with the video that the user can act on."""


@dataclass
class Settings:
    color: tuple = (255, 0, 0)  # RGB
    thickness: int = 10
    fill_lane: bool = False


@dataclass
class Result:
    frames: int
    left_rate: float
    right_rate: float
    fps: float
    direction: str


# ---------------------------------------------------------------- image stages


def resize(frame):
    height, width = frame.shape[:2]
    scale = min(1, MAX_WIDTH / width)
    # H.264 needs even dimensions.
    size = (int(width * scale) // 2 * 2, int(height * scale) // 2 * 2)
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def threshold(frame):
    """Keep narrow stripes that are whiter or yellower than the road around them."""
    lightness, _, yellowness = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
    stripe = cv2.getStructuringElement(cv2.MORPH_RECT, (frame.shape[1] // 16, 1))
    white = cv2.morphologyEx(lightness, cv2.MORPH_TOPHAT, stripe) > 30
    yellow = cv2.morphologyEx(yellowness, cv2.MORPH_TOPHAT, stripe) > 18
    gradient = np.abs(cv2.Sobel(lightness, cv2.CV_32F, 1, 0, ksize=3)) > 50
    gradient |= np.abs(cv2.Sobel(yellowness, cv2.CV_32F, 1, 0, ksize=3)) > 30
    edges = cv2.dilate(gradient.astype(np.uint8), np.ones((3, frame.shape[1] // 50), np.uint8))
    return ((white | yellow) & (edges > 0)).astype(np.uint8) * 255


def road_points(points, shape):
    """Turn (x ratio, depth) into pixels; depth is 0 at the horizon and 1 at the bottom."""
    return np.float32([(x * shape[1], (HORIZON + depth * (1 - HORIZON)) * shape[0])
                       for x, depth in points])


def region_of_interest(mask):
    corners = [(0, 1), (0, 0.5), (0.35, FAR - 0.02), (0.65, FAR - 0.02), (1, 0.5), (1, 1)]
    region = np.zeros_like(mask)
    cv2.fillPoly(region, [road_points(corners, mask.shape).astype(np.int32)], 255)
    return cv2.bitwise_and(mask, region)


def bird_transform(shape):
    far, near = (0.88 * depth * (1 - HORIZON) for depth in (FAR, 1))  # half a lane
    corners = [(0.5 - far, FAR), (0.5 + far, FAR), (0.5 + near, 1), (0.5 - near, 1)]
    target = np.float32(
        [(LANE_LEFT, 0), (LANE_RIGHT, 0), (LANE_RIGHT, BIRD_H), (LANE_LEFT, BIRD_H)]
    )
    return cv2.getPerspectiveTransform(road_points(corners, shape), target)


def to_bird_view(image, matrix):
    return cv2.warpPerspective(image, matrix, (BIRD_W, BIRD_H), flags=cv2.INTER_LINEAR)


def remove_specks(mask):
    """Drop blobs too short to be a painted line, such as grass and road texture."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 100).astype(np.uint8))
    keep = stats[:, cv2.CC_STAT_HEIGHT] > BIRD_H * 0.05
    keep[0] = False
    return keep[labels].astype(np.uint8) * 255


# ---------------------------------------------------------------- line search
# Curves are x = a*y^2 + b*y + c, with y from 0 (far) to 1 (near) in the bird's-eye view.


def find_bases(mask, left_fit, right_fit, lane_width):
    """Pick the two strongest histogram peaks that are about one lane apart."""
    histogram = np.sum(mask[BIRD_H // 2:] > 0, axis=0).astype(np.float32)
    histogram = cv2.GaussianBlur(histogram[None], (31, 1), 0)[0]
    columns = np.arange(0, BIRD_W, 4)
    lefts, rights = (
        columns if fit is None else np.clip([int(np.polyval(fit, 0.8))], 0, BIRD_W - 1)
        for fit in (left_fit, right_fit)
    )
    left, right = np.meshgrid(lefts, rights, indexing="ij")
    gap = right - left
    score = histogram[left] + histogram[right]
    expected = lane_width or LANE_WIDTH
    score -= 0.2 * np.abs((left + right) / 2 - BIRD_W / 2) + 0.2 * np.abs(gap - expected)
    score[(gap < (0.7 if lane_width else 0.35) * expected) | (gap > 1.4 * expected)] = -np.inf
    best = np.unravel_index(np.argmax(score), score.shape)
    return left[best], right[best]


def sliding_windows(ys, xs, base):
    """Follow one line upwards from its base, window by window."""
    picked, x, step = [], base, 0
    for window in reversed(range(WINDOWS)):
        inside = np.flatnonzero((ys * WINDOWS // 1 == window) & (np.abs(xs - x) < MARGIN))
        picked.append(inside)
        if len(inside) > 40:
            center = xs[inside].mean()
            step = 0.5 * step + 0.5 * (center - x)
            x = center
        x += step
    picked = np.concatenate(picked)
    return ys[picked], xs[picked]


def near_fit(ys, xs, fit):
    near = np.abs(xs - np.polyval(fit, ys)) < MARGIN
    return ys[near], xs[near]


def vote_curve(ys, xs, tries=200, sample=400):
    """RANSAC: the curve through three random pixels that most other pixels agree with."""
    rng = np.random.default_rng(0)
    trios = rng.integers(len(ys), size=(tries, 3))
    terms = np.vander(ys, 3)
    distinct = np.abs(np.linalg.det(terms[trios])) > 1e-6
    trios = trios[distinct & (np.ptp(ys[trios], axis=1) > np.ptp(ys) / 3)]
    if not len(trios):
        return np.polyfit(ys, xs, 2)
    curves = np.linalg.solve(terms[trios], xs[trios][..., None])[..., 0]
    some = rng.integers(len(ys), size=sample)
    votes = np.abs(curves @ terms[some].T - xs[some]) < STRIPE / 2
    return curves[np.argmax(votes.sum(axis=1))]


def find_paint(ys, xs):
    """Return the pixels of one painted stripe and their curve, or None if there is no stripe."""
    if len(ys) < MIN_PIXELS:
        return None
    fit = vote_curve(ys, xs)
    for _ in range(4):
        paint = np.abs(xs - np.polyval(fit, ys)) < STRIPE
        if paint.sum() < MIN_PIXELS:
            return None
        fit = np.polyfit(ys[paint], xs[paint], 2)
    if paint.mean() < 0.6 or np.ptp(ys[paint]) < 0.2:
        return None
    return ys[paint], xs[paint], fit


# ---------------------------------------------------------------- tracking


class Line:
    """One lane line and the least-squares sums of its recent paint."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.fit = None
        self.missed = 0
        self.left_side = np.zeros((3, 3))
        self.right_side = np.zeros(3)
        self.spans = deque(maxlen=SPAN_FRAMES)

    def update(self, ys, xs, trust):
        """Add new paint while older paint fades, so gaps between dashes stay covered."""
        memory = trust * (1 - FADE * len(np.unique(ys)) / BIRD_H)
        terms = np.vander(ys, 3)
        # One bird's-eye pixel covers about nine times more of the frame near the car.
        weighted = terms * (1 + 5 * ys)[:, None]
        self.left_side = memory * self.left_side + weighted.T @ terms
        self.right_side = memory * self.right_side + weighted.T @ xs
        self.missed = 0
        self.spans.append((ys.min(), ys.max()))

    def equations(self):
        """Least-squares equations of the curve, scaled by the amount of paint."""
        weight = self.left_side[2, 2]
        return self.left_side / weight, self.right_side / weight

    def miss(self):
        self.missed += 1
        if self.missed > HOLD_FRAMES:
            self.reset()

    def points(self):
        """Curve covering every row where the paint was recently visible."""
        tops, bottoms = zip(*self.spans)
        ys = np.linspace(np.median(tops), max(bottoms), 60)
        return np.column_stack([np.polyval(self.fit, ys), ys * BIRD_H]).astype(np.float32)


def history_trust(lines, found):
    """Trust older paint less once both lines move the same way; a bounce moves them apart."""
    moves = [np.polyval(paint[2] - line.fit, paint[0]).mean()
             for line, paint in zip(lines, found) if paint and line.fit is not None]
    return 1 / (1 + (np.mean(moves) / SETTLE) ** 2) if moves else 1


def fit_lines(lines):
    """Fit x = a*y^2 + b*y + c to each line, where a is the bend."""
    lines = [line for line in lines if line.spans]
    bends = [line.fit[0] for line in lines if line.fit is not None]
    pull = 0
    if bends:
        # A nearly straight road cannot bend suddenly, so a jump is only the camera bouncing.
        bend = np.mean([np.linalg.solve(*line.equations())[0] for line in lines]) / LANE_WIDTH
        pull = STEADY / (1 + (bend / GENTLE) ** 2) ** 2
    for line in lines:
        left_side, right_side = line.equations()
        left_side[0, 0] += pull
        right_side[0] += pull * np.mean(bends or 0)
        line.fit = np.linalg.solve(left_side, right_side)


def plausible_pair(left, right, lane_width):
    """Where both are visible, lines must not cross and must stay roughly one lane apart."""
    (left_ys, _, left_fit), (right_ys, _, right_fit) = left, right
    ys = np.linspace(max(left_ys.min(), right_ys.min()), min(left_ys.max(), right_ys.max()), 5)
    widths = np.polyval(right_fit - left_fit, ys) / lane_width
    # The road ahead may be hilly, so allow more variation far from the car.
    return np.all((widths > 0.4 + 0.3 * ys) & (widths < 2 - 0.6 * ys))


class LaneDetector:
    def __init__(self, shape, settings=None):
        self.settings = settings or Settings()
        self.lane_width = None
        self.matrix = bird_transform(shape)
        self.inverse = np.linalg.inv(self.matrix)
        self.left, self.right = Line(), Line()

    def process(self, frame):
        """Return the frame with lines drawn, and whether each line was detected."""
        detected = self.track(self.bird_mask(frame))
        return self.draw(frame), detected

    def bird_mask(self, frame):
        return remove_specks(to_bird_view(region_of_interest(threshold(frame)), self.matrix))

    def track(self, mask):
        """Search around the last fits first, then with sliding windows for any line not found."""
        lines = (self.left, self.right)
        ys, xs = np.nonzero(mask)
        ys = ys / BIRD_H
        found = [None if line.fit is None else find_paint(*near_fit(ys, xs, line.fit))
                 for line in lines]
        if None in found:
            fits = [line.fit if paint else None for line, paint in zip(lines, found)]
            bases = find_bases(mask, *fits, self.lane_width)
            found = [paint or find_paint(*sliding_windows(ys, xs, base))
                     for paint, base in zip(found, bases)]
        if None not in found and not plausible_pair(*found, self.lane_width or LANE_WIDTH):
            found[self.worse(found)] = None
        trust = history_trust(lines, found)
        for line, paint in zip(lines, found):
            line.update(*paint[:2], trust) if paint else line.miss()
        fit_lines(lines)
        self.update_width()
        return tuple(paint is not None for paint in found)

    def worse(self, found):
        """Index of the paint that lies further from its line's history."""
        def drift(line, paint):
            ys, xs, _ = paint
            return np.inf if line.fit is None else np.abs(xs - np.polyval(line.fit, ys)).mean()

        return int(drift(self.right, found[1]) > drift(self.left, found[0]))

    def update_width(self):
        if self.left.fit is None or self.right.fit is None:
            self.lane_width = None
            return
        width = max(np.polyval(self.right.fit - self.left.fit, 0.8), 1)
        self.lane_width = 0.9 * (self.lane_width or width) + 0.1 * width

    def draw(self, frame):
        output = frame.copy()
        color = self.settings.color[::-1]
        curves = [self.to_frame(line) for line in (self.left, self.right) if line.fit is not None]
        if self.settings.fill_lane and len(curves) == 2:
            area = np.vstack([curves[0], curves[1][::-1]])
            layer = output.copy()
            cv2.fillPoly(layer, [area], (80, 200, 80))
            output = cv2.addWeighted(layer, 0.35, output, 0.65, 0)
        for curve in curves:
            cv2.polylines(output, [curve], False, color, self.settings.thickness, cv2.LINE_AA)
        return output

    def to_frame(self, line):
        points = cv2.perspectiveTransform(line.points()[None], self.inverse)[0]
        return np.round(points).astype(np.int32)

    def direction(self):
        """Road direction from how far the lines bend, relative to the lane width."""
        fits = [line.fit for line in (self.left, self.right) if line.fit is not None]
        if not fits:
            return None
        bend = np.mean(fits, axis=0)[0] / LANE_WIDTH
        if abs(bend) < CURVE_THRESHOLD:
            return "Straight"
        return "Right curve" if bend > 0 else "Left curve"


# ---------------------------------------------------------------- video


def open_video(path):
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    problem = None
    if not capture.isOpened() or fps <= 0 or frames <= 0:
        problem = "This file could not be read as a video. Try an MP4 file."
    elif frames / fps > MAX_SECONDS + 0.5:
        problem = f"The video is longer than {MAX_SECONDS} seconds. Trim it and retry."
    if problem:
        capture.release()
        raise LaneTrackError(problem)
    return capture, fps, frames


def video_writer(path, size, fps):
    writer = imageio_ffmpeg.write_frames(
        str(path), size, fps=fps, pix_fmt_in="bgr24", codec="libx264", macro_block_size=2,
        output_params=["-crf", "21", "-preset", "veryfast", "-movflags", "+faststart"],
    )
    writer.send(None)
    return writer


def road_direction(directions):
    """Most common direction, or both when the first and second half of the video differ."""
    half = (len(directions) + 1) // 2
    first, second = (Counter(part).most_common(1)[0][0] if part else None
                     for part in (directions[:half], directions[half:]))
    return first if second in (first, None) else f"{first}, then {second.lower()}"


def process_video(source, target, settings=None, progress=None):
    """Detect lanes in a video, save the annotated H.264 copy and return a Result."""
    capture, fps, total = open_video(source)
    detector = writer = None
    hits, directions, count = np.zeros(2), [], 0
    start = time.perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame = resize(frame)
            if detector is None:
                detector = LaneDetector(frame.shape, settings)
                writer = video_writer(target, frame.shape[1::-1], fps)
            output, detected = detector.process(frame)
            writer.send(output)
            hits += detected
            count += 1
            if any(detected):
                directions.append(detector.direction())
            if progress:
                progress(min(count / total, 1))
    finally:
        capture.release()
        if writer:
            writer.close()
    if not count:
        raise LaneTrackError("No frames could be read from this video.")
    rates = (hits / count).tolist()
    if max(rates) < MIN_DETECTION_RATE:
        raise LaneTrackError("No visible lane lines were found in this video.")
    return Result(count, *rates, count / (time.perf_counter() - start),
                  road_direction(directions))
