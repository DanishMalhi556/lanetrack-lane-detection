"""LaneTrack: lane line detection and tracking with OpenCV and NumPy."""

import time
from collections import Counter, deque
from dataclasses import dataclass

import cv2
import imageio_ffmpeg
import numpy as np

MAX_WIDTH = 1280
MAX_SECONDS = 60
MIN_DETECTION_RATE = 0.1

HORIZON = 0.59  # default horizon row, as a ratio of the frame height

# Bird's-eye view: a typical lane becomes a rectangle between these columns.
BIRD_W, BIRD_H = 640, 720
LANE_LEFT, LANE_RIGHT = 192, 448
LANE_WIDTH = LANE_RIGHT - LANE_LEFT

WINDOWS = 12
MARGIN = 35
STRIPE = 15  # paint pixels lie this close to their fitted curve
MIN_PIXELS = 150
HOLD_FRAMES = 10
SPAN_FRAMES = 12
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


def sample_frames(path, count=16):
    capture, _, total = open_video(path)
    frames = []
    for index in np.linspace(0, total - 1, count).astype(int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if ok:
            frames.append(resize(frame))
    capture.release()
    return frames


def vanishing_row(frames):
    """Row, as a ratio of the height, where most painted lines converge, or None."""
    segments = []
    for frame in frames:
        mask = threshold(frame)
        height, width = mask.shape
        mask[:int(height * 0.3)] = 0
        found = cv2.HoughLinesP(mask, 1, np.pi / 180, 40,
                                minLineLength=width // 16, maxLineGap=10)
        segments += [] if found is None else found.reshape(-1, 4).tolist()
    if len(segments) < 20:
        return None

    # Intersect random pairs of segments and keep the point that most segments aim at.
    start, end = np.hsplit(np.array(segments, float), 2)
    length = np.linalg.norm(end - start, axis=1)
    normal = (end - start)[:, ::-1] * (-1, 1) / length[:, None]
    offset = np.sum(normal * start, axis=1)
    first, second = np.random.default_rng(0).integers(len(start), size=(2, 3000))
    pairs = np.stack([normal[first], normal[second]], axis=1)
    crossing = np.abs(np.linalg.det(pairs)) > 0.3
    offsets = np.stack([offset[first], offset[second]], axis=1)[crossing]
    points = np.linalg.solve(pairs[crossing], offsets[..., None])[..., 0]
    ratios = points / (width, height)
    points = points[np.all((ratios > (0.2, 0.1)) & (ratios < (0.8, 0.75)), axis=1)]
    if not len(points):
        return None
    support = (np.abs(points @ normal.T - offset) < 0.012 * width) @ length
    return points[np.argmax(support), 1] / height


def find_horizon(path):
    """Use the estimated horizon only if it finds lanes in more frames than the default."""
    frames = sample_frames(path)
    estimate = vanishing_row(frames)
    if estimate is None:
        return HORIZON

    def lanes_found(horizon):
        return sum(all(LaneDetector(frame.shape, horizon=horizon).process(frame)[1])
                   for frame in frames)

    return estimate if lanes_found(estimate) > lanes_found(HORIZON) else HORIZON


def road_points(points, shape, horizon):
    """Turn (x ratio, depth) into pixels; depth is 0 at the horizon and 1 at the bottom."""
    return np.float32([(x * shape[1], (horizon + depth * (1 - horizon)) * shape[0])
                       for x, depth in points])


def region_of_interest(mask, horizon=HORIZON):
    corners = [(0, 1), (0, 0.5), (0.35, 0.15), (0.65, 0.15), (1, 0.5), (1, 1)]
    region = np.zeros_like(mask)
    cv2.fillPoly(region, [road_points(corners, mask.shape, horizon).astype(np.int32)], 255)
    return cv2.bitwise_and(mask, region)


def bird_transform(shape, horizon=HORIZON):
    far, near = (0.88 * depth * (1 - horizon) for depth in (0.17, 1))  # half a lane
    corners = [(0.5 - far, 0.17), (0.5 + far, 0.17), (0.5 + near, 1), (0.5 - near, 1)]
    target = np.float32(
        [(LANE_LEFT, 0), (LANE_RIGHT, 0), (LANE_RIGHT, BIRD_H), (LANE_LEFT, BIRD_H)]
    )
    return cv2.getPerspectiveTransform(road_points(corners, shape, horizon), target)


def to_bird_view(image, matrix):
    return cv2.warpPerspective(image, matrix, (BIRD_W, BIRD_H), flags=cv2.INTER_LINEAR)


def remove_specks(mask):
    """Drop blobs too short to be a painted line, such as grass and road texture."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 100).astype(np.uint8))
    keep = stats[:, cv2.CC_STAT_HEIGHT] > BIRD_H * 0.05
    keep[0] = False
    return keep[labels].astype(np.uint8) * 255


# ---------------------------------------------------------------- line search


def find_bases(mask, left_fit, right_fit, lane_width):
    """Pick the two strongest histogram peaks that are about one lane apart."""
    histogram = np.sum(mask[BIRD_H // 2:] > 0, axis=0).astype(np.float32)
    histogram = cv2.GaussianBlur(histogram[None], (31, 1), 0)[0]
    columns = np.arange(0, BIRD_W, 4)
    lefts, rights = (
        columns if fit is None else np.clip([int(np.polyval(fit, BIRD_H * 0.8))], 0, BIRD_W - 1)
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
    height = BIRD_H // WINDOWS
    picked, x, step = [], base, 0
    for top in range(BIRD_H - height, -1, -height):
        inside = np.flatnonzero((ys >= top) & (ys < top + height) & (np.abs(xs - x) < MARGIN))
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
    powers = np.stack([ys**2, ys, np.ones_like(ys)], axis=1).astype(float)
    gaps = np.ptp(ys[trios], axis=1)
    distinct = np.abs(np.linalg.det(powers[trios])) > 1
    trios = trios[distinct & (gaps > np.ptp(ys) / 3)]
    if not len(trios):
        return np.polyfit(ys, xs, 2)
    curves = np.linalg.solve(powers[trios], xs[trios][..., None])[..., 0]
    some = rng.integers(len(ys), size=sample)
    votes = np.abs(curves @ powers[some].T - xs[some]) < STRIPE / 2
    return curves[np.argmax(votes.sum(axis=1))]


def fit_line(ys, xs):
    """Second-degree fit and visible rows of one line, or None if the pixels are not a stripe."""
    if len(ys) < MIN_PIXELS:
        return None
    # One bird's-eye pixel covers about six times more of the frame near the car.
    weights = 1 + 5 * ys / BIRD_H
    fit = vote_curve(ys, xs)
    for _ in range(4):
        paint = np.abs(xs - np.polyval(fit, ys)) < STRIPE
        if paint.sum() < MIN_PIXELS:
            return None
        fit = np.polyfit(ys[paint], xs[paint], 2, w=weights[paint])
    rows = np.unique(ys[paint])
    if paint.mean() < 0.6 or np.ptp(rows) < BIRD_H * 0.2:
        return None
    return fit, rows


# ---------------------------------------------------------------- tracking


class Line:
    """Smoothed state of one lane line."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.fit = None
        self.missed = 0
        self.spans = deque(maxlen=SPAN_FRAMES)

    def update(self, fit, rows):
        """Trust the new fit more when more of the line is visible."""
        if self.fit is not None:
            weight = 0.25 + 0.6 * len(rows) / BIRD_H
            fit = weight * fit + (1 - weight) * self.fit
        self.fit = fit
        self.missed = 0
        self.spans.append((rows[0], rows[-1]))

    def miss(self):
        self.missed += 1
        if self.missed > HOLD_FRAMES:
            self.reset()

    def points(self):
        """Curve covering every row where the paint was recently visible."""
        tops, bottoms = zip(*self.spans)
        ys = np.linspace(np.median(tops), max(bottoms), 60)
        return np.column_stack([np.polyval(self.fit, ys), ys]).astype(np.float32)


def plausible_pair(left, right, lane_width):
    """Where both are visible, lines must not cross and must stay roughly one lane apart."""
    (left_fit, left_rows), (right_fit, right_rows) = left, right
    ys = np.linspace(max(left_rows[0], right_rows[0]), BIRD_H, 5)
    widths = np.polyval(right_fit - left_fit, ys) / lane_width
    # The road ahead may be hilly, so allow more variation far from the car.
    lowest = np.interp(ys, (0, BIRD_H), (0.4, 0.7))
    highest = np.interp(ys, (0, BIRD_H), (2.0, 1.4))
    return np.all((widths > lowest) & (widths < highest))


class LaneDetector:
    def __init__(self, shape, settings=None, horizon=HORIZON):
        self.settings = settings or Settings()
        self.horizon = horizon
        self.lane_width = None
        self.matrix = bird_transform(shape, horizon)
        self.inverse = np.linalg.inv(self.matrix)
        self.left, self.right = Line(), Line()

    def process(self, frame):
        """Return the frame with lines drawn, and whether each line was detected."""
        detected = self.track(self.bird_mask(frame))
        return self.draw(frame), detected

    def bird_mask(self, frame):
        road = region_of_interest(threshold(frame), self.horizon)
        return remove_specks(to_bird_view(road, self.matrix))

    def track(self, mask):
        """Search around the last fits first, then with sliding windows for any line not found."""
        lines = (self.left, self.right)
        ys, xs = np.nonzero(mask)
        found = [line.fit is not None and fit_line(*near_fit(ys, xs, line.fit)) for line in lines]
        if not all(found):
            fits = [match[0] if match else None for match in found]
            bases = find_bases(mask, *fits, self.lane_width)
            found = [match or fit_line(*sliding_windows(ys, xs, base))
                     for match, base in zip(found, bases)]
        if all(found):
            width = np.polyval(found[1][0] - found[0][0], BIRD_H * 0.8)
            self.lane_width = self.lane_width or max(width, 1)
            if plausible_pair(*found, self.lane_width):
                self.lane_width += 0.1 * (width - self.lane_width)
            else:
                found[self.worse(found)] = None
        for line, match in zip(lines, found):
            line.update(*match) if match else line.miss()
            if line.fit is None:
                self.lane_width = None
        return tuple(match is not None for match in found)

    def worse(self, found):
        """Index of the measurement that strays further from its line's history."""
        def drift(line, fit):
            ys = np.array([0, BIRD_H / 2, BIRD_H])
            return np.inf if line.fit is None else np.abs(np.polyval(fit - line.fit, ys)).max()

        return int(drift(self.right, found[1][0]) > drift(self.left, found[0][0]))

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
        bend = np.mean(fits, axis=0)[0] * BIRD_H**2 / LANE_WIDTH
        if abs(bend) < CURVE_THRESHOLD:
            return "Straight"
        return "Right curve" if bend > 0 else "Left curve"


# ---------------------------------------------------------------- video


def open_video(path):
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not capture.isOpened() or fps <= 0 or frames <= 0:
        raise LaneTrackError("This file could not be read as a video. Try an MP4 file.")
    if frames / fps > MAX_SECONDS + 0.5:
        raise LaneTrackError(f"The video is longer than {MAX_SECONDS} seconds. Trim it and retry.")
    return capture, fps, frames


def video_writer(path, size, fps):
    writer = imageio_ffmpeg.write_frames(
        str(path), size, fps=fps, pix_fmt_in="bgr24", codec="libx264", macro_block_size=2,
        output_params=["-crf", "21", "-preset", "veryfast", "-movflags", "+faststart"],
    )
    writer.send(None)
    return writer


def process_video(source, target, settings=None, progress=None):
    """Detect lanes in a video, save the annotated H.264 copy and return a Result."""
    capture, fps, total = open_video(source)
    horizon = find_horizon(source)
    detector = writer = None
    hits, directions, count = np.zeros(2), Counter(), 0
    start = time.perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame = resize(frame)
            if detector is None:
                detector = LaneDetector(frame.shape, settings, horizon)
                writer = video_writer(target, frame.shape[1::-1], fps)
            output, detected = detector.process(frame)
            writer.send(output)
            hits += detected
            directions[detector.direction()] += 1
            count += 1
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
    directions.pop(None, None)
    return Result(count, *rates, count / (time.perf_counter() - start),
                  directions.most_common(1)[0][0])
