"""Orange ping-pong ball detection for the SO-101 arm camera (any camera height).

    python ball_detector.py --camera 1              # live window, circles on balls
    python ball_detector.py --image frame.jpg       # one saved picture
    python ball_detector.py --list                  # which camera indices work

Method (based on Ball-Toss-In-Cup/ball_finder.py, made size-independent):
  1. ORANGE mask: saturated, bright orange (balls), excluding the warm-white table
     and darker skin.
  2. Each orange blob gets a circle fit to its edge (RANSAC). Any size is allowed,
     with no assumed ball radius; only enough edge pixels to fit a circle are needed. Touching balls are split by repeated fits.
  3. Shape checks, all ratios (size-free): the circle must be mostly orange inside
     and its edge must really be round.
  4. Context check: the ring just outside a ball must not be skin-coloured. Bright
     patches on fingers and palms are orange too, but they are surrounded by skin.
  5. YOLO (COCO yolo11m-seg, class "orange" = how it sees ping-pong balls) confirms
     balls and adds ones the colour mask misses. Also size-independent.
  6. Live mode: a ball is only drawn once it has been seen in at least 3 of the last
     5 frames near the same place. One-frame flickers are not drawn.
Needs: pip install ultralytics opencv-python   (first run downloads yolo11m-seg.pt, ~45 MB)
q / Esc quits.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ball_finder import _edge_points, fit_circle_ransac, yolo_balls
import ball_finder

# Colours in OpenCV HSV (H 0-179), measured on the arm camera (Nov 16):
#   balls  H 11-13, S 145-210, V 210-235
#   table  H 20-25, S  45-113          hand  H 4-10, S 117-164, V 93-153
BALL_LO, BALL_HI = np.array([4, 120, 170]), np.array([18, 255, 255])
# "Skin-ish": what surrounds a false patch on a hand: orange hue, darker than a ball.
# Hue stops at 17 so the warm-white table (H 20-25) and ball shadows don't count;
# ball pixels themselves are removed, so a touching ball doesn't count either.
SKIN_LO, SKIN_HI = np.array([0, 80, 50]), np.array([17, 255, 255])

MIN_EDGE_PIXELS = 10       # minimum evidence to fit a circle, not an expected ball size
MIN_FILL = 0.8             # orange share inside the fitted circle
MIN_EDGE_ROUND = 0.5       # share of the blob's edge that lies on the circle
MAX_RING_SKIN = 0.35       # skin/orange share in the ring just outside the circle
CLUSTER_COVER_MIN = 0.7    # touching balls: fitted circles must cover this much of the blob

# Live-view stability filter
HISTORY = 5                # frames remembered
MIN_HITS = 3               # a ball must appear in this many of them
MATCH_FRAC = 0.6           # same ball if centres are within 0.6 x radius


@dataclass
class Ball:
    x: float                 # centre, pixels
    y: float
    radius: float            # pixels
    yolo: float | None       # YOLO confidence ("orange"), None if colour only
    fill: float              # orange share inside the circle


def _mask(hsv, lo, hi, k=5):
    m = cv2.inRange(hsv, lo, hi)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kern)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, kern)


def _share(mask, u, v, r_in, r_out):
    """Share of mask pixels in the annulus r_in..r_out (r_in=0: the disk)."""
    a = np.zeros_like(mask)
    cv2.circle(a, (int(round(u)), int(round(v))), max(1, int(r_out)), 255, -1)
    if r_in > 0:
        cv2.circle(a, (int(round(u)), int(round(v))), int(r_in), 0, -1)
    n = cv2.countNonZero(a)
    return cv2.countNonZero(mask & a) / n if n else 0.0


class PingPongBallDetector:
    """Find orange ping-pong balls in BGR frames, at any distance from the camera."""

    def __init__(self, use_yolo: bool = True, imgsz=640, device="cpu", weights=None):
        self.use_yolo, self.imgsz, self.device = use_yolo, imgsz, device
        self.model = None
        if weights:
            from ultralytics import YOLO
            self.model = YOLO(weights)
            if "orange_ping_pong_ball" not in self.model.names.values():
                raise ValueError("Custom weights must contain orange_ping_pong_ball")
        self.history: deque[list[Ball]] = deque(maxlen=HISTORY)

    def _circles(self, blob, r_lo, r_hi):
        """Circle(s) fitted to one blob's edge; several if balls touch."""
        pts = _edge_points(blob)
        area = cv2.countNonZero(blob)
        first = fit_circle_ransac(pts, r_lo, r_hi, iters=300)
        if first is None:
            return []
        u, v, r, inl = first
        if area <= 1.6 * np.pi * r * r:          # one ball
            # Refinement can leave the RANSAC radius bounds. Also reject a
            # circular patch fitted inside an elongated orange object.
            _, _, width, height = cv2.boundingRect(cv2.findNonZero(blob))
            round_box = min(width, height) / max(width, height) >= 0.75
            return [(u, v, r)] if (r_lo <= r <= r_hi and
                inl >= MIN_EDGE_ROUND and round_box and
                0.7 <= area / (np.pi * r * r) <= 1.3) else []
        circles = [(u, v, r)]                     # touching balls: peel off one at a time
        r_lo2, r_hi2 = max(r_lo, int(0.7 * r)), int(1.4 * r) + 1
        min_pts = 0.3 * 2 * np.pi * r
        pts = pts[np.abs(np.hypot(pts[:, 0] - u, pts[:, 1] - v) - r) > 4]
        for k in range(int(area / (np.pi * r * r)) + 1):
            if len(pts) < min_pts:
                break
            fit = fit_circle_ransac(pts, r_lo2, r_hi2, iters=300, seed=k + 1)
            if fit is None or fit[3] * len(pts) < min_pts:
                break
            u, v, r2, _ = fit
            circles.append((u, v, r2))
            pts = pts[np.abs(np.hypot(pts[:, 0] - u, pts[:, 1] - v) - r2) > 4]
        cover = np.zeros_like(blob)
        for u, v, r2 in circles:
            cv2.circle(cover, (int(u), int(v)), int(r2), 255, -1)
        return circles if cv2.countNonZero(cover & blob) / area >= CLUSTER_COVER_MIN else []

    def detect_frame(self, frame: np.ndarray) -> list[Ball]:
        """Balls in a single frame (no stability filter)."""
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
        ball_m = _mask(hsv, BALL_LO, BALL_HI)
        skin_m = _mask(hsv, SKIN_LO, SKIN_HI) & ~ball_m
        h = frame.shape[0]
        r_lo, r_hi = 1e-3, float(np.hypot(*frame.shape[:2]))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(ball_m)
        found: list[Ball] = []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < MIN_EDGE_PIXELS:
                continue
            blob = (labels == i).astype(np.uint8) * 255
            for u, v, r in self._circles(blob, r_lo, r_hi):
                if not r_lo <= r <= r_hi:
                    continue
                fill = _share(ball_m, u, v, 0, r * 0.9)
                ring = _share(skin_m, u, v, r * 1.2, r * 1.6)
                if fill >= MIN_FILL and ring <= MAX_RING_SKIN:
                    found.append(Ball(u, v, r, None, fill))
        # drop duplicates (same ball found twice)
        found.sort(key=lambda b: -b.fill)
        uniq = []
        for b in found:
            if all(np.hypot(b.x - o.x, b.y - o.y) > 0.6 * max(b.radius, o.radius) for o in uniq):
                uniq.append(b)
        found = uniq
        # Custom class weights replace the COCO fruit proxy when provided.
        ys = []
        if self.use_yolo and self.model is not None:
            ids = [k for k, v in self.model.names.items() if v == "orange_ping_pong_ball"]
            result = self.model.predict(frame, imgsz=self.imgsz, device=self.device,
                                        conf=0.25, classes=ids, verbose=False)[0]
            ys = [(tuple(row[:4]), float(row[4]), "orange_ping_pong_ball", None)
                  for row in result.boxes.data.cpu().numpy()]
            found = []  # custom mode reports learned detections, not colour-only guesses
        elif self.use_yolo:
            ys = yolo_balls(frame, imgsz=self.imgsz, device=self.device, include_masks=False)
        for (x0, y0, x1, y1), conf, _, ymask in ys:
            hit = next((b for b in found if x0 <= b.x <= x1 and y0 <= b.y <= y1), None)
            if hit:
                hit.yolo = round(conf, 2)
                continue
            u, v = (x0 + x1) / 2, (y0 + y1) / 2
            r = min(x1 - x0, y1 - y0) / 2
            if r_lo <= r <= r_hi and abs((x1 - x0) - (y1 - y0)) < 0.3 * max(x1 - x0, y1 - y0) \
                    and _share(ball_m, u, v, 0, r * 0.8) >= 0.5:
                found.append(Ball(u, v, r, round(conf, 2), _share(ball_m, u, v, 0, r * 0.8)))
        return found

    def detect(self, frame: np.ndarray, stable: bool = True) -> list[Ball]:
        """Balls in this frame. stable=True (live video): only balls also seen in
        MIN_HITS of the last HISTORY frames near the same place."""
        balls = self.detect_frame(frame)
        if not stable:
            return balls
        self.history.append(balls)
        out = []
        for b in balls:
            hits = sum(any(np.hypot(b.x - o.x, b.y - o.y) < MATCH_FRAC * max(b.radius, o.radius)
                           for o in past) for past in self.history)
            if hits >= MIN_HITS or (b.yolo and b.yolo >= 0.4 and hits >= 2):
                out.append(b)
        return out

    @staticmethod
    def draw(frame: np.ndarray, balls: list[Ball]) -> np.ndarray:
        for b in balls:
            c = (int(b.x), int(b.y))
            cv2.circle(frame, c, int(b.radius), (0, 255, 0), 3)
            cv2.circle(frame, c, 3, (0, 255, 0), -1)
            label = f"ball (yolo {b.yolo:.2f})" if b.yolo else "ball"
            cv2.putText(frame, label, (c[0] - 45, c[1] - int(b.radius) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"{len(balls)} ball(s)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        return frame


def list_cameras(max_index: int = 3) -> None:
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        if ok:
            for _ in range(10):            # let auto-exposure settle
                ok, frame = cap.read()
            cv2.imwrite(f"camera_{i}.jpg", frame)
        print(f"camera {i}: " + (f"OK {frame.shape[1]}x{frame.shape[0]}, saved camera_{i}.jpg"
                                 if ok else "not available"))
        cap.release()


def main() -> None:
    ap = argparse.ArgumentParser(description="Live orange ping-pong ball detection")
    ap.add_argument("--camera", type=int, default=0, help="camera index (see --list)")
    ap.add_argument("--list", action="store_true", help="list camera indices and exit")
    ap.add_argument("--image", help="run on a saved image instead of the camera")
    ap.add_argument("--no-yolo", action="store_true", help="colour + shape only (faster)")
    ap.add_argument("--weights", help="custom orange_ping_pong_ball YOLO weights")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO input size; larger helps tiny balls")
    ap.add_argument("--device", default="cpu", help="cpu, mps (Apple GPU), or CUDA device")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()
    if args.list:
        list_cameras()
        return

    if args.imgsz < 32:
        ap.error("imgsz must be >= 32")
    detector = PingPongBallDetector(not args.no_yolo, args.imgsz, args.device, args.weights)
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            ap.error(f"Cannot read image: {args.image}")
        balls = detector.detect(frame, stable=False)
        print(f"{len(balls)} ball(s):", [(round(b.x), round(b.y), round(b.radius), b.yolo) for b in balls])
        cv2.imshow("Ping-pong ball detector", detector.draw(frame, balls))
        cv2.waitKey(0)
        return

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}; try --list")
    print("Press q/Esc to quit, s to save a raw training frame. One window shows processed frames.")
    worker = ThreadPoolExecutor(max_workers=1)
    future = None
    submitted_frame = None
    result_view = None
    balls = []
    submitted = result_time = 0.0
    detection_ms = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed"); break
            raw_frame = frame.copy()
            now = time.monotonic()
            if future is not None and future.done():
                balls = future.result()
                result_view = detector.draw(submitted_frame.copy(), balls)
                result_time = submitted
                detection_ms = (now - submitted) * 1000
                future = None
            # Never enqueue old frames: only one inference job can be in flight.
            if future is None:
                submitted = now
                submitted_frame = frame.copy()
                future = worker.submit(detector.detect, submitted_frame)
            age = now - result_time
            # One window; annotations remain attached to their source frame.
            # Capture still drains continuously and no inference backlog forms.
            view = result_view.copy() if result_view is not None else frame
            status = (f"inference {detection_ms:.0f} ms; result age {age:.2f}s"
                      if result_time else "YOLO warming up")
            cv2.putText(view, status, (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 255, 255), 1)
            cv2.imshow("Ping-pong ball detector", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                folder = Path(__file__).with_name("ball_training") / "unlabeled"
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"frame_{time.time_ns()}.jpg"
                if not cv2.imwrite(str(path), raw_frame):
                    raise OSError(f"Could not save {path}")
                print(f"Saved raw training frame: {path}")
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        worker.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    main()
