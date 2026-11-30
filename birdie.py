"""
Birdie detection + tracking.

Candidates come from one of two sources, both fed into the same Kalman tracker so
the classical and deep approaches can be compared fairly (proposal: classical vs deep):
- MotionBirdieDetector: 3-frame differencing, small bright blobs (classical)
- TrackNet: a deep model run in tracknet.py (or its CSV output: Frame, Visibility, X, Y)
"""
import csv

import cv2
import numpy as np



class MotionBirdieDetector:
    def __init__(self, frame_shape, diff_threshold=25):
        h, w = frame_shape[:2]
        scale = (w / 1920.0) ** 2            # blob size depends on resolution
        self.min_area = max(1.0, 3 * scale)
        self.max_area = max(30.0, 400 * scale)
        self.diff_threshold = diff_threshold
        self.prev1 = None
        self.prev2 = None
        self.kernel = np.ones((3, 3), np.uint8)

    def detect(self, frame, player_boxes=()):
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        cands = []
        if self.prev1 is not None and self.prev2 is not None:
            # pixels that differ from BOTH previous frames = object's *current* position
            d1 = cv2.absdiff(gray, self.prev1)
            d2 = cv2.absdiff(gray, self.prev2)
            motion = cv2.bitwise_and(d1, d2)
            _, mask = cv2.threshold(motion, self.diff_threshold, 255, cv2.THRESH_BINARY)
            mask = cv2.dilate(mask, self.kernel, iterations=1)

            n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
            for i in range(1, n):
                area = stats[i, cv2.CC_STAT_AREA]
                bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
                if not (self.min_area <= area <= self.max_area):
                    continue
                if max(bw, bh) > 6 * max(1, min(bw, bh)):      # long streaks = lines/rackets
                    continue
                cx, cy = cents[i]
                brightness = float(gray[int(cy), int(cx)])
                cands.append((float(cx), float(cy), brightness, _inside_body(cx, cy, player_boxes)))
        self.prev2, self.prev1 = self.prev1, gray
        return cands


def _inside_body(x, y, boxes, pad=0.1):
    #capturing the players head, arm, racket possibly
    for bx, by, bw, bh in boxes:
        if (bx - pad * bw <= x <= bx + (1 + pad) * bw and
                by - pad * bh <= y <= by + (1 + pad) * bh):
            return True
    return False


def load_tracknet_csv(path, fps=None):
    #this is inlcluding the TrackNet-style CSV -> {frame: (x, y)} for visible frames
    with open(path) as f:
        rows = [{k.strip().lower(): v for k, v in row.items()} for row in csv.DictReader(f)]
    # TrackNetV4's predict.py writes one 'Frame' value per group of 3 frames (each value appears
    # 3 times), so 'Frame' is not the video frame index. When values repeat that way, the row
    # number is the true 0-based frame index.
    frames = [int(float(r["frame"])) for r in rows]
    repeated = len(set(frames)) < 0.6 * len(frames)
    pts = {}
    for i, row in enumerate(rows):
        if int(float(row.get("visibility", 1))) == 1:
            pts[i if repeated else frames[i]] = (float(row["x"]), float(row["y"]), 255.0, False)
    return drop_fixed_spots(pts, fps) if fps else pts


def drop_fixed_spots(pts, fps, cell=16, min_dwell_s=1.0, min_episodes=3, episode_gap_s=5.0, long_dwell_s=8.0):
    """Remove 'shuttle' detections that sit on the same spot: a paint junction, a logo on a shirt, a ceiling
    light, the net post. A real shuttle in flight never stays in one 16 px cell for 8 s in total, and never
    returns to it in 3 separate episodes (more than 5 s apart) for over a second. Points in such a cell and its
    neighbours are dropped."""
    cells = {}
    for f, p in pts.items():
        cells.setdefault((int(p[0]) // cell, int(p[1]) // cell), []).append(f)
    fixed = set()
    for c, fr in cells.items():
        fr.sort()
        episodes = 1 + sum(1 for a, b in zip(fr, fr[1:]) if (b - a) / fps > episode_gap_s)
        dwell = len(fr) / fps
        if (dwell >= min_dwell_s and episodes >= min_episodes) or dwell >= long_dwell_s:
            fixed.update((c[0] + dx, c[1] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
    return {f: p for f, p in pts.items() if (int(p[0]) // cell, int(p[1]) // cell) not in fixed}


class BirdieTracker:
    # uses the constant-velocity Kalman filter that picks the candidate closest to the
    #prediction and bridges short gaps (birdie hidden by a racket or a player)

    def __init__(self, fps, frame_shape, max_gap_s=0.15, confirm_hits=3):
        self.fps = fps
        h, w = frame_shape[:2]
        self.base_gate = 0.06 * max(h, w)# pixels
        # a birdie flying in front of a player moves fast; a slow "birdie" next to a
        # player is almost always the player's own motion (feet, arms, racket)
        self.min_body_speed = 0.6 * max(h, w) / fps # px per frame
        self.max_gap = max(2, int(max_gap_s * fps))
        self.confirm_hits = confirm_hits
        self.kf = None
        self.missed = 0
        self.hits = 0
        self.last_pt = None

    def _new_kf(self, x, y):
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1],
                                        [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1.0
        kf.processNoiseCov[2:, 2:] *= 10
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2.0
        kf.errorCovPost = np.eye(4, dtype=np.float32) * 100
        kf.statePost = np.array([[x], [y], [0], [0]], np.float32)
        return kf

    def update(self, candidates):
        # candidates: [(x, y, score, in_body)]. Returns (x, y, status) where status is "seen", "predicted" or None
        if self.kf is None:
            free = [c for c in candidates if not c[3]]   # never start on a player's body
            if free:
                # start from the brightest candidate
                x, y = max(free, key=lambda c: c[2])[:2]
                self.kf = self._new_kf(x, y)
                self.hits, self.missed = 1, 0
            return None

        pred = self.kf.predict()
        px, py = float(pred[0, 0]), float(pred[1, 0])
        gate = self.base_gate * (1 + self.missed) * (2.0 if self.hits < self.confirm_hits else 1.0)

        best, best_d = None, gate
        for x, y, _, in_body in candidates:
            d = np.hypot(x - px, y - py)
            if in_body:
                speed = float(np.hypot(pred[2, 0], pred[3, 0]))
                if (self.hits < self.confirm_hits or d > 0.5 * self.base_gate
                        or speed < self.min_body_speed):
                    continue
            if d < best_d:
                best, best_d = (x, y), d

        if best is not None:
            self.kf.correct(np.array([[best[0]], [best[1]]], np.float32))
            self.hits += 1
            self.missed = 0
            if self.hits >= self.confirm_hits:
                return (best[0], best[1], "seen")
            return None

        self.missed += 1
        if self.missed > self.max_gap or self.hits < self.confirm_hits:
            self.kf = None                           # lost -> re-acquire next frame
            self.hits = 0
            if candidates:
                return self.update(candidates)
            return None
        return (px, py, "predicted")
