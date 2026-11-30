"""
#Rally analysis (runs after detection, on the stored per-frame results)

- split the birdie track into rallies
- find hits (sharp direction change next to a player)
  * landing position of each rally (last seen birdie point -> court meters)
  * shot speed (average ground speed between two hits)
"""
import numpy as np

MPS_TO_MPH = 2.23694

# A rally is a stretch of time in which the shuttle is FLYING. All thresholds are in seconds or in
# frame heights, so they do not depend on resolution or frame rate. Defaults were tuned on one 2.6 min doubles
# video (11 rallies); check them on yours with evaluate.py --rally-gt.
RALLY_PARAMS = {
    "window_s": 0.25,        # the shuttle must travel at least `min_travel` within this time to count as flying
    "min_travel": 0.03,      # in frame heights (about 32 px on 1080p). A dot sitting on the floor or a player never does
    "gap_bridge_s": 1.0,     # gaps shorter than this never end a rally (shuttle hidden by a body or the net)
    "gap_end_s": 3.0,        # gaps longer than this always end it (nobody picks a shuttle up and serves in 3 s)
    "players_active": 0.2,   # between the two, the rally continues only if players are still moving this fast
                             # (body heights per second; a weak signal on our footage: rallies and idle handling overlap)
    "min_flight_s": 1.0,     # a rally needs at least this much flying time (shortest real rallies, 2-3 s, can fall below)
}
MAX_SHOT_MPS = 100.0         # average speed of a shot above this (about 224 mph) is a tracking error, not a shot
MIN_SHOT_S = 0.15            # no real shot flies for less than this: two hits closer together are one hit seen twice


def _flying_frames(birdie, fps, frame_h, p):
    #True for frames lying inside a span where the shuttle moved at least min_travel within window_s
    n = len(birdie)
    seen = np.array([b is not None and b[2] == "seen" for b in birdie])
    idx = np.flatnonzero(seen)
    moving = np.zeros(n, bool)
    w = max(2, int(round(p["window_s"] * fps)))
    prev = np.searchsorted(idx, idx - w, side="right") - 1     # last seen frame at least w frames earlier
    for k, f in enumerate(idx):
        j = prev[k]
        if j < 0 or f - idx[j] > 3 * w:
            continue
        d = np.hypot(birdie[f][0] - birdie[idx[j]][0], birdie[f][1] - birdie[idx[j]][1]) / frame_h
        if d >= p["min_travel"]:
            moving[idx[j]:f + 1] = True
    return moving, seen


def _player_activity(players, fps, n):
    #Body-heights per second that the tracked players' boxes move (median over players), per frame; NaN = unknown
    w = max(1, int(round(0.5 * fps)))
    hist = {}
    for f, ps in (players or {}).items():
        for q in ps:
            if q.get("coasted"):
                continue
            x, y, bw, bh = q["box"]
            hist.setdefault(q["id"], {})[f] = (x + bw / 2, y + bh / 2, bh)
    per = [[] for _ in range(n)]
    for d in hist.values():
        for f, (cx, cy, bh) in d.items():
            g = d.get(f - w)
            if g is not None and f < n:
                per[f].append(np.hypot(cx - g[0], cy - g[1]) / max(bh, 1) / (w / fps))
    return np.array([np.median(v) if v else np.nan for v in per])


def _on_player(pt, players_at_frame, pad=0.08):
    #True if the pixel lies on a tracked player's body (box grown a little). A shuttle there is held, being hit,
    #or hidden behind the player, or the "shuttle" is really white clothing: it cannot be a shuttle on the floor.
    for q in players_at_frame or []:
        x, y, w, h = q["box"]
        if x - pad * w <= pt[0] <= x + w * (1 + pad) and y - pad * h <= pt[1] <= y + h * (1 + pad):
            return True
    return False


def _resting_point(birdie, end, fps, frame_h):
    #A shuttle that has just landed usually lies still for a moment before someone picks it up. If the tracker
    #sees a still cluster right after the last flying frame, close to where the flight ended, that is the landing
    #on the floor itself (not a mid-air point). Returns the (x, y) pixel or None.
    pts = np.array([[birdie[f][0], birdie[f][1]]
                    for f in range(end + 1, min(len(birdie), end + int(2.5 * fps)))
                    if birdie[f] is not None and birdie[f][2] == "seen"])
    if len(pts) < 3 or birdie[end] is None:
        return None
    c = np.median(pts, axis=0)
    spread = float(np.median(np.hypot(*(pts - c).T)))
    if spread > 0.03 * frame_h or np.hypot(*(c - np.array(birdie[end][:2]))) > 0.25 * frame_h:
        return None
    return c


def segment_rallies(birdie, fps, players=None, frame_h=None, params=None):
    """birdie: per-frame list of (x, y, status) or None. Returns [(start, end)] frame ranges.
    The rally ends when the shuttle has stopped flying for a while: not seen at all (hidden / picked up) or lying still.
    Short gaps are bridged; in the in-between range the players decide: still running around = rally goes on,
    standing or walking = it is over."""
    p = {**RALLY_PARAMS, **(params or {})}
    frame_h = frame_h or 1080
    n = len(birdie)
    moving, seen = _flying_frames(birdie, fps, frame_h, p)
    act = _player_activity(players, fps, n)
    idx = np.flatnonzero(moving)
    if len(idx) == 0:
        return []
    runs, start, prev = [], idx[0], idx[0]
    for f in idx[1:]:
        gap = (f - prev) / fps
        if gap <= p["gap_bridge_s"]:
            keep = True
        elif gap <= p["gap_end_s"]:
            a = act[prev:f]
            keep = bool(np.isfinite(a).any() and np.nanmedian(a) >= p["players_active"])
        else:
            keep = False
        if not keep:
            runs.append((start, prev))
            start = f
        prev = f
    runs.append((start, prev))
    out = []
    for s_, e_ in runs:
        if moving[s_:e_ + 1].sum() / fps < p["min_flight_s"]:
            continue
        s2, e2 = np.flatnonzero(seen[s_:e_ + 1])[[0, -1]]      # trim to frames where the shuttle was really seen
        out.append((int(s_ + s2), int(s_ + e2)))
    return out


def _trajectory(birdie, s, e):
    #Interpolated, lightly smoothed (N, 2) image trajectory for frames 
    frames = np.arange(s, e + 1)
    # only real detections; Kalman predictions overshoot exactly at hits
    known = [(f, birdie[f][0], birdie[f][1]) for f in frames
             if birdie[f] is not None and birdie[f][2] == "seen"]
    kf = np.array([k[0] for k in known])
    xs = np.interp(frames, kf, [k[1] for k in known])
    ys = np.interp(frames, kf, [k[2] for k in known])
    traj = np.stack([xs, ys], axis=1)
    seen = np.array([birdie[f] is not None and birdie[f][2] == "seen" for f in frames])
    if len(traj) >= 5:
        kernel = np.ones(3) / 3
        traj[1:-1, 0] = np.convolve(traj[:, 0], kernel, "valid")
        traj[1:-1, 1] = np.convolve(traj[:, 1], kernel, "valid")
    return frames, traj, seen


def _gap_runs(seen):
    runs, start = [], None
    for i, s in enumerate(seen):
        if not s and start is None:
            start = i
        elif s and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(seen) - 1))
    return runs


def _dist_to_reach(pt, box):
    #Pixel distance from the birdie to a player's racket-reach area (0 if inside)
    x, y, w, h = box
    x0, x1 = x - 0.6 * h, x + w + 0.6 * h   # arm + racket to the sides
    y0, y1 = y - 0.5 * h, y + h    # and above the head
    dx = max(x0 - pt[0], 0, pt[0] - x1)
    dy = max(y0 - pt[1], 0, pt[1] - y1)
    return float(np.hypot(dx, dy))


def _nearest_player(pt, players_at_frame, side=None, court=None):
    #Closest player by racket reach (ties broken by distance to the head).
    #If side is given, prefer players on that half of the court
    best, best_key, best_d = None, (float("inf"), float("inf")), float("inf")
    for p in players_at_frame or []:
        if side and court and court.side(p["court"]) != side:
            continue
        x, y, w, h = p["box"]
        d = _dist_to_reach(pt, p["box"])
        key = (d, np.hypot(pt[0] - (x + w / 2), pt[1] - y) / max(h, 1))
        if key < best_key:
            best, best_key, best_d = p, key, d
    if best is None and side:
        return _nearest_player(pt, players_at_frame)
    return best, best_d


def detect_hits(frames, traj, seen, players, fps, min_angle=50.0):
    k = max(2, int(round(0.05 * fps)))
    min_sep = int(0.25 * fps)
    scores = np.zeros(len(traj))
    for i in range(k, len(traj) - k):
        v_in = traj[i] - traj[i - k]
        v_out = traj[i + k] - traj[i]
        n_in, n_out = np.linalg.norm(v_in), np.linalg.norm(v_out)
        if n_in < 1e-3 or n_out < 1e-3:
            continue
        ang = np.degrees(np.arccos(np.clip(np.dot(v_in, v_out) / (n_in * n_out), -1, 1)))
        accel = n_out / n_in
        if not seen[max(0, i - k):i + k + 1].all():
            # corner bridged by interpolation: the top of a smooth arc hidden behind a
            # player also looks like a corner, so demand a real reversal
            if ang < 100:
                continue
        elif ang < min_angle and accel < 2.5:
            continue
        p, d = _nearest_player(traj[i], players.get(int(frames[i])))
        if p is None or d > 0:          # a hit has to happen within racket reach
            continue
        scores[i] = ang + 30 * min(accel, 4)

    hits = []
    for i in np.argsort(-scores):
        if scores[i] <= 0:
            break
        if all(abs(i - j) > min_sep for j in hits):
            hits.append(int(i))
    # A birdie is often hidden by the hitter's body at the moment of contact, so the
    # corner shows up where tracking resumes. Move such hits to the middle of the gap.
    runs = [g for g in _gap_runs(seen) if g[1] - g[0] >= 2]
    moved = []
    for i in hits:
        near = [g for g in runs if g[0] - k <= i <= g[1] + k + 1]
        moved.append((near[0][0] + near[0][1]) // 2 if near else i)
    hits = sorted(set(moved))
    min_shot = max(2, int(round(MIN_SHOT_S * fps)))
    kept = []
    for h in hits:
        if not kept or h - kept[-1] >= min_shot:
            kept.append(h)
    hits = kept

    # the serve / first contact is usually hidden by the server's body, so the rally's
    # first tracked point starts a shot without a detected hit
    serve_added = not hits or hits[0] > min_sep
    if serve_added:
        hits.insert(0, 0)
    return hits, serve_added


def _drop_repeated_landings(rallies, shots, frame_h, radius=0.04, min_repeats=2):
    #Real landings are scattered all over the court. If other rallies "land" within about 40 px of the same
    #pixel, it is a fixed look-alike (floor glare, a line junction), so none of them is trusted.
    valid = [r for r in rallies if r["landing_valid"]]
    for r in valid:
        near = sum(1 for o in valid if o is not r and
                   np.hypot(o["landing_px_x"] - r["landing_px_x"], o["landing_px_y"] - r["landing_px_y"]) < radius * frame_h)
        if near >= min_repeats:
            r.update(landing_valid=False, landing_x_m=None, landing_y_m=None, landing_side=None, landing_in=None,
                     landing_confidence="none", landing_kind="repeated spot", final_shot_speed_mph=None)
            for s in shots:
                if s["rally"] == r["rally"] and s["ends_rally"]:
                    s["speed_plausible"] = False


def analyse(birdie, players, court, fps, game="doubles", frame_h=None):
    #birdie: per-frame list; players: {frame: [ {id, court, box}, ... ]}
    rallies_out, shots_out = [], []
    for r_idx, (s, e) in enumerate(segment_rallies(birdie, fps, players, frame_h), start=1):
        frames, traj, seen = _trajectory(birdie, s, e)
        hits, serve_added = detect_hits(frames, traj, seen, players, fps)

        #landing (end of rally). The floor homography is only valid where the shuttle is ON the floor, so a
        #landing is accepted only if one of the last tracked points (within 1 s of the end) maps to somewhere
        #on or just around the court. A shuttle last seen high in the air maps to nonsense (hundreds of meters).
        land_img, landing_valid, landing_kind, landing_frame = traj[-1], False, "none", e
        rest = _resting_point(birdie, e, fps, frame_h or 1080)
        if (rest is not None and court.inside(court.to_court([rest])[0], margin=1.5, back_margin=2.5)
                and not _on_player(rest, players.get(e + 1))):
            land_img, landing_valid, landing_kind, landing_frame = rest, True, "resting", e + 1
        else:
            for k in range(len(traj) - 1, max(-1, len(traj) - 1 - int(round(fps))), -1):
                m = max(3, int(round(0.1 * fps)))
                descending = k >= m and traj[k][1] - traj[k - m][1] > 0     # image y grows downward
                if (seen[k] and descending and court.inside(court.to_court([traj[k]])[0], margin=1.5, back_margin=2.5)
                        and not _on_player(traj[k], players.get(int(frames[k])))):
                    land_img, landing_valid, landing_kind, landing_frame = traj[k], True, "last seen in flight", int(frames[k])
                    break
        land_court = court.to_court([land_img])[0]
        tail = traj[-max(3, int(0.1 * fps)):]
        falling = (tail[-1][1] - tail[0][1]) > 0        # moving down in the image
        landed_in = court.is_in(land_court, game) if landing_valid else None
        land_side = court.side(land_court) if landing_valid else None

        #shots between hits 
        # who hit each shot
        # Badminton hits alternate between the halves. Anchor on the hit where the
        # birdie was closest to a racket and alternate from there; this avoids the
        # perspective trap where a high birdie *looks* close to the far player.
        reach = []
        for h in hits:
            p, d = _nearest_player(traj[h], players.get(int(frames[h])))
            reach.append((d, court.side(p["court"]) if p else None))
        other = {"near": "far", "far": "near"}
        sides = [None] * len(hits)
        valid = [i for i, (d, sd) in enumerate(reach)
                 if sd is not None and not (i == 0 and serve_added)]
        if valid:
            a = min(valid, key=lambda i: reach[i][0])
            anchor_side = reach[a][1]
        else:
            # only the serve: the server is on the half opposite to where it landed
            a, anchor_side = len(hits) - 1, other[land_side] if landed_in else None
        if anchor_side:
            for i in range(len(hits)):
                sides[i] = anchor_side if (i - a) % 2 == 0 else other[anchor_side]

        # shots between hits 
        rally_shots = []
        for h_i, h in enumerate(hits):
            end_i = hits[h_i + 1] if h_i + 1 < len(hits) else len(traj) - 1
            if end_i - h < 2:
                continue
            f0, f1 = int(frames[h]), int(frames[end_i])
            hitter, _ = _nearest_player(traj[h], players.get(f0), sides[h_i], court)
            if hitter is None:
                continue
            start_c = np.asarray(hitter["court"], float)
            is_last = h_i + 1 >= len(hits)
            if is_last:
                end_c = np.asarray(land_court, float)
            else:
                receiver, _ = _nearest_player(traj[end_i], players.get(f1), sides[h_i + 1], court)
                end_c = np.asarray(receiver["court"] if receiver else land_court, float)

            dur = (f1 - f0) / fps
            dist = float(np.linalg.norm(end_c - start_c))
            speed = dist / dur if dur > 0 else 0.0
            plausible = speed <= MAX_SHOT_MPS and not (is_last and not landing_valid)

            rally_shots.append({
                "rally": r_idx, "shot": len(rally_shots) + 1,
                "start_frame": f0, "end_frame": f1,
                "hitter_id": hitter["id"], "hitter_side": court.side(start_c),
                "start_x_m": round(float(start_c[0]), 2), "start_y_m": round(float(start_c[1]), 2),
                "end_x_m": round(float(end_c[0]), 2), "end_y_m": round(float(end_c[1]), 2),
                "duration_s": round(dur, 3), "distance_m": round(dist, 2),
                "avg_speed_mps": round(speed, 2), "avg_speed_mph": round(speed * MPS_TO_MPH, 1),
                "ends_rally": is_last,
                "speed_plausible": bool(plausible),
            })

        last = rally_shots[-1] if rally_shots else None
        if landing_valid and landed_in:
            point_to = "near" if land_side == "far" else "far"
        else:
            point_to = ("far" if last["hitter_side"] == "near" else "near") if last else None

        rallies_out.append({
            "rally": r_idx, "start_frame": s, "end_frame": e,
            "start_time_s": round(s / fps, 2), "duration_s": round((e - s) / fps, 2),
            "num_shots": len(rally_shots),
            "landing_valid": bool(landing_valid),
            "landing_x_m": round(float(land_court[0]), 2) if landing_valid else None,
            "landing_y_m": round(float(land_court[1]), 2) if landing_valid else None,
            "landing_side": land_side, "landing_in": bool(landed_in) if landing_valid else None,
            "landing_confidence": (("high" if (falling or landing_kind == "resting") else "low") if landing_valid else "none"),
            "landing_kind": landing_kind, "landing_frame": int(landing_frame),
            "landing_px_x": round(float(land_img[0]), 1), "landing_px_y": round(float(land_img[1]), 1),
            "final_shot_speed_mph": last["avg_speed_mph"] if last and last["speed_plausible"] else None,
            "point_to_side": point_to,
        })
        shots_out += rally_shots
    _drop_repeated_landings(rallies_out, shots_out, frame_h or 1080)
    return rallies_out, shots_out
