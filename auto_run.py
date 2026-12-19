"""One-key pipeline for the A4 laser pointing bench (console + corner clicks).

Every run (the phone/camera may have moved):
  read saved lens intrinsic -> click the four A4 backing-sheet corners
  -> save a fresh A4 plane record for this run
  -> capture no-light background -> detect paper shapes
  -> choose 12 blank marks -> connect/arm gimbal -> laser on (D6, armed only;
     press L on the PC keyboard to toggle it) -> search spot in yaw 60..120
     deg, pitch 90..135 deg -> 12-point automatic calibration and fit
  -> closed-loop (Broyden) pointing to paper shapes: with the live preview
     window a mouse click selects the paper whose centre to locate (A=auto
     remaining); without a window all shapes are tested in order.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
from collections import deque
from datetime import datetime
from itertools import combinations, product

import cv2 as cv
import numpy as np

from app import Link, Trial
from auto_calibration import AutoCalibration, StartSweep, select_marks
from control import (AXIS_LIMITS, HEIGHT, MAX_TIME, SETTLE, SCALE, WIDTH, Mount,
                     feasible, nominal_commands, quantize_command, slew_time, valid_xy)
from fixed_board import latest, load_reference, match
from spot_mount import MarkMismatch, _predict
from stage3_core import Field, MARKS
from vision import (AmbiguousSpot, BOARD, BOARD_CORNERS, MODES, Rectifier,
                    find_paper, find_spot, image_out, saved_mode, suppress_halo)

NAMES = dict(circle='圆形', square='正方形', triangle='三角形', star='五角星')
LOCATE_TOLERANCE = 1.3  # strict closed-loop stop (mm)
LOCATE_ACCEPT = 2.0     # accept the nearest reachable pulse at the quantisation floor (mm)
VIDEO_DELAY_MIN = 0.22  # camera latency estimate bounds (s): WiFi phone stream can lag
VIDEO_DELAY_START = 0.45  # measured Iriun lag on this link is ~0.3 s; raised if a slower stream is seen
VIDEO_DELAY_MAX = 2.5
SPOT_SPREAD = 1.0       # mm: spot readings agreeing within this count as one pose
STALE_GRACE = 0.6       # s: how long to wait for a move to show before trusting unchanged frames
LOOSE_SPREAD = 2.0      # mm: fallback spread after a long shimmer wait (median still usable)
BACKLASH = 2.5          # deg: dip below every target so gear slack is always taken up the same way
ALIGN_TOL = 3.0         # mm: live-frame tolerance to the rebind reference (camera creeps ~0.3 mm/min)
DRIFT_TOL = 1.5         # mm: whole-sheet offset that means the background no longer matches
SCAN_SETTLE = 0.12      # s: short settle during spot search (no backlash dip needed)
SEARCH_MISSES = 2       # fresh frames without a spot before leaving a scan pose


def log(*parts):
    print('[' + time.strftime('%H:%M:%S') + ']', *parts, flush=True)


class FrameGrabber(threading.Thread):
    """Continuously drain the camera and expose only its newest frame.

    DirectShow virtual cameras (Iriun Webcam) keep delivering frames into a
    driver queue even while the program is busy (servo waits, detection,
    drawing).  Reading one frame on demand therefore shows pictures from
    seconds ago: every wait adds another stale frame to the backlog.  A
    dedicated reader drains the queue at the camera's own rate and keeps
    just the latest picture, so callers always see the present moment.
    """

    def __init__(self, cap):
        super().__init__(daemon=True, name='camera-grabber')
        self.cap = cap
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._frame = None
        self._seq = 0
        self._at = 0.0
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            try:
                ok, frame = self.cap.read()
            except Exception:
                ok, frame = False, None
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._at = time.monotonic()
                self._cond.notify_all()

    def latest(self):
        with self._lock:
            return self._frame, self._seq, self._at

    def wait_newer(self, seq, timeout=0.1):
        """Wait until a frame newer than seq exists; return (frame, seq)."""
        end = time.monotonic() + max(0.0, timeout)
        with self._cond:
            while self._seq <= seq and not self._halt.is_set():
                left = end - time.monotonic()
                if left <= 0:
                    break
                self._cond.wait(min(left, 0.1))
            return self._frame, self._seq

    def stop(self):
        self._halt.set()
        with self._cond:
            self._cond.notify_all()


def laser_pwm_level(percent):
    """Map 1..100 % to the D6 PWM value (6..255) with a squared curve.

    A linear duty made the 10 % key steps near full power almost invisible
    (255 -> 230 -> 204 barely changed the dot), so it looked as if -/+ did
    nothing.  Squaring the fraction keeps 100 % at 255 but makes every step
    clearly dimmer (90 % -> 207, 80 % -> 163, 50 % -> 64, 10 % -> 6).
    """
    pct = int(np.clip(round(float(percent)), 1, 100))
    return max(6, min(255, int(round(255.0 * (pct / 100.0) ** 2))))


def track_video_delay(runner, observed):
    """Track how long after a command the camera stream shows the new pose.

    WiFi webcam frames (Iriun) can arrive seconds late. Every accepted spot
    must come from a frame captured after the last command, otherwise a stale
    pose from an earlier scan/calibration move is mistaken for the new one.
    The estimate rises immediately when a slower stream is seen and decays
    slowly, so it stays a safe upper bound.
    """
    observed = float(np.clip(observed, VIDEO_DELAY_MIN, VIDEO_DELAY_MAX))
    current = float(getattr(runner, 'video_delay', VIDEO_DELAY_START))
    if observed > current:
        current = min(VIDEO_DELAY_MAX, observed + 0.15)
    else:
        current = max(VIDEO_DELAY_MIN, 0.7 * current + 0.3 * observed)
    try:
        runner.video_delay = current
    except Exception:
        pass
    return current


def stable_readings(samples, count=3, spread=SPOT_SPREAD):
    """Median of the most recent `count` spot readings that agree within `spread` mm.

    A single noisy frame (bloom flicker, glare on a coloured paper shape, a
    compressed WiFi frame) must not discard a measurement that is otherwise
    consistent. Look for an agreeing group anywhere in the recent window of up
    to five readings instead of demanding that every consecutive frame matches.
    """
    items = [np.asarray(p, float) for p in samples if p is not None]
    if len(items) < count:
        return None
    best = None
    for idx in combinations(range(len(items)), count):
        pts = np.asarray([items[i] for i in idx])
        center = np.median(pts, axis=0)
        if float(np.max(np.linalg.norm(pts - center, axis=1))) <= spread:
            if best is None or idx[-1] > best[0]:
                best = (idx[-1], center)
    return None if best is None else best[1]


def fit_homographies(hits, ref, tolerance=2.5, limit=4):
    """Candidate mappings from live detections (px/SCALE) to BOARD pixels.

    Uses every reference kind that the live frame detects at least as often as
    the reference (e.g. only triangles/stars when glare washes out squares).
    Returns up to `limit` best candidates sorted by worst-point error; the
    caller must confirm them on the rectified board before trusting one.
    """
    kinds = sorted({r.kind for r in ref})
    hit_by = {k: [i for i, h in enumerate(hits) if h.kind == k] for k in kinds}
    ref_by = {k: [r for r in ref if r.kind == k] for k in kinds}
    supported = [k for k in kinds if len(hit_by[k]) >= len(ref_by[k])]
    required = [r for r in ref if r.kind in supported]
    if len(required) < 4:
        return []
    anchors = []
    for combo in combinations(required, 4):
        pts = np.float32([r.center for r in combo])
        if not cv.isContourConvex(pts):
            continue
        area = abs(cv.contourArea(pts))
        if area >= 2000:
            anchors.append((area, combo))
    anchors.sort(key=lambda item: -item[0])
    solutions = []
    for _, combo in anchors[:8]:
        for choice in product(*[hit_by[r.kind] for r in combo]):
            if len(set(choice)) < 4:
                continue
            src = np.float32([[hits[i].center[0] * SCALE, hits[i].center[1] * SCALE]
                              for i in choice])
            dst = np.float32([r.center * SCALE for r in combo])
            M = cv.getPerspectiveTransform(src, dst)
            if not np.isfinite(M).all():
                continue
            proj = cv.perspectiveTransform(
                np.float32([[h.center[0] * SCALE, h.center[1] * SCALE] for h in hits]
                           ).reshape(-1, 1, 2), M).reshape(-1, 2)
            used, errs, ok = set(), [], True
            for r in required:
                choices = [(float(np.linalg.norm(pt - r.center * SCALE)) / SCALE, i)
                           for i, (h, pt) in enumerate(zip(hits, proj))
                           if h.kind == r.kind and i not in used]
                if not choices:
                    ok = False
                    break
                err, i = min(choices)
                if err > tolerance:
                    ok = False
                    break
                used.add(i)
                errs.append(err)
            if ok:
                solutions.append((max(errs), float(np.mean(errs)), M, len(required)))
    solutions.sort(key=lambda item: (item[0], item[1]))
    return [dict(max_mm=a, mean_mm=b, H=m, used=n)
            for a, b, m, n in solutions[:limit]]


class Runner:
    def __init__(self, args):
        self.args = args
        self.plane = latest()
        self.record_root = self.plane.parent
        self.ref_img, self.ref = load_reference(self.plane)
        self.rect = Rectifier(self.plane / 'intrinsic.npz', self.plane / 'table.npz')
        self.mode = saved_mode(self.plane / 'table.npz')
        self.cap = None
        self._grabber = None
        self._last_raw_seq = 0
        self._last_plane_seq = 0
        self.link = None
        self.armed = False
        self.laser_on = False
        self.laser_brightness = int(np.clip(
            int(getattr(args, 'laser_brightness', 100) or 100), 1, 100))
        self.laser_pwm_supported = True
        self.command = np.array([90.0, 90.0])
        self.last_ping = 0.0
        self.freeze_until = 0.0
        self.moved_at = 0.0
        self.hidden_at = None
        self.shown_at = None
        self.blank_serial = 0
        self._laser_resume_at = None
        self.video_delay = VIDEO_DELAY_START
        self.bg = None
        self.field = None
        self.backups = {}
        # Optional live preview window (--show, enabled by 一键运行.bat).
        self.show = bool(getattr(args, 'show', False))
        self.preview_failed = False
        self.preview_spot = None
        self.preview_goal = None
        self.preview_note = ''
        self._preview_base = None
        self._preview_window = False
        self._preview_time = 0.0
        # Live paper shapes on the current preview frame (refreshed from the
        # camera, so swapped/moved pieces update while the window is open).
        self.live_hits = None
        self.live_hits_at = 0.0
        self._live_seen = 0.0
        # Mouse-click / key selection during the closed-loop locating test.
        self._preview_clicks = deque(maxlen=16)
        self._preview_keys = deque(maxlen=8)
        self._preview_closed = False
        # WASD manual spot search before calibration + learned per-paper
        # positioning offsets (kept per run; getattr defaults cover test
        # doubles built with object.__new__).
        self._manual_mode = False
        self._manual_keys = deque(maxlen=8)
        self._manual_cancel = False
        self._locate_offsets = []

    # ---------- live preview ----------
    PREVIEW_TITLE = 'Laser Positioning - Live'
    PREVIEW_HEADER = 52  # two-row top bar: shape counts + pose/laser/error
    PREVIEW_FOOTER = 26

    def _preview_mouse(self, event, x, y, flags, param):
        """Record a left click on the rectified preview in board millimetres."""
        if event != cv.EVENT_LBUTTONDOWN:
            return
        base = self._preview_base
        if base is None:
            return
        h, w = base.shape[:2]
        if (y < self.PREVIEW_HEADER or y >= h - self.PREVIEW_FOOTER
                or not (0 <= x < w)):
            return  # status bars at the top/bottom
        self._preview_clicks.append((float(x) / SCALE, float(y) / SCALE))

    LIVE_SHAPES_INTERVAL = 0.2
    LIVE_HALO_PAD = 230  # up to ~77 mm: a full-power beam bloom is ~60 mm wide

    def paper_items(self):
        """Shapes to draw/click now: live detections, else the saved reference."""
        live = getattr(self, 'live_hits', None)
        if live is not None:
            return live
        return getattr(self, 'ref', None) or []

    def _live_shape_plausible(self, hit):
        """Reject a glow/reflection blob much larger than any real paper piece."""
        try:
            contour = np.asarray(hit.contour, np.int32).reshape(-1, 1, 2)
            area = float(cv.contourArea(contour))
            _, _, w, h = cv.boundingRect(contour)
        except Exception:
            return True
        refs = getattr(self, 'ref', ()) or ()
        areas, spans = [], []
        for r in refs:
            c = getattr(r, 'contour', None)
            if c is None:
                continue
            c = np.asarray(c, np.int32).reshape(-1, 1, 2)
            a = float(cv.contourArea(c))
            if a <= 0:
                continue
            rx, ry, rw, rh = cv.boundingRect(c)
            areas.append(a)
            spans.append(max(rw, rh))
        if not areas:
            return True
        # A beam halo merged with a piece is several times the paper size;
        # a tiny glint fragment is far below one.
        if area > 1.7 * max(areas) or max(w, h) > 1.7 * max(spans):
            return False
        if area < 0.3 * min(areas) or max(w, h) < 0.35 * min(spans):
            return False
        return True

    def refresh_live_shapes(self, frame, *, force=False):
        """Re-detect paper pieces on the current rectified preview frame.

        The saved reference only describes the sheet at calibration time;
        pieces can be moved or swapped while the preview is open, so the
        contours, counts and labels have to follow what the camera sees now.
        """
        if frame is None or getattr(frame, 'ndim', 0) != 3:
            return False
        if tuple(frame.shape[1::-1]) != tuple(BOARD):
            return False  # raw camera frame, not rectified to the A4 board
        now = time.monotonic()
        if not force and now - self.live_hits_at < self.LIVE_SHAPES_INTERVAL:
            return False
        self.live_hits_at = now
        clean = frame
        bg = getattr(self, 'bg', None)
        if bg is not None:
            spot = self.preview_spot
            if spot is None and getattr(self, 'laser_on', False):
                # Not locating yet (waiting for a click): look for the beam
                # so its wide pink bloom can be suppressed before segmenting.
                if now - getattr(self, '_live_spot_at', 0.0) >= 0.5:
                    self._live_spot_at = now
                    try:
                        self._live_spot = find_spot(frame, bg, None, 60.0)
                    except Exception:
                        self._live_spot = None
                spot = getattr(self, '_live_spot', None)
            if spot is not None:
                try:
                    clean = suppress_halo(frame, bg, spot, pad=self.LIVE_HALO_PAD)
                except Exception:
                    clean = frame
        modes = tuple(dict.fromkeys(m for m in (self.mode, 'glare', 'color', 'light') if m))
        picked = None
        for mode in modes:
            try:
                hits, _ = find_paper(clean, preview_mode=mode, confirmations=())
            except Exception:
                continue
            # Never draw a merged glow/reflection blob as a paper piece.
            hits = [h for h in hits if self._live_shape_plausible(h)]
            hits = sorted(hits, key=lambda h: (h.center[1], h.center[0]))
            if picked is None or len(hits) > len(picked):
                picked = hits
            if len(hits) >= 4:
                break
        picked = picked or []
        if picked:
            self.live_hits = picked
            self._live_seen = now
        elif (self.live_hits is None
              or now - getattr(self, '_live_seen', 0.0) >= 0.8):
            # A short empty run can be a dropped/blown-out frame; clear the
            # old shapes only once the blank view persists.
            self.live_hits = picked
        return True

    def nearest_shape(self, x_mm, y_mm, limit_mm=26.0):
        """Number of the paper shape under a click, or None if too far."""
        items = self.paper_items()
        if not items:
            return None
        pts = np.asarray([r.center for r in items], float)
        dist = np.linalg.norm(pts - np.asarray([x_mm, y_mm], float), axis=1)
        i = int(np.argmin(dist))
        if float(dist[i]) > limit_mm:
            return None
        return i + 1, float(dist[i])

    def _preview_draw(self):
        base = self._preview_base
        if base is None:
            return None
        img = base.copy()
        h, w = img.shape[:2]
        colors = dict(circle=(0, 200, 0), square=(0, 255, 255),
                      triangle=(0, 0, 255), star=(255, 0, 255))
        order = ('triangle', 'square', 'circle', 'star')
        # Paper shapes (live detection on the current frame, board mm ->
        # preview pixels): coloured outline by shape, white cross + red dot
        # centre and the "index kind (x, y) mm" label, matching the A4 review
        # window.
        refs = self.paper_items()
        counts = {k: sum(r.kind == k for r in refs) for k in order}
        drawn = []
        for i, r in enumerate(refs, 1):
            color = colors.get(r.kind, (255, 255, 255))
            box = None
            contour = getattr(r, 'contour', None)
            if contour is not None:
                try:
                    contour = np.asarray(contour, np.int32).reshape(-1, 1, 2)
                    cv.drawContours(img, [contour], -1, color, 2, cv.LINE_AA)
                    box = cv.boundingRect(contour)
                except Exception:
                    box = None
            cx = int(round(float(r.center[0]) * SCALE))
            cy = int(round(float(r.center[1]) * SCALE))
            if 0 <= cx < w and 0 <= cy < h:
                cv.drawMarker(img, (cx, cy), (255, 255, 255),
                              cv.MARKER_CROSS, 14, 1, cv.LINE_AA)
                cv.circle(img, (cx, cy), 3, (0, 0, 255), -1, cv.LINE_AA)
            drawn.append((i, r, box, cx, cy))
        # Labels are placed greedily around each shape, avoiding overlap with
        # labels already put down (nearby pieces otherwise hide each other's
        # index and coordinates).
        placed = []

        def overlap(a, b):
            return (max(0, min(a[2], b[2]) - max(a[0], b[0]))
                    * max(0, min(a[3], b[3]) - max(a[1], b[1])))

        obstacles = [(j, (b[0] - 4, b[1] - 4, b[0] + b[2] + 4, b[1] + b[3] + 4))
                     for j, (_, _, b, _, _) in enumerate(drawn) if b is not None]
        y_min, y_max = self.PREVIEW_HEADER + 18, h - self.PREVIEW_FOOTER - 6
        for i, r, box, cx, cy in drawn:
            text = f'{i} {r.kind} ({r.center[0]:.1f},{r.center[1]:.1f})'
            tw, th = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, .5, 1)[0]
            if box is not None:
                x, y, bw, bh = box
                spots = [(x, y - 8), (x, y + bh + 18),
                         (x + bw - tw, y - 8), (x + bw - tw, y + bh + 18),
                         (x + (bw - tw) // 2, y - 8),
                         (x + (bw - tw) // 2, y + bh + 18),
                         (x + bw + 4, cy + 5), (x - tw - 4, cy + 5),
                         (x, y - 26), (x, y + bh + 36)]
            else:
                spots = [(cx + 6, cy - 8), (cx + 6, cy + 22),
                         (cx - tw - 6, cy - 8), (cx - tw - 6, cy + 22)]
            best = None
            for tx, ty in spots:
                tx = int(max(4, min(tx, max(4, w - tw - 4))))
                ty = int(max(y_min, min(ty, y_max)))
                rect = (tx - 2, ty - th - 2, tx + tw + 2, ty + 4)
                cost = 10 * sum(overlap(rect, other) for other in placed)
                cost += 4 * sum(overlap(rect, ob) for j, ob in obstacles if j != i - 1)
                if best is None or cost < best[0]:
                    best = (cost, tx, ty, rect)
                if cost == 0:
                    break
            _, tx, ty, rect = best
            placed.append(rect)
            cv.putText(img, text, (tx + 1, ty + 1), cv.FONT_HERSHEY_SIMPLEX,
                       .5, (0, 0, 0), 2, cv.LINE_AA)
            cv.putText(img, text, (tx, ty), cv.FONT_HERSHEY_SIMPLEX,
                       .5, (0, 255, 255), 1, cv.LINE_AA)
        goal = self.preview_goal
        spot = self.preview_spot
        if goal is not None:
            gx = int(round(float(goal[0]) * SCALE))
            gy = int(round(float(goal[1]) * SCALE))
            cv.circle(img, (gx, gy), 11, (0, 215, 255), 2, cv.LINE_AA)
            cv.drawMarker(img, (gx, gy), (0, 215, 255), cv.MARKER_CROSS, 16, 1, cv.LINE_AA)
            if spot is not None:
                sx = int(round(float(spot[0]) * SCALE))
                sy = int(round(float(spot[1]) * SCALE))
                cv.line(img, (sx, sy), (gx, gy), (0, 215, 255), 1, cv.LINE_AA)
        if spot is not None:
            sx = int(round(float(spot[0]) * SCALE))
            sy = int(round(float(spot[1]) * SCALE))
            cv.circle(img, (sx, sy), 14, (0, 0, 255), 1, cv.LINE_AA)
            cv.drawMarker(img, (sx, sy), (0, 0, 255), cv.MARKER_CROSS, 10, 1, cv.LINE_AA)
        overlay = img.copy()
        cv.rectangle(overlay, (0, 0), (w, self.PREVIEW_HEADER), (0, 0, 0), -1)
        cv.rectangle(overlay, (0, h - self.PREVIEW_FOOTER), (w, h), (0, 0, 0), -1)
        cv.addWeighted(overlay, 0.55, img, 0.45, 0, img)
        # Top row 1: shape counts coloured like their contours + centre key.
        x = 10
        for k in order:
            text = f'{k} {counts[k]}'
            cv.putText(img, text, (x + 1, 19), cv.FONT_HERSHEY_SIMPLEX,
                       .5, (0, 0, 0), 3, cv.LINE_AA)
            cv.putText(img, text, (x, 18), cv.FONT_HERSHEY_SIMPLEX,
                       .5, colors[k], 1, cv.LINE_AA)
            x += cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, .5, 1)[0][0] + 24
        tail = f'total {len(refs)} | centre (x, y) mm'
        cv.putText(img, tail, (x + 1, 19), cv.FONT_HERSHEY_SIMPLEX,
                   .45, (0, 0, 0), 3, cv.LINE_AA)
        cv.putText(img, tail, (x, 18), cv.FONT_HERSHEY_SIMPLEX,
                   .45, (255, 255, 255), 1, cv.LINE_AA)
        # Top row 2: pose, laser state, spot coordinates and current error.
        cmd = self.command
        pwm = laser_pwm_level(self.laser_brightness)
        laser_tag = (f'LASER ON {self.laser_brightness}% PWM{pwm}' if self.laser_on
                     else f'LASER OFF {self.laser_brightness}% PWM{pwm}')
        head = (f'YAW {cmd[0]:5.1f}  PITCH {cmd[1]:5.1f}   ' + laser_tag)
        if spot is not None:
            head += f'   SPOT ({spot[0]:5.1f},{spot[1]:5.1f})'
            if goal is not None:
                err = float(np.linalg.norm(np.asarray(goal, float) - np.asarray(spot, float)))
                head += f'   ERR {err:4.1f} mm'
        cv.putText(img, head, (8, 42), cv.FONT_HERSHEY_SIMPLEX, 0.48,
                   (255, 255, 255), 1, cv.LINE_AA)
        note = self.preview_note or 'L=laser  -/+=brightness  Q/Esc=close preview'
        cv.putText(img, note, (8, h - 8), cv.FONT_HERSHEY_SIMPLEX, 0.48,
                   (200, 255, 200), 1, cv.LINE_AA)
        return img

    def pump_preview(self, frame=None, *, force=False):
        """Refresh the optional live window; never affects the control flow."""
        if not self.show or self.preview_failed:
            return
        if frame is not None:
            self._preview_base = frame
        if self._preview_base is None:
            return
        now = time.monotonic()
        if not force and now - self._preview_time < 0.03:
            return
        self._preview_time = now
        try:
            if not self._preview_window:
                cv.namedWindow(self.PREVIEW_TITLE, cv.WINDOW_AUTOSIZE)
                cv.setMouseCallback(self.PREVIEW_TITLE, self._preview_mouse)
                self._preview_window = True
            elif (hasattr(cv, 'WND_PROP_VISIBLE')
                  and cv.getWindowProperty(self.PREVIEW_TITLE, cv.WND_PROP_VISIBLE) < 1):
                self._preview_closed = True
                self.show = False
                self._preview_window = False
                return
            self.refresh_live_shapes(self._preview_base)
            img = self._preview_draw()
            if img is not None:
                cv.imshow(self.PREVIEW_TITLE, img)
            key = cv.waitKey(1) & 0xFF
            if key in (ord('l'), ord('L')):
                # The preview window can take keyboard focus: let L still
                # toggle the laser there just like on the console.
                self.toggle_laser()
            elif key in (ord('-'), ord('_'), ord('[')):
                self.step_laser_brightness(-10)
            elif key in (ord('+'), ord('='), ord(']')):
                self.step_laser_brightness(+10)
            elif key in (ord('a'), ord('A')):
                # Auto-run the remaining closed-loop locating tests.  In the
                # manual WASD spot-search phase A means "yaw left" instead.
                if not getattr(self, '_manual_mode', False):
                    self._preview_keys.append('auto')
            elif key in (27, ord('q'), ord('Q')):
                self._preview_closed = True
                self.show = False
                try:
                    cv.destroyWindow(self.PREVIEW_TITLE)
                except Exception:
                    pass
                self._preview_window = False
        except Exception:
            # Headless session or missing GUI backend: keep the run going.
            self.preview_failed = True
            self.show = False
            log('实时预览窗口无法打开（无图形界面或被占用）；可加 --no-show 关闭预览。')
            try:
                cv.destroyAllWindows()
            except Exception:
                pass

    # ---------- device helpers ----------
    def set_laser(self, on, *, quiet=False):
        if self.link is None:
            raise RuntimeError('串口未连接，无法控制激光。')
        try:
            state = self.link.laser(bool(on))
        except Exception as exc:
            self.laser_on = False
            text = str(exc)
            if 'FORMAT' in text:
                text += '（固件不含 D6 激光指令，请重新上传 desk_gimbal.ino）'
            raise RuntimeError('激光开关失败：' + text) from exc
        self.laser_on = bool(state)
        if not quiet:
            log('激光已开启（D6）。' if self.laser_on else '激光已关闭（D6）。')
        return self.laser_on

    def toggle_laser(self):
        """One L key press toggles the D6 laser while the gimbal is armed."""
        if self.link is None or not self.armed:
            log('激光仅在舵机使能时可控：请先让程序连接串口并使能云台。')
            return
        try:
            self.set_laser(not self.laser_on)
        except Exception as exc:
            log(str(exc))

    def apply_laser_brightness(self, percent=None, *, announce=True):
        """Set the D6 PWM duty (1..100 %) on firmware with the B command."""
        if percent is not None:
            self.laser_brightness = int(np.clip(round(float(percent)), 1, 100))
        if self.link is None:
            return self.laser_brightness
        level = laser_pwm_level(self.laser_brightness)
        try:
            got = self.link.brightness(level)
        except Exception as exc:
            text = str(exc)
            if 'FORMAT' in text or 'RANGE' in text:
                self.laser_pwm_supported = False
                log('当前固件不支持 PWM 调光：请重新上传 '
                    'firmware/desk_gimbal/desk_gimbal.ino；本次激光保持全亮。')
            else:
                log('设置激光亮度失败：' + text)
            return self.laser_brightness
        self.laser_pwm_supported = True
        if announce:
            tail = '' if self.laser_on else '（激光未点亮，按 L 开光后可见）'
            log(f'激光亮度：{self.laser_brightness}%（D6 PWM {got}/255）{tail}')
        return self.laser_brightness

    def step_laser_brightness(self, delta, *, quiet=False):
        """Adjust brightness in whole percent steps while armed."""
        if self.link is None or not self.armed:
            if not quiet:
                log('激光亮度需在串口连接并使能云台后调节。')
            return
        if not self.laser_pwm_supported:
            if not quiet:
                log('当前固件不支持 PWM 调光，请重新上传 desk_gimbal.ino。')
            return
        self.apply_laser_brightness(self.laser_brightness + int(delta),
                                    announce=not quiet)

    def poll_keys(self):
        """Press L on the PC keyboard to toggle the laser during the run.

        The key is consumed with msvcrt instead of readline so it never gets
        inserted into a console prompt; non-L keys are discarded while the
        automatic pipeline is running.
        """
        if os.name != 'nt' or self.link is None or not self.armed:
            return
        try:
            import msvcrt
        except ImportError:
            return
        while msvcrt.kbhit():
            key = msvcrt.getwch()
            if key in ('\x00', '\xe0'):
                if msvcrt.kbhit():
                    msvcrt.getwch()
                continue
            if key in ('l', 'L'):
                self.toggle_laser()
            elif key in ('-', '_', '[', '－', '＿'):
                self.step_laser_brightness(-10)
            elif key in ('+', '=', ']', '＋', '＝'):
                self.step_laser_brightness(+10)
            elif getattr(self, '_manual_mode', False) and key in ('q', 'Q'):
                self._manual_cancel = True
            elif getattr(self, '_manual_mode', False) and key in ('c', 'C'):
                self._manual_keys.append('C')

    def resume_laser(self, *, force=False):
        """Relight a beam hidden by approach(blank=True) once the horn settled."""
        at = getattr(self, '_laser_resume_at', None)
        if at is None:
            return False
        if not force and time.monotonic() < at:
            return False
        self._laser_resume_at = None
        if self.armed and self.link is not None and not self.laser_on:
            try:
                self.set_laser(True, quiet=True)
            except Exception:
                self.laser_on = False
        self.shown_at = time.monotonic()
        return True

    def keepalive(self, keys=True):
        if not self.armed or self.link is None:
            return
        self.resume_laser()
        if keys:
            self.poll_keys()
        now = time.monotonic()
        if now - self.last_ping < 0.30:
            return
        try:
            self.link.ping()
        except Exception:
            self.link.arm()          # ARM leaves the beam off; restore it.
            if self.laser_on:
                self.link.laser(True)
            self.link.move(self.command)
        self.last_ping = time.monotonic()

    def sleep(self, seconds):
        end = time.monotonic() + max(0.0, seconds)
        while True:
            self.keepalive()
            if self.show:
                self._pump_live_frame()
            now = time.monotonic()
            if now >= end:
                return
            time.sleep(min(0.04, end - now))

    def _pump_live_frame(self):
        """Show the newest camera frame while the program is waiting.

        Without draining, servo waits left the last drawn picture on screen
        for the whole wait and then handed the next read an old queued frame.
        """
        grabber = getattr(self, '_grabber', None)
        if grabber is not None:
            frame, _, _ = grabber.latest()
            if (frame is not None and frame.shape[1::-1] == self.rect.size
                    and float(frame.std(axis=(0, 1)).max()) >= 2.0):
                try:
                    self.pump_preview(self.rect(frame))
                    return
                except Exception:
                    pass
        self.pump_preview()

    def _next_raw(self, timeout=0.03):
        """Newest fresh raw frame not yet consumed by the calibration window."""
        grabber = getattr(self, '_grabber', None)
        if grabber is None:
            ok, frame = self.cap.read()
            return frame if ok else None
        last = getattr(self, '_last_plane_seq', 0)
        frame, seq = grabber.wait_newer(last, timeout)
        if seq <= last or frame is None:
            return None
        self._last_plane_seq = seq
        return frame

    def open_camera(self):
        index = self.args.camera
        cap = cv.VideoCapture(index, cv.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f'无法打开相机 {index}，请确认未被工作台占用。')
        cap.set(cv.CAP_PROP_FRAME_WIDTH, self.rect.size[0])
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, self.rect.size[1])
        cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
        deadline = time.monotonic() + 8.0
        ok_frame = None
        while time.monotonic() < deadline:
            ok, raw = cap.read()
            if not ok or raw is None:
                time.sleep(0.05)
                continue
            if raw.shape[1::-1] != self.rect.size or float(raw.mean()) <= 2.0:
                continue
            if float(raw.std(axis=(0, 1)).max()) < 2.0:
                continue  # blank placeholder, e.g. Iriun without the phone
            ok_frame = raw
            if self.show:
                try:
                    self.pump_preview(self.rect(raw))
                except Exception:
                    self.pump_preview(raw)
            break
        if ok_frame is None:
            cap.release()
            raise RuntimeError('相机没有有效画面：请确认手机端 Iriun Webcam 已运行且与电脑连接同一 WiFi，'
                               '并关闭占用相机的工作台等程序后重试。')
        self.cap = cap
        # Iriun's auto exposure ramps for a second or two after opening:
        # paper colour masks miss shapes in the first dark frames. Wait for a
        # few frames with a stable mean brightness before handing the stream on.
        last, steady = None, 0
        end = time.monotonic() + 5.0
        while time.monotonic() < end:
            ok, raw = cap.read()
            if not ok or raw is None or raw.shape[1::-1] != self.rect.size:
                continue
            if self.show and float(raw.std(axis=(0, 1)).max()) >= 2.0:
                try:
                    self.pump_preview(self.rect(raw))
                except Exception:
                    pass
            mean = float(raw.mean())
            if mean > 2.0 and last is not None and abs(mean - last) < 1.5:
                steady += 1
                if steady >= 3:
                    break
            else:
                steady = 0
            last = mean if mean > 2.0 else last
        for _ in range(3):
            cap.read()
        # Drain continuously from now on: only the newest frame is ever shown
        # or measured, so latency no longer grows with every servo wait.
        self._grabber = FrameGrabber(cap)
        self._grabber.start()
        self._last_raw_seq = 0
        self._last_plane_seq = 0

    def read_raw(self, timeout=2.0):
        grabber = getattr(self, '_grabber', None)
        if grabber is None:
            return self._read_raw_direct(timeout)
        deadline = time.monotonic() + timeout
        blank = False
        last = getattr(self, '_last_raw_seq', 0)
        while time.monotonic() < deadline:
            left = deadline - time.monotonic()
            frame, seq = grabber.wait_newer(last, min(0.08, max(0.0, left)))
            if seq <= last or frame is None:
                continue
            if frame.shape[1::-1] != self.rect.size:
                last = seq
                continue
            if float(frame.std(axis=(0, 1)).max()) < 2.0:
                # Iriun occasionally emits a single blank frame while the
                # phone stream reconnects; only a run of them is fatal.
                blank = True
                last = seq
                continue
            raw = frame
            self._last_raw_seq = seq
            if self.show:
                try:
                    self.pump_preview(self.rect(raw))
                except Exception:
                    self.pump_preview(raw)
            return raw
        if blank:
            raise RuntimeError('相机画面为空白（Iriun 未连接手机？）。'
                               '请确认手机端 Iriun Webcam 正在传输画面。')
        raise RuntimeError('长时间未收到相机画面。')

    def _read_raw_direct(self, timeout=2.0):
        """Old on-demand read used only when no drain thread exists (tests)."""
        deadline = time.monotonic() + timeout
        blank = False
        while time.monotonic() < deadline:
            ok, raw = self.cap.read()
            if ok and raw is not None and raw.shape[1::-1] == self.rect.size:
                if float(raw.std(axis=(0, 1)).max()) < 2.0:
                    blank = True
                    time.sleep(0.05)
                    continue
                if self.show:
                    try:
                        self.pump_preview(self.rect(raw))
                    except Exception:
                        self.pump_preview(raw)
                return raw
            time.sleep(0.02)
        if blank:
            raise RuntimeError('相机画面为空白（Iriun 未连接手机？）。'
                               '请确认手机端 Iriun Webcam 正在传输画面。')
        raise RuntimeError('长时间未收到相机画面。')

    def read_frame(self):
        return self.rect(self.read_raw())

    def connect(self):
        link = Link(self.args.port)
        try:
            link.stop()          # Hold also forces the D6 laser off.
        except Exception:
            link.port.close()
            raise
        self.link = link
        self.armed = False
        self.laser_on = False

    def approach(self, dest, settle=SETTLE, blank=False):
        """Drive to dest with the gear slack always taken up from below.

        The servos have ~1.2 deg of backlash (the same command lands 10-25 mm
        apart near the top-right corner depending on which side it was
        approached from). Dip BACKLASH below the target first, wait until the
        horns reach that lower pose, then rise to the target: every observed
        pose is then a repeatable function of its command.

        With ``blank`` the beam is switched off for the whole dip/travel and
        switched back on only once the horn is settled at ``dest``.  During
        closed-loop positioning the pre-dip would otherwise make the visible
        laser spot swing 20-40 mm away and back on every correction, which
        looks like the beam is bouncing around the target.
        """
        dest = quantize_command(dest)
        if not feasible(dest):
            raise ValueError(f'角度越界 {dest}')
        if getattr(self, '_laser_resume_at', None) is not None:
            self.resume_laser(force=True)
        self.hidden_at = None
        self.shown_at = None
        hidden = bool(blank and self.laser_on and self.link is not None)
        if hidden:
            try:
                self.set_laser(False, quiet=True)
                self.hidden_at = time.monotonic()
                self.blank_serial = getattr(self, 'blank_serial', 0) + 1
            except Exception:
                hidden = False
                self.hidden_at = None
        try:
            current = self.command.copy()
            pre = quantize_command(np.clip(dest - BACKLASH, *AXIS_LIMITS))
            if float(np.max(np.abs(pre - current))) > 0.05:
                self.link.move(pre)
                self.command = pre
                self.last_ping = time.monotonic()
                # Firmware slews with an eased 50 deg/s profile; reaching `pre` is enough to strain
                # the gear train on the lower side. The short dwell keeps the
                # intermediate pose out of stable camera readings.
                # The horn must really reach `pre` before the final move: with
                # only a 0.06 s pause the gear was still coasting on the upper
                # side and the same command landed 10-15 mm apart. Wait like the
                # proven goto_cmd(): a mechanical settle interval plus the slew.
                self.sleep(0.40 + slew_time(pre - current))
            travel = slew_time(dest - pre)
            self.link.move(dest)
            self.command = dest
            self.last_ping = time.monotonic()
            self.moved_at = self.last_ping
            self.freeze_until = self.moved_at + settle + travel
            if hidden and self.armed and self.link is not None:
                # Keep the beam dark for the whole back-and-forth travel and
                # relight only at the settled target pose: relighting at the
                # start of the final slew made the visible spot sweep in from
                # ~25 mm below (looked like the beam "popping"/bouncing).
                self._laser_resume_at = self.freeze_until
        finally:
            if (hidden and self._laser_resume_at is None
                    and self.armed and self.link is not None):
                try:
                    self.set_laser(True, quiet=True)
                except Exception:
                    self.laser_on = False
                self.shown_at = time.monotonic()

    def move(self, dest, settle=SETTLE):
        self.approach(dest, settle)

    def nudge(self, dest, settle=SETTLE):
        """Correction step that keeps the 'approached from below' landing.

        approach() dips BACKLASH below the target and rises so the final
        motion always comes from the same side of the gear slack.  Inside a
        correction sequence the horn is already on that rising side, so a
        target at or above the current command on both axes can move straight
        there: no 2.5 deg dip, no 0.4 s dwell and the beam stays lit for the
        tiny one-way step.  Any downward axis still takes the full dipped
        approach (with the beam hidden while it swings).
        """
        dest = quantize_command(dest)
        if not feasible(dest):
            raise ValueError(f'角度越界 {dest}')
        if getattr(self, '_laser_resume_at', None) is not None:
            self.resume_laser(force=True)
        current = self.command.copy()
        delta = dest - current
        if float(np.max(np.abs(delta))) <= 0.05:
            self.command = dest
            return
        if bool(np.all(delta >= -1e-9)):
            travel = slew_time(delta)
            self.link.move(dest)
            self.command = dest
            self.last_ping = time.monotonic()
            self.moved_at = self.last_ping
            self.freeze_until = self.moved_at + settle + travel
            return
        self.approach(dest, settle=settle, blank=True)

    def correct_move(self, dest):
        """Closed-loop correction: keeps the backlash branch, dips only if needed."""
        self.nudge(dest)

    def quick_move(self, dest, settle=SCAN_SETTLE):
        """Fast search move: direct slew, no backlash dip or pre-dwell.

        Only while hunting for the beam: the landing accuracy of a scan pose
        is irrelevant (the accepted pose is re-issued through approach()
        before calibration, so the starting sample keeps the same backlash
        bias as every later point).
        """
        dest = quantize_command(dest)
        if not feasible(dest):
            raise ValueError(f'角度越界 {dest}')
        travel = slew_time(dest - self.command)
        self.link.move(dest)
        self.command = dest
        self.last_ping = time.monotonic()
        self.moved_at = self.last_ping
        self.freeze_until = self.moved_at + settle + travel

    # ---------- vision ----------
    def detect(self, frame, target=None, strict=False, radius=28.0):
        try:
            spot = find_spot(frame, self.bg, target, radius, strict=strict)
        except AmbiguousSpot:
            raise ValueError('检测到多个光斑或亮峰，已停止。请检查反光和背景。')
        clean = suppress_halo(frame, self.bg, spot)
        hits, _ = find_paper(clean, preview_mode=self.mode,
                             confirmations=getattr(self.rect, 'confirmations', ()))
        matched = match(self.ref, hits)
        # One paper can be missed in a single frame when the dim desk lamp or
        # the laser bloom washes out a pale piece. The layout is still usable
        # as long as most pieces are found and every found centre sits on its
        # reference; capture_background() separately insists on all pieces.
        aligned = (len(matched) >= max(4, len(self.ref) - 3) and
                   all(np.linalg.norm(self.ref[n - 1].center - h.center) <= ALIGN_TOL
                       for n, h in matched.items()))
        return spot, aligned, matched

    def live_homography(self, raw):
        """Refit the A4 homography on the current raw frame; None if unverified."""
        try:
            und = self.rect.undistort(raw)
        except Exception:
            return None
        clean = suppress_halo(und, und, None)
        modes = tuple(dict.fromkeys(m for m in ('glare', 'light', 'color', self.mode) if m))
        for mode in modes:
            try:
                hits, _ = find_paper(clean, preview_mode=mode, confirmations=())
            except Exception:
                continue
            if len(hits) < 4:
                continue
            for fit in fit_homographies(hits, self.ref):
                H = fit['H']
                # A four-anchor homography fits the anchors exactly but lets a
                # single noisy centroid tilt the whole sheet by 1-3 mm.  Refine
                # it on all matching piece centres before accepting it.
                try:
                    src, dst = [], []
                    proj = cv.perspectiveTransform(
                        np.float32([[h.center[0] * SCALE, h.center[1] * SCALE] for h in hits]
                                   ).reshape(-1, 1, 2), H).reshape(-1, 2)
                    used = set()
                    for r in self.ref:
                        best = None
                        for i, (h, pt) in enumerate(zip(hits, proj)):
                            if i in used or h.kind != r.kind:
                                continue
                            dist = float(np.linalg.norm(pt - r.center * SCALE)) / SCALE
                            if dist <= 2.5 and (best is None or dist < best[0]):
                                best = (dist, i)
                        if best is not None:
                            used.add(best[1])
                            src.append([hits[best[1]].center[0] * SCALE,
                                        hits[best[1]].center[1] * SCALE])
                            dst.append([r.center[0] * SCALE, r.center[1] * SCALE])
                    if len(src) >= 6:
                        refined, _ = cv.findHomography(np.float32(src), np.float32(dst), 0)
                        if refined is not None and np.isfinite(refined).all():
                            H = refined
                except Exception:
                    pass
                checked = self.verify_homography(und, H, self.ref, mode)
                if checked is not None:
                    return H, checked[0], fit['used']
        return None

    def sync_view(self, *, announce=True):
        """Follow a phone-stream framing/aspect switch while the run is going.

        Iriun occasionally switches between sensor crops (16:9 <-> 4:3) when
        exposure or app state changes: the same sheet suddenly looks vertically
        stretched and a fixed homography is wrong.  Re-fit the board
        homography from the visible pieces and re-warp the stored raw
        background, so millimetre targets stay valid.
        """
        if getattr(self, 'bg_raw', None) is None:
            return False
        try:
            raw = self.read_raw()
        except Exception:
            return False
        # Quick gate: if the stored homography still puts every piece on its
        # reference centre, the view has not switched crop/aspect.  Refitting
        # on such a frame only adds 0.2-0.5 mm of noise to the millimetre
        # coordinate frame (and makes the closed-loop chase phantom errors).
        try:
            frame = self.rect(raw)
            clean = suppress_halo(frame, frame, None)
            hits, _ = find_paper(clean, preview_mode=self.mode,
                                 confirmations=getattr(self.rect, 'confirmations', ()))
            matched = match(self.ref, hits)
            if len(matched) >= max(4, len(self.ref) - 2):
                dev = max(float(np.linalg.norm(self.ref[n - 1].center - h.center))
                          for n, h in matched.items())
                if dev <= 2.5:
                    return False
        except Exception:
            pass
        got = self.live_homography(raw)
        if got is None:
            return False
        H, peak, used = got
        old = np.asarray(self.rect.H, float)
        pts = np.float32([[r.center[0] * SCALE, r.center[1] * SCALE]
                          for r in self.ref]).reshape(-1, 1, 2)
        # How far the new board frame moves the reference centres relative to
        # the stored one: compare H@inv(old) against the identity, not H and
        # old applied to board coordinates (which are not camera pixels).
        try:
            delta = H @ np.linalg.inv(old)
            moved = cv.perspectiveTransform(pts, delta).reshape(-1, 2)
            shift = float(np.max(np.linalg.norm(moved - pts.reshape(-1, 2), axis=1))) / SCALE
        except Exception:
            return False
        if shift < 3.0:
            return False
        self.rect.H = np.asarray(H, float)
        und = self.rect.undistort(self.bg_raw)
        self.bg = cv.warpPerspective(und, self.rect.H, BOARD)
        if announce:
            log(f'检测到相机画面帧幅变化（纸片偏移 {shift:.1f} mm），已重新对齐（{used} 点，'
                f'最大偏差 {peak:.2f} mm）')
        return True

    def tracked_spot(self, frame, target):
        """Laser spot only: the closed-loop phase needs no full-sheet detection."""
        for radius in (28.0, 60.0):
            try:
                spot = find_spot(frame, self.bg, target, radius, strict=False)
            except AmbiguousSpot:
                spot = None
            if spot is not None:
                return spot
        return None

    def rebuild_reference(self, raw):
        """Re-detect the paper pieces on a fixed view and save a fresh reference.

        Keeps the existing A4 homography (four-corner matrix) so millimetre
        coordinates do not change; only the piece list / saved reference photo
        and detection mode are rebuilt.  Used when the saved reference lists
        fewer pieces than the sheet actually holds (a pale piece missed at
        capture time under the old lighting).
        """
        with np.load(self.plane / 'table.npz', allow_pickle=True) as data:
            H = np.asarray(data['H'], float)
            clicks = np.asarray(data['clicks'], np.float32)
            source = str(data['source']) if 'source' in data else self.plane.name
            turns = int(data['turns']) if 'turns' in data else 0
        bare = Rectifier(self.plane / 'intrinsic.npz')
        und = bare.undistort(raw)
        board = cv.warpPerspective(und, H, BOARD)
        best = None
        for mode in ('light', self.mode, 'glare', 'color'):
            if mode is None:
                continue
            try:
                hits, mask = find_paper(board, preview_mode=mode)
            except Exception:
                continue
            if best is None or len(hits) > len(best[1]):
                best = (mode, hits, mask)
        if best is None or len(best[1]) < 4:
            raise ValueError('当前画面识别不到足够的纸片，无法重建参考。')
        mode, hits, mask = best
        hits = sorted(hits, key=lambda h: (h.center[1], h.center[0]))
        out = self.record_root / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_auto')
        out.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(self.plane / 'intrinsic.npz', out / 'intrinsic.npz')
        image_out(out / '原图.png', raw)
        image_out(out / '校正画面.png', board)
        image_out(out / '颜色分割.png', mask)
        image_out(out / '识别预览.png', self._plane_preview(board, hits))
        with (out / '纸片坐标.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.writer(stream)
            writer.writerow(['编号', '图形', 'X_mm', 'Y_mm'])
            for n, h in enumerate(hits, 1):
                writer.writerow([n, NAMES[h.kind],
                                 round(float(h.center[0]), 3),
                                 round(float(h.center[1]), 3)])
        name = {v: k for k, v in MODES.items()}.get(mode, '浅色纸片 · 深底')
        (out / '识别模式.txt').write_text(name, encoding='utf-8-sig')
        np.savez(out / 'table.npz', H=H, clicks=clicks, size=self.rect.size,
                 turns=turns, source=source, confirmations=json.dumps([]))
        self.plane = out
        self.ref_img, self.ref = load_reference(out)
        self.rect = Rectifier(out / 'intrinsic.npz', out / 'table.npz')
        self.mode = saved_mode(out / 'table.npz')
        log(f'已按当前画面重建纸片参考：{len(self.ref)} 张（识别模式 {name}），'
            f'新平面记录 {out.name}')
        for n, h in enumerate(self.ref, 1):
            log(f'   {n:02d} 号 {NAMES[h.kind]:<3s} ({h.center[0]:6.1f}, {h.center[1]:6.1f}) mm')

    def plane_aligned(self, raw):
        try:
            frame = self.rect(raw)
            clean = suppress_halo(frame, frame, None)
            hits, _ = find_paper(clean, preview_mode=self.mode,
                                 confirmations=getattr(self.rect, 'confirmations', ()))
            matched = match(self.ref, hits)
        except Exception:
            return False
        return (len(matched) == len(self.ref) and
                all(np.linalg.norm(self.ref[n - 1].center - h.center) <= ALIGN_TOL
                    for n, h in matched.items()))

    # ---------- per-run A4 plane calibration (camera moves each experiment) ----------
    @staticmethod
    def a4_homography(points):
        """Undistorted camera pixels -> BOARD pixels, TL/TR/BR/BL order."""
        pts = np.float32(points)
        if (pts.shape != (4, 2) or not cv.isContourConvex(pts)
                or cv.contourArea(pts, oriented=True) < 1000
                or pts[[0, 3], 0].mean() >= pts[[1, 2], 0].mean()
                or pts[:2, 1].mean() >= pts[2:, 1].mean()):
            raise ValueError('请按「左上、右上、右下、左下」顺序点选 A4 底纸四角，并让底纸长边横向放置。')
        edges = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
        if edges[0] + edges[2] < edges[1] + edges[3]:
            raise ValueError('A4 底纸长边应横向放置：请旋转画面或底纸后重新点四角。')
        return cv.getPerspectiveTransform(pts, BOARD_CORNERS)

    @staticmethod
    def _detect_on_board(board, mode):
        hits, mask = find_paper(board, preview_mode=mode)
        return sorted(hits, key=lambda h: (h.center[1], h.center[0])), mask

    @staticmethod
    def _plane_preview(board, hits):
        """Rectified black sheet with coloured shape contours and mm centres.

        Contour colour by shape (BGR): circle=green, square=yellow,
        triangle=red, star=purple. No bounding boxes; centre cross + dot and
        the text ``index kind (x_mm,y_mm)`` are drawn for every piece.
        """
        colors = dict(circle=(0, 200, 0), square=(0, 255, 255),
                      triangle=(0, 0, 255), star=(255, 0, 255))
        order = ('triangle', 'square', 'circle', 'star')
        counts = {k: sum(h.kind == k for h in hits) for k in order}
        vis = board.copy()
        for n, h in enumerate(hits, 1):
            color = colors.get(h.kind, (255, 255, 255))
            contour = np.asarray(h.contour, np.int32).reshape(-1, 1, 2)
            cv.drawContours(vis, [contour], -1, color, 2, cv.LINE_AA)
            cx, cy = np.rint(h.center * SCALE).astype(int)
            cv.drawMarker(vis, (int(cx), int(cy)), (255, 255, 255),
                          cv.MARKER_CROSS, 14, 1, cv.LINE_AA)
            cv.circle(vis, (int(cx), int(cy)), 3, (0, 0, 255), -1, cv.LINE_AA)
            x, y, w, hh = cv.boundingRect(contour)
            text = f'{n} {h.kind} ({h.center[0]:.1f},{h.center[1]:.1f})'
            tx = max(4, min(x, vis.shape[1] - 250))
            ty = y - 8 if y > 46 else min(vis.shape[0] - 6, y + hh + 18)
            cv.putText(vis, text, (tx + 1, ty + 1), cv.FONT_HERSHEY_SIMPLEX,
                       .5, (0, 0, 0), 2, cv.LINE_AA)
            cv.putText(vis, text, (tx, ty), cv.FONT_HERSHEY_SIMPLEX,
                       .5, (0, 255, 255), 1, cv.LINE_AA)
        # Top summary bar: shape counts coloured like the contour legend,
        # followed by the centre-marker key.  Shared by the live review window
        # and the saved 识别预览.png.
        overlay = vis.copy()
        cv.rectangle(overlay, (0, 0), (vis.shape[1], 32), (0, 0, 0), -1)
        cv.addWeighted(overlay, 0.58, vis, 0.42, 0, vis)
        x = 10
        for k in order:
            text = f'{k} {counts[k]}'
            cv.putText(vis, text, (x + 1, 23), cv.FONT_HERSHEY_SIMPLEX,
                       .5, (0, 0, 0), 3, cv.LINE_AA)
            cv.putText(vis, text, (x, 22), cv.FONT_HERSHEY_SIMPLEX,
                       .5, colors[k], 1, cv.LINE_AA)
            x += cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, .5, 1)[0][0] + 24
        tail = f'total {len(hits)} | white cross + red dot = centre (x, y) mm'
        cv.putText(vis, tail, (x + 1, 23), cv.FONT_HERSHEY_SIMPLEX,
                   .45, (0, 0, 0), 3, cv.LINE_AA)
        cv.putText(vis, tail, (x, 22), cv.FONT_HERSHEY_SIMPLEX,
                   .45, (255, 255, 255), 1, cv.LINE_AA)
        return vis

    @staticmethod
    def _log_shapes(hits):
        counts = {k: sum(h.kind == k for h in hits) for k in NAMES}
        summary = '，'.join(f'{NAMES[k]} {n} 张' for k, n in counts.items())
        log(f'识别到 {len(hits)} 张彩色纸片：{summary or "无"}')
        log('编号  形状     中心X(mm)   中心Y(mm)')
        for n, h in enumerate(hits, 1):
            log(f'{n:2d}    {NAMES[h.kind]:<4}   {h.center[0]:8.2f}   {h.center[1]:8.2f}')

    def save_a4_plane(self, raw, undistorted, points, H, mode, hits, mask,
                      board, *, name=None):
        """Write a plane record with the same files as the studio's commit_plane."""
        out = self.record_root / (name or datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        out.mkdir(parents=True, exist_ok=False)
        with np.load(self.plane / 'table.npz', allow_pickle=True) as data:
            source = str(data['source']) if 'source' in data else self.plane.name
        shutil.copyfile(self.plane / 'intrinsic.npz', out / 'intrinsic.npz')
        image_out(out / '原图.png', raw)
        image_out(out / '去畸变.png', undistorted)
        image_out(out / '校正画面.png', board)
        image_out(out / '颜色分割.png', mask)
        preview = self._plane_preview(board, hits)
        with (out / '纸片坐标.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.writer(stream)
            writer.writerow(['编号', '图形', 'X_mm', 'Y_mm'])
            for n, h in enumerate(hits, 1):
                writer.writerow([n, NAMES[h.kind],
                                 round(float(h.center[0]), 3),
                                 round(float(h.center[1]), 3)])
        image_out(out / '识别预览.png', preview)
        mode_name = {v: k for k, v in MODES.items()}.get(mode, '彩纸 · 自动抗反光')
        (out / '识别模式.txt').write_text(mode_name, encoding='utf-8')
        np.savez(out / 'table.npz', H=np.asarray(H, np.float64),
                 clicks=np.float32(np.asarray(points, float)),
                 size=np.asarray(self.rect.size, np.int32), turns=0,
                 source=source, confirmations=json.dumps([]))
        self.plane = out
        self.ref_img, self.ref = load_reference(out)
        self.rect = Rectifier(out / 'intrinsic.npz', out / 'table.npz')
        self.mode = saved_mode(out / 'table.npz')
        log(f'本次 A4 平面标定已保存：{out}（识别到 {len(self.ref)} 张纸片，'
            f'模式：{mode_name}）')
        return out

    def choose_a4_plane(self, raw):
        """Show the live Iriun view, click this run's A4 corners, inspect shapes.

        The phone/camera is moved between experiments, so the perspective map
        is re-established every run. The live undistorted picture is shown;
        clicks in order TL, TR, BR, BL define the black A4 sheet plane. After
        Enter the rectified sheet is shown with each coloured paper piece
        framed, numbered and labelled with its shape and geometric centre (mm).
        """
        log('本次 A4 平面标定：已连接 Iriun Webcam，实时画面窗口已打开；'
            '请按「左上→右上→右下→左下」点击底纸四角。')
        bare = Rectifier(self.plane / 'intrinsic.npz')
        if raw.shape[1::-1] != bare.size:
            raise ValueError(f'相机分辨率 {raw.shape[1::-1]} 与内参 {bare.size} 不一致，'
                             '请恢复相机分辨率或先做相机标定。')
        und = bare.undistort(raw)
        sh, sw = und.shape[:2]
        scale = min(1.0, 1100.0 / sw, 620.0 / sh)
        dw, dh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
        latest_raw, latest_und = raw, und
        latest_base = (cv.resize(und, (dw, dh), interpolation=cv.INTER_AREA)
                       if scale < 1 else und.copy())
        win = 'Iriun Webcam - A4 plane calibration (TL TR BR BL)'
        points = []
        state = dict(review=False, H=None, board=None, hits=None, mask=None,
                     mode=None, points=None, raw=None, und=None)
        modes = list(dict.fromkeys([m for m in (self.mode, 'glare', 'auto', 'color')
                                    if m in MODES.values()]))

        def on_mouse(event, x, y, flags, param):
            if event == cv.EVENT_LBUTTONDOWN and not state['review'] and len(points) < 4:
                points.append((min(max(x, 0), dw - 1), min(max(y, 0), dh - 1)))

        def hud(img, line1, line2):
            for text, y in ((line1, 24), (line2, 52)):
                cv.putText(img, text, (11, y + 1), cv.FONT_HERSHEY_SIMPLEX,
                           .58, (0, 0, 0), 4, cv.LINE_AA)
                cv.putText(img, text, (10, y), cv.FONT_HERSHEY_SIMPLEX,
                           .58, (0, 255, 255), 2, cv.LINE_AA)

        cv.namedWindow(win, cv.WINDOW_AUTOSIZE)
        cv.setMouseCallback(win, on_mouse)
        saved = None
        last_detect = 0.0

        def enter_review():
            """Switch straight into the live rectified review once 4 corners exist."""
            nonlocal last_detect
            pts = [(x / scale, y / scale) for x, y in points]
            try:
                H = self.a4_homography(pts)
            except ValueError as exc:
                log(str(exc))
                points.clear()
                return False
            board = cv.warpPerspective(latest_und, H, BOARD)
            mode = state['mode'] or modes[0]
            log(f'四角已确认，正在识别彩色纸片（模式 {mode}）...')
            try:
                hits, mask = self._detect_on_board(board, mode)
            except Exception:
                hits, mask = [], state['mask']
            state.update(review=True, H=H, board=board, hits=hits,
                         mask=mask, mode=mode, points=pts,
                         raw=latest_raw, und=latest_und)
            last_detect = time.monotonic()
            log(f'识别到 {len(hits)} 张纸片。实时校正画面已接管：轮廓与坐标随画面刷新，'
                '回车保存并继续，R 重新点四角，M 切换识别模式。')
            self._log_shapes(hits)
            return True

        try:
            while True:
                frame = self._next_raw(0.03)
                if (frame is not None and frame.shape[1::-1] == bare.size
                        and float(frame.std(axis=(0, 1)).max()) >= 2.0):
                    latest_raw = frame
                    latest_und = bare.undistort(frame)
                    latest_base = (cv.resize(latest_und, (dw, dh),
                                             interpolation=cv.INTER_AREA)
                                   if scale < 1 else latest_und.copy())
                # No Enter needed: the fourth corner click flips straight to
                # the live rectified board with shapes overlaid.
                if not state['review'] and len(points) == 4:
                    enter_review()
                if not state['review']:
                    img = latest_base.copy()
                    names = ('TL', 'TR', 'BR', 'BL')
                    for i, (x, y) in enumerate(points):
                        cv.circle(img, (x, y), 6, (0, 255, 255), -1)
                        cv.circle(img, (x, y), 9, (0, 0, 255), 2)
                        cv.putText(img, names[i], (x + 10, y - 10),
                                   cv.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
                    hud(img, 'LIVE Iriun Webcam | click black A4 sheet corners: '
                             'TL > TR > BR > BL | 4th click = live preview',
                        f'{len(points)}/4 clicked | R=reset | Esc=cancel')
                    cv.imshow(win, img)
                else:
                    # Keep the review live too: warp every new camera frame
                    # through H and re-detect pieces so contours, counts and
                    # centre coordinates follow papers moved or swapped on
                    # the sheet instead of freezing on the Enter keyframe.
                    state['board'] = cv.warpPerspective(latest_und, state['H'], BOARD)
                    state['raw'], state['und'] = latest_raw, latest_und
                    now = time.monotonic()
                    if now - last_detect >= 0.22:
                        try:
                            hits, mask = self._detect_on_board(
                                state['board'], state['mode'])
                        except Exception:
                            hits, mask = state['hits'], state['mask']
                        state.update(hits=hits, mask=mask)
                        last_detect = now
                    vis = self._plane_preview(state['board'], state['hits'])
                    vh = vis.shape[0]
                    bar = vis.copy()
                    cv.rectangle(bar, (0, vh - 30), (vis.shape[1], vh), (0, 0, 0), -1)
                    cv.addWeighted(bar, 0.58, vis, 0.42, 0, vis)
                    cv.putText(vis, 'LIVE review | Enter=save & continue | R=reclick | M=switch mode | Esc=cancel',
                               (10, vh - 9), cv.FONT_HERSHEY_SIMPLEX, .5,
                               (0, 255, 255), 1, cv.LINE_AA)
                    cv.imshow(win, vis)
                if cv.getWindowProperty(win, cv.WND_PROP_VISIBLE) < 1:
                    raise ValueError('A4 平面标定窗口被关闭，运行取消。')
                key = cv.waitKey(5 if not state['review'] else 10) & 0xFF
                if key == 255:
                    continue
                if key in (27, ord('q'), ord('Q')):
                    raise ValueError('已取消 A4 平面标定。')
                if key in (ord('r'), ord('R')):
                    points.clear()
                    state.update(review=False, hits=None, mask=None)
                    log('已清空四角，实时画面继续，请重新点击底纸四角。')
                    continue
                if state['review'] and key in (ord('m'), ord('M')):
                    nxt = modes[(modes.index(state['mode']) + 1) % len(modes)]
                    hits, mask = self._detect_on_board(state['board'], nxt)
                    state.update(mode=nxt, hits=hits, mask=mask)
                    last_detect = time.monotonic()
                    log(f'切换识别模式为 {nxt}：识别到 {len(hits)} 张纸片。')
                    self._log_shapes(hits)
                    continue
                if key in (10, 13):
                    if not state['review']:
                        log(f'请点满 4 个角（当前 {len(points)}/4），点满第 4 个角会自动进入实时预览。')
                        continue
                    else:
                        # Save a frame-consistent set: the latest live picture,
                        # its rectified board and the detection on that board.
                        board = cv.warpPerspective(latest_und, state['H'], BOARD)
                        try:
                            hits, mask = self._detect_on_board(board, state['mode'])
                        except Exception:
                            hits, mask = state['hits'], state['mask']
                        state.update(board=board, raw=latest_raw, und=latest_und,
                                     hits=hits, mask=mask)
                        if len(state['hits']) < 4:
                            log(f'只识别到 {len(state["hits"])} 张纸片，至少需要 4 张；'
                                '按 M 切换识别模式或 R 重新点四角。')
                            continue
                        if len(state['hits']) != len(self.ref):
                            log(f'注意：本次识别 {len(state["hits"])} 张，与上次参考 '
                                f'{len(self.ref)} 张不同；若确认无误可按回车保存，否则 R 重选。')
                        saved = self.save_a4_plane(
                            state['raw'], state['und'], state['points'], state['H'],
                            state['mode'], state['hits'], state['mask'], state['board'])
                        break
        finally:
            try:
                cv.destroyWindow(win)
            except cv.error:
                pass
        return saved

    @staticmethod
    def verify_homography(und, H, ref, mode):
        """Warp with H; require all reference shapes on the rectified board.

        Returns (worst_mm, border_penalty) or None. The penalty is the part of
        the board border that is not dark sheet (wood/bright clutter), which
        favours a true A4 rectification over a skewed saved coordinate frame.
        """
        warp = cv.warpPerspective(und, H, BOARD)
        hits, _ = find_paper(suppress_halo(warp, warp, None), preview_mode=mode,
                             confirmations=())
        matched = match(ref, hits, tolerance=2.5)
        if len(matched) != len(ref):
            return None
        peak = max(float(np.linalg.norm(ref[n - 1].center - h.center))
                   for n, h in matched.items())
        if peak > 2.0:
            return None
        hsv = cv.cvtColor(warp, cv.COLOR_BGR2HSV)
        S, V = hsv[..., 1], hsv[..., 2]
        h, w = S.shape
        b = max(12, int(min(h, w) * 0.035))
        ring = np.zeros_like(S, dtype=bool)
        ring[:b], ring[-b:], ring[:, :b], ring[:, -b:] = True, True, True, True
        weird = (S > 100) | (V > 165) | (V < 35)
        penalty = float(np.count_nonzero(weird & ring)) / float(np.count_nonzero(ring))
        return peak, penalty

    def rebind(self, raw):
        """Reuse the saved intrinsic; match the live view to a saved paper layout.

        The phone/camera may be moved between sessions: the lens distortion model
        is still valid, only the A4 homography changes. Shapes detected in the
        current undistorted frame are fitted to every saved plane's numbering;
        each candidate is then confirmed by rectifying the board and detecting
        all reference shapes there. A fresh plane record is stored on success.
        """
        folders = sorted((p.parent for p in self.record_root.glob('*/table.npz')),
                         key=lambda p: (p / 'table.npz').stat().st_mtime, reverse=True)
        found = []
        for folder in folders[:16]:
            local = []
            try:
                _, ref = load_reference(folder)
                with np.load(folder / 'intrinsic.npz') as data:
                    size = tuple(int(v) for v in data['size'])
                if size != tuple(self.rect.size) or len(ref) < 4:
                    continue
                base_mode = saved_mode(folder / 'table.npz')
                und = Rectifier(folder / 'intrinsic.npz').undistort(raw)
                # The phone stream may switch crop/aspect between sessions, so
                # the mode that worked at capture time can miss pale pieces in
                # the new brightness.  Try the saved mode first, then the other
                # colour masks; the rectified verification board decides.
                modes = [m for m in dict.fromkeys([base_mode, 'glare', 'light', 'color'])
                         if m is not None]
                clean = suppress_halo(und, und, None)
                for mode in modes:
                    try:
                        hits, _ = find_paper(clean, preview_mode=mode, confirmations=())
                    except Exception:
                        continue
                    if len(hits) < 4:
                        continue
                    for fit in fit_homographies(hits, ref):
                        checked = self.verify_homography(und, fit['H'], ref, mode)
                        if checked is not None:
                            peak, penalty = checked
                            local.append((penalty, peak, folder, mode, und, fit))
                            break
                    if local:
                        break
            except Exception:
                continue
            if local:
                # Newest record with a verified fit: it has the most complete
                # piece list (e.g. a 10-piece reference instead of an old 9).
                found = local
                break
        if not found:
            raise ValueError('当前相机画面与此前保存的纸片摆位都对不上：请确认 10 张纸片都在画面内、'
                             '清晰无遮挡，或在“工作台”里重新点选 A4 四角。')
        penalty, error, folder, mode, und, fit = min(
            found, key=lambda item: (round(item[0], 2), item[1]))
        H = fit['H']
        out = self.record_root / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_auto')
        out.mkdir(parents=True, exist_ok=False)
        clicks = cv.perspectiveTransform(np.float32([BOARD_CORNERS]),
                                         np.linalg.inv(H))[0]
        shutil.copyfile(folder / 'intrinsic.npz', out / 'intrinsic.npz')
        image_out(out / '原图.png', raw)
        image_out(out / '校正画面.png', cv.warpPerspective(und, H, BOARD))
        name = {v: k for k, v in MODES.items()}.get(mode)
        if name:
            (out / '识别模式.txt').write_text(name, encoding='utf-8-sig')
        np.savez(out / 'table.npz', H=H, clicks=np.asarray(clicks, np.float32),
                 size=self.rect.size, turns=0, source=folder.name,
                 confirmations=json.dumps([]))
        self.plane = out
        self.ref_img, self.ref = load_reference(out)
        self.rect = Rectifier(out / 'intrinsic.npz', out / 'table.npz')
        self.mode = saved_mode(out / 'table.npz')
        log(f'已沿用相机内参，按 {folder.name} 的 {len(self.ref)} 张纸片编号对齐当前机位：'
            f'拟合用 {fit["used"]} 个检测点，校正后 {len(self.ref)} 张核对最大偏差 {error:.2f} mm，'
            f'新平面记录 {out.name}')
        if not self.plane_aligned(raw):
            raise ValueError('自动对齐后仍无法核对纸片位置，请调整画面后重试。')

    # ---------- phases ----------
    def confirm_background(self):
        """Wait for Enter while L toggles the armed laser without joining the prompt."""
        if os.name != 'nt':
            input('① 请确认激光已关闭、纸片完整，然后按回车采集无光背景...')
            return
        try:
            import msvcrt
        except ImportError:
            input('① 请确认激光已关闭、纸片完整，然后按回车采集无光背景...')
            return
        while msvcrt.kbhit():        # drop keys typed during the A4 window
            key = msvcrt.getwch()
            if key in ('\x00', '\xe0') and msvcrt.kbhit():
                msvcrt.getwch()
        print('① 请确认纸片完整。当前舵机已使能、激光默认关闭；'
              '按电脑 L 键可开/关激光，确认关闭后按回车采集无光背景...',
              flush=True)
        self.preview_note = 'Ready: press Enter in the console to capture dark background (L = laser).'
        while True:
            self.keepalive(keys=False)
            # Keep pumping the preview window while waiting for Enter, otherwise
            # Windows marks it "Not Responding" and the hint never appears.
            self.pump_preview()
            if msvcrt.kbhit():
                key = msvcrt.getwch()
                if key in ('\x00', '\xe0'):
                    if msvcrt.kbhit():
                        msvcrt.getwch()
                    continue
                if key in ('\r', '\n'):
                    if self.laser_on:
                        log('激光仍开启：请先按 L 关闭激光，再按回车采集无光背景。')
                        continue
                    print(flush=True)
                    return
                if key in ('l', 'L'):
                    self.toggle_laser()
                    continue
                # Other keys are swallowed so nothing is echoed into the prompt.
            time.sleep(0.03)

    def capture_background(self):
        self.preview_goal = None
        self.preview_spot = None
        self.preview_note = 'Capturing dark background...'
        if not self.args.yes:
            self.confirm_background()
        if getattr(self, '_grabber', None) is None:
            for _ in range(4):
                self.cap.grab()
        # A single frame may miss a pale paper (dim lamp, bloom), so keep the
        # best frame over a short window and insist on all pieces being seen
        # together before choosing blank marks or recording the goal centres.
        deadline = time.monotonic() + 8.0
        frame, frame_raw, matched = None, None, {}
        while True:
            raw = self.read_raw()
            candidate = self.rect(raw)
            self.keepalive(keys=False)
            clean = suppress_halo(candidate, candidate, None)
            hits, _ = find_paper(clean, preview_mode=self.mode,
                                 confirmations=getattr(self.rect, 'confirmations', ()))
            found = match(self.ref, hits)
            if len(found) == len(self.ref):
                frame, frame_raw, matched = candidate, raw, found
                break
            if len(found) > len(matched):
                frame, frame_raw, matched = candidate, raw, found
            if time.monotonic() >= deadline:
                break
            time.sleep(0.08)
        if len(matched) != len(self.ref):
            self.save_debug(frame, '背景异常')
            raise ValueError(f'识别到的纸片编号不完整（{len(matched)}/{len(self.ref)} 张参考），请核对画面。')
        self.bg_raw = frame_raw
        self.bg = frame.copy()
        self.goals = {n: np.asarray(h.center, float).copy() for n, h in matched.items()}
        log(f'形状识别：共 {len(matched)} 张纸片（{self.mode}）')
        for n in sorted(matched):
            h = matched[n]
            log(f'   {n:02d} 号 {NAMES[h.kind]:<3s} 中心 ({h.center[0]:6.1f}, {h.center[1]:6.1f}) mm')
        marks, backups = select_marks(self.bg, list(matched.values()), None,
                                      alternatives=True)
        self.field = Field(self.plane, None)
        self.field.new()
        self.field.set_plan(marks)
        self.backups = backups
        log(f'已采集无光背景，自动选好 12 个空白点，记录目录 {self.field.path}')
        for i, p in enumerate(marks, 1):
            log(f'   {i:2d} 号 ({p[0]:6.1f}, {p[1]:6.1f}) mm')

    def try_pose(self, timeout=1.6, *, misses_needed=4, search=False):
        """Wait for a stable, usable spot at the current pose. None -> keep scanning.

        Frames filmed before ``ready`` (command time + measured stream lag)
        still show an older scan pose, so they are drained without being
        interpreted. After that a pose without a usable spot returns None
        once a few fresh frames confirm the absence.

        ``search=True`` is the fast path used while hunting for the beam: it
        only asks "is a spot visible on this fresh frame?" (no full-sheet
        shape alignment per frame) and leaves the pose after
        ``misses_needed`` empty frames.
        """
        self.sleep(max(0.0, self.freeze_until - time.monotonic()))
        moved_at = getattr(self, 'moved_at', None)
        ready = self.freeze_until
        if moved_at is not None:
            ready = max(ready, moved_at + getattr(self, 'video_delay', VIDEO_DELAY_START) + 0.15)
        deadline = max(ready, time.monotonic()) + timeout
        samples = deque(maxlen=5)
        misses = 0
        unaligned_since = None
        while time.monotonic() < deadline:
            frame = self.read_frame()
            self.keepalive()
            now = time.monotonic()
            if search:
                # Reflections/bloom are just "no usable spot here" while
                # scanning, so one bad detection never aborts the search.
                try:
                    spot = find_spot(frame, self.bg, None, strict=False)
                except AmbiguousSpot:
                    spot = None
            else:
                spot, aligned, _ = self.detect(frame, None, strict=False)
                if not aligned:
                    # The beam crossing a coloured paper can hide a shape for a
                    # frame or two; only a sustained mismatch means the sheet
                    # moved.  A lit laser can also shift the phone's auto
                    # exposure until find_paper sees fewer pieces, yet the
                    # spot itself is still found; keep it as long as it is
                    # visible, otherwise every scan pose looks empty.
                    if unaligned_since is None:
                        unaligned_since = now
                    elif now - unaligned_since > 3.0 and spot is None:
                        raise ValueError('纸片移动或编号不全，请核对画面。')
                else:
                    unaligned_since = None
            if moved_at is not None and now < ready:
                continue
            self.preview_spot = None if spot is None else np.asarray(spot, float).copy()
            if spot is None:
                misses += 1
                if misses >= misses_needed:
                    return None
                continue
            misses = 0
            samples.append(spot)
            stable = stable_readings(samples, 3)
            if stable is None:
                continue
            # The probe stage steps inward first, so a spot 12 mm from the
            # sheet edge is still a safe starting point (pitch=110 lands at
            # x~17 on this mount, which the old 20-24 mm gate kept rejecting).
            margin = 12 if self.field.mount is None else 8
            return stable if valid_xy(stable, margin) else None
        return None

    # Poses near the last measured landing band; tried before the full raster
    # so a run locks the spot in ~10 s instead of ~2 min (less time for the
    # phone stand to creep).
    QUICK_STARTS = ((95.0, 115.0), (100.0, 120.0), (90.0, 110.0),
                    (85.0, 115.0), (95.0, 120.0), (100.0, 110.0))

    # Coarse-to-fine search grid over the reachable band (yaw 60..120 deg,
    # pitch 90..135 deg).  A 10 deg pass is tried first (35 poses) and the
    # remaining 5 deg points only when the coarse pass finds nothing; rows and
    # columns are walked from the middle of the desk outwards so a normal
    # mounting hits within a few poses.
    _SCAN_YAWS = (90., 80., 100., 70., 110., 60., 120.)
    _SCAN_PITCHES = (110., 120., 100., 130., 90.)
    _FINE_YAWS = (90., 85., 95., 80., 100., 75., 105., 70., 110., 65., 115., 60., 120.)
    _FINE_PITCHES = (110., 105., 115., 100., 120., 95., 125., 90., 130., 135.)

    @classmethod
    def scan_poses(cls):
        """Ordered poses: 10 deg coarse raster, then the 5 deg rest."""
        coarse = [np.array((y, p), float)
                  for p in cls._SCAN_PITCHES for y in cls._SCAN_YAWS]
        seen = {(float(p[0]), float(p[1])) for p in coarse}
        fine = [np.array((y, p), float)
                for p in cls._FINE_PITCHES for y in cls._FINE_YAWS
                if (y, p) not in seen]
        return coarse, fine

    def good_start(self, spot):
        """A start spot must sit in a blank patch, not on a shape or the border.

        The 12-point run probes +/-2 deg from the start pose: a beam sitting
        on a bright paper (or 5 mm from the sheet edge) either loses the
        reflected spot or steps straight off the sheet during the first probe.
        """
        if not valid_xy(spot, 18):
            return False
        ref = getattr(self, 'ref', None)
        if ref:
            nearest = min(float(np.linalg.norm(np.asarray(r.center, float) - spot))
                          for r in ref)
            if nearest < 18.0:
                return False
        return True

    def saved_mount_prior(self):
        """Latest saved installation model + correction from earlier runs."""
        try:
            base = self.field.records / '临时摆位'
        except Exception:
            return None
        best = None
        for info in base.glob('*/安装参数.json'):
            try:
                data = json.loads(info.read_text(encoding='utf8'))
                mount = data.get('mount')
                if not mount:
                    continue
                mtime = info.stat().st_mtime
                if best is None or mtime > best[0]:
                    best = (mtime, info.parent, mount)
            except Exception:
                continue
        if best is None:
            return None
        try:
            mount = Mount(**best[2])
            correction = None
            fit_file = best[1] / 'fit.npy'
            if fit_file.exists():
                fit = np.load(fit_file, allow_pickle=False)
                if np.shape(fit) == (3, 2) and np.isfinite(fit).all():
                    correction = fit
            return mount, correction
        except Exception:
            return None

    def predicted_starts(self):
        """Poses that land the beam near blank desk patches per the last mount."""
        prior = self.saved_mount_prior()
        if prior is None:
            return []
        mount, correction = prior
        seeds = []
        for xy in ((150., 62.), (150., 150.), (95., 62.), (205., 62.),
                   (95., 150.), (205., 150.), (150., 105.), (95., 105.)):
            xy = np.asarray(xy, float)
            if not self.good_start(xy):
                continue
            cmd = quantize_command(np.clip(nominal_commands(mount, xy, correction),
                                           *AXIS_LIMITS))
            if not feasible(cmd):
                continue
            if all(float(np.max(np.abs(cmd - s))) > 1.0 for s in seeds):
                seeds.append(cmd)
            if len(seeds) >= 4:
                break
        return seeds

    def blank_near(self, spot, *, clearance=20.0, margin=20.0):
        """Nearest blank start point around a rejected spot (on sheet, clear of papers)."""
        refs = getattr(self, 'ref', None) or []
        spot = np.asarray(spot, float)
        centre = np.array([WIDTH / 2.0, HEIGHT / 2.0])
        best = None
        for radius in (24.0, 30.0, 38.0, 46.0, 56.0):
            for ang in range(0, 360, 15):
                a = np.radians(ang)
                q = spot + radius * np.array([np.cos(a), np.sin(a)])
                if not valid_xy(q, margin):
                    continue
                if refs and min(float(np.linalg.norm(np.asarray(r.center, float) - q))
                                for r in refs) < clearance:
                    continue
                score = radius + 0.04 * float(np.linalg.norm(q - centre))
                if best is None or score < best[0]:
                    best = (score, q)
            if best is not None:
                return best[1]
        return None

    def steer_near(self, dest, raw):
        """From a visible spot on a paper/border, measure the local Jacobian and
        step the beam onto a nearby blank patch.

        The rig's mm/deg sensitivity varies a lot across the sheet (the saved
        mount prior can misplace a coarse pose by 30-60 mm), so two small 2 deg
        probes are measured directly instead of trusting the old model.  Returns
        (accepted spot, final command) or (None, None).
        """
        spot = np.asarray(raw, float)
        target = self.blank_near(spot)
        if target is None:
            return None, None
        base = quantize_command(np.clip(np.asarray(dest, float), *AXIS_LIMITS))
        if not feasible(base):
            return None, None
        J = np.zeros((2, 2))
        for axis in (0, 1):
            step = 2.0
            delta = np.zeros(2)
            delta[axis] = step
            cand = quantize_command(np.clip(base - delta, *AXIS_LIMITS))
            moved = cand - base
            if abs(moved[axis]) < 0.5:
                cand = quantize_command(np.clip(base + delta, *AXIS_LIMITS))
                moved = cand - base
            if abs(moved[axis]) < 0.5:
                return None, None
            self.quick_move(cand)
            moved_spot = self.try_pose(timeout=1.3, misses_needed=SEARCH_MISSES, search=True)
            if moved_spot is None:
                # Try the opposite direction when one side leaves the sheet.
                cand = quantize_command(np.clip(base + delta, *AXIS_LIMITS))
                moved = cand - base
                if abs(moved[axis]) < 0.5:
                    return None, None
                self.quick_move(cand)
                moved_spot = self.try_pose(timeout=1.3, misses_needed=SEARCH_MISSES, search=True)
            if moved_spot is None:
                return None, None
            J[:, axis] = (np.asarray(moved_spot, float) - spot) / moved[axis]
        if not np.isfinite(J).all() or np.linalg.cond(J) > 40.0:
            return None, None
        command, cur = base.copy(), spot
        for _ in range(2):
            target = self.blank_near(cur)
            if target is None:
                return None, None
            try:
                dtheta = np.linalg.solve(J, target - cur)
            except np.linalg.LinAlgError:
                return None, None
            dtheta = np.clip(dtheta, -14.0, 14.0)
            if float(np.max(np.abs(dtheta))) < 0.3:
                return None, None
            nxt = quantize_command(np.clip(command + dtheta, *AXIS_LIMITS))
            if not feasible(nxt) or float(np.max(np.abs(nxt - command))) < 0.4:
                return None, None
            self.quick_move(nxt)
            moved = self.try_pose(timeout=1.4, misses_needed=SEARCH_MISSES, search=True)
            if moved is None:
                return None, None
            command, cur = nxt, np.asarray(moved, float)
            if self.good_start(cur):
                log(f'  引导到空白区：指令 {command[0]:.1f}°/{command[1]:.1f}° → '
                    f'光斑 ({cur[0]:.1f}, {cur[1]:.1f}) mm')
                return cur, command
        return None, None

    def probe_start_pose(self, dest, *, fast=True):
        """Move quickly to a scanned pose and return (accepted_spot, raw_spot).

        The fast move skips the backlash dip (that is irrelevant while
        searching); once a blank spot is seen the pose is re-issued through
        approach() so the starting sample for calibration has the same
        backlash bias as every later point.
        """
        if fast:
            self.quick_move(dest)
            raw = self.try_pose(timeout=1.4, misses_needed=SEARCH_MISSES, search=True)
        else:
            self.approach(dest)
            raw = self.try_pose()
        if raw is None:
            return None, None
        if not self.good_start(raw):
            # The beam is visible but sits on a coloured piece or too close to
            # the sheet edge/corner.  Instead of discarding the pose, steer to
            # the nearest blank patch with a measured local Jacobian.
            log(f'  光斑 ({raw[0]:.1f}, {raw[1]:.1f}) mm 贴近纸片或边缘，'
                f'就近引导到空白区...')
            found, final = self.steer_near(dest, raw)
            if found is None:
                return None, raw
            self.approach(final)
            confirmed = self.try_pose()
            if confirmed is not None and self.good_start(confirmed):
                return confirmed, found
            return None, found
        if not fast:
            return raw, raw
        self.approach(dest)
        confirmed = self.try_pose()
        if confirmed is not None and self.good_start(confirmed):
            return confirmed, raw
        return None, raw

    def refine_near(self, pose, raw):
        """A spot was seen off a blank patch and steering failed: probe small
        offsets around the pose for a blank landing."""
        log(f'  光斑 ({raw[0]:.1f}, {raw[1]:.1f}) mm 不在空白区，探测相邻位姿...')
        for dy, dp in ((0., 2.), (0., -2.), (2., 0.), (-2., 0.),
                       (0., 4.), (0., -4.), (4., 0.), (-4., 0.),
                       (4., 4.), (-4., 4.), (4., -4.), (-4., -4.)):
            dest = quantize_command(np.clip(pose + np.array([dy, dp]), *AXIS_LIMITS))
            if not feasible(dest):
                continue
            self.quick_move(dest)
            spot = self.try_pose(timeout=1.2, misses_needed=SEARCH_MISSES, search=True)
            if spot is None or not self.good_start(spot):
                continue
            self.approach(dest)
            confirmed = self.try_pose()
            if confirmed is not None and self.good_start(confirmed):
                return confirmed
        return None

    def view_aligned(self, frame=None):
        """Whether the rectified frame still matches the saved paper layout.

        The phone's Iriun stream can switch between wide and close-up framing
        or drop to another resolution mid-run.  The rectified frame then no
        longer matches the stored reference/background, so no laser spot can
        be recognised and a blind scan would walk every pose for minutes.
        """
        try:
            if frame is None:
                frame = self.read_frame()
            clean = suppress_halo(frame, self.bg, None)
            hits, _ = find_paper(clean, preview_mode=self.mode,
                                 confirmations=getattr(self.rect, 'confirmations', ()))
            matched = match(self.ref, hits)
        except Exception:
            return False
        if len(matched) < max(4, len(self.ref) - 3):
            return False
        return all(np.linalg.norm(self.ref[n - 1].center - h.center) <= ALIGN_TOL
                   for n, h in matched.items())

    MANUAL_STEP = 1.0          # deg per WASD tap, like the gimbal test bat
    MANUAL_HOLD_DELAY = 0.35   # s held before repeating
    MANUAL_HOLD_REPEAT = 0.10  # s between repeats while held

    def _manual_hw_keys(self):
        """WASD/R/C/Enter currently held (global key state, window focus free)."""
        if os.name != 'nt':
            return set()
        try:
            import ctypes
            user32 = ctypes.windll.user32
        except Exception:
            return set()
        keys = set()
        for name, vk in (('W', 0x57), ('A', 0x41), ('S', 0x53), ('D', 0x44),
                         ('R', 0x52), ('C', 0x43), ('ENTER', 0x0D)):
            try:
                if user32.GetAsyncKeyState(vk) & 0x8000:
                    keys.add(name)
            except Exception:
                pass
        return keys

    def _manual_send(self, cmd):
        """Slew straight to cmd for manual adjustment (no dip, beam visible)."""
        cmd = quantize_command(np.clip(np.asarray(cmd, float), *AXIS_LIMITS))
        if not feasible(cmd) or float(np.max(np.abs(cmd - self.command))) < 0.05:
            return False
        travel = slew_time(cmd - self.command)
        self.link.move(cmd)
        self.command = cmd
        self.last_ping = time.monotonic()
        self.moved_at = self.last_ping
        self.freeze_until = self.moved_at + SCAN_SETTLE + travel
        return True

    def manual_move(self, key):
        """One 1-degree WASD step in command space (W/S pitch, A/D yaw)."""
        key = str(key).upper()
        cmd = np.asarray(self.command, float).copy()
        if key == 'W':
            cmd[1] -= self.MANUAL_STEP
        elif key == 'S':
            cmd[1] += self.MANUAL_STEP
        elif key == 'A':
            cmd[0] -= self.MANUAL_STEP
        elif key == 'D':
            cmd[0] += self.MANUAL_STEP
        else:
            return False
        return self._manual_send(cmd)

    def manual_move_to(self, dest):
        return self._manual_send(dest)

    def _manual_note(self, spot):
        if spot is None:
            self.preview_note = 'No spot: W/A/S/D move | R centre | L laser | C scan'
        elif self.good_start(spot):
            self.preview_note = (
                f'SPOT ({spot[0]:.1f},{spot[1]:.1f}): hold 0.8 s or Enter = calibrate')
        else:
            self.preview_note = (
                f'SPOT ({spot[0]:.1f},{spot[1]:.1f}): WASD to a blank area')

    def _manual_commit(self, spot):
        """Re-issue the chosen pose through approach() so calibration starts
        on the same backlash branch as every probe; return the confirmed spot."""
        raw = np.asarray(spot, float)
        if not valid_xy(raw, 2.0):
            self.preview_note = 'SPOT outside the A4 sheet: WASD back onto the paper'
            return None
        if self.good_start(raw):
            self.approach(quantize_command(np.clip(self.command, *AXIS_LIMITS)),
                          blank=True)
        else:
            log(f'  光斑 ({raw[0]:.1f}, {raw[1]:.1f}) mm 贴近纸片或边缘，'
                f'尝试就近引导到空白区...')
            found, final = self.steer_near(self.command, raw)
            if found is None:
                self.preview_note = ('SPOT on a shape/edge: WASD to blank paper '
                                     'or move further from the pieces')
                return None
            self.approach(final, blank=True)
        confirmed = self.try_pose(timeout=1.4, misses_needed=SEARCH_MISSES,
                                  search=True)
        if confirmed is not None and self.good_start(confirmed):
            log(f'手动调整到位：光斑 ({confirmed[0]:.1f}, {confirmed[1]:.1f}) mm，'
                f'指令 {self.command[0]:.1f}°/{self.command[1]:.1f}°。')
            return confirmed
        if confirmed is not None:
            self.preview_spot = np.asarray(confirmed, float).copy()
        self.preview_note = ('Spot moved to a shape/edge after re-seating: '
                             'WASD again or choose another patch')
        return None

    def check_current_spot(self):
        """Is a usable start spot already visible at the current pose?"""
        try:
            self.quick_move(self.command, settle=0.45)
        except Exception:
            return None
        raw = self.try_pose(timeout=1.2, misses_needed=3, search=True)
        if raw is None:
            return None
        if self.good_start(raw):
            # Re-issue through approach() for the standard backlash branch.
            self.approach(self.command, blank=True)
            confirmed = self.try_pose(timeout=1.4, misses_needed=SEARCH_MISSES,
                                      search=True)
            if confirmed is not None and self.good_start(confirmed):
                return confirmed
            return None
        log(f'当前光斑 ({raw[0]:.1f}, {raw[1]:.1f}) mm 贴近纸片或边缘，就近引导...')
        found, final = self.steer_near(self.command, raw)
        if found is None:
            return None
        self.approach(final, blank=True)
        confirmed = self.try_pose(timeout=1.4, misses_needed=SEARCH_MISSES,
                                  search=True)
        if confirmed is not None and self.good_start(confirmed):
            return confirmed
        return None

    def manual_find_start(self):
        """Live WASD control (like the gimbal test bat) to bring the beam on
        the sheet when the starting pose shows no usable spot.

        W/S = pitch up/down, A/D = yaw left/right (1 deg per tap, hold
        repeats), R = centre 90/90, Enter = confirm, C = fall back to the
        automatic scan, Q/Esc or closing the window = cancel.  Once the spot
        rests on blank paper for ~0.8 s it starts 12-point calibration by
        itself.  Returns the confirmed spot, or None if the user chose scan.
        """
        log('当前画面未见可用光斑：进入 WASD 手动寻光（W/S 俯仰、A/D 偏航，R 回中，'
            'L 激光，Enter 确认，C 自动扫描，Esc/Q 取消）。')
        self._manual_mode = True
        self._manual_cancel = False
        self._manual_keys.clear()
        self.preview_goal = None
        prev_down, held_at, next_repeat = set(), {}, {}
        spot, misses = None, 0
        candidate, candidate_at = None, 0.0
        try:
            while True:
                if (self._preview_closed or not self.show
                        or self.preview_failed or self._manual_cancel):
                    raise KeyboardInterrupt
                frame = self.read_frame()
                now = time.monotonic()
                self.keepalive()

                events = []
                hw = self._manual_hw_keys()
                for k in hw - prev_down:
                    events.append(k)
                    held_at[k] = now
                    next_repeat[k] = now + self.MANUAL_HOLD_DELAY
                for k in ('W', 'A', 'S', 'D'):
                    if (k in hw and now >= next_repeat.get(k, 0.0)
                            and now >= held_at.get(k, now) + self.MANUAL_HOLD_DELAY):
                        events.append(k)
                        next_repeat[k] = now + self.MANUAL_HOLD_REPEAT
                prev_down = hw
                while self._manual_keys:
                    events.append(self._manual_keys.popleft())

                moved = False
                for k in events:
                    if k == 'R':
                        moved = self.manual_move_to([90.0, 90.0]) or moved
                    elif k == 'C':
                        return None
                    elif k == 'ENTER':
                        if spot is not None:
                            accepted = self._manual_commit(spot)
                            if accepted is not None:
                                return accepted
                    elif k in ('W', 'A', 'S', 'D'):
                        moved = self.manual_move(k) or moved
                if moved:
                    candidate, candidate_at = None, 0.0

                if now >= self.freeze_until + self.video_delay + 0.05:
                    try:
                        found = find_spot(frame, self.bg, None, strict=False)
                    except Exception:
                        found = None
                    if found is not None and valid_xy(found, 0.0):
                        spot = np.asarray(found, float)
                        misses = 0
                    else:
                        misses += 1
                        if misses >= 4:
                            spot = None
                self.preview_spot = None if spot is None else spot.copy()
                self._manual_note(spot)

                # Rest the beam on a blank patch for 0.8 s -> calibrate.
                if (spot is not None and self.good_start(spot)
                        and not moved and not hw):
                    if (candidate is None
                            or float(np.linalg.norm(spot - candidate)) > 1.2):
                        candidate, candidate_at = spot.copy(), now
                    elif now - candidate_at >= 0.8:
                        accepted = self._manual_commit(spot)
                        if accepted is not None:
                            return accepted
                        candidate, candidate_at = None, 0.0
                else:
                    candidate, candidate_at = None, 0.0
        finally:
            self._manual_mode = False
            self._manual_cancel = False
            self._manual_keys.clear()

    def find_start(self):
        self.preview_goal = None
        self.preview_spot = None
        self.preview_note = 'Searching for the laser spot...'
        # 1) Look at the view we already have: with the laser on and the
        #    gimbal near its previous pose the spot is often already on the
        #    sheet, so calibration can start at once without any scan.
        log('检查当前位姿画面是否已有光斑...')
        spot = self.check_current_spot()
        if spot is not None:
            log(f'当前位姿已有光斑 ({spot[0]:.1f}, {spot[1]:.1f}) mm，直接进入 12 点标定。')
            return spot
        # 2) Interactive run: hand over to WASD (gimbal-test-bat style) so the
        #    operator can park the spot on the paper instead of a long scan.
        if self.show and not self.preview_failed:
            spot = self.manual_find_start()
            if spot is not None:
                return spot
            log('收到 C：继续自动扫描寻找光斑。')
        use_prior = getattr(self.args, 'quick_starts', True)
        if use_prior:
            seeds = self.predicted_starts()
            if seeds:
                log(f'按上次安装模型预测起始位姿（{len(seeds)} 个候选）...')
                for dest in seeds:
                    log(f'预测探测 指令 {dest[0]:.1f}°/{dest[1]:.1f}°')
                    spot, raw = self.probe_start_pose(dest)
                    if spot is not None:
                        log(f'找到光斑 ({spot[0]:.1f}, {spot[1]:.1f}) mm，结束扫描。')
                        return spot
                    if raw is not None:
                        log(f'  光斑 ({raw[0]:.1f}, {raw[1]:.1f}) mm 太靠边或贴近纸片，继续...')
            for yaw, pitch in self.QUICK_STARTS:
                dest = np.array([yaw, pitch], float)
                if seeds and any(float(np.max(np.abs(dest - s))) <= 2.0 for s in seeds):
                    continue
                log(f'优先探测 指令 {yaw:.0f}°/{pitch:.0f}°')
                spot, _ = self.probe_start_pose(dest)
                if spot is not None:
                    log(f'找到光斑 ({spot[0]:.1f}, {spot[1]:.1f}) mm，结束扫描。')
                    return spot
        coarse, fine = self.scan_poses()
        log(f'开始快速扫描：10° 粗扫 {len(coarse)} 点（中心优先），'
            f'未命中再补 5° 细扫 {len(fine)} 点')
        for label, poses in (('粗扫', coarse), ('细扫', fine)):
            misses = 0
            view_bad = 0
            for i, dest in enumerate(poses, 1):
                log(f'{label} {i}/{len(poses)}  指令 {dest[0]:.0f}°/{dest[1]:.0f}°')
                spot, raw = self.probe_start_pose(dest)
                if spot is not None:
                    log(f'找到光斑 ({spot[0]:.1f}, {spot[1]:.1f}) mm，结束扫描。')
                    return spot
                if raw is not None:
                    spot = self.refine_near(dest, raw)
                    if spot is not None:
                        log(f'找到光斑 ({spot[0]:.1f}, {spot[1]:.1f}) mm，结束扫描。')
                        return spot
                misses += 1
                if misses % 6 == 0:
                    # Every few empty poses make sure the stream still shows
                    # the calibrated layout; fail clearly instead of scanning
                    # all 95 poses when the phone view has changed.
                    if self.view_aligned():
                        view_bad = 0
                    else:
                        view_bad += 1
                        if view_bad >= 2:
                            raise ValueError('扫描中相机画面与已保存的底纸/纸片摆位不一致：'
                                             '可能是手机 Iriun 取景/分辨率变了或被遮挡；'
                                             '已停止扫描，请恢复取景稳定后重跑。')
        raise ValueError('已扫完整个可达范围，未找到稳定的起始光斑。请核对安装角和画面。')

    def save_debug(self, frame, tag='调试'):
        """Save a rectified frame next to the run record so a failed wait can be inspected."""
        if frame is None or getattr(self, 'field', None) is None:
            return
        try:
            image_out(self.field.path / f'{tag}_画面.png', frame)
        except Exception:
            pass

    @staticmethod
    def stale_message(previous, changed, samples):
        if samples:
            arr = np.asarray(list(samples), float)
            center = np.median(arr, axis=0)
            spread = float(np.max(np.linalg.norm(arr - center, axis=1)))
            return (f'等待稳定画面超时：光斑读数跳动 {spread:.1f} mm（最近在 '
                    f'({center[0]:.1f}, {center[1]:.1f}) mm），'
                    '请确认光斑清晰、不贴纸边、不被纸片反光干扰。')
        if changed:
            return '等待稳定画面超时：光斑移动后画面仍不稳定，请检查手机视频。'
        if previous is not None:
            return (f'等待稳定画面超时：画面中的光斑一直停在 ({previous[0]:.1f}, '
                    f'{previous[1]:.1f}) mm，没有随指令移动。请检查手机画面是否滞后、'
                    '舵机是否转动、光斑是否被裁掉。')
        return '等待稳定画面超时，请检查光斑与手机视频。'

    def observe_after_move(self, deadline, previous=None, expected=None, allow_lost=False,
                           target=None, radius=28.0, wide=False):
        """Wait for a settled spot that was filmed after the last command.

        With ``allow_lost`` a vanished beam returns None after the normal wait
        instead of raising: during the first probes the caller can then step
        back to the last good pose and retry on the other side.

        With ``wide`` the directed search around ``target`` (the model's
        predicted landing) falls back to an unrestricted search when it finds
        nothing.  An interim mount fit can mispredict a cross-sheet jump by
        tens of millimetres; the beam is still visibly on the sheet, so accept
        that real landing and let the local slope pull it back.  Otherwise a
        usable landing was reported as "no unique spot" and the run stopped.

        The phone stream delivers the latest frame (~0.3 s behind the scene)
        and drops intermediate frames, so a frame read after ``freeze_until``
        may still have been captured during the approach.  Sampling therefore
        starts only once the camera delay has also elapsed after the pose has
        settled, and a reading is accepted only after several agreeing frames.
        """
        self.sleep(max(0.0, self.freeze_until - time.monotonic()))
        moved_at = getattr(self, 'moved_at', None)
        timed = moved_at is not None
        delay = float(getattr(self, 'video_delay', VIDEO_DELAY_START))
        ready = self.freeze_until
        if timed:
            ready = max(ready, moved_at + 0.15) + delay + 0.05
        start = time.monotonic()
        sample_deadline = max(self.freeze_until + 8.0, ready + 5.0)
        # Every target is reached by dipping below it and rising (see
        # approach()), so the brief lower pose can show up in a stream frame
        # or two. A real change therefore needs three concordant readings and
        # must cover a sizeable fraction of the expected displacement; a
        # single noisy frame or a transient pre-pose never shortens the wait.
        shift_min = 0.75
        if expected is not None:
            shift_min = max(0.75, min(0.35 * float(expected), 8.0))
        watch_change = previous is not None and (expected is None or expected >= 1.0)
        changed = False
        recent = deque(maxlen=5)
        samples = deque(maxlen=5)
        unaligned_since = None
        drift_since = None
        last_seen = start
        frame = None
        wide_announced = False
        while True:
            now = time.monotonic()
            if now >= deadline or now >= sample_deadline:
                Runner.save_debug(self, frame, '观察超时')
                raise ValueError(Runner.stale_message(previous, changed, samples or recent))
            frame = self.read_frame()
            self.keepalive()
            now = time.monotonic()
            try:
                spot, aligned, matched = self.detect(frame, target, strict=False, radius=radius)
            except ValueError:
                # An ambiguous frame while sweeping is not fatal: the
                # stability window below decides what is real.
                spot, aligned, matched = None, True, {}
            if not aligned:
                # Travelling over a coloured paper can mask one shape for a
                # moment; only a sustained failure to align all papers counts
                # — and only when no spot was found either.  With the laser on
                # the phone's auto exposure can leave find_paper with fewer
                # pieces for the whole calibration, while find_spot still sees
                # a real, usable beam; dropping it here broke every align.
                if unaligned_since is None:
                    unaligned_since = now
                elif now - unaligned_since > 3.0 and spot is None:
                    Runner.save_debug(self, frame, '编号丢失')
                    raise ValueError('纸片移动或编号不全，请核对画面。')
            else:
                unaligned_since = None
            if len(matched) >= 6:
                # A whole-sheet offset (phone stand bumped, base paper slid)
                # leaves the stored background misaligned: the bright rim of
                # every paper then looks like a brand-new white core, and the
                # unrestricted fallback below mistakes it for the beam. Even
                # without that, every recorded mm would be biased by the same
                # offset, so stop instead of finishing a corrupted calibration.
                offsets = np.array([h.center - self.ref[n - 1].center
                                    for n, h in matched.items()
                                    if 1 <= n <= len(self.ref)])
                drift = float(np.linalg.norm(np.median(offsets, axis=0)))
                if drift > DRIFT_TOL:
                    if drift_since is None:
                        drift_since = now
                    elif now - drift_since > 1.5:
                        Runner.save_debug(self, frame, '机位漂移')
                        raise ValueError(f'相机或底纸在运行中移动了约 {drift:.1f} mm'
                                         '（纸片整体偏离参考位置），背景已失效；'
                                         '本次标定作废，请固定手机与底纸后重新运行。')
                else:
                    drift_since = None
            else:
                drift_since = None
            if spot is None and wide:
                # The directed neighbourhood follows the interim model's
                # prediction. That model is fitted on the first few marks and
                # can miss a long cross-sheet jump by >100 mm; the beam is
                # still uniquely visible on the sheet. Accept the real landing
                # and let _response() learn from it instead of failing here.
                try:
                    alt, _, _ = self.detect(frame, None, strict=False, radius=340.0)
                except ValueError:
                    alt = None
                if alt is not None and valid_xy(alt, 1):
                    if not wide_announced:
                        log(f'预测落点附近未检出光斑，全画面找到 '
                            f'({alt[0]:.1f}, {alt[1]:.1f}) mm，按实测落点继续。')
                        wide_announced = True
                    spot = alt
            if spot is None:
                # The beam may sweep across/off the sheet while travelling.
                # Only a sustained loss after the stream should have caught up
                # means the spot really left the usable area.
                quiet_since = max(last_seen, ready)
                if now >= ready and now - quiet_since > 2.5:
                    Runner.save_debug(self, frame, '未见光斑')
                    if allow_lost:
                        return None
                    raise ValueError('移动后未见唯一光斑：请确认光斑仍在底纸上，'
                                     '没有被纸片反光干扰或移出画面。')
                continue
            last_seen = now
            last_spot = np.asarray(spot, float)
            recent.append(last_spot)
            if watch_change and not changed:
                center_seen = stable_readings(recent, 3)
                if (center_seen is not None
                        and float(np.linalg.norm(center_seen - previous)) > shift_min):
                    changed = True
                    if timed:
                        # The stream shows the new pose now: learn the real
                        # latency and stop waiting on the old estimate.
                        track_video_delay(self, now - moved_at - .10)
                        delay = float(getattr(self, 'video_delay', delay))
                        ready = max(self.freeze_until,
                                    min(moved_at + 0.15 + delay + 0.05, now + 0.10))
                        sample_deadline = max(sample_deadline, ready + 5.0)
                    samples.clear()
                    samples.extend(recent)
                elif now < ((ready + STALE_GRACE) if timed else (start + 1.2)):
                    continue
            if timed and now < ready:
                continue
            samples.append(last_spot)
            center = stable_readings(samples, 3, SPOT_SPREAD)
            if center is None and now >= ready + 2.5:
                # Persistent shimmer wider than the normal spread: the median
                # is still a usable calibration sample (the 12-point fit
                # averages such noise out).
                center = stable_readings(samples, 3, LOOSE_SPREAD)
            if center is not None:
                self.preview_spot = np.asarray(center, float).copy()
                return center

    def load_saved_field(self, spec='auto'):
        """Fill this run's Field with the 12 accepted rows of an earlier run.

        Used to skip scan + point-by-point calibration and go straight to the
        closed-loop positioning test when a complete 12/12 field record from
        the same setup already exists.
        """
        base = self.field.records / '临时摆位'
        src = None
        if spec and spec != 'auto':
            src = Path(spec)
            if not (src / 'field_fit.csv').exists():
                raise ValueError(f'找不到标定记录：{src}')
        else:
            best = None
            for d in base.glob('*'):
                f = d / 'field_fit.csv'
                if not (f.exists() and (d / '自动选点.npy').exists()):
                    continue
                try:
                    with f.open(encoding='utf-8-sig') as stream:
                        count = sum(1 for _ in csv.DictReader(stream))
                except OSError:
                    continue
                if count == 12 and (best is None or f.stat().st_mtime > best[0]):
                    best = (f.stat().st_mtime, d)
            if best is None:
                raise ValueError('没有找到已采完 12 点的临时摆位记录，请先完整标定一次。')
            src = best[1]
        plan = np.load(src / '自动选点.npy', allow_pickle=False)
        with (src / 'field_fit.csv').open(encoding='utf-8-sig') as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 12:
            raise ValueError(f'{src.name} 只有 {len(rows)}/12 个标定点，请先完整标定。')
        self.field.set_plan(plan)
        for r in rows:
            self.field.record(int(r['mark']) - 1,
                              [float(r['x_mm']), float(r['y_mm'])],
                              [float(r['yaw_deg']), float(r['pitch_deg'])])
        self.field.flush()
        log(f'复用十二点标定记录 {src.name}（跳过扫描与逐点标定）。')
        return src

    def calibrate(self, spot):
        run = AutoCalibration(self.field, self.backups, allow_jump=True)
        deadline = time.monotonic() + 420.0
        trace_path = self.field.path / '标定轨迹.csv'
        trace = []
        try:
            while True:
                dest = run.advance(spot, self.command)
                count = len(self.field.rows)
                if dest is None:
                    self.last_spot = np.asarray(spot, float).copy()
                    log(f'已采 {count}/12，标定完成。')
                    return
                log(f'已采 {count}/12 · {run.message}')
                if run.index is not None and run.index < len(self.field.marks):
                    self.preview_goal = np.asarray(self.field.marks[run.index], float).copy()
                else:
                    self.preview_goal = None
                self.preview_note = f'12-point calibration: {count}/12  (step {len(trace) + 1})'
                dest = np.asarray(dest, float)
                expected = getattr(run, 'expected_motion', None)
                before = np.asarray(spot, float).copy()
                base_cmd = self.command.copy()
                probing = getattr(run, 'jac', None) is None
                # Where should the beam appear?  A model prediction during
                # large jumps, the local Jacobian during trims, and the old
                # spot during the first 2-degree probes.  Restricting the
                # detector to this neighbourhood keeps stray white glints or
                # paper glare from being mistaken for the laser.
                guess = None
                if getattr(run, 'geometry', None) is not None:
                    try:
                        guess = np.asarray(_predict(run.geometry, *dest), float)
                    except (ValueError, AttributeError):
                        guess = None
                if guess is None and getattr(run, 'jac', None) is not None:
                    guess = before + run.jac @ (dest - self.command)
                if guess is None:
                    guess = before.copy()
                span = float(np.linalg.norm(guess - before))
                radius = float(np.clip(max(60.0 if probing else 42.0, 1.5 * span + 20.0), 42.0, 110.0))
                started = time.monotonic()
                # Hide the beam while the horn dips and travels: the old
                # pre-dip pose can never flash up in the stream, and the
                # dark-frame gate makes the landing sample latency-proof.
                self.approach(dest, blank=True)
                spot = self.observe_after_move(deadline, previous=spot, expected=expected,
                                               allow_lost=probing, target=guess, radius=radius,
                                               wide=True)
                if spot is None:
                    # A first probe pushed the beam off the sheet (deadband
                    # jump near an edge). Return to the last good pose through
                    # approach() so the same command lands in the same place,
                    # then let the state machine probe the other side.
                    log('   试动后光斑移出底纸，退回原位改向重试...')
                    self.approach(base_cmd, blank=True)
                    base_spot = self.observe_after_move(deadline, previous=None, expected=None,
                                                        target=before, radius=45.0)
                    if not run.retry_lost(base_spot, base_cmd):
                        raise ValueError('起始试动两个方向都找不到光斑，请把光斑先移到纸面中部再运行。')
                    spot = base_spot
                    continue
                waited = time.monotonic() - started
                moved = float(np.linalg.norm(spot - before))
                trace.append((len(trace) + 1, round(float(dest[0]), 1), round(float(dest[1]), 1),
                              round(float(spot[0]), 2), round(float(spot[1]), 2),
                              round(moved, 2),
                              '' if expected is None else round(float(expected), 2),
                              round(waited, 2), round(float(getattr(self, 'video_delay', 0.0)), 2),
                              run.message))
                log(f'   落点 ({spot[0]:.1f}, {spot[1]:.1f}) mm · 实测位移 {moved:.1f} mm'
                    + ('' if expected is None else f' / 预计 {float(expected):.1f} mm')
                    + f' · 用时 {waited:.2f} s')
        except Exception:
            frame = None
            try:
                frame = self.read_frame()
            except Exception:
                pass
            self.save_debug(frame, '标定异常')
            self.save_debug(getattr(self, 'bg', None), '标定异常_背景')
            raise
        finally:
            with trace_path.open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(('序号', '指令yaw', '指令pitch', '光斑x_mm', '光斑y_mm',
                                 '实测位移_mm', '预计位移_mm', '等待_s', '视频延迟_s', '步骤'))
                for row in trace:
                    writer.writerow(row)

    def write_locate_report(self, results):
        path = self.field.path / '定位结果.csv'
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(('编号', '图形', '目标x_mm', '目标y_mm', '光斑x_mm', '光斑y_mm',
                             '误差_mm', '稳定时间_s', '修正次数', '状态'))
            for r in results:
                spot = r['spot']
                writer.writerow((r['number'], NAMES[r['kind']],
                                 round(float(r['target'][0]), 2), round(float(r['target'][1]), 2),
                                 '' if spot is None else round(float(spot[0]), 2),
                                 '' if spot is None else round(float(spot[1]), 2),
                                 '' if r['error'] is None else round(r['error'], 2),
                                 round(r['time_s'], 2), r['iterations'], r['status']))

    def _preview_poll(self):
        """One idle sensor/preview frame while waiting for a click or key."""
        self.read_frame()

    LOCATE_OFFSET_RADIUS = 110.0   # mm: neighbourhood of past settle corrections
    LOCATE_OFFSET_SIGMA = 55.0     # mm: Gaussian falloff
    LOCATE_OFFSET_GAIN = 0.7       # conservative share of the interpolated bias
    LOCATE_OFFSET_CAP = (0.8, 0.8)  # deg: never pre-bias first shot further

    def locate_offset(self, goal):
        """Interpolated command bias from earlier papers settled in this run.

        The 12-point fit still misses some target areas by 10-18 mm (up to
        ~1 deg), especially near the right edge.  Every settled paper gives
        an accurate local residual (its final command minus the model
        prediction); nearby papers share most of that bias, so the next
        first shot can start much closer and skip a correction cycle.
        """
        entries = getattr(self, '_locate_offsets', None) or []
        goal = np.asarray(goal, float)
        num = np.zeros(2)
        den = 0.0
        for at, delta in entries:
            dist = float(np.linalg.norm(np.asarray(at, float) - goal))
            if dist > self.LOCATE_OFFSET_RADIUS:
                continue
            w = float(np.exp(-(dist / self.LOCATE_OFFSET_SIGMA) ** 2))
            num += w * np.asarray(delta, float)
            den += w
        if den <= 1e-9:
            return np.zeros(2)
        bias = self.LOCATE_OFFSET_GAIN * num / den
        cap = np.asarray(self.LOCATE_OFFSET_CAP, float)
        peak = float(np.max(np.abs(bias) / cap))
        if peak > 1.0:
            bias = bias / peak
        return bias

    def remember_locate(self, goal, residual):
        """Store a settled paper's local command residual for nearby targets."""
        offsets = getattr(self, '_locate_offsets', None)
        if offsets is None:
            offsets = self._locate_offsets = []
        residual = np.asarray(residual, float)
        if not np.isfinite(residual).all():
            return
        residual = np.clip(residual, -1.5, 1.5)
        goal = np.asarray(goal, float)
        for i, (at, _) in enumerate(offsets):
            if float(np.linalg.norm(np.asarray(at, float) - goal)) <= 3.0:
                offsets[i] = (goal.copy(), residual)
                return
        offsets.append((goal.copy(), residual))
        if len(offsets) > 24:
            del offsets[:-24]

    def _locate_one(self, n, ref, goal=None):
        """Closed-loop Broyden pointing to paper n's centre (None if skipped)."""
        last_spot = getattr(self, 'last_spot', None)
        goals = getattr(self, 'goals', {})
        if goal is None:
            goal = np.asarray(goals.get(n, ref.center), float).copy()
        else:
            goal = np.asarray(goal, float).copy()
        kind = ref.kind
        label = f'{n:02d} 号{NAMES[kind]}'
        self.sync_view()
        if not valid_xy(goal, 5):
            log(f'{label} 中心离纸边太近，跳过。')
            return None
        nominal_raw = np.asarray(nominal_commands(self.field.mount, goal, self.field.fit), float)
        nominal = nominal_raw + self.locate_offset(goal)
        low, high = AXIS_LIMITS
        excess = float(np.max(np.maximum(low - nominal, nominal - high)))
        if excess > 0.8:
            log(f'{label} 超出云台工作空间（目标需 {nominal[0]:.1f}°/{nominal[1]:.1f}°，'
                f'限位 {low:.0f}°~{high:.0f}°），跳过。')
            return dict(number=n, kind=kind, target=goal, spot=None, error=None,
                        time_s=0.0, iterations=0, status='超出云台限位',
                        settled=False)
        first = quantize_command(np.clip(nominal, *AXIS_LIMITS))
        if not feasible(first):
            log(f'{label} 首次指令超出范围，跳过。')
            return None
        if excess > 0.15:
            log(f'{label} 首次指令略超限位，已限幅到 {first[0]:.1f}°/{first[1]:.1f}°')
        self.preview_goal = np.asarray(goal, float).copy()
        self.preview_note = f'Locating paper {n}/{len(self.paper_items() or self.ref)} ...'
        log(f'定位 {label}  目标 ({goal[0]:.1f}, {goal[1]:.1f}) mm  '
            f'首次指令 {first[0]:.1f}°/{first[1]:.1f}°')
        paper = None
        contour = getattr(ref, 'contour', None)
        if contour is not None:
            try:
                paper = np.asarray(contour, float).reshape(-1, 2) / SCALE
            except Exception:
                paper = None
        trial = Trial(f'{kind}#{n}', goal, first, True, previous=self.command,
                      direct=True, tolerance=LOCATE_TOLERANCE, accept=LOCATE_ACCEPT,
                      max_time=MAX_TIME + 3.0 * float(getattr(self, 'video_delay', 0.0)) + 6.0,
                      reach=60.0, paper=paper)
        self.approach(trial.command, blank=True)
        moved_at = self.moved_at
        state = None
        last_sync = time.monotonic() - 1.0
        while True:
            frame = self.read_frame()
            now = time.monotonic()
            self.keepalive()
            # Camera and paper are fixed: the target centre from the
            # background capture stays valid.  Only the laser spot has to
            # be tracked; full-sheet shape detection during convergence is
            # fragile (the beam bloom clips the very piece being aimed at,
            # and phone auto-exposure shifts the colour mask).
            spot = self.tracked_spot(frame, trial.goal)
            if spot is None and now - last_sync >= 0.35:
                last_sync = now
                if self.sync_view():
                    frame = self.read_frame()
                    spot = self.tracked_spot(frame, trial.goal)
            self.preview_spot = None if spot is None else np.asarray(spot, float).copy()
            delay = float(getattr(self, 'video_delay', 0.0))
            # freeze_until is the wall time at which the horn settles; its
            # settled image only arrives in the stream `delay` later.
            ready = max(self.freeze_until, moved_at + 0.15) + delay + 0.05
            if now < ready:
                continue
            if spot is not None:
                last_spot = np.asarray(spot, float).copy()
            before_iter = trial.iterations
            before_cmd = self.command.copy()
            state = trial.update(now, spot, self, self.field.mount, self.field.fit)
            if trial.iterations != before_iter:
                if trial.spot is not None and trial.final_error is not None:
                    log(f'    修正 {trial.iterations}: 光斑 ({trial.spot[0]:.2f}, {trial.spot[1]:.2f}) mm，'
                        f'剩余误差 {trial.final_error:.2f} mm -> 指令 '
                        f'{trial.command[0]:.1f}°/{trial.command[1]:.1f}°'
                        f'（{trial.solver.event}）')
                # Wait for the newly commanded pose to settle and for the
                # stream to catch up before feeding further frames.
                moved_at = self.moved_at
                last_sync = time.monotonic() - 1.0
            if state:
                break
        elapsed = time.monotonic() - trial.t0
        spot = None if trial.spot is None else trial.spot
        error = None if trial.final_error is None else float(trial.final_error)
        settled = (state == 'settled' and error is not None
                   and error <= LOCATE_ACCEPT + 1e-9)
        if settled:
            try:
                residual = np.asarray(trial.command, float) - nominal_raw
                if float(np.max(np.abs(residual))) <= 1.5:
                    self.remember_locate(goal, residual)
            except Exception:
                pass
        if not settled:
            # Keep the failing view for offline tuning (spot on clipped paper).
            try:
                image_out(self.field.path / f'定位失败_{n:02d}_画面.png', frame)
                image_out(self.field.path / '定位失败_背景.png', self.bg)
                (self.field.path / f'定位失败_{n:02d}.txt').write_text(
                    f'目标 {goal.tolist()}\n指令 {trial.command.tolist()}\n'
                    f'光斑 {None if spot is None else spot.tolist()}\n'
                    f'误差 {error}\n状态 {state}\n', encoding='utf-8')
            except Exception:
                pass
        log(f'  -> {state or "无结果"}，终点误差 ' +
            ('--' if error is None else f'{error:.2f} mm') +
            f'，修正 {trial.iterations} 次，用时 {elapsed:.2f} s')
        return dict(number=n, kind=kind, target=goal, spot=spot, error=error,
                    time_s=elapsed, iterations=trial.iterations,
                    status=state or 'unknown', settled=settled)

    def locate_all(self):
        """Closed-loop pointing: mouse-click a paper shape, or auto-test all."""
        if self.args.skip_locate:
            return
        log('================ 闭环定位测试（逐张纸片） ================')
        results = {}
        auto = (not self.show) or bool(getattr(self.args, 'auto_locate', False))
        if not auto:
            self._preview_clicks.clear()
            self._preview_keys.clear()
            self.preview_goal = None
            self.preview_spot = None
            hint = ('Click a paper shape to locate its centre | '
                    'A=auto remaining | Q/Esc=close')
            self.preview_note = hint
            log('请在实时画面中用鼠标点击要定位的纸片（自动吸附到最近的纸片中心）；'
                '按 A 键自动依次定位其余纸片，按 Q/Esc 结束。')
            while not self._preview_closed:
                if self.preview_failed or not self.show:
                    auto = True
                    log('实时画面窗口不可用，改为自动依次定位全部纸片。')
                    break
                self.keepalive()
                self._preview_poll()
                if self._preview_keys:
                    while self._preview_keys:
                        if self._preview_keys.popleft() == 'auto':
                            auto = True
                    if auto:
                        log('收到 A：自动依次定位其余纸片。')
                        break
                if not self._preview_clicks:
                    continue
                x_mm, y_mm = self._preview_clicks.popleft()
                self._preview_clicks.clear()
                pick = self.nearest_shape(x_mm, y_mm)
                if pick is None:
                    self.preview_note = 'No paper shape near that click | ' + hint
                    log(f'点击位置 ({x_mm:.1f}, {y_mm:.1f}) mm 不在任何纸片图形上，请重新点击。')
                    continue
                n = pick[0]
                items = self.paper_items()
                if not items or n > len(items):
                    self._preview_clicks.clear()
                    continue
                live = getattr(self, 'live_hits', None) is not None
                ref = items[n - 1]
                log(f'鼠标点选 {n:02d} 号{NAMES[ref.kind]}，闭环定位其中心...')
                result = self._locate_one(n, ref,
                                          goal=ref.center if live else None)
                if result is not None:
                    results[n] = result
                    if result.get('error') is not None:
                        self.preview_note = (
                            f'Paper {n:02d} {ref.kind}: err {result["error"]:.2f} mm | '
                            + hint)
                self._preview_clicks.clear()
        if auto:
            items = list(self.paper_items())
            live = getattr(self, 'live_hits', None) is not None
            for n, ref in enumerate(items, 1):
                if n in results:
                    continue
                result = self._locate_one(n, ref,
                                          goal=ref.center if live else None)
                if result is not None:
                    results[n] = result
        if not results:
            log('未点选任何纸片，未执行定位。')
            self.preview_goal = None
            self.preview_spot = None
            self.preview_note = 'No paper selected. Press Q/Esc to close.'
            return
        ordered = [results[k] for k in sorted(results)]
        self.write_locate_report(ordered)
        ok = [r for r in ordered if r['settled']]
        reachable = [r for r in ordered if r['status'] != '超出云台限位']
        log('================ 定位测试汇总 ================')
        if ok:
            errs = [r['error'] for r in ok]
            times = [r['time_s'] for r in ok]
            if len(reachable) != len(ordered):
                log(f'其中 {len(ordered) - len(reachable)} 张超出云台限位，未计入')
            log(f'闭环稳定且误差 ≤{LOCATE_ACCEPT:.1f} mm：{len(ok)}/{len(reachable)}')
            tight = [r for r in ok if r['error'] <= LOCATE_TOLERANCE + 1e-9]
            log(f'其中误差 ≤{LOCATE_TOLERANCE:.1f} mm：{len(tight)}/{len(ok)}')
            log(f'终点光斑误差：平均 {np.mean(errs):.2f} mm，最大 {np.max(errs):.2f} mm')
            log(f'响应稳定时间：平均 {np.mean(times):.2f} s，最大 {np.max(times):.2f} s')
        else:
            log(f'本轮没有稳定落在 2 mm 内的纸片（0/{len(reachable)}）。')
        log(f'定位结果表：{self.field.path / "定位结果.csv"}')
        self.preview_goal = None
        self.preview_spot = None
        self.preview_note = f'Done: {len(ok)}/{len(reachable)} settled within {LOCATE_ACCEPT:.1f} mm. Press Q/Esc to close.'

    def close(self):
        self.laser_on = False
        try:
            if self.link is not None:
                try:
                    if self.armed:
                        self.link.stop()   # Hold turns the laser off as well.
                except Exception:
                    pass
                finally:
                    self.link.port.close()
        finally:
            self.link = None
            self.armed = False
            grabber = getattr(self, '_grabber', None)
            if grabber is not None:
                grabber.stop()
                try:
                    grabber.join(timeout=1.0)
                except Exception:
                    pass
                self._grabber = None
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            if self._preview_window:
                try:
                    cv.destroyWindow(self.PREVIEW_TITLE)
                except Exception:
                    pass
                self._preview_window = False

    def wait_for_plane(self, timeout=25.0):
        """First usable frame whose paper layout matches (or is re-bound)."""
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            try:
                raw = self.read_raw()
            except Exception as exc:
                last = exc
                time.sleep(0.2)
                continue
            if self.plane_aligned(raw):
                return raw
            try:
                self.rebind(raw)
                return raw
            except Exception as exc:
                last = exc
                time.sleep(0.3)
        raise ValueError('无法核对相机画面与纸片摆位：'
                         + (str(last) if last else '没有有效画面。')
                         + ' 请让整张黑色底纸和 10 张纸片清晰占满画面、保持手机 Iriun 画面稳定。')

    def run(self):
        log(f'平面标定：{self.plane.name}    相机 {self.args.camera}    串口 {self.args.port}')
        interactive_plane = not (
            getattr(self.args, 'replane', False)
            or getattr(self.args, 'rebind', False)
            or getattr(self.args, 'reuse_plane', False))
        keep_show = self.show
        if interactive_plane:
            # choose_a4_plane() opens its own live click/review window with the
            # coloured shape contours and centre coordinates; do not stack the
            # generic live window underneath it.
            self.show = False
        self.preview_note = 'Opening camera...'
        self.open_camera()
        self.preview_note = 'Camera ready; rebinding plane...'
        log('相机画面正常。')
        raw = self.read_raw()
        if getattr(self.args, 'replane', False):
            # Re-detect all pieces on the fixed view and keep the existing H.
            log('按当前固定画面重建纸片参考（--replane）。')
            self.rebuild_reference(raw)
        elif getattr(self.args, 'rebind', False):
            # Explicitly re-fit the homography to the live view even if the
            # saved plane is still just inside tolerance.
            log('按当前画面重新对齐机位（--rebind）。')
            self.rebind(raw)
        elif getattr(self.args, 'reuse_plane', False):
            log('沿用最近保存的 A4 平面标定（--reuse-plane）。')
            raw = self.wait_for_plane()
        else:
            raw = self.choose_a4_plane(raw)
            if raw is None:
                raise ValueError('A4 平面标定未保存。')
            self.preview_note = 'A4 plane saved; live view ready.'
        if interactive_plane:
            self.show = keep_show
        try:
            self.connect()
            self.link.arm()
            self.armed = True
            self.laser_on = False
            self.apply_laser_brightness(self.laser_brightness)
            self.last_ping = time.monotonic()
            self.freeze_until = self.last_ping + 1.6
            log('串口已连接，舵机已使能，激光默认关闭；按电脑 L 键可开/关激光，'
                '- / + 键可降低/提高激光亮度。')
            self.capture_background()
            # The prompt may have taken longer than the initial settle wait.
            self.sleep(max(0.0, self.freeze_until - time.monotonic()))
            self.keepalive(keys=False)
            self.set_laser(True)
            log('激光已开启；运行中按电脑 L 键可随时开关激光。')
            reuse_field = getattr(self.args, 'reuse_field', None)
            if reuse_field:
                self.move([90.0, 90.0])
                self.sleep(max(0.0, self.freeze_until - time.monotonic()))
                self.load_saved_field(reuse_field)
            else:
                spot = self.find_start()
                log('已锁定起始光斑，开始 12 点自动标定...')
                self.calibrate(spot)
            for attempt in range(3):
                try:
                    train, validation = self.field.finalize()
                    break
                except MarkMismatch as exc:
                    if attempt >= 2:
                        raise
                    log(f'{exc} 自动重采该点（第 {attempt + 1} 次）...')
                    self.calibrate(self.last_spot)
            m = self.field.mount
            stats = self.field.mount_stats
            log('================ 十二点标定完成 ================')
            log(f'记录已保存：{self.field.path}')
            log(f'含光背景平面：{self.plane.name}')
            log(f'临时安装估计：X={m.x:.2f} Y={m.y:.2f} H={m.h:.2f} '
                f'朝+X偏航角={m.yaw_zero:.1f}° 中位下俯角={m.pitch_at_40:.1f}° '
                f'偏航方向={m.yaw_sign:+d} 俯仰方向={m.pitch_sign:+d}')
            log(f'训练残差 RMS：偏航 {train[0]:.3f}° / 俯仰 {train[1]:.3f}°')
            log(f'留一验证 RMS：偏航 {validation[0]:.3f}° / 俯仰 {validation[1]:.3f}°')
            if stats and 'leave_one_out_mm' in stats:
                peak = max(stats['leave_one_out_mm'])
                log(f'留一预测最大偏差：{peak:.2f} mm')
            rows = [self.field.rows[i] for i in sorted(self.field.rows)]
            log(' 号   目标(mm)        落点(mm)       误差mm   偏航/俯仰(°)')
            for i, row in enumerate(rows, 1):
                # Compare with the mark actually used for this number: an
                # unreachable blank patch is swapped to its same-cell backup
                # during calibration (field.marks tracks the swap), so the
                # legacy MARKS constant would show meaningless 30-70 mm gaps.
                ref = self.field.marks[i - 1]
                err = float(np.linalg.norm(row[:2] - ref))
                log(f'{i:2d}  ({ref[0]:6.1f},{ref[1]:6.1f})  '
                    f'({row[0]:6.1f},{row[1]:6.1f})  {err:5.2f}   {row[2]:.1f}/{row[3]:.1f}')
            self.locate_all()
        finally:
            self.close()


def main():
    parser = argparse.ArgumentParser(description='A4 十二点自动标定 + 纸片闭环定位（无界面）')
    parser.add_argument('--port', default='COM6')
    parser.add_argument('--camera', type=int, default=1)
    parser.add_argument('--yes', action='store_true', help='不等待回车提示（自动测试用）')
    parser.add_argument('--reuse-plane', action='store_true',
                        help='跳过本次四角点选，沿用最近保存的 A4 平面标定（机位未动时可用）')
    parser.add_argument('--rebind', action='store_true',
                        help='按当前画面重新对齐机位并保存新平面记录（相机挪过或漂移后使用）')
    parser.add_argument('--replane', action='store_true',
                        help='按当前固定画面重新识别全部纸片并重建参考（沿用已有四角矩阵，不重新点选）')
    parser.add_argument('--reuse-field', nargs='?', const='auto', default=None,
                        metavar='目录', help='复用已采完的 12 点标定记录，跳过扫描/标定直接闭环定位'
                        '（缺省或 auto 取最近一次完整记录，也可给出 临时摆位 记录目录）')
    parser.add_argument('--skip-locate', action='store_true', help='只做十二点自动标定，不做定位测试')
    parser.add_argument('--laser-brightness', type=int, default=100, metavar='1-100',
                        help='D6 激光 PWM 亮度百分比（1~100，默认 100，按平方曲线映射到 PWM，'
                             '低百分比明显更暗）；运行中可按 - / +（或窗口内 -/+）每次调 10%')
    parser.add_argument('--auto-locate', action='store_true',
                        help='闭环定位不等待鼠标点选，自动依次定位全部纸片'
                             '（有实时画面时默认由鼠标点击选择，按 A 也可自动定位其余）')
    parser.add_argument('--show', dest='show', action='store_true',
                        help='运行时弹出实时画面窗口（任务结束请按 Q 或 Esc 关闭窗口）')
    parser.add_argument('--no-show', dest='show', action='store_false',
                        help='不显示实时画面窗口')
    parser.set_defaults(show=False)
    args = parser.parse_args()
    runner = Runner(args)
    try:
        runner.run()
    except KeyboardInterrupt:
        runner.close()
        log('已手动中断。')
        return 130
    except Exception as exc:
        runner.close()
        log('运行失败：' + str(exc))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
