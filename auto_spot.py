"""Automatically scan and steer the gimbal light spot onto the A4 paper / target mark.

Usage (run with the project's .venv python):
    .venv\\Scripts\\python.exe auto_spot.py --port COM6 --camera 1
    .venv\\Scripts\\python.exe auto_spot.py --port COM6 --camera 1 --target 148.5 105
    .venv\\Scripts\\python.exe auto_spot.py --port COM6 --camera 1 --no-scan

The script:
1. Loads the latest A4 plane calibration (intrinsic.npz + table.npz).
2. Opens the local camera and COM port, arms the gimbal.
3. Detects the bright red/white laser spot in an extended rectified view around the A4 paper.
4. If the spot is not visible, sweeps yaw/pitch across the paper range until it enters view.
5. Estimates the local 2x2 Jacobian (spot mm per servo degree) and runs a closed-loop
   proportional controller to move the spot to the target (default: mark 5 at 148.5, 105 mm).
6. Sends STOP before exiting.

Safety: the light source is not controlled here. Keep hands and cables clear of the gimbal.
"""
import argparse
from pathlib import Path
import threading
import time

import cv2 as cv
import numpy as np

from app import Link
from control import SCALE, slew_time
from fixed_board import ROOT, latest, load_reference
from vision import Rectifier, image_in, saved_mode

# Extended board view: margin around A4 in mm.
MARGIN_MM = 80
PAD = MARGIN_MM * SCALE
BOARD_W, BOARD_H = 297 * SCALE + 1, 210 * SCALE + 1
EXT_W, EXT_H = BOARD_W + 2 * PAD, BOARD_H + 2 * PAD
T_EXT = np.array([[1, 0, PAD], [0, 1, PAD], [0, 0, 1]], dtype=float)
PAPER_MARKS = [(x, y) for y in (25., 105., 185.) for x in (30., 148.5, 267.)]
DEBUG_DIR = ROOT / 'tmp' / 'agent_ui'


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def cam_to_mm(u, v):
    return np.array([(u - PAD) / SCALE, (v - PAD) / SCALE], dtype=float)


def mm_to_ext(xy):
    return np.array([xy[0] * SCALE + PAD, xy[1] * SCALE + PAD], dtype=float)


class CameraStream:
    """Continuously drain the USB camera in a background thread.

    Iriun/DirectShow queues frames if they are not consumed promptly; reading
    only after a move then returns stale frames from several commands ago.
    Keeping a thread that always grabs the newest frame removes that backlog.
    """

    @staticmethod
    def _thumb(raw):
        g = cv.cvtColor(cv.resize(raw, (160, 90), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)
        g = g.astype(np.float32)
        v = (g - g.mean()).ravel()
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-6 else v

    def __init__(self, index, size, template=None):
        self.cap = cv.VideoCapture(index, cv.CAP_DSHOW)
        if not self.cap.isOpened():
            raise RuntimeError(f'无法打开相机 {index}')
        self.cap.set(cv.CAP_PROP_FRAME_WIDTH, size[0])
        self.cap.set(cv.CAP_PROP_FRAME_HEIGHT, size[1])
        self.cap.set(cv.CAP_PROP_FPS, 30)
        self.cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
        self.template = self._thumb(template) if template is not None else None
        self.prev = None
        self.reject_since = None
        self.cap_size = tuple(int(v) for v in size)
        self.lock = threading.Lock()
        self.frame = None
        self.stamp = 0.0
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            try:
                ok, raw = self.cap.read()
            except Exception:
                ok, raw = False, None
            # Iriun returns black/torn frames while its stream starts or glitches.
            # Compare against the previous accepted frame (structure of a normal
            # stream is nearly unchanged frame to frame, corr > 0.99) instead of
            # the saved reference photo: phone auto-exposure/white-balance drift
            # can lower the reference correlation to ~0.5 over time, which would
            # otherwise reject every healthy frame.
            if ok and raw is not None and raw.shape[1::-1] == self.cap_size and float(raw.mean()) > 2.0:
                feat = self._thumb(raw)
                good = True
                if self.prev is not None:
                    good = float(self.prev @ feat) >= 0.88
                elif self.template is not None:
                    good = float(self.template @ feat) >= 0.30
                if not good:
                    now = time.monotonic()
                    if self.reject_since is None:
                        self.reject_since = now
                    elif now - self.reject_since > 0.6:
                        good = True   # stale reference or a real scene change: resync
                if good:
                    self.prev = feat
                    self.reject_since = None
                    with self.lock:
                        self.frame = raw
                        self.stamp = time.monotonic()
                    continue
            if self.reject_since is None and not (ok and raw is not None):
                self.reject_since = time.monotonic()
            time.sleep(0.008)

    def latest(self, timeout=1.5, after=None, on_wait=None):
        deadline = time.monotonic() + timeout
        next_call = time.monotonic() + 0.3
        while time.monotonic() < deadline:
            with self.lock:
                raw, stamp = self.frame, self.stamp
            if raw is not None and (after is None or stamp > after):
                return raw, stamp
            if on_wait is not None and time.monotonic() >= next_call:
                try:
                    on_wait()
                except Exception:
                    pass
                next_call = time.monotonic() + 0.3
            time.sleep(0.006)
        raise RuntimeError('摄像头没有新画面')

    def release(self):
        self.running = False
        try:
            self.thread.join(timeout=1.0)
        finally:
            self.cap.release()


class SpotFinder:
    """Detect the small bright laser spot in the extended rectified view."""

    def __init__(self, plane):
        self.plane = plane
        self.rect = Rectifier(plane / 'intrinsic.npz', plane / 'table.npz')
        self.mode = saved_mode(plane / 'table.npz')
        _, ref = load_reference(plane)
        self.paper_centers = np.array([h.center for h in ref], dtype=float)
        self.H_ext = T_EXT @ self.rect.H

    def rectify(self, raw):
        if raw.shape[1::-1] != self.rect.size:
            raise ValueError(f'camera frame {raw.shape[1::-1]} != calibration {self.rect.size}')
        undist = self.rect.undistort(raw)
        return cv.warpPerspective(undist, self.H_ext, (EXT_W, EXT_H))

    def detect(self, ext, target=None, allow_white=True):
        """Return (spot_mm, kind, area) or None.

        The laser spot has a red halo around a saturated white/pink core.  Red
        wires on the desk are also red, so candidates must be small and compact
        and normally include a bright core.  Requiring a red halo prevents white
        paper or wire glints from being mistaken for the spot.
        """
        b, g, r = (c.astype(np.int16) for c in cv.split(ext))
        mx = np.maximum(np.maximum(b, g), r)
        mn = np.minimum(np.minimum(b, g), r)
        red = ((r >= 200) & (r - np.maximum(b, g) >= 40)).astype(np.uint8)
        core_all = ((mn >= 220) & (mx - mn <= 45))
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13))
        n, labels, stats, _ = cv.connectedComponentsWithStats(cv.dilate(red, kernel), connectivity=8)
        cands = []
        for k in range(1, n):
            x0, y0, w, h = (int(v) for v in stats[k, :4])
            if max(w, h) > 110:
                continue
            roi_lab = labels[y0:y0 + h, x0:x0 + w] == k
            roi_red = red[y0:y0 + h, x0:x0 + w]
            roi_core = core_all[y0:y0 + h, x0:x0 + w] & roi_lab
            red_px = int(roi_red.sum())
            core_px = int(roi_core.sum())
            if red_px < 4 or red_px > 1000:
                continue
            roi_r = r[y0:y0 + h, x0:x0 + w]
            rmax = int(roi_r[roi_lab].max()) if roi_lab.any() else 0
            excess = int((roi_r - np.maximum(b[y0:y0 + h, x0:x0 + w], g[y0:y0 + h, x0:x0 + w]))[roi_lab].max())
            combined = (roi_red > 0) | roi_core
            yy, xx = np.nonzero(combined)
            if len(xx) == 0:
                continue
            mm = cam_to_mm(x0 + xx.mean(), y0 + yy.mean())
            if not (-MARGIN_MM + 4 <= mm[0] <= 297 + MARGIN_MM - 4 and
                    -MARGIN_MM + 4 <= mm[1] <= 210 + MARGIN_MM - 4):
                continue
            # Real laser: hot core inside the red halo.  Dim red wire fragments
            # without a core are rejected.
            good = core_px >= 8 and rmax >= 235
            red_only = allow_white and core_px == 0 and rmax >= 248 and excess >= 90 and red_px <= 90 and max(w, h) <= 24
            if not (good or red_only):
                continue
            # Avoid white paper pieces (only relevant for the optional red-only path).
            if np.min(np.linalg.norm(self.paper_centers - mm, axis=1)) < 14 and core_px < 8:
                continue
            cands.append((mm, 'red', red_px + core_px, core_px))
        if not cands:
            return None
        if target is not None:
            cands.sort(key=lambda c: np.linalg.norm(c[0] - np.asarray(target)))
        else:
            cands.sort(key=lambda c: -c[2])
        mm, kind, area, _ = cands[0]
        return mm, kind, area

    def capture(self, cap, frames=1, after=None, on_wait=None, timeout=1.5):
        if hasattr(cap, 'latest'):
            raw, _ = cap.latest(timeout=timeout, after=after, on_wait=on_wait)
        else:
            ok, raw = cap.read()
            if not ok:
                raise RuntimeError('camera returned no frame')
        ext = self.rectify(raw)
        return ext, raw

    def save_debug(self, ext, spot_mm=None, target=None, name='auto_spot_last.png'):
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        im = ext.copy()
        if target is not None:
            cv.drawMarker(im, tuple(mm_to_ext(target).astype(int)), (0, 255, 255), cv.MARKER_CROSS, 22, 2)
        if spot_mm is not None:
            p = tuple(np.rint(mm_to_ext(spot_mm)).astype(int))
            cv.circle(im, p, 18, (0, 0, 255), 2)
        cv.imencode('.png', im)[1].tofile(str(DEBUG_DIR / name))


def wait_settle(link, dy, dp, extra=0.40):
    """Wait for mechanical settling while refreshing the 1.5 s watchdog."""
    delay = max(0.40, extra) + slew_time([dy, dp])
    end = time.monotonic() + delay
    next_ping = time.monotonic()
    while time.monotonic() < end:
        now = time.monotonic()
        if now >= next_ping:
            link.ping()
            next_ping = now + 0.3
        time.sleep(max(0.0, min(0.12, end - time.monotonic())))
    link.ping()


def move(link, cmd, yaw, pitch):
    new = np.round(np.clip([cmd[0] + yaw, cmd[1] + pitch], 45.0, 135.0), 1)
    dy, dp = new[0] - cmd[0], new[1] - cmd[1]
    if abs(dy) < 1e-9 and abs(dp) < 1e-9:
        return cmd, False
    link.move(new)
    wait_settle(link, dy, dp)
    return new, True


def scan_positions(step=8.0, center=(110.0, 128.0)):
    """Full feasible yaw/pitch grid, ordered outward from `center` (default yaw 110°)."""
    vals = []
    v = 46.0
    while v <= 135.0:
        vals.append(round(v, 1))
        v += step
    if vals[-1] < 134.0:
        vals.append(134.0)
    out = [(y, p) for y in vals for p in vals if 45 <= y <= 135 and 45 <= p <= 135]
    out.sort(key=lambda yp: ((yp[0] - center[0]) ** 2 + (yp[1] - center[1]) ** 2,
                             abs(yp[0] - center[0]) + abs(yp[1] - center[1])))
    return out


def measure_stable(finder, cap, target, n=3, gap=0.09, link=None):
    spots = []
    ping = (lambda: link.ping()) if link is not None else None

    def fresh(after):
        try:
            return finder.capture(cap, after=after, on_wait=ping, timeout=1.2)[0]
        except RuntimeError:
            return None

    time.sleep(0.15)
    for i in range(n):
        if link is not None:
            link.ping()
        t0 = time.monotonic()
        ext = fresh(t0)
        found = None if ext is None else finder.detect(ext, target=target)
        if found is None and i == 0:
            # Retry with another freshly captured frame.
            time.sleep(0.15)
            t0 = time.monotonic()
            ext = fresh(t0)
            found = None if ext is None else finder.detect(ext, target=target)
        if found is None:
            return None, ext
        spots.append(found[0])
        time.sleep(gap)
    arr = np.array(spots)
    if np.max(np.linalg.norm(arr - arr.mean(axis=0), axis=1)) > 3.0:
        return None, ext
    return np.median(arr, axis=0), ext


def wait_spot(finder, cap, target=None, link=None, timeout=6.0, n=2):
    """Keep polling fresh frames until the spot is seen or `timeout` expires.

    The Iriun stream occasionally stalls or emits torn frames for a few seconds;
    during that time the firmware watchdog is refreshed by pings inside
    measure_stable so the arm does not drop.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if link is not None:
            link.ping()
        sp, ext = measure_stable(finder, cap, target=target, n=n, gap=0.07, link=link)
        if sp is not None:
            return sp, ext
        time.sleep(0.15)
    return None, None


def spot_at_pose(finder, cap, target=None, tries=4, link=None):
    """Read a newly captured frame after a move; tolerate short Iriun glitches."""
    ping = (lambda: link.ping()) if link is not None else None
    ext = None

    def fresh(after):
        try:
            return finder.capture(cap, after=after, on_wait=ping)[0]
        except RuntimeError:
            return None

    for i in range(tries):
        if link is not None:
            link.ping()
        time.sleep(0.12 + 0.08 * i)
        t0 = time.monotonic()
        ext = fresh(t0)
        hit = None if ext is None else finder.detect(ext, target=target)
        if hit is not None:
            time.sleep(0.10)
            t0 = time.monotonic()
            ext2 = fresh(t0)
            hit2 = None if ext2 is None else finder.detect(ext2, target=target)
            if hit2 is not None and np.linalg.norm(hit[0] - hit2[0]) < 4.0:
                return hit2, ext2
    return None, ext


def main():
    ap = argparse.ArgumentParser(description='自动扫描并把光斑移到 A4 目标参考点')
    ap.add_argument('--port', default='COM6')
    ap.add_argument('--camera', type=int, default=1)
    ap.add_argument('--target', nargs=2, type=float, default=[148.5, 105.0],
                    help='目标坐标 x y，单位 mm（默认 5 号参考点 148.5 105）')
    ap.add_argument('--plane', default=None, help='平面标定记录目录，默认最新一次')
    ap.add_argument('--step', type=float, default=8.0, help='扫描步距（度）')
    ap.add_argument('--no-scan', action='store_true', help='光斑不在画面中时不扫描')
    ap.add_argument('--tolerance', type=float, default=2.0, help='到达容差 mm')
    ap.add_argument('--yaw-start', type=float, default=110.0,
                    help='起始偏航指令（下云台），默认 110°；扫描也以此为优先')
    ap.add_argument('--pitch-start', type=float, default=128.0, help='起始俯仰指令，默认 128°')
    args = ap.parse_args()
    target = np.array(args.target, dtype=float)
    plane = Path(args.plane) if args.plane else latest()
    log(f'平面标定: {plane.name}')

    finder = SpotFinder(plane)
    cap = CameraStream(args.camera, finder.rect.size, template=image_in(plane / '原图.png'))
    time.sleep(0.1)

    link = Link(args.port)
    cmd = np.array([90.0, 90.0])
    start_cmd = np.round(np.clip([args.yaw_start, args.pitch_start], 45.0, 135.0), 1)
    try:
        link.stop()
        link.arm()
        log('舵机已使能，等待回中稳定 1.6 s')
        # Firmware disarms after 1.5 s without traffic, so keep pinging while waiting.
        end = time.monotonic() + 1.75
        while time.monotonic() < end:
            link.ping()
            time.sleep(0.3)
        # Current position is unknown to the firmware; first move to the nominal start.
        link.move(start_cmd)
        cmd = start_cmd.copy()
        wait_settle(link, 90, 90, extra=0.6)
        log(f'下云台已转到 {cmd[0]:.1f}°，俯仰 {cmd[1]:.1f}°')

        found = None
        ext = None
        spot, ext = wait_spot(finder, cap, target=None, link=link, timeout=4.0, n=2)
        if spot is not None:
            found = spot
        if found is None:
            if args.no_scan:
                raise SystemExit('当前画面未检测到光斑；可去掉 --no-scan 让脚本自动扫描。')
            log(f'当前画面（{cmd[0]:.1f}/{cmd[1]:.1f}）没有光斑，开始围绕 {start_cmd[0]:.0f}° 扫描云台角度...')
            pts = scan_positions(args.step, center=tuple(start_cmd))
            for i, (yaw, pitch) in enumerate(pts):
                cmd, _ = move(link, cmd, yaw - cmd[0], pitch - cmd[1])
                if i % 10 == 0:
                    log(f'扫描 {i + 1}/{len(pts)}  指令 {cmd[0]:.1f}/{cmd[1]:.1f}')
                hit, ext = spot_at_pose(finder, cap, link=link)
                if hit is not None:
                    found = hit[0]
                    log(f'扫描到光斑: {found[0]:.1f}, {found[1]:.1f} mm ({hit[1]}, {hit[2]} px)  指令 {cmd[0]:.1f}/{cmd[1]:.1f}')
                    break
            if found is None:
                finder.save_debug(ext, None, target, 'auto_spot_notfound.png')
                raise SystemExit('扫描结束仍未检测到光斑：请检查光源是否真正出光、镜头是否遮挡，或光斑是否在扫描范围外。')
        else:
            log(f'当前光斑: {found[0]:.1f}, {found[1]:.1f} mm  指令 {cmd[0]:.1f}/{cmd[1]:.1f}')

        finder.save_debug(ext, found, target, 'auto_spot_found.png')
        # If spot starts far outside paper, move toward paper center first to avoid losing it.
        if not (0 <= found[0] <= 297 and 0 <= found[1] <= 210):
            log('光斑在纸外，先向 A4 中心引导...')

        # Estimate local Jacobian d(spot mm)/d(cmd deg) empirically.
        def estimate_jacobian():
            nonlocal cmd
            base_cmd = cmd.copy()
            base_spot, _ = wait_spot(finder, cap, target=None, link=link, timeout=4.0, n=2)
            if base_spot is None:
                return None
            J = np.zeros((2, 2))
            for axis in (0, 1):
                step = 2.0
                # Probe toward the inside of the firmware's 45..135 degree range.
                first = step if base_cmd[axis] + step <= 135.0 else -step
                spot2 = None
                used = 0.0
                for sign in (first, -first):
                    d = [0.0, 0.0]
                    d[axis] = sign
                    new_cmd, moved = move(link, base_cmd, d[0], d[1])
                    used = float(new_cmd[axis] - base_cmd[axis])
                    if moved and abs(used) > 0.05:
                        spot2, _ = wait_spot(finder, cap, target=None, link=link, timeout=3.0, n=2)
                    back, _ = move(link, new_cmd, base_cmd[0] - new_cmd[0], base_cmd[1] - new_cmd[1])
                    if spot2 is not None:
                        break
                    spot2 = None
                    log(f'{"偏航" if axis == 0 else "俯仰"} 探测 {sign:+.1f}° 未检测到光斑，换方向')
                cmd = base_cmd.copy()
                if spot2 is None:
                    log(f'探测 {"偏航" if axis == 0 else "俯仰"} 两个方向都丢失光斑，跳过')
                    return None
                J[:, axis] = (spot2 - base_spot) / used
            return J, base_spot

        J = None
        spot = found
        jac = None
        for probe in range(4):
            if jac is not None:
                break
            res = estimate_jacobian()
            if res is not None:
                jac, spot = res
                log(f'局部雅可比 (mm/°): yaw→({jac[0,0]:.2f},{jac[1,0]:.2f})  pitch→({jac[0,1]:.2f},{jac[1,1]:.2f})')
            else:
                log('重试方向探测...')
        if jac is None or abs(np.linalg.det(jac)) < 0.2 or not np.isfinite(jac).all():
            raise SystemExit('无法可靠探测光斑移动方向（雅可比不可逆），请检查光斑是否稳定可见。')

        # Closed-loop proportional control to target.
        gain = 0.5
        last_cmd = cmd.copy()
        last_spot = spot.copy()
        last_ext = ext
        last_err = float(np.linalg.norm(target - spot))
        for it in range(36):
            err_vec = target - spot
            err = float(np.linalg.norm(err_vec))
            log(f'迭代 {it}: 光斑 ({spot[0]:.1f}, {spot[1]:.1f}) mm  误差 {err:.2f} mm  增益 {gain:.2f}  指令 {cmd[0]:.1f}/{cmd[1]:.1f}')
            if err <= args.tolerance:
                log(f'到达目标：{target[0]:.1f}, {target[1]:.1f} mm，误差 {err:.2f} mm')
                break
            try:
                dcmd = np.linalg.solve(jac, err_vec * gain)
            except np.linalg.LinAlgError:
                raise SystemExit('雅可比不可逆')
            max_step = 4.0 if err > 8.0 else 1.5
            n = np.max(np.abs(dcmd))
            if n > max_step:
                dcmd *= max_step / n
            rounded = np.round(dcmd, 1)
            if not np.any(rounded):
                k = int(np.argmax(np.abs(dcmd)))
                rounded[k] = 0.1 if dcmd[k] >= 0 else -0.1
            dcmd = rounded
            if np.max(np.abs(dcmd)) < 0.25 and err <= 4.0:
                log(f'已接近目标（误差 {err:.2f} mm），受 0.1° 舵机分辨率与检测误差限制，按当前位置结束。')
                break
            last_cmd = cmd.copy()
            last_spot = spot.copy()
            last_err = err
            if ext is not None:
                last_ext = ext
            new_cmd, moved = move(link, cmd, dcmd[0], dcmd[1])
            if not moved:
                log('指令已无法细分，停止。')
                break
            cmd = new_cmd
            hit, ext2 = wait_spot(finder, cap, target=target, link=link, timeout=6.0, n=2)
            if hit is not None:
                spot = hit
                ext = ext2
                continue
            # Lost the spot after the move: step back and give the camera time.
            log('移动后光斑暂时未取到，回退到上一位置并减小增益...')
            move(link, cmd, last_cmd[0] - cmd[0], last_cmd[1] - cmd[1])
            cmd = last_cmd.copy()
            checkpoint, ext3 = wait_spot(finder, cap, target=target, link=link, timeout=8.0, n=2)
            if checkpoint is None:
                log(f'回退后仍未取到光斑（摄像头可能短暂卡顿/花屏）；保留最后有效位置，误差 {last_err:.2f} mm。')
                spot = last_spot
                ext = last_ext
                break
            gain = max(0.12, gain * 0.55)
            spot = checkpoint
            ext = ext3
        else:
            log('达到最大迭代次数，未完全收敛。')

        finder.save_debug(ext, spot, target, 'auto_spot_last.png')
        log(f'结束状态：光斑 ({spot[0]:.1f}, {spot[1]:.1f}) mm，目标 ({target[0]:.1f}, {target[1]:.1f}) mm，'
            f'指令 {cmd[0]:.1f}/{cmd[1]:.1f}')
    finally:
        try:
            link.stop()
            log('已发送 STOP。')
        except Exception as exc:
            log(f'STOP 失败: {exc}')
        try:
            link.port.close()
        except Exception:
            pass
        cap.release()


if __name__ == '__main__':
    main()
