"""Position the laser spot at 12 hand-picked points on the black A4 cardstock.

The workbench's built-in nine-point flow is hard-wired to the 9 fixed grid marks
and the positioning page refuses to run until that fit exists.  This script does
not use it: it measures the spot with the camera and drives the gimbal with a
local-Jacobian closed loop (same primitives as auto_spot.py).

The 12 targets are chosen deliberately (3 rows x 4 columns) to spread over the
reachable black area, at least ~20 mm away from every coloured paper piece and
inside the 45..135 deg yaw/pitch range.  `--random` switches to generated points.

Usage:
    .venv\\Scripts\\python.exe random_position.py --count 12
    .venv\\Scripts\\python.exe random_position.py --random --count 12 --seed 20261215

For every target it reports the final spot position, error and command, writes
tmp/agent_ui/random_<time>.csv and tmp/agent_ui/random_last.png, then STOP.
"""
import argparse
import csv
import time
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import Link
from fixed_board import ROOT, latest
from vision import image_in
from auto_spot import (CameraStream, DEBUG_DIR, SpotFinder, log, move,
                       scan_positions, wait_settle, wait_spot)

# 12 hand-picked targets on the black cardstock (mm, current experiment's
# rectified coordinates), chosen as 3 rows x 4 columns over the reachable black
# region.  They keep >=20 mm clear of the 10 coloured paper pieces (latest
# 平面标定记录/纸片坐标.csv) and stay inside the yaw/pitch 45..135 degree range
# with this temporary mount: r >= ~160 mm from the gimbal axis and
# yaw between ~50 and ~105 deg for the rows picked here.
TARGETS = [
    (48.0, 32.0), (112.0, 30.0), (190.0, 30.0), (262.0, 28.0),
    (60.0, 98.0), (130.0, 94.0), (194.0, 98.0), (268.0, 96.0),
    (68.0, 176.0), (128.0, 178.0), (196.0, 180.0), (258.0, 180.0),
]
# Only used with --random.
BOX = (40.0, 280.0, 30.0, 175.0)
MIN_SEP = 25.0


def make_targets(count, seed, random=False, box=BOX, min_sep=MIN_SEP):
    if not random:
        return np.array(TARGETS[:count], dtype=float)
    rng = np.random.default_rng(seed)
    x0, x1, y0, y1 = box
    out = []
    while len(out) < count:
        p = rng.uniform([x0, y0], [x1, y1])
        if all(np.linalg.norm(p - q) >= min_sep for q in out):
            out.append(p)
    return np.array(out)


# Degrees of pre-offset used to take up servo gear slack.  1.6 deg was not
# always enough near the top-right (pitch ~108): the same command could land
# ~25 mm apart depending on the approach path.  2.5 deg measured repeatable
# to ~0.5-1.7 mm at T3/T4/T11 from four different approach directions.
BACKLASH = 2.5


def goto_cmd(link, cmd, new_cmd, slack=BACKLASH):
    """Move to new_cmd, always finishing with an increasing-command approach.

    The servos have ~1.2 deg of backlash: the same command lands ~11 mm apart
    depending on whether it was reached from above or below (measured at
    90/110 deg: 208.2 mm from above vs 219.5 mm from below, each repeatable to
    ~0.2 mm).  Approaching from below only (drop to new_cmd - slack, then rise
    to new_cmd) makes the command->spot mapping repeatable.
    """
    new_cmd = np.round(np.clip(np.asarray(new_cmd, float), 45.0, 135.0), 1)
    pre = np.round(np.clip(new_cmd - slack, 45.0, 135.0), 1)
    cur = np.asarray(cmd, float)
    if np.max(np.abs(pre - cur)) > 1e-9:
        link.move(pre)
        wait_settle(link, pre[0] - cur[0], pre[1] - cur[1])
    if np.max(np.abs(new_cmd - pre)) > 1e-9:
        link.move(new_cmd)
        wait_settle(link, new_cmd[0] - pre[0], new_cmd[1] - pre[1])
    return new_cmd


def estimate_jacobian(finder, cap, link, cmd):
    """Probe +-2 deg per axis (backlash-safe moves); return (J, base_spot, cmd)."""
    cmd = np.asarray(cmd, float)
    base_spot, _ = wait_spot(finder, cap, target=None, link=link, timeout=4.0, n=2)
    if base_spot is None:
        return None, None, cmd
    J = np.zeros((2, 2))
    for axis in (0, 1):
        step = 2.0
        first = step if cmd[axis] + step <= 135.0 else -step
        spot2, used = None, 0.0
        for sign in (first, -first):
            probe = cmd.copy()
            probe[axis] = np.clip(cmd[axis] + sign, 45.0, 135.0)
            new_cmd = goto_cmd(link, cmd, probe)
            used = float(new_cmd[axis] - cmd[axis])
            if abs(used) > 0.05:
                spot2, _ = wait_spot(finder, cap, target=None, link=link, timeout=3.0, n=2)
            goto_cmd(link, new_cmd, cmd)
            if spot2 is not None:
                break
            spot2 = None
        if spot2 is None:
            return None, None, cmd
        J[:, axis] = (spot2 - base_spot) / used
    return J, base_spot, cmd


def main():
    ap = argparse.ArgumentParser(description='把光斑依次定位到随机选取的 N 个纸面点')
    ap.add_argument('--port', default='COM6')
    ap.add_argument('--camera', type=int, default=1)
    ap.add_argument('--count', type=int, default=12)
    ap.add_argument('--seed', type=int, default=20261215,
                    help='仅 --random 时使用的随机种子')
    ap.add_argument('--random', action='store_true',
                    help='改为随机生成目标点（默认使用手工挑选的 12 个黑卡纸点）')
    ap.add_argument('--tol', type=float, default=2.0)
    ap.add_argument('--only', default='',
                    help='只跑指定序号的点，如 3,8,11（便于诊断）')
    ap.add_argument('--max-iter', type=int, default=36)
    ap.add_argument('--plane', default=None)
    ap.add_argument('--yaw-start', type=float, default=110.0)
    ap.add_argument('--pitch-start', type=float, default=128.0)
    args = ap.parse_args()

    targets = make_targets(args.count, args.seed, random=args.random)
    log(f'{"随机生成" if args.random else "手工挑选（黑卡纸上 3×4）"}，{args.count} 个目标点（mm）：')
    for i, p in enumerate(targets, 1):
        log(f'  T{i:<2d} ({p[0]:6.1f}, {p[1]:6.1f})')

    plane = Path(args.plane) if args.plane else latest()
    log(f'平面标定: {plane.name}')
    finder = SpotFinder(plane)
    cap = CameraStream(args.camera, finder.rect.size, template=image_in(plane / '原图.png'))
    time.sleep(0.1)
    link = Link(args.port)
    start = np.round(np.clip([args.yaw_start, args.pitch_start], 45.0, 135.0), 1)
    rows = []
    cmd = start.copy()
    spot = None
    try:
        link.stop()
        link.arm()
        end = time.monotonic() + 1.75
        while time.monotonic() < end:
            link.ping()
            time.sleep(0.3)
        pre0 = np.round(np.clip(start - BACKLASH, 45.0, 135.0), 1)
        link.move(pre0)
        wait_settle(link, 0, 0, extra=0.5)
        link.move(start)
        wait_settle(link, start[0] - pre0[0], start[1] - pre0[1], extra=0.3)
        cmd = start.copy()
        log(f'下云台转到 {cmd[0]:.1f}° / 俯仰 {cmd[1]:.1f}°，等待光斑出现...')
        spot, ext = wait_spot(finder, cap, target=None, link=link, timeout=4.0, n=2)
        if spot is None:
            log('起始画面没有光斑，扫描云台...')
            for i, (y, p) in enumerate(scan_positions(8.0, tuple(start))):
                cmd = goto_cmd(link, cmd, np.array([y, p]))
                hit, ext = wait_spot(finder, cap, target=None, link=link, timeout=2.5, n=2)
                if hit is not None:
                    spot = hit
                    log(f'扫描到光斑 ({spot[0]:.1f}, {spot[1]:.1f}) mm @ {cmd[0]:.1f}/{cmd[1]:.1f}')
                    break
        if spot is None:
            raise SystemExit('未找到光斑，退出。')
        log(f'起始光斑 ({spot[0]:.1f}, {spot[1]:.1f}) mm @ {cmd[0]:.1f}/{cmd[1]:.1f}')
        cmd = np.array(cmd, dtype=float)

        ok_count = 0
        t_all = time.monotonic()
        only = {int(x) for x in args.only.replace(' ', '').split(',') if x}
        for i, target in enumerate(targets, 1):
            if only and i not in only:
                continue
            log(f'--- T{i} 目标 ({target[0]:.1f}, {target[1]:.1f}) ---')
            t0 = time.monotonic()
            try:
                spot, cmd, err, iters = _goto(finder, cap, link, cmd, spot, target, args.tol,
                                              max_iter=args.max_iter)
            except RuntimeError as exc:
                log(f'T{i} 失败：{exc}')
                spot, ext = wait_spot(finder, cap, target=None, link=link, timeout=6.0, n=2)
                continue
            reached = err <= args.tol + 1e-6
            ok_count += int(reached)
            log(f'T{i} {"✓" if reached else "×"} 落点 ({spot[0]:.1f}, {spot[1]:.1f})  误差 {err:.2f} mm  '
                f'指令 {cmd[0]:.1f}/{cmd[1]:.1f}  迭代 {iters}  用时 {time.monotonic() - t0:.1f}s')
            rows.append((i, target[0], target[1], spot[0], spot[1], err,
                         1 if reached else 0, cmd[0], cmd[1], iters))
        total = time.monotonic() - t_all
        errs = [r[5] for r in rows]
        if errs:
            log(f'===== 汇总：{ok_count}/{len(targets)} 个点在 {args.tol:.1f} mm 内；'
                f'平均误差 {np.mean(errs):.2f} mm，最大 {np.max(errs):.2f} mm，总用时 {total:.1f} s =====')
        else:
            log(f'===== 没有完成任何目标点，总用时 {total:.1f} s =====')
        stamp = time.strftime('%H%M%S')
        out_csv = DEBUG_DIR / f'random_{stamp}.csv'
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        with out_csv.open('w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(['idx', 'target_x_mm', 'target_y_mm', 'spot_x_mm', 'spot_y_mm',
                        'error_mm', 'within_tol', 'yaw_deg', 'pitch_deg', 'iterations'])
            for r in rows:
                w.writerow([r[0], f'{r[1]:.2f}', f'{r[2]:.2f}', f'{r[3]:.2f}', f'{r[4]:.2f}',
                            f'{r[5]:.3f}', r[6], f'{r[7]:.1f}', f'{r[8]:.1f}', r[9]])
        log(f'结果已写入 {out_csv}')
        if spot is not None:
            ext_last = ext
            try:
                ext_last, _ = finder.capture(cap, after=time.monotonic(), on_wait=link.ping, timeout=2.0)
            except RuntimeError:
                pass
            finder.save_debug(ext_last, spot, target, 'random_last.png')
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


def _goto(finder, cap, link, cmd, spot, target, tol, max_iter=36):
    """Drive the spot to target; returns (spot, cmd, err, iters).

    The servo axes are strongly coupled and the local Jacobian changes across
    the paper, so J is refreshed by Broyden rank-1 updates after every actual
    move and re-probed by +-2 deg perturbations when progress stalls.
    """
    cmd = np.array(cmd, dtype=float)
    jac, base_spot, cmd = estimate_jacobian(finder, cap, link, cmd)
    if base_spot is not None:
        spot = base_spot
    gain = 0.5
    best_err = float(np.linalg.norm(target - spot))
    best_spot, best_cmd = spot.copy(), cmd.copy()
    stall = 0
    err = best_err
    iters = 0
    for iters in range(1, max_iter + 1):
        err_vec = target - spot
        err = float(np.linalg.norm(err_vec))
        if err < best_err - 1e-9:
            best_err, best_spot, best_cmd = err, spot.copy(), cmd.copy()
            stall = 0
        else:
            stall += 1
        if err <= tol:
            break
        if jac is None or not np.isfinite(jac).all() or abs(np.linalg.det(jac)) < 0.2:
            jac, base_spot, cmd = estimate_jacobian(finder, cap, link, cmd)
            if base_spot is None:
                log('    雅可比不可用且丢斑，结束该点')
                break
            spot = base_spot
            gain = 0.5
            stall = 0
            continue
        if stall >= 6:
            log('    连续无进展，重新探测局部雅可比...')
            new_jac, base_spot, cmd = estimate_jacobian(finder, cap, link, cmd)
            if base_spot is None:
                log('    探测时丢斑，结束该点')
                break
            spot = base_spot
            best_err = float(np.linalg.norm(target - spot))
            best_spot, best_cmd = spot.copy(), cmd.copy()
            stall = 0
            gain = 0.5
            if new_jac is not None and abs(np.linalg.det(new_jac)) > 0.2 and np.isfinite(new_jac).all():
                jac = new_jac
            continue
        dcmd = np.linalg.solve(jac, err_vec * gain)
        max_step = 2.0 if err > 12.0 else (0.8 if err > 4.0 else 0.4)
        n = float(np.max(np.abs(dcmd)))
        if n > max_step:
            dcmd *= max_step / n
        raw = dcmd.copy()
        dcmd = np.round(dcmd, 1)
        if not np.any(dcmd):
            # Too small to quantise: push the dominant *servo* axis by one step.
            k = int(np.argmax(np.abs(raw)))
            dcmd = np.array([0.0, 0.0])
            dcmd[k] = 0.1 * np.sign(raw[k])
        log(f'    it{iters}: 光斑 ({spot[0]:.1f},{spot[1]:.1f}) 误差 {err:.2f} '
            f'Δ指令 {dcmd[0]:+.1f}/{dcmd[1]:+.1f} 指令 {cmd[0]:.1f}/{cmd[1]:.1f} 内部 {raw[0]:+.2f}/{raw[1]:+.2f}')
        prev_cmd, prev_spot = cmd.copy(), spot.copy()
        target_cmd = np.round(np.clip(cmd + dcmd, 45.0, 135.0), 1)
        if np.max(np.abs(target_cmd - cmd)) < 1e-9:
            break
        cmd = goto_cmd(link, cmd, target_cmd)
        hit, _ = wait_spot(finder, cap, target=target, link=link, timeout=5.0, n=2)
        if hit is None:
            # step back to the last good pose and slow down
            cmd = goto_cmd(link, cmd, prev_cmd)
            back, _ = wait_spot(finder, cap, target=target, link=link, timeout=6.0, n=2)
            if back is None:
                break
            spot = back
            gain = max(0.2, gain * 0.6)
            continue
        # Broyden update with the actually executed command delta.  A move that
        # small enough to sit inside servo deadband/backlash can leave the spot
        # unmoved; feeding that zero response back would wrongly flatten J, and
        # a response far from the linear prediction means J is stale: re-probe
        # instead of trusting it.
        actual = cmd - prev_cmd
        ds = hit - prev_spot
        den = float(actual @ actual)
        if den > 0.09 and float(np.linalg.norm(ds)) > 0.25:   # ignore deadband moves
            pred = jac @ actual
            miss = float(np.linalg.norm(ds - pred))
            if miss < 6.0:
                jac = jac + np.outer(ds - pred, actual) / den
            elif miss < 80.0:                                 # ignore glitched detections
                jac = None
        spot = hit
    else:
        # Loop exhausted: if an earlier pose was better, go back there.
        if best_err < err - 0.05 and float(np.linalg.norm(best_cmd - cmd)) >= 0.05:
            cmd = goto_cmd(link, cmd, best_cmd)
            back, _ = wait_spot(finder, cap, target=target, link=link, timeout=5.0, n=2)
            if back is not None:
                spot = back
                err = float(np.linalg.norm(target - spot))
    return spot, cmd, err, iters


if __name__ == '__main__':
    main()
