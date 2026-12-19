"""Camera preview and optional two-axis control for a closed A4 test bench."""
import argparse
from collections import deque
import csv
from datetime import datetime
import json
from pathlib import Path
import time

import cv2 as cv
import numpy as np

from control import (DEADBAND, MAX_TIME, SETTLE, VERIFY, Mount, feasible, nominal_commands,
                     slew_time, valid_xy)
from positioning import Broyden, PositioningError, point_in_polygon
from vision import KINDS, Rectifier, annotate, find_paper, find_spot, image_out, saved_mode, suppress_halo
from control import SCALE
from fixed_board import load_reference, match


# One-shot locating: after a correction the WiFi stream can lag by more than
# the estimated video delay and still show the pre-move pose.  An unchanged
# spot inside this grace window is treated as a stale frame, not as an
# unresponsive servo (feeding it to Broyden taught the wrong Jacobian and
# triggered a needless extra correction).
STALE_MOVE_GRACE = 2.2


class Link:
    def __init__(self, name=None, *, transport=None):
        self.seq = 0
        if transport is not None:
            self.port = transport
            return
        if not name:
            raise ValueError('请选择串口。')
        import serial
        self.port = serial.Serial(name, 115200, timeout=0.09, write_timeout=0.3)
        try:
            time.sleep(2.1)  # Uno may reset when the serial port opens.
            self.port.reset_input_buffer()
        except BaseException:
            self.port.close()
            raise

    def request(self, message, expected):
        self.port.write((message+'\n').encode('ascii'))
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            answer = self.port.readline().decode('ascii', errors='replace').strip()
            if answer == expected:
                return
            if answer.startswith('ERR'):
                raise RuntimeError(answer)
        raise TimeoutError(f'Missing serial response: {expected}')

    def arm(self):
        self.request('ARM', 'READY')

    def move(self, command):
        if not feasible(command):
            raise ValueError('角度超限，指令未发送。')
        self.seq = (self.seq + 1) % 10000
        y, p = np.rint(np.asarray(command) * 10).astype(int)
        self.request(f'M {self.seq} {y} {p}', f'ACK {self.seq}')

    def ping(self):
        self.request('H', 'OK')

    def laser(self, on=None):
        """Switch the D6 laser (None toggles); the board only allows it armed."""
        message = 'L' if on is None else ('L 1' if on else 'L 0')
        self.port.write((message + '\n').encode('ascii'))
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            answer = self.port.readline().decode('ascii', errors='replace').strip()
            if answer in ('LASER 0', 'LASER 1'):
                return answer == 'LASER 1'
            if answer.startswith('ERR'):
                raise RuntimeError(answer)
        raise TimeoutError('Missing serial response: LASER 0/1')

    def brightness(self, level=None):
        """Query or set the D6 PWM laser brightness (1..255); returns the level."""
        if level is None:
            message = 'B'
        else:
            level = int(level)
            if not 1 <= level <= 255:
                raise ValueError('激光亮度需为 1~255。')
            message = f'B {level}'
        self.port.write((message + '\n').encode('ascii'))
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            answer = self.port.readline().decode('ascii', errors='replace').strip()
            if answer.startswith('BRIGHT '):
                return int(answer.split()[1])
            if answer.startswith('ERR'):
                raise RuntimeError(answer)
        raise TimeoutError('Missing serial response: BRIGHT <n>')

    def stop(self):
        self.request('S', 'STOP')


def camera(index, width, height):
    cam = cv.VideoCapture(index)
    if not cam.isOpened():
        cam.release()
        raise RuntimeError('Cannot open camera')
    for prop, value in ((cv.CAP_PROP_FRAME_WIDTH, width), (cv.CAP_PROP_FRAME_HEIGHT, height),
                        (cv.CAP_PROP_FPS, 30), (cv.CAP_PROP_BUFFERSIZE, 1)):
        cam.set(prop, value)
    return cam


class Trial:
    def __init__(self, kind, goal, command, closed, *, clock=time.monotonic, previous=None,
                 direct=False, tolerance=DEADBAND, accept=None, max_time=MAX_TIME, reach=28.0,
                 paper=None):
        if not valid_xy(goal, 5) or not feasible(command):
            raise ValueError('目标或指令超出可用范围。')
        self.kind, self.goal, self.closed = kind, goal, closed
        self.paper = (None if paper is None
                      else np.asarray(paper, float).reshape(-1, 2))
        self.tolerance = float(tolerance)
        self.reach = float(reach)
        self.accept = max(self.tolerance, float(self.tolerance if accept is None else accept))
        self.max_time = float(max_time)
        self.command = np.round(command, 1)
        self.clock = clock
        self.t0 = clock()
        # Firmware slews with an eased 50 deg/s profile. Include a settling interval.
        wait = 1.6 if previous is None else SETTLE + slew_time(self.command-previous)
        self.observe_after = self.t0 + wait
        self.trail = deque(maxlen=3)
        self.solver = (Broyden(direct=direct, tolerance=self.tolerance, accept=self.accept)
                       if closed else None)
        self.stable, self.misses, self.iterations = 0, 0, 0
        self.miss_since = None
        self.initial_error, self.final_error, self.spot = None, None, None
        self._stale_from = None
        self._stale_at = 0.0

    def update(self, now, spot, link, mount, feedforward):
        if now-self.t0 >= self.max_time:
            return 'timeout'
        if now < self.observe_after:
            return None
        if spot is None or not valid_xy(spot) or np.linalg.norm(self.goal-spot) > self.reach:
            # Wi-Fi camera frames arrive ~30/s: a handful of empty or ambiguous
            # frames is a blink, not a failure. Only a sustained absence (1.2 s)
            # aborts the trial.
            self.misses += 1
            if self.miss_since is None:
                self.miss_since = now
            self.stable = 0
            self.trail.clear()
            if now - self.miss_since >= 1.2:
                return 'spot_missing_or_ambiguous'
            return None
        self.misses = 0
        self.miss_since = None
        self.trail.append(np.array(spot, dtype=float))
        if len(self.trail) < 3:
            return None
        self.spot = np.median(self.trail, axis=0)
        if self._stale_from is not None and self.solver is not None and self.solver.direct:
            # Direct locating only: skip frames that still look exactly like
            # the pre-correction pose while the stream catches up.
            if (np.linalg.norm(self.spot - self._stale_from) <= 0.30
                    and now - self._stale_at < STALE_MOVE_GRACE):
                self.trail.clear()
                return None
            self._stale_from = None
        self.final_error = float(np.linalg.norm(self.goal - self.spot))
        if self.initial_error is None:
            self.initial_error = self.final_error
        if not self.closed:
            self.stable += 1
            return 'open_measured' if self.stable >= VERIFY else None
        quiet = np.max(np.linalg.norm(np.asarray(self.trail)-self.spot, axis=1)) <= .8
        # In one-shot (direct) mode the acceptance deadband is the full
        # tolerance (2 mm): once the beam sits inside it, hold still. Chasing
        # the last millimetre with further moves is what made the gimbal bounce.
        band = self.accept if (self.solver is not None and self.solver.direct) else self.tolerance
        if self.final_error <= band:
            if np.linalg.norm(self.goal - spot) > band:
                self.stable = 0
                return None
            self.stable += 1
            return 'settled' if self.stable >= VERIFY and quiet else None
        if not quiet:
            self.stable = 0
            return None
        # Actuator quantisation may leave a residual slightly above the strict
        # tolerance even when the nearest reachable pulse was chosen. Hold the
        # best pose and accept it only after it stays quiet inside `accept`.
        floor = (self.solver is not None and self.solver.direct
                 and self.final_error <= self.accept)
        if floor and self.solver.stalls >= 3:
            self.stable += 1
            return 'settled' if self.stable >= VERIFY else None
        if self.iterations >= 12:
            if floor:
                self.stable += 1
                return 'settled' if self.stable >= VERIFY else None
            return 'step_limit_or_quantization'
        try:
            inside = (self.paper is not None
                      and point_in_polygon(self.spot, self.paper))
            updated = self.solver.step(mount, feedforward, self.goal, self.spot,
                                       self.command, inside=inside)
        except PositioningError as exc:
            if str(exc) == 'no_progress' and self.solver.direct and (
                    self.final_error <= self.accept or self.solver.best <= self.accept):
                if self.final_error <= self.accept:
                    self.stable += 1
                    return 'settled' if self.stable >= VERIFY else None
                return None
            return str(exc)
        if np.array_equal(updated, self.command):
            if floor:
                self.stable += 1
                return 'settled' if self.stable >= VERIFY else None
            return 'step_limit_or_quantization'
        if hasattr(link, 'correct_move'):
            link.correct_move(updated)
        else:
            link.move(updated)
        travel = slew_time(updated - self.command)
        self.command = updated
        self.stable = 0
        self.iterations += 1
        self._stale_from = self.spot.copy()
        self._stale_at = self.clock()
        self.observe_after = self.clock() + travel + SETTLE
        self.trail.clear()
        return None


def write_log(path, trial, result):
    path = Path(path)
    is_new = not path.exists() or not path.stat().st_size
    rounded = lambda x: '' if x is None else round(float(x), 3)
    with path.open('a', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        if is_new:
            writer.writerow(('time','mode','kind','target_x_mm','target_y_mm','spot_x_mm','spot_y_mm',
                             't_s','initial_error_mm','final_error_mm','iterations','status'))
        spot = [None, None] if trial.spot is None else trial.spot
        writer.writerow((datetime.now().isoformat(timespec='seconds'), 'closed' if trial.closed else 'open',
                         trial.kind, *map(rounded, trial.goal), *map(rounded, spot),
                         rounded(time.monotonic()-trial.t0), rounded(trial.initial_error),
                         rounded(trial.final_error), trial.iterations, result))


def run(args):
    if args.capture:
        Path(args.capture).mkdir(exist_ok=True, parents=True)
        stream = camera(args.camera, 1280, 720)
        try:
            while True:
                ok, frame = stream.read()
                if not ok:
                    raise RuntimeError('Camera frame missing')
                window = 'Calibration capture: C saves, Esc quits'
                cv.imshow(window, frame)
                key = cv.waitKey(1) & 255
                if key == 27 or cv.getWindowProperty(window, cv.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord('c'):
                    path = Path(args.capture) / f'{time.time_ns()}.png'
                    image_out(path, frame)
                    print(path)
        finally:
            stream.release()
            cv.destroyAllWindows()
        return

    if not args.intrinsic or not args.perspective:
        raise ValueError('Specify --intrinsic and --perspective, or use --capture')
    if args.jog and not args.port:
        raise ValueError('--jog requires --port')
    rectifier = Rectifier(args.intrinsic, args.perspective)
    paper_mode = saved_mode(args.perspective)
    reference = []
    if getattr(args, 'fixed', False):
        _, reference = load_reference(Path(args.perspective).parent)
        if not 1 <= len(reference) <= 10 or args.jog:
            raise ValueError('Fixed mode needs 1-10 saved shapes, without --jog')
    selected = None
    with open(args.mount, encoding='utf-8-sig') as file:
        mount = Mount(**json.load(file))
    fit = np.load(args.fit) if args.fit else None
    stream = camera(args.camera, *rectifier.size)
    link, background, trial = None, None, None
    armed, jog = False, np.array([90., 90.])
    last_ping = 0.0
    window = 'A4 vision / servo bench'
    status = 'Preview only' if not args.port else 'B: background   A: arm   S: stop   Esc: quit'
    try:
        if args.port:
            link = Link(args.port)
        while True:
            ok, source = stream.read()
            if not ok:
                raise RuntimeError('Camera frame missing')
            now = time.monotonic()
            frame = rectifier(source)
            spot = find_spot(frame, background, trial.goal if trial else None) if background is not None else None
            clean = suppress_halo(frame, background, spot)
            hits, _ = find_paper(clean, preview_mode=paper_mode, confirmations=rectifier.confirmations)
            numbered = match(reference, hits) if reference else {}
            if armed and now-last_ping >= 0.35:
                link.ping()
                last_ping = now
            if trial:
                result = trial.update(now, spot, link, mount, fit)
                if result:
                    write_log(args.log, trial, result)
                    status = result if trial.final_error is None else f'{result}, {trial.final_error:.2f} mm'
                    print(status)
                    trial = None
                    link.stop()
                    armed = False
            display = annotate(clean, [] if reference else hits, trial.goal if trial else None, spot)
            if reference:
                for num, hit in numbered.items():
                    color = (30,235,255) if selected == num else (255,245,215)
                    cv.drawContours(display, [hit.contour], -1, color, 2, cv.LINE_AA)
                    x, y = np.rint(hit.center * SCALE).astype(int)
                    cv.putText(display, str(num), (x-9,y+6), cv.FONT_HERSHEY_SIMPLEX, .62, color, 2, cv.LINE_AA)
                if not armed and not trial:
                    status = f'{len(numbered)}/{len(reference)} visible | 1-9, 0=10 | selected: {selected or "-"}'
            cv.rectangle(display, (0,0), (display.shape[1],29), (22,25,25), -1)
            cv.putText(display, status, (8,21), cv.FONT_HERSHEY_SIMPLEX, 0.55, (225,240,240), 1, cv.LINE_AA)
            cv.imshow(window, display)
            key = cv.waitKey(1) & 255
            if key == 27 or cv.getWindowProperty(window, cv.WND_PROP_VISIBLE) < 1:
                if trial:
                    write_log(args.log, trial, 'user_stop')
                    trial = None
                break
            if key == ord('b') and not armed:
                background = frame.copy()
                status = 'Background captured'
            if reference and not trial and ord('0') <= key <= ord('9'):
                n = key-ord('0') or 10
                selected = n if n in numbered else None
                status = f'Selected {selected}. Enter to confirm' if selected else 'Shape missing'
                continue
            if key == ord('a') and link and not armed:
                link.arm()
                armed = True
                status = 'Armed: IJKL jog, M mark' if args.jog else 'Armed: 1 circle / 2 triangle / 3 square / 4 star'
                if reference:
                    status = 'Armed: select 1-9 or 0=10, Enter to confirm, S to stop'
            if key == ord('s') and armed:
                if trial:
                    write_log(args.log, trial, 'user_stop')
                    trial = None
                link.stop()
                armed, status = False, 'Stopped'
                selected = None
            if armed and args.jog and key in map(ord, 'ijkl'):
                offsets = {'j': [-.3,0], 'l': [.3,0], 'i': [0,.3], 'k': [0,-.3]}
                jog = np.round(np.clip(jog + offsets[chr(key)], 45, 135), 1)
                link.move(jog)
                status = f'Jog  yaw {jog[0]:.1f}  pitch {jog[1]:.1f}'
            if armed and args.jog and key == ord('m') and background is not None:
                expected = np.array([args.mark_x, args.mark_y])
                measured = find_spot(frame, background, expected, radius=10)
                if measured is None or np.linalg.norm(measured-expected) > 2:
                    status = 'Mark rejected: need one spot within 2 mm'
                else:
                    path = Path(args.jog)
                    empty = not path.exists() or not path.stat().st_size
                    with path.open('a', newline='', encoding='utf-8') as file:
                        writer = csv.writer(file)
                        if empty:
                            writer.writerow(('x_mm','y_mm','yaw_deg','pitch_deg'))
                        writer.writerow((*np.round(measured, 3), *jog))
                    status = f'Saved field sample at {measured[0]:.1f}, {measured[1]:.1f} mm'
            action = key in (10,13) if reference else ord('1') <= key <= ord('4')
            if armed and not args.jog and trial is None and action:
                if reference:
                    if selected not in numbered or len(numbered) != len(reference):
                        status = 'Verify all numbered shapes, then select one'
                        continue
                    item = numbered[selected]
                    kind = f'{item.kind}#{selected}'
                    targets = [item] if valid_xy(item.center,5) else []
                else:
                    kind = KINDS[key-ord('1')]
                    targets = [item for item in hits if item.kind == kind and valid_xy(item.center, 5)]
                if len(targets) != 1 or background is None:
                    status = 'Need one target of this shape and a clean background (B before A)'
                    continue
                goal = targets[0].center.copy()
                command = nominal_commands(mount, goal, fit)
                if not feasible(command):
                    status = 'Target outside calibrated command range'
                    continue
                trial = Trial(kind, goal, command, not args.open_loop)
                selected = None
                link.move(trial.command)
                status = f'Observing {kind}  {goal[0]:.1f}, {goal[1]:.1f} mm'
    except Exception:
        if trial:
            write_log(args.log, trial, 'runtime_error')
        raise
    finally:
        if link:
            try:
                link.stop()
            except Exception:
                pass  # Firmware watchdog stops changing commands if communication is lost.
            link.port.close()
        stream.release()
        cv.destroyAllWindows()


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--capture')
    parser.add_argument('--intrinsic')
    parser.add_argument('--perspective')
    parser.add_argument('--mount', default='mount.json')
    parser.add_argument('--fit')
    parser.add_argument('--port')
    parser.add_argument('--open-loop', action='store_true')
    parser.add_argument('--fixed', action='store_true', help='Match numbered shapes to the saved A4 photo')
    parser.add_argument('--log', default='field_runs.csv')
    parser.add_argument('--jog', help='Field-fit output CSV')
    parser.add_argument('--mark-x', type=float, default=148.5)
    parser.add_argument('--mark-y', type=float, default=105)
    args = parser.parse_args()
    if args.jog and not valid_xy((args.mark_x,args.mark_y), 5):
        parser.error('Jog mark must be in the working area')
    run(args)


if __name__ == '__main__':
    cli()
