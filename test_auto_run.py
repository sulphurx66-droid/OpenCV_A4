"""Offline end-to-end check of the headless bat pipeline (no camera/serial)."""
import contextlib
import io
import shutil
import sys
import tempfile
import threading
import time
import types
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

import auto_run
from app import Link
from control import SCALE, slew_time
from auto_calibration import select_marks
from auto_run import Runner
from fixed_board import ROOT, match, load_reference
from fixed_replay import VirtualPort
from simulate import predicted_actual
from stage3_core import Field, render_test_signal
from vision import (BOARD, BOARD_CORNERS, Rectifier, find_paper, image_in,
                    saved_mode, suppress_halo)


class FakeRunner(Runner):
    def __init__(self, args, data):
        super().__init__(args)
        self.data = data
        self.bg = None

    def open_camera(self):
        class FakeCap:
            def grab(self):
                return True
            def release(self):
                return None
        self.cap = FakeCap()

    def connect(self):
        self.link = Link(transport=VirtualPort())
        self.armed = False

    def approach(self, dest, settle=0.0, blank=False):
        """Ideal bench: no gear backlash, so a single command is enough."""
        dest = auto_run.quantize_command(dest)
        travel = slew_time(dest - self.command)
        self.link.move(dest)
        self.command = dest
        self.last_ping = time.monotonic()
        self.moved_at = self.last_ping
        self.freeze_until = self.moved_at + settle + travel

    def read_raw(self):
        return np.full((720, 1280, 3), 80, np.uint8)

    def plane_aligned(self, raw):
        return True

    def read_frame(self):
        bus = self.link.port
        cmd = bus.commands[-1] if bus.commands else self.command
        point = predicted_actual(cmd, np.zeros(2))
        return render_test_signal(self.bg, point)

    def capture_background(self):
        from stage3_core import Field
        self.bg = self.ref_img.copy()
        clean = suppress_halo(self.bg, self.bg, None)
        hits, _ = find_paper(clean, preview_mode=self.mode,
                             confirmations=getattr(self.rect, 'confirmations', ()))
        matched = match(self.ref, hits)
        if len(matched) != len(self.ref):
            raise ValueError('纸片编号不完整，无法选择标定点。')
        marks, backups = select_marks(self.bg, list(matched.values()), None,
                                      alternatives=True)
        self.field = Field(self.plane, None, self.data)
        self.field.new()
        self.field.set_plan(marks)
        self.backups = backups


class EndToEndTest(unittest.TestCase):
    def test_calibration_and_locate_all(self):
        args = SimpleNamespace(port='COM6', camera=1, yes=True, skip_locate=False,
                               reuse_plane=True)
        with tempfile.TemporaryDirectory() as tmp:
            runner = FakeRunner(args, Path(tmp))
            runner.run()
            self.assertEqual(len(runner.field.rows), 12)
            self.assertIsNotNone(runner.field.fit)
            rows = (runner.field.path / '定位结果.csv').read_text(encoding='utf-8-sig')
            lines = [l for l in rows.splitlines() if l.strip()]
            self.assertEqual(len(lines), 1 + len(runner.ref))
            self.assertGreaterEqual(rows.count('settled'), 8)
            self.assertIn('定位结果.csv', '\n'.join(str(p) for p in Path(tmp).rglob('*')))


class CornerPlaneTest(unittest.TestCase):
    """Every run can pick fresh A4 corners; save files match studio format."""

    def test_fresh_corner_plane_is_reusable(self):
        source = ROOT / '平面标定记录' / '20261215_214833_528220'
        if not (source / '原图.png').exists():
            self.skipTest('缺少历史平面标定记录')
        args = SimpleNamespace(port='COM6', camera=1, yes=True, skip_locate=True,
                               reuse_plane=True)
        raw = image_in(source / '原图.png')
        with np.load(source / 'table.npz', allow_pickle=True) as table:
            clicks = np.float32(table['clicks'])
            old_source = str(table['source'])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / '平面标定记录'
            shutil.copytree(source, root / source.name)
            runner = Runner(args)
            runner.record_root = root
            runner.plane = root / source.name
            runner.ref_img, runner.ref = load_reference(runner.plane)
            runner.rect = Rectifier(runner.plane / 'intrinsic.npz',
                                    runner.plane / 'table.npz')
            runner.mode = saved_mode(runner.plane / 'table.npz')
            bare = Rectifier(runner.plane / 'intrinsic.npz')
            und = bare.undistort(raw)
            H = runner.a4_homography(clicks)
            board = cv.warpPerspective(und, H, BOARD)
            hits, mask = runner._detect_on_board(board, runner.mode)
            out = runner.save_a4_plane(raw, und, clicks, H, runner.mode,
                                       hits, mask, board, name='20261215_235959_000001')
            self.assertEqual(runner.plane, out)
            self.assertTrue(runner.plane_aligned(raw))
            self.assertEqual(len(runner.ref), len(hits))
            for name in ('intrinsic.npz', 'table.npz', '原图.png', '校正画面.png',
                         '识别模式.txt', '纸片坐标.csv', '识别预览.png'):
                self.assertTrue((out / name).exists(), name)
            with np.load(out / 'table.npz', allow_pickle=True) as table:
                self.assertEqual(table['clicks'].shape, (4, 2))
                np.testing.assert_allclose(table['clicks'], clicks)
                self.assertEqual(tuple(int(v) for v in table['size']), (1280, 720))
                self.assertEqual(int(table['turns']), 0)
                self.assertEqual(str(table['source']), old_source)
            # Bad click orders are rejected before saving.
            with self.assertRaises(ValueError):
                runner.a4_homography(clicks[::-1])


class RebindTest(unittest.TestCase):
    """Moved camera: keep intrinsic, re-fit the A4 homography from the shapes."""

    def test_rebind_after_camera_moved(self):
        source = ROOT / '平面标定记录' / '20261215_214833_528220'
        if not (source / '原图.png').exists():
            self.skipTest('缺少历史平面标定记录')
        args = SimpleNamespace(port='COM6', camera=1, yes=True, skip_locate=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / '平面标定记录'
            shutil.copytree(source, root / source.name)
            runner = Runner(args)
            runner.record_root = root
            runner.plane = root / source.name
            runner.ref_img, runner.ref = load_reference(runner.plane)
            runner.rect = Rectifier(runner.plane / 'intrinsic.npz',
                                    runner.plane / 'table.npz')
            runner.mode = saved_mode(runner.plane / 'table.npz')
            raw = image_in(source / '原图.png')
            # Simulate a moved phone: closer view of the same sheet, rotated,
            # background replaced by flat gray so nothing else looks like paper.
            h, w = raw.shape[:2]
            und = Rectifier(source / 'intrinsic.npz').undistort(raw)
            H = np.load(source / 'table.npz')['H']
            corners = cv.perspectiveTransform(np.float32([BOARD_CORNERS]),
                                              np.linalg.inv(H))[0]
            x0, y0 = np.floor(corners.min(0)).astype(int) - 15
            x1, y1 = np.ceil(corners.max(0)).astype(int) + 15
            fill = tuple(int(v) for v in raw.reshape(-1, 3).mean(0))
            paper = und.copy()
            mask = np.zeros(und.shape[:2], np.uint8)
            cv.fillPoly(mask, [np.round(corners).astype(np.int32)], 255)
            paper[mask == 0] = fill
            crop = paper[max(0, y0):y1, max(0, x0):x1]
            ch, cw = crop.shape[:2]
            s = min(1150 / cw, 630 / ch)
            nw, nh = int(cw * s), int(ch * s)
            canvas = np.empty((720, 1280, 3), np.uint8)
            canvas[:] = fill
            ox, oy = (1280 - nw) // 2, (720 - nh) // 2
            canvas[oy:oy + nh, ox:ox + nw] = cv.resize(crop, (nw, nh),
                                                       interpolation=cv.INTER_AREA)
            moved = cv.warpAffine(canvas, cv.getRotationMatrix2D((640, 360), 3.0, 1.0),
                                  (1280, 720), flags=cv.INTER_LINEAR, borderValue=fill)
            self.assertFalse(runner.plane_aligned(moved))
            runner.rebind(moved)
            self.assertNotEqual(runner.plane, root / source.name)
            self.assertTrue(runner.plane.name.endswith('_auto'))
            self.assertTrue(runner.plane_aligned(moved))
            self.assertEqual(len(runner.ref), 10)
            with np.load(runner.plane / 'table.npz') as table:
                self.assertEqual(table['clicks'].shape, (4, 2))
                self.assertEqual(tuple(int(v) for v in table['size']), (1280, 720))
                self.assertEqual(int(table['turns']), 0)
                self.assertEqual(str(table['source']), source.name)
            self.assertEqual((runner.plane / 'intrinsic.npz').read_bytes(),
                             (source / 'intrinsic.npz').read_bytes())


class LaserKeyTest(unittest.TestCase):
    """The PC L key toggles D6 during the headless run; stop turns it off."""

    def test_poll_keys_and_close(self):
        args = SimpleNamespace(port='COM6', camera=1, yes=True, skip_locate=True,
                               reuse_plane=True)
        with tempfile.TemporaryDirectory() as tmp:
            runner = FakeRunner(args, Path(tmp))
            bus = VirtualPort()
            runner.link = Link(transport=bus)
            runner.link.arm()
            runner.armed = True
            runner.laser_on = False
            queue = deque()

            def fake_kbhit():
                return bool(queue)

            def fake_getwch():
                return queue.popleft()

            fake = types.ModuleType('msvcrt')
            fake.kbhit = fake_kbhit
            fake.getwch = fake_getwch
            with patch.dict(sys.modules, {'msvcrt': fake}), \
                 patch.object(auto_run, 'log'):
                queue.extend('l')
                runner.poll_keys()
                self.assertTrue(runner.laser_on and bus.laser)
                queue.extend('x')
                runner.poll_keys()
                self.assertTrue(runner.laser_on and bus.laser)
                queue.extend('L')
                runner.poll_keys()
                self.assertFalse(runner.laser_on or bus.laser)
                runner.armed = False
                queue.extend('l')
                runner.poll_keys()
                self.assertFalse(bus.laser)
                runner.armed = True
                queue.clear()
                queue.extend('l')
                runner.poll_keys()
                self.assertTrue(runner.laser_on and bus.laser)
                runner.close()
            self.assertFalse(bus.laser or bus.armed)
            self.assertIsNone(runner.link)

    def test_blank_move_relights_only_after_servo_settles(self):
        """A correction keeps the beam dark until the horn reaches the new pose.

        Relighting as soon as the final move was queued made the spot sweep in
        from the backlash dip ~25 mm below the target, which looked like the
        beam bouncing on every fine trim.
        """
        args = SimpleNamespace(port='COM6', camera=1, yes=True, skip_locate=True,
                               reuse_plane=True)
        with tempfile.TemporaryDirectory() as tmp:
            runner = FakeRunner(args, Path(tmp))
            bus = VirtualPort()
            runner.link = Link(transport=bus)
            runner.link.arm()
            runner.armed = True
            runner.command = np.array([90., 90.])
            runner.set_laser(True, quiet=True)
            with patch.object(runner, 'sleep'):
                Runner.approach(runner, np.array([90., 94.]), blank=True)
            self.assertFalse(runner.laser_on or bus.laser)   # still dark in transit
            self.assertIsNotNone(runner._laser_resume_at)
            runner.keepalive(keys=False)
            self.assertFalse(runner.laser_on or bus.laser)   # not due yet
            runner._laser_resume_at = time.monotonic() - 1e-4
            runner.keepalive(keys=False)
            self.assertTrue(runner.laser_on and bus.laser)
            self.assertIsNotNone(runner.shown_at)

    def test_background_prompt_handles_L_without_echo(self):
        args = SimpleNamespace(port='COM6', camera=1, yes=False, skip_locate=True,
                               reuse_plane=True)
        with tempfile.TemporaryDirectory() as tmp:
            runner = FakeRunner(args, Path(tmp))
            bus = VirtualPort()
            runner.link = Link(transport=bus)
            runner.link.arm()
            runner.armed = True
            runner.laser_on = False
            queue = deque()
            lock = threading.Lock()

            def fake_kbhit():
                with lock:
                    return bool(queue)

            def fake_getwch():
                with lock:
                    return queue.popleft()

            fake = types.ModuleType('msvcrt')
            fake.kbhit = fake_kbhit
            fake.getwch = fake_getwch
            out = io.StringIO()
            done = threading.Event()
            with patch.dict(sys.modules, {'msvcrt': fake}), \
                 patch.object(auto_run, 'log'), contextlib.redirect_stdout(out):
                worker = threading.Thread(target=lambda: (runner.confirm_background(),
                                                          done.set()))
                worker.start()
                for _ in range(100):
                    if '按回车采集无光背景' in out.getvalue():
                        break
                    time.sleep(.01)

                def push(key):
                    with lock:
                        queue.append(key)

                push('l')
                time.sleep(.08)
                self.assertTrue(runner.laser_on and bus.laser)
                push('\r')
                time.sleep(.08)
                self.assertFalse(done.is_set())      # refused while beam is on
                self.assertTrue(bus.laser)
                push('x')                            # swallowed, never echoed
                time.sleep(.05)
                self.assertTrue(runner.laser_on)
                push('l')
                time.sleep(.08)
                self.assertFalse(runner.laser_on or bus.laser)
                push('\r')
                worker.join(1.0)
                self.assertTrue(done.is_set())
                self.assertNotIn('x', out.getvalue().split('\n')[-1])
            self.assertFalse(bus.laser)


class ScanTest(unittest.TestCase):
    def test_try_pose_waits_for_servo_settle(self):
        class Fake:
            field = SimpleNamespace(mount=object())

            def __init__(self):
                self.freeze_until = time.monotonic() + 0.15
                self.delays = []

            def sleep(self, delay):
                self.delays.append(delay)
                time.sleep(delay)

            def read_frame(self):
                return None

            def keepalive(self):
                pass

            def detect(self, *args, **kwargs):
                return None, True, {}

        fake = Fake()
        t0 = time.monotonic()
        spot = Runner.try_pose(fake, timeout=0.1)
        self.assertIsNone(spot)
        self.assertTrue(fake.delays and fake.delays[0] > 0.05)
        self.assertGreaterEqual(time.monotonic() - t0, 0.1)


class StaleFrameTest(unittest.TestCase):
    def test_observe_after_move_waits_for_fresh_video(self):
        old = np.array([50., 50.])
        new = np.array([54., 50.])
        frames = [old] * 5 + [new] * 3

        class Fake:
            def __init__(self):
                self.freeze_until = time.monotonic()
                self.i = 0

            def sleep(self, delay):
                pass

            def read_frame(self):
                return None

            def keepalive(self):
                pass

            def detect(self, *args, **kwargs):
                p = frames[min(self.i, len(frames) - 1)]
                self.i += 1
                return p, True, {}

        fake = Fake()
        spot = Runner.observe_after_move(fake, deadline=time.monotonic() + 3,
                                         previous=old, expected=None)
        np.testing.assert_allclose(spot, new)
        self.assertEqual(fake.i, 8)

    def test_observe_after_move_waits_out_long_stream_lag(self):
        old = np.array([50., 50.])
        new = np.array([54., 50.])
        t0 = time.monotonic()

        class Fake:
            def __init__(self):
                self.freeze_until = t0
                self.moved_at = t0
                self.video_delay = 1.8
                self.keepalive_calls = 0

            def sleep(self, delay):
                pass

            def read_frame(self):
                return None

            def keepalive(self):
                self.keepalive_calls += 1

            def detect(self, *args, **kwargs):
                return (old if time.monotonic() - t0 < 1.4 else new), True, {}

        fake = Fake()
        spot = Runner.observe_after_move(fake, deadline=time.monotonic() + 4,
                                         previous=old, expected=None)
        # The stale pre-move frame must never be returned as the new pose.
        np.testing.assert_allclose(spot, new)
        self.assertLess(fake.video_delay, 1.8)

    def test_try_pose_rejects_same_spot_from_stale_pose(self):
        spot = np.array([120., 90.])
        t0 = time.monotonic()

        class Fake:
            field = SimpleNamespace(mount=object())

            def __init__(self):
                self.freeze_until = t0
                self.moved_at = t0
                self.video_delay = 0.35
                self.calls = 0

            def sleep(self, delay):
                pass

            def read_frame(self):
                return None

            def keepalive(self):
                pass

            def detect(self, *args, **kwargs):
                self.calls += 1
                return spot, True, {}

        fake = Fake()
        result = Runner.try_pose(fake, timeout=1.0)
        # A spot shown before the stream caught up with the command is not
        # trusted; the pose is accepted only after the learned delay.
        self.assertGreaterEqual(time.monotonic() - t0, 0.45)
        np.testing.assert_allclose(result, spot)

    def test_observe_ignores_single_noisy_frame(self):
        old = np.array([50., 50.])
        new = np.array([58., 50.])
        glitch = old + np.array([1.6, 0.3])
        frames = [old, glitch, old, old, new, new, new, new, new, new]
        t0 = time.monotonic()

        class Fake:
            def __init__(self):
                self.freeze_until = t0
                self.moved_at = t0
                self.video_delay = 1.2
                self.i = 0

            def sleep(self, delay):
                pass

            def read_frame(self):
                return None

            def keepalive(self):
                pass

            def detect(self, *args, **kwargs):
                time.sleep(0.04)
                p = frames[min(self.i, len(frames) - 1)]
                self.i += 1
                return p, True, {}

        fake = Fake()
        spot = Runner.observe_after_move(fake, deadline=time.monotonic() + 4,
                                         previous=old, expected=None)
        np.testing.assert_allclose(spot, new)
        # One glitchy frame must neither pass as the servo response nor let the
        # latency estimate drop as if fresh video had arrived.
        self.assertGreater(fake.video_delay, 0.9)
        self.assertGreaterEqual(fake.i, 7)

    def test_observe_tolerates_missing_frames_and_jitter(self):
        base = np.array([120., 90.])
        seq = [base, None, base + [.6, 0.], None, base + [.2, .1],
               None, base + [.3, 0.], None, base + [.1, .2]]
        t0 = time.monotonic()

        class Fake:
            def __init__(self):
                self.freeze_until = t0
                self.i = 0

            def sleep(self, delay):
                pass

            def read_frame(self):
                return None

            def keepalive(self):
                pass

            def detect(self, *args, **kwargs):
                p = seq[min(self.i, len(seq) - 1)]
                self.i += 1
                return p, True, {}

        fake = Fake()
        # Old code cleared its buffer on every None frame and demanded three
        # consecutive readings within 0.8 mm, so this shimmer never settled.
        spot = Runner.observe_after_move(fake, deadline=time.monotonic() + 3,
                                         previous=base, expected=.5)
        self.assertLessEqual(float(np.linalg.norm(spot - base)), .6)
        self.assertEqual(fake.i, 5)

    def test_stale_wait_timeout_reports_jitter(self):
        seq = [np.array([120., 90.]), np.array([125., 90.]), np.array([122.5, 90.])]
        t0 = time.monotonic()

        class Fake:
            field = None

            def __init__(self):
                self.freeze_until = t0
                self.i = 0

            def sleep(self, delay):
                pass

            def read_frame(self):
                return None

            def keepalive(self):
                pass

            def detect(self, *args, **kwargs):
                p = seq[self.i % 3]
                self.i += 1
                return p, True, {}

        fake = Fake()
        with self.assertRaises(ValueError) as caught:
            Runner.observe_after_move(fake, deadline=time.monotonic() + 0.12,
                                      previous=None, expected=None)
        self.assertIn('跳动', str(caught.exception))


class ClickLocateTest(unittest.TestCase):
    """With the live preview open, a mouse click picks which paper to locate."""

    class ClickRunner(FakeRunner):
        def __init__(self, args, data, script):
            super().__init__(args, data)
            self.show = True
            self.script = list(script)

        def _preview_poll(self):
            # Feed scripted mouse clicks / keys instead of reading a GUI window.
            if not self.script:
                self._preview_closed = True
                return
            item = self.script.pop(0)
            if item == 'close':
                self._preview_closed = True
            elif item == 'auto':
                self._preview_keys.append('auto')
            else:
                self._preview_clicks.append(tuple(item))

    def test_click_selects_one_shape(self):
        args = SimpleNamespace(port='COM6', camera=1, yes=True, skip_locate=False,
                               reuse_plane=True, show=True, auto_locate=False)
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.ClickRunner(args, Path(tmp), [])
            self.assertEqual(len(runner.ref), 10)
            # Nearest-shape snap: exact centre, nearby and far clicks.
            c5 = runner.ref[4].center
            self.assertEqual(runner.nearest_shape(float(c5[0]), float(c5[1]))[0], 5)
            self.assertEqual(runner.nearest_shape(float(c5[0]) + 6.0, float(c5[1]) - 4.0)[0], 5)
            self.assertIsNone(runner.nearest_shape(-50.0, -50.0))
            picked = runner.ref[2]           # 3rd shape (star in the reference)
            runner.script[:] = [(float(picked.center[0]), float(picked.center[1])), 'close']
            with contextlib.redirect_stdout(io.StringIO()) as out:
                runner.run()
            text = out.getvalue()
            self.assertIn('鼠标点选 03 号', text)
            self.assertIn('请在实时画面中用鼠标点击要定位的纸片', text)
            rows = (runner.field.path / '定位结果.csv').read_text(encoding='utf-8-sig')
            lines = [l for l in rows.splitlines() if l.strip()]
            self.assertEqual(len(lines), 2)   # header + the single clicked paper
            self.assertTrue(lines[1].startswith('3,'), lines[1])
            self.assertEqual(len(runner.field.rows), 12)

    def test_live_shapes_follow_current_frame(self):
        """Overlays are re-detected live, not frozen from the saved photo."""
        args = SimpleNamespace(port='COM6', camera=1, yes=True, skip_locate=True,
                               reuse_plane=True, show=True, auto_locate=False)
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.ClickRunner(args, Path(tmp), [])
            frame = runner.ref_img.copy()
            self.assertTrue(runner.refresh_live_shapes(frame, force=True))
            self.assertEqual(len(runner.paper_items()), 10)
            self.assertFalse(runner.refresh_live_shapes(frame))  # throttled
            gone = runner.ref[2]
            contour = np.asarray(gone.contour, np.int32).reshape(-1, 1, 2)
            cv.drawContours(frame, [contour], -1, (30, 30, 30), -1)
            self.assertTrue(runner.refresh_live_shapes(frame, force=True))
            self.assertEqual(len(runner.paper_items()), 9)
            self.assertEqual(len(runner.ref), 10)   # saved reference untouched
            # A raw camera-sized frame is not treated as the rectified board.
            self.assertFalse(runner.refresh_live_shapes(np.zeros((480, 640, 3), np.uint8), force=True))

    def test_laser_bloom_is_not_drawn_as_paper(self):
        """A wide pink beam bloom must not become a giant fake paper outline."""
        args = SimpleNamespace(port='COM6', camera=1, yes=True, skip_locate=True,
                               reuse_plane=True, show=True, auto_locate=False)
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.ClickRunner(args, Path(tmp), [])
            bg = runner.ref_img.copy()
            piece = next(r for r in runner.ref if r.kind == 'square')
            sx, sy = (float(v) for v in piece.center)
            cx, cy = sx * SCALE, sy * SCALE
            yy, xx = np.mgrid[0:bg.shape[0], 0:bg.shape[1]].astype(np.float32)
            glow = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 48 ** 2))
            frame = bg.astype(np.float32)
            frame[:, :, 2] = np.clip(frame[:, :, 2] + glow * 150, 0, 255)
            frame[:, :, 1] = np.clip(frame[:, :, 1] + glow * 35, 0, 255)
            frame[:, :, 0] = np.clip(frame[:, :, 0] + glow * 80, 0, 255)
            frame = np.rint(frame).astype(np.uint8)
            ref_areas = [r.area for r in runner.ref]
            # Without the beam position, size filtering alone drops the blob.
            runner.bg = None
            runner.live_hits = None
            runner.live_hits_at = 0.0
            runner.refresh_live_shapes(frame, force=True)
            self.assertEqual(len(runner.live_hits), 9)
            # With the beam known, the halo is suppressed and the piece under
            # it is still recognised as a normal-sized square.
            runner.bg = bg
            runner.preview_spot = np.array([sx, sy])
            runner.laser_on = True
            runner.live_hits = None
            runner.live_hits_at = 0.0
            runner.refresh_live_shapes(frame, force=True)
            self.assertEqual(len(runner.live_hits), 10)
            self.assertTrue(all(h.area <= 1.7 * max(ref_areas)
                                for h in runner.live_hits))
            target = min(runner.live_hits,
                         key=lambda h: np.linalg.norm(h.center - (sx, sy)))
            self.assertEqual(target.kind, 'square')
            self.assertLess(np.linalg.norm(target.center - (sx, sy)), 2.0)

    def test_auto_key_runs_remaining(self):
        args = SimpleNamespace(port='COM6', camera=1, yes=True, skip_locate=False,
                               reuse_plane=True, show=True, auto_locate=False)
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.ClickRunner(args, Path(tmp), [])
            picked = runner.ref[0]
            runner.script[:] = [(float(picked.center[0]), float(picked.center[1])),
                                'auto', 'close']
            with contextlib.redirect_stdout(io.StringIO()) as out:
                runner.run()
            text = out.getvalue()
            self.assertIn('鼠标点选 01 号', text)
            self.assertIn('收到 A：自动依次定位其余纸片', text)
            rows = (runner.field.path / '定位结果.csv').read_text(encoding='utf-8-sig')
            lines = [l for l in rows.splitlines() if l.strip()]
            self.assertEqual(len(lines), 1 + len(runner.ref))


    def test_manual_move_and_start_helpers(self):
        """WASD moves the gimbal 1 deg per tap; Start checks the current pose
        and manual mode commits a spot that rests on blank paper."""
        args = SimpleNamespace(port='COM6', camera=1, yes=True, skip_locate=True,
                               reuse_plane=True, show=True, auto_locate=False)
        with tempfile.TemporaryDirectory() as tmp:
            runner = FakeRunner(args, Path(tmp))
            bus = VirtualPort()
            runner.link = Link(transport=bus)
            runner.link.arm()
            runner.armed = True
            runner.set_laser(True, quiet=True)
            runner.command = np.array([90., 90.])
            # Bat convention: W = pitch up (-), S = down (+), A = yaw-, D = yaw+.
            self.assertTrue(runner.manual_move('W'))
            np.testing.assert_allclose(runner.command, [90., 89.])
            self.assertTrue(runner.manual_move('S'))
            self.assertTrue(runner.manual_move('D'))
            np.testing.assert_allclose(runner.command, [91., 90.])
            self.assertTrue(runner.manual_move('A'))
            np.testing.assert_allclose(runner.command, [90., 90.])
            runner.command = np.array([45., 135.])
            self.assertFalse(runner.manual_move('A'))   # already at lower limit
            self.assertTrue(runner.laser_on and bus.laser)  # beam stays visible

            # Blank patch of the reference layout, clear of every piece.
            blank = next(
                np.array([x, y], float)
                for y in range(30, 190, 10) for x in range(30, 270, 10)
                if runner.good_start(np.array([x, y], float)))
            runner.command = np.array([90., 90.])
            runner.try_pose = lambda *a, **k: blank.copy()
            self.assertIsNotNone(runner.check_current_spot())

            # Manual mode: an Enter with the spot on blank paper confirms it.
            state = {'n': 0}

            def fake_frame():
                state['n'] += 1
                if state['n'] == 2:
                    runner._manual_keys.append('ENTER')
                return np.zeros((BOARD[1], BOARD[0], 3), np.uint8)

            runner.read_frame = fake_frame
            runner.poll_keys = lambda: None
            runner._manual_hw_keys = lambda: set()
            with patch('auto_run.find_spot', return_value=blank):
                got = runner.manual_find_start()
            self.assertIsNotNone(got)
            np.testing.assert_allclose(got, blank)

            # C hands back to the automatic scan.
            runner.read_frame = lambda: (runner._manual_keys.append('C'),
                                         np.zeros((BOARD[1], BOARD[0], 3), np.uint8))[1]
            with patch('auto_run.find_spot', return_value=blank):
                self.assertIsNone(runner.manual_find_start())

    def test_nudge_skips_dip_on_rising_move_only(self):
        args = SimpleNamespace(port='COM6', camera=1, yes=True, skip_locate=True,
                               reuse_plane=True)
        with tempfile.TemporaryDirectory() as tmp:
            runner = object.__new__(Runner)
            runner.command = np.array([90., 90.])
            runner.link = Link(transport=VirtualPort())
            runner.link.arm()
            runner.armed = True
            runner.set_laser(True, quiet=True)
            runner._laser_resume_at = None
            runner.hidden_at = runner.shown_at = None
            runner.blank_serial = 0
            runner.last_ping = runner.moved_at = runner.freeze_until = 0.0
            runner.sleep = lambda s: None
            bus = runner.link.port
            # Upward-only trim: single command, no dip, beam stays on.
            before = len(bus.commands)
            Runner.nudge(runner, np.array([90., 90.3]))
            self.assertEqual(len(bus.commands), before + 1)
            np.testing.assert_allclose(runner.command, [90., 90.3])
            self.assertTrue(runner.laser_on and bus.laser)
            # A downward trim still takes the dipped approach and blanks the beam.
            Runner.nudge(runner, np.array([89., 90.3]))
            np.testing.assert_allclose(runner.command, [89., 90.3])
            self.assertEqual(len(bus.commands), before + 3)  # dip + final
            self.assertFalse(runner.laser_on)
            self.assertIsNotNone(runner._laser_resume_at)

    def test_locate_offsets_interpolate_and_cap(self):
        args = SimpleNamespace(port='COM6', camera=1, yes=True, skip_locate=True,
                               reuse_plane=True)
        with tempfile.TemporaryDirectory() as tmp:
            runner = FakeRunner(args, Path(tmp))
            np.testing.assert_allclose(runner.locate_offset([100., 100.]), [0., 0.])
            runner.remember_locate(np.array([100., 100.]), np.array([0.4, 1.0]))
            near = runner.locate_offset([110., 100.])
            self.assertAlmostEqual(float(near[0]), 0.28, places=3)
            self.assertAlmostEqual(float(near[1]), 0.70, places=3)
            far = runner.locate_offset([20., 20.])
            np.testing.assert_allclose(far, [0., 0.])
            # A large local residual is capped so it can never pre-bias far.
            runner.remember_locate(np.array([200., 100.]), np.array([9., 9.]))
            capped = runner.locate_offset([200., 100.])
            self.assertLessEqual(float(np.max(np.abs(capped))), 0.8001)

    def test_runner_brightness_setting_and_step(self):
        args = SimpleNamespace(port='COM6', camera=1, yes=True, skip_locate=True,
                               reuse_plane=True, laser_brightness=60)
        with tempfile.TemporaryDirectory() as tmp:
            runner = FakeRunner(args, Path(tmp))
            bus = VirtualPort()
            runner.link = Link(transport=bus)
            runner.link.arm()
            runner.armed = True
            self.assertEqual(runner.laser_brightness, 60)
            self.assertEqual(runner.apply_laser_brightness(), 60)
            self.assertEqual(bus.laser_level, auto_run.laser_pwm_level(60))
            runner.step_laser_brightness(-10)
            self.assertEqual(runner.laser_brightness, 50)
            self.assertEqual(bus.laser_level, auto_run.laser_pwm_level(50))
            runner.step_laser_brightness(-100)
            self.assertEqual(runner.laser_brightness, 1)
            self.assertEqual(bus.laser_level, auto_run.laser_pwm_level(1))
            # Squared perceptual curve: 100 % -> 255, 50 % -> 64, 10 % -> 6.
            self.assertEqual(auto_run.laser_pwm_level(100), 255)
            self.assertEqual(auto_run.laser_pwm_level(90), 207)
            self.assertEqual(auto_run.laser_pwm_level(50), 64)
            self.assertEqual(auto_run.laser_pwm_level(10), 6)

    def test_preview_minus_plus_keys_change_brightness(self):
        args = SimpleNamespace(port='COM6', camera=1, yes=True, skip_locate=True,
                               reuse_plane=True, laser_brightness=100, show=True,
                               auto_locate=False)
        with tempfile.TemporaryDirectory() as tmp:
            runner = FakeRunner(args, Path(tmp))
            bus = VirtualPort()
            runner.link = Link(transport=bus)
            runner.link.arm()
            runner.armed = True
            runner.apply_laser_brightness(100)
            runner.show = True
            runner.preview_failed = False
            runner._preview_base = np.zeros((631, 892, 3), np.uint8)
            keys = [ord('-'), ord('-'), ord('+'), ord('='), ord('q')]
            seq = iter(keys)
            with patch.object(cv, 'namedWindow'), patch.object(cv, 'setMouseCallback'), \
                 patch.object(cv, 'imshow'), patch.object(cv, 'destroyWindow'), \
                 patch.object(cv, 'getWindowProperty', return_value=1), \
                 patch.object(cv, 'waitKey', side_effect=lambda *_: next(seq)):
                runner.pump_preview(force=True)
                self.assertEqual((runner.laser_brightness, bus.laser_level), (90, 207))
                runner.pump_preview(force=True)
                self.assertEqual((runner.laser_brightness, bus.laser_level), (80, 163))
                runner.pump_preview(force=True)
                self.assertEqual((runner.laser_brightness, bus.laser_level), (90, 207))
                runner.pump_preview(force=True)
                self.assertEqual((runner.laser_brightness, bus.laser_level), (100, 255))
                runner.pump_preview(force=True)
                self.assertFalse(runner.show)


class FrameGrabberTest(unittest.TestCase):
    def test_drain_keeps_only_newest_frame(self):
        class BurstCap:
            def __init__(self):
                self.i = 0

            def read(self):
                self.i += 1
                if self.i <= 40:
                    img = np.full((4, 6, 3), self.i % 256, np.uint8)
                    return True, img
                time.sleep(0.005)
                return False, None

            def release(self):
                return None

        grab = auto_run.FrameGrabber(BurstCap())
        grab.start()
        try:
            deadline = time.monotonic() + 1.0
            while grab.latest()[1] < 40 and time.monotonic() < deadline:
                time.sleep(0.01)
            frame, seq, _ = grab.latest()
            self.assertGreaterEqual(seq, 40)
            self.assertEqual(int(frame[0, 0, 0]), seq % 256)
            # A late reader immediately receives the newest frame instead of
            # the oldest queued one: no latency build-up during servo waits.
            got, got_seq = grab.wait_newer(0, 0.2)
            self.assertGreaterEqual(got_seq, 40)
            self.assertIs(got, frame)
        finally:
            grab.stop()
            grab.join(timeout=1.0)


if __name__ == '__main__':
    unittest.main()
