"""Offline tests of the visual feedback path. No device is opened."""
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import netcam
from app import Link, Trial
from control import Mount, feasible, inverse_jacobian
from fixed_board import latest
from fixed_replay import VirtualPort
from positioning import Broyden, PositioningError, point_in_polygon
from spot_mount import MarkMismatch
from stage3_core import Field, simulated_samples


class Positioning(unittest.TestCase):
    def setUp(self):
        self.goal = np.array([150., 100.])
        self.mount = Mount()
        self.cmd = np.array([90., 90.])

    def test_coupled_quantized_secant(self):
        model = Broyden()
        p = self.goal - [13, 8]
        q = model.step(self.mount, None, self.goal, p, self.cmd)
        j = model.jac.copy()
        dq = q-self.cmd
        ds = .85 * (j @ dq)
        model.step(self.mount, None, self.goal, p+ds, q)
        self.assertEqual(model.updates, 1)
        np.testing.assert_allclose(model.jac @ dq, .5*(j @ dq + ds))
        self.assertIsNone(Trial('new', self.goal, q, True).solver.previous)

    def test_bounds_and_deadband(self):
        for distance, cap in [(2,0), (3,.4), (11,.8), (22,2.)]:
            for q in (self.cmd, np.array([45.,135.])):
                step = Broyden().step(self.mount,None,self.goal,self.goal+[distance,0],q)
                self.assertTrue(feasible(step))
                np.testing.assert_allclose(step*10, np.rint(step*10))
                self.assertLessEqual(np.max(np.abs(q-step)),cap+1e-8)

    def test_inconsistent_response_resets(self):
        model = Broyden()
        p = self.goal - [15,0]
        q = model.step(self.mount, None, self.goal, p, self.cmd)
        p = p - [8,0]
        model.step(self.mount, None, self.goal, p, q)
        self.assertEqual(model.event, 'reset')
        np.testing.assert_allclose(model.jac, np.linalg.inv(inverse_jacobian(self.mount,None,p)))

    def test_singular_stop(self):
        fit = np.zeros((3,2))
        fit[1,0] = -45.
        with self.assertRaisesRegex(PositioningError, 'invalid_jacobian'):
            Broyden().step(self.mount,fit,self.goal,self.goal+[6,0],self.cmd)

    def test_direct_one_step_then_trim(self):
        # One-shot mode: the very first correction jumps straight to the
        # predicted command (full gain, no small-step pacing), so there is no
        # visible back-and-forth bouncing before the deadband is reached.
        spot = self.goal - [34., 21.]
        q = self.cmd.copy()
        model = Broyden(direct=True)
        self.assertTrue(Trial('direct', self.goal, q, True, direct=True).solver.direct)
        self.assertFalse(Trial('legacy', self.goal, q, True).solver.direct)
        moves = []
        for _ in range(4):
            distance = np.linalg.norm(self.goal - spot)
            if distance <= 2:
                break
            new = model.step(self.mount, None, self.goal, spot, q)
            self.assertTrue(np.allclose(new / .1, np.rint(new / .1)))
            moves.append(float(np.max(np.abs(new - q))))
            spot = spot + np.linalg.inv(inverse_jacobian(self.mount, None, spot)) @ (new - q)
            q = new
        self.assertGreater(moves[0], 2.0)
        self.assertEqual(len(moves), 1)
        self.assertLessEqual(np.linalg.norm(self.goal - spot), 2.0)
        self.assertTrue(model.coarse_done)

    def test_direct_trim_inside_paper_steps_at_most_2mm(self):
        # Once the beam is inside the target paper piece, corrections must be
        # small inward nudges (<=2 mm predicted) so it creeps to the centre
        # instead of bouncing around or leaving the piece.
        polygon = np.array([[138., 88.], [162., 88.], [162., 112.], [138., 112.]])
        self.assertTrue(point_in_polygon(self.goal, polygon))
        self.assertFalse(point_in_polygon([130., 100.], polygon))
        spot = np.array([159., 100.])          # inside, 9 mm off centre
        q = self.cmd.copy()
        model = Broyden(direct=True)
        moves = []
        for _ in range(12):
            if np.linalg.norm(self.goal - spot) <= 2.0:
                break
            inside = point_in_polygon(spot, polygon)
            self.assertTrue(inside)
            new = model.step(self.mount, None, self.goal, spot, q, inside=inside)
            self.assertTrue(np.allclose(new / .1, np.rint(new / .1)))
            moved = np.linalg.inv(inverse_jacobian(self.mount, None, spot)) @ (new - q)
            moves.append(float(np.linalg.norm(moved)))
            spot = spot + moved
            q = new
            self.assertTrue(point_in_polygon(spot, polygon))
        self.assertTrue(moves and all(0 < m <= 2.0001 for m in moves), moves)
        self.assertGreaterEqual(len(moves), 2)   # several gentle trims, not a leap
        self.assertLessEqual(np.linalg.norm(self.goal - spot), 2.0)

    def test_direct_stale_unchanged_spot_is_ignored(self):
        # WiFi lag: frames right after a direct correction still show the old
        # pose.  They must not be fed to Broyden as an unresponsive move.
        t = 0.
        link = Link(transport=VirtualPort())
        link.arm()
        goal = np.array([150., 100.])
        cmd = np.array([90., 90.])
        trial = Trial('stale', goal, cmd, True, clock=lambda: t,
                      previous=cmd, direct=True)
        old = goal + np.array([10., 0.])
        for _ in range(30):
            t += .05
            trial.update(t, old, link, self.mount, None)
            if link.port.commands:
                break
        self.assertTrue(link.port.commands)
        moved_at = t
        moves = len(link.port.commands)
        # Held-over pre-move frames within the grace window are ignored.
        while t - moved_at < 1.8:
            t += .35
            self.assertIsNone(trial.update(t, old, link, self.mount, None))
        self.assertEqual(len(link.port.commands), moves)
        # A frame that actually moved is accepted immediately.
        fresh = goal + np.array([7., 0.])
        for _ in range(4):
            t += .05
            trial.update(t, fresh, link, self.mount, None)
        np.testing.assert_allclose(trial.spot, fresh, atol=0.1)

    def test_jitter_then_stuck(self):
        t = 0.
        link = Link(transport=VirtualPort())
        link.arm()
        trial = Trial('test',self.goal,self.cmd,True,clock=lambda:t,previous=self.cmd)
        for shift in (7,12,7,12,7):
            t += .35
            self.assertIsNone(trial.update(t,self.goal+[shift,0],link,self.mount,None))
        self.assertFalse(link.port.commands)
        for _ in range(100):
            t += .05
            state = trial.update(t,self.goal+[7,0],link,self.mount,None)
            if state:
                break
        self.assertEqual(state, 'no_progress')
        self.assertEqual(trial.solver.updates, 0)

    def test_snapshot_timeout_cannot_repeat_last_frame(self):
        cam = netcam.SnapshotCamera.__new__(netcam.SnapshotCamera)
        cam._lock = threading.Lock()
        cam._stamp = time.monotonic()
        cam._frame = np.zeros((2,2))
        cam._seq, cam._read_seq = 1, 0
        with patch.object(netcam, 'READ_TIMEOUT', 0):
            self.assertTrue(cam.read()[0])
            self.assertFalse(cam.read()[0])
            cam._seq += 1
            cam._stamp -= 10
            self.assertFalse(cam.read()[0])

    def test_retry_one_bad_mark(self):
        with tempfile.TemporaryDirectory() as tmp:
            field = Field(latest(), None, Path(tmp))
            field.new()
            samples = simulated_samples()
            for i,row in enumerate(samples):
                field.record(i,row[:2],row[2:]+[0,3 if i==1 else 0])
            with self.assertRaises(MarkMismatch):
                field.finalize()
            self.assertEqual(field.retry_mark,1)
            self.assertIsNone(field.fit)
            with self.assertRaises(ValueError):
                field.record(0,samples[0,:2],samples[0,2:])
            field.record(1,samples[1,:2],samples[1,2:])
            field.finalize()
            self.assertIsNotNone(field.fit)
            self.assertIsNone(field.retry_mark)
