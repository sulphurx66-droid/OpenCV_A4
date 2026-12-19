"""Point planning and full calibration with a simulated two-axis mount."""
import math
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from auto_calibration import AutoCalibration, StartSweep, select_marks
from control import Mount, SCALE, slew_time
from fixed_board import latest, load_reference
from spot_mount import _predict
from stage3_core import Field


class SlewTimeTest(unittest.TestCase):
    def test_matches_eased_firmware_profile(self):
        self.assertEqual(slew_time([0, 0]), 0.0)
        # 10 deg: ramp 0.133 s + cruise 0.2 s at 50 deg/s.
        self.assertAlmostEqual(slew_time([0, 10]), 10 / 50 + 50 / 375, places=6)
        # 2 deg stays triangular: 2*sqrt(d/a).
        self.assertAlmostEqual(slew_time([-2, 0]), 2 * math.sqrt(2 / 375), places=6)
        self.assertGreater(slew_time([20, 0]), 10 / 50)


class SweepTest(unittest.TestCase):
    def test_servo_grid(self):
        sweep=StartSweep()
        self.assertEqual(set(map(tuple,sweep.path)),{(x,y) for x in range(60,121,5) for y in range(90,136,5)})
        self.assertTrue(np.all(np.abs(np.diff(sweep.path,axis=0)).sum(axis=1)==5))
        self.assertTrue(np.all(np.diff(sweep.path[:,1])>=0))
        cmd=np.array([90.,90.])
        for _ in sweep.path[1:]:
            cmd=sweep.next_pose(cmd)
        with self.assertRaisesRegex(ValueError,'已扫完'):
            sweep.next_pose(cmd)

    def test_reject_outside_scan_grid(self):
        for pose in ((59,90),(121,90),(90,89),(90,136)):
            search=StartSweep()
            search.path[0]=pose
            with self.assertRaises(ValueError):
                search.next_pose(np.array([90.,90.]))


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.folder=latest()
        self.bg,self.ref=load_reference(self.folder)
        directory=tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data=Path(directory.name)

    def test_glare_and_contour_clearance(self):
        img=np.zeros_like(self.bg)
        plan=select_marks(img,[])
        cv.circle(img,tuple((plan[0]*SCALE).astype(int)),8,(255,255,255),-1)
        changed=select_marks(img,[])
        self.assertGreaterEqual(np.linalg.norm(plan[0]-changed[0]),11)
        for p in select_marks(self.bg,self.ref):
            for hit in self.ref:
                self.assertLess(cv.pointPolygonTest(hit.contour,tuple(p*SCALE),True),-10*SCALE)
        with self.assertRaises(ValueError):
            select_marks(np.full_like(img,255),[])

    def test_no_estimated_motion_without_valid_start(self):
        f=Field(self.folder,None,self.data)
        f.new()
        a=AutoCalibration(f)
        with self.assertRaises(ValueError):
            a.advance([10,10],[90,90])
        a=AutoCalibration(f)
        dest=a.advance([140,100],[90,90])
        with self.assertRaises(ValueError):
            a.advance([140,100],dest)
        self.assertFalse(f.rows)

    def test_plan_round_trip_and_retry(self):
        f=Field(self.folder,Mount(),self.data)
        f.new()
        plan,backup=select_marks(self.bg,self.ref,f.mount,alternatives=True)
        f.set_plan(plan)
        i=next(iter(backup))
        f.change_mark(i,backup[i])
        f.record(i,backup[i],f.mount.angles(backup[i]))
        with self.assertRaises(ValueError):
            f.change_mark(i,plan[i])
        restored=Field(self.folder,Mount(),self.data)
        restored.restore(f.path)
        np.testing.assert_allclose(restored.marks,f.marks)
        np.testing.assert_allclose(restored.rows[i],f.rows[i])

    def test_temporary_direction_and_noise(self):
        plan,backup=select_marks(self.bg,self.ref,alternatives=True)
        for mount in (Mount(),Mount(-107,117,177,76,122.8,-1,1)):
            field=Field(self.folder,None,self.data)
            field.new()
            field.set_plan(plan)
            a=AutoCalibration(field,backup.copy())
            rng=np.random.default_rng(72)
            cmd=mount.angles((145,95)).round(1)
            for _ in range(140):
                spot=_predict(mount,*(np.round(cmd/.1)*.1))+rng.normal(0,.12,2)
                cmd=a.advance(spot,cmd)
                if cmd is None:break
            self.assertEqual(len(field.rows),12)
            field.finalize()
            self.assertEqual(field.mount.yaw_sign,mount.yaw_sign)
            self.assertLess(max(field.mount_stats['leave_one_out_mm']),10.)

    def test_geometry_jump_speeds_cross_cell_moves(self):
        from spot_mount import _predict
        plan,backup=select_marks(self.bg,self.ref,alternatives=True)
        mount=Mount()
        field=Field(self.folder,None,self.data)
        field.new()
        field.set_plan(plan)
        a=AutoCalibration(field,backup.copy(),allow_jump=True)
        rng=np.random.default_rng(72)
        cmd=mount.angles((145,95)).round(1)
        moves=0
        for _ in range(140):
            spot=_predict(mount,*(np.round(cmd/.1)*.1))+rng.normal(0,.12,2)
            cmd=a.advance(spot,cmd)
            moves+=1
            if cmd is None:
                break
        self.assertEqual(len(field.rows),12)
        self.assertIsNone(cmd)
        self.assertLessEqual(moves,45)
        field.finalize()
        self.assertLess(max(field.mount_stats['leave_one_out_mm']),10.)

    def test_stale_probe_slope_near_mark_converges_by_trim_update(self):
        # Replays the 5th mark of the 17:15 run: the local plant has pitch ->
        # x about -9.3 mm/deg while the probe Jacobian still holds -4 mm/deg.
        # Before the trim-update fix the controller kept alternating between
        # pitch 132.2 and 131.7 (2.3-2.4 mm away) until the stall guard aborted.
        plan=select_marks(self.bg,self.ref)
        class F:
            marks=plan.copy()
            rows={}
            retry_mark=None
            mount=None
            def change_mark(self,i,p): self.marks[i]=np.asarray(p,float)
            def record(self,i,spot,cmd):
                if np.linalg.norm(self.marks[i]-spot)>2:
                    raise ValueError('too far')
                self.rows[i]=np.r_[spot,cmd]
        plant=np.array([[-.04,-9.33],[-3.44,-.61]])
        cmd0=np.array([74.1,132.2])
        spot0=np.array([51.63,103.16])
        target=plan[4]
        qstar=cmd0+np.linalg.solve(plant,target-spot0)
        f=F()
        a=AutoCalibration(f,{},allow_jump=True)
        a.jac=np.array([[-.16,-3.98],[-3.53,-1.17]])
        rng=np.random.default_rng(7)
        cmd=cmd0.copy()
        moves=0
        for _ in range(5):
            spot=target+plant@(cmd-qstar)+rng.normal(0,.2,2)
            cmd=a.advance(spot,cmd)
            moves+=1
            if cmd is None or 4 in f.rows:
                break
        self.assertIn(4,f.rows)
        self.assertLessEqual(np.linalg.norm(f.rows[4][:2]-target),2.0)
        self.assertLessEqual(moves,5)

    def test_initial_probe_retries_after_stale_frame(self):
        plan,backup=select_marks(self.bg,self.ref,alternatives=True)
        mount=Mount()
        field=Field(self.folder,None,self.data)
        field.new()
        field.set_plan(plan)
        a=AutoCalibration(field,backup.copy(),allow_jump=True)
        cmd=np.array([90.,90.])
        spot=np.asarray(_predict(mount,*cmd),float)
        dest=a.advance(spot,cmd)
        # Stale frame: the spot did not appear to move after the first probe.
        dest=a.advance(spot,dest)
        self.assertFalse(field.rows)
        self.assertTrue(a.probe_sync)
        # Fresh frame at the synchronisation pose becomes the new baseline.
        spot=np.asarray(_predict(mount,*dest),float)
        dest=a.advance(spot,dest)
        self.assertFalse(a.probe_sync)
        spot=np.asarray(_predict(mount,*dest),float)
        dest=a.advance(spot,dest)
        self.assertEqual(len(a.columns),1)
        for _ in range(140):
            if dest is None:
                break
            spot=np.asarray(_predict(mount,*(np.round(np.asarray(dest,float)/.1)*.1)),float)
            dest=a.advance(spot,np.asarray(dest,float))
        self.assertIsNone(dest)
        self.assertEqual(len(field.rows),12)
        field.finalize()
        self.assertLess(max(field.mount_stats['leave_one_out_mm']),10.)

    def test_oversized_probe_retries_smaller_and_reversed(self):
        plan,backup=select_marks(self.bg,self.ref,alternatives=True)
        field=Field(self.folder,None,self.data)
        field.new()
        field.set_plan(plan)
        a=AutoCalibration(field,backup.copy(),allow_jump=True)
        cmd=np.array([90.,90.])
        spot=np.array([140.,100.])
        dest=a.advance(spot,cmd)
        # The bat probes 2 degrees (up to 80 mm allowed); 100 mm is absurd.
        retry=a.advance(spot+np.array([100.,0.]),dest)
        self.assertIsNotNone(retry)
        self.assertEqual(a.probe_attempts,1)
        self.assertEqual(a.probe_dir,-1.0)
        self.assertAlmostEqual(a.probe_step,1.0)
        self.assertFalse(np.array_equal(retry,dest))

    def test_narrow_probe_columns_retry_with_larger_step(self):
        plan,backup=select_marks(self.bg,self.ref,alternatives=True)
        mount=Mount()
        field=Field(self.folder,None,self.data)
        field.new()
        field.set_plan(plan)
        a=AutoCalibration(field,backup.copy(),allow_jump=True)
        cmd=np.array([90.,90.])
        spot=np.asarray(_predict(mount,*cmd),float)
        dest=a.advance(spot,cmd)
        # Yaw probe only shows a ~1.8 mm noise wiggle instead of a real move
        # (the 2-degree probe expects at least 1.4 mm).
        noisy=spot+np.array([1.8,0.1])
        dest=a.advance(noisy,dest)
        self.assertEqual(len(a.columns),1)
        # Pitch probe wiggles along a nearly parallel direction, so the two
        # response vectors cannot be told apart.
        noisy2=noisy+np.array([1.8,0.3])
        dest=a.advance(noisy2,dest)
        self.assertIsNone(a.jac)
        self.assertFalse(field.rows)
        self.assertTrue(a.probe_sync)
        self.assertEqual(a.columns,[])
        self.assertEqual(a.cond_retries,1)
        self.assertAlmostEqual(a.probe_step,3.0)
        self.assertIn('重新确认',a.message)
        # After resynchronising, the larger clean probes define the Jacobian
        # and the full 12-point calibration still converges.
        for _ in range(400):
            cmd=np.asarray(dest,float)
            spot=np.asarray(_predict(mount,*(np.round(cmd/.1)*.1)),float)
            dest=a.advance(spot,cmd)
            if dest is None:
                break
        self.assertIsNone(dest)
        self.assertIsNotNone(a.jac)
        self.assertEqual(len(field.rows),12)
        field.finalize()
        self.assertLess(max(field.mount_stats['leave_one_out_mm']),10.)
