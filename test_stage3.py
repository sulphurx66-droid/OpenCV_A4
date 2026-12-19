"""Offline stage 3 checks. All observations are synthetic or saved locally."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import cv2 as cv
import numpy as np

from app import Link, Trial
from control import Mount, correction_step, nominal_commands
from fixed_replay import VirtualPort
from fixed_board import latest, load_reference, match
from stage3_core import (Field, MARKS, MODES, fit_field, simulated_samples, unique_stable,
                         run_demo, render_test_signal)
from vision import Rectifier, find_spot, BOARD_CORNERS
from spot_mount import estimate_mount


class Geometry(unittest.TestCase):
    def test_spot_mount(self):
        for sy in (-1,1):
            for sp in (-1,1):
                m=Mount(-143,86,119,86,92,sy,sp)
                est,info=estimate_mount([[*p,*m.angles(p)] for p in MARKS])
                np.testing.assert_allclose(list(vars(est).values()),list(vars(m).values()),atol=.001)
                self.assertLess(max(info['leave_one_out_mm']),.001)
        bad=simulated_samples()
        bad[1,3]+=3
        for rows in (bad,bad[:8],np.tile(bad[0],(9,1))):
            with self.assertRaises(ValueError):
                estimate_mount(rows)

    def test_corners_and_reference(self):
        f=latest()
        r=Rectifier(f/'intrinsic.npz',f/'table.npz')
        with np.load(f/'table.npz') as data:
            np.testing.assert_allclose(cv.perspectiveTransform(data['clicks'][None],r.H)[0],
                                       BOARD_CORNERS,atol=1e-3)
        _,ref=load_reference(f)
        self.assertTrue(ref)
        self.assertEqual(len(match(ref,ref[::-1])),len(ref))
        self.assertNotIn(1,match(ref,ref[1:]))
        self.assertNotIn(1,match(ref,ref+[ref[0]]))

    def test_mount(self):
        np.testing.assert_allclose(Mount().angles((148.5,105)), [90,84.2436], atol=.001)
        m=Mount(x=-100,y=105,h=100,pitch_at_40=130)
        np.testing.assert_allclose(m.angles((0,105)),[90,135])
        with self.assertRaises(ValueError):
            Mount(h=0)
        with self.assertRaises(ValueError):
            nominal_commands(Mount(),(50,60),np.ones((2,2)))

    def test_twelve_point_fit_restore_and_plane_guard(self):
        with tempfile.TemporaryDirectory() as td:
            f=Field(latest(),Mount(),Path(td))
            f.new()
            for n,r in enumerate(simulated_samples()):
                f.record(n,r[:2],r[2:])
            with self.assertRaises(ValueError):
                f.record(0,MARKS[0],[90,90])
            _,validation=f.finalize()
            self.assertTrue(np.all(validation<.5))
            other=Field(f.folder,Mount(),Path(td))
            other.restore(f.path)
            np.testing.assert_allclose(f.fit,other.fit)
            with self.assertRaises(ValueError):
                Field(f.folder,Mount(h=135),Path(td)).restore(f.path)
            with self.assertRaises(ValueError):
                fit_field(np.repeat(simulated_samples()[:1],9,axis=0), Mount())

    def test_samples(self):
        self.assertIsNone(unique_stable([None]*5))
        self.assertIsNone(unique_stable([[0,0]]*4+[[3,0]]))
        np.testing.assert_allclose(unique_stable([[1,2]]*5),[1,2])


class Feedback(unittest.TestCase):
    def setUp(self):
        self.frame, self.ref = load_reference(latest())
        self.goal=self.ref[0].center.copy()
        self.bus=Link(transport=VirtualPort())
        self.bus.arm()
        self.clock=0.
        self.mount=Mount()
        self.trial=Trial('test',self.goal,self.mount.angles(self.goal),True,clock=lambda:self.clock)
        self.clock=2.

    def process(self,spot):
        self.clock+=.04
        return self.trial.update(self.clock,spot,self.bus,self.mount,None)

    def test_vision_and_multiple(self):
        frame=render_test_signal(self.frame,self.goal)
        np.testing.assert_allclose(find_spot(frame,self.frame,self.goal),self.goal,atol=.2)
        self.assertIsNone(find_spot(frame,frame,self.goal))
        self.assertIsNone(find_spot(frame,self.frame,self.goal+[40,0]))
        double=render_test_signal(frame,self.goal+[6,0])
        self.assertIsNone(find_spot(double,self.frame,self.goal))
        self.assertIsNone(find_spot(double,self.frame,None))
        self.assertIsNone(find_spot(self.frame,self.frame,None))

    def test_bright_paper_needs_new_red_contrast(self):
        white=np.full_like(self.frame,255)
        spot=render_test_signal(white,self.goal)
        np.testing.assert_allclose(find_spot(spot,white,self.goal),self.goal,atol=.2)
        self.assertIsNone(find_spot(spot,spot,self.goal))
        tinted=white.copy()
        tinted[10:15,10:15]=(225,225,255)
        self.assertIsNone(find_spot(tinted,white,None))

    def test_missing_and_timeout(self):
        # A short run of empty frames is just camera flicker: keep waiting.
        for _ in range(5):
            self.assertIsNone(self.process(None))
        for _ in range(10):
            self.assertIsNone(self.process(None))
        result = None
        for _ in range(60):
            result = self.process(None)
            if result:
                break
        self.assertEqual(result, 'spot_missing_or_ambiguous')
        self.clock=9
        self.assertEqual(self.process(self.goal),'timeout')
        self.assertFalse(self.bus.port.commands)

    def test_settle_and_deadband(self):
        for _ in range(4):
            self.assertIsNone(self.process(self.goal+[1,0]))
        self.assertIsNone(self.process(self.goal+[3,0]))
        for _ in range(2):
            self.assertIsNone(self.process(self.goal))
        self.assertEqual(self.process(self.goal),'settled')
        self.assertFalse(self.bus.port.commands)

    def test_step_and_settling_delay(self):
        for _ in range(3):
            self.process(self.goal+[10,0])
        self.assertEqual(len(self.bus.port.commands),1)
        for _ in range(4):
            self.process(self.goal+[10,0])
        self.assertEqual(len(self.bus.port.commands),1)
        for shift,limit in [(6,1.5),(20,5)]:
            cmd=np.array([90.,90.])
            changed=correction_step(self.mount,None,self.goal,self.goal+[shift,0],cmd)
            self.assertLessEqual(max(abs(changed-cmd)),limit)
        for invalid in ([90,136],[44,90],[np.nan,90]):
            with self.assertRaises(ValueError):
                self.bus.move(invalid)

    def test_feedback_and_real_photo(self):
        rows,traces=run_demo(latest())
        self.assertEqual(len(rows),len(self.ref)*3)
        self.assertTrue(traces)
        closed=[r for r in rows if r['mode']==MODES[-1]]
        # 2 mm deadband is checked on the noisy observation, so the noise-free
        # model endpoint can sit slightly outside it when 0.1 deg quantisation
        # stops the loop on the edge; allow that small margin.
        self.assertTrue(all(r['status']=='settled' and r['model_mm']<=2.5 for r in closed))
        self.assertTrue(all(r['steps']<=12 for r in closed))

    def test_nack(self):
        with patch.object(self.bus.port,'readline',return_value=b'ERR DISARMED\n'):
            with self.assertRaisesRegex(RuntimeError,'DISARMED'):
                self.bus.ping()


class Laser(unittest.TestCase):
    def test_laser_only_when_armed_and_off_on_stop(self):
        bus = VirtualPort()
        link = Link(transport=bus)
        with self.assertRaisesRegex(RuntimeError, 'DISARMED'):
            link.laser(True)
        self.assertFalse(bus.laser)
        link.arm()
        self.assertFalse(bus.laser)          # ARM never lights the beam by itself
        self.assertTrue(link.laser(True))
        self.assertTrue(bus.laser)
        link.ping()
        self.assertTrue(bus.laser)           # heartbeat does not disturb the beam
        self.assertFalse(link.laser())       # L toggles off
        self.assertFalse(bus.laser)
        self.assertTrue(link.laser())        # L toggles on
        self.assertTrue(bus.laser)
        self.assertFalse(link.laser(False))  # L 0
        self.assertFalse(bus.laser)
        link.laser(True)
        link.stop()                          # S / disarming always switches it off
        self.assertFalse(bus.laser)
        self.assertFalse(bus.armed)
        link.arm()
        self.assertFalse(bus.laser)
        link.laser(True)
        bus.close()                          # link lost / board reset
        self.assertFalse(bus.laser)

    def test_pwm_brightness_query_set_and_persist(self):
        bus = VirtualPort()
        link = Link(transport=bus)
        with self.assertRaisesRegex(RuntimeError, 'DISARMED'):
            link.brightness(80)
        link.arm()
        self.assertEqual(link.brightness(), 255)
        self.assertEqual(link.brightness(64), 64)
        self.assertEqual(bus.laser_level, 64)
        self.assertTrue(link.laser(True))
        self.assertEqual(link.brightness(), 64)   # toggling does not reset duty
        link.stop()
        link.arm()
        self.assertEqual(link.brightness(), 64)   # stored duty survives re-arm
        with self.assertRaises(ValueError):
            link.brightness(0)
        with self.assertRaises(ValueError):
            link.brightness(256)


if __name__=='__main__':
    unittest.main()
