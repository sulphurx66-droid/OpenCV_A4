"""Offline GUI regression tests. No real camera or serial device is opened."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import tkinter as tk
import unittest
from unittest.mock import patch, Mock

import numpy as np
import studio
import stage3
import stage3_report
from app import Link
from fixed_replay import VirtualPort
from stage3_core import Field, simulated_samples, render_test_signal
from simulate import predicted_actual


class WorkbenchTest(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data=Path(tmp.name)
        self.root=tk.Tk()
        self.root.withdraw()
        self.ui=a=studio.Studio(self.root,scan=False)
        self.addCleanup(a.temp.cleanup)
        self.addCleanup(a.close)
        a.canvas.winfo_width=lambda:720
        a.canvas.winfo_height=lambda:520
        self.root.update_idletasks()
        a.redraw()
        for p in (patch.object(studio,'ROOT',self.data),
                  patch.object(stage3_report,'DATA',self.data),
                  patch.object(stage3,'Field',side_effect=lambda folder,mount:Field(folder,mount,self.data)),
                  patch.object(studio.messagebox,'askokcancel',return_value=True)):
            p.start()
            self.addCleanup(p.stop)

    def test_four_clicks_and_export(self):
        a=self.ui
        if a.is_sample or not a.ref:self.skipTest('No live profile')
        original=a.folder
        n=len(a.ref)
        a.pick(1)
        self.assertEqual(a.target.current(),0)
        a.load_photo(original/'原图.png')
        self.assertEqual(a.tool,2)
        with np.load(original/'table.npz') as info:
            corners=info['clicks']
            for i in range(int(info['turns'])):
                w,h=a.frame.shape[1::-1]
                a.rotate()
                corners=np.column_stack((h-1-corners[:,1],corners[:,0]))
        for p in corners:
            x,y=a.origin+a.scale*p
            a.click(SimpleNamespace(x=x,y=y))
        a.quick_view()
        self.assertEqual(len(a.numbered),n)
        self.assertTrue(all(str(k).startswith('T') for k in a.numbered))
        a.toggle_mask()
        a.save_result()
        self.assertEqual(len(list(self.data.glob('取景记录/*/纸片坐标.csv'))),1)
        a.go(2)
        a.commit_plane()
        self.assertEqual(len(a.ref),n)
        self.assertNotEqual(a.folder,original)
        a.go(6)
        a.run_demo()
        self.assertTrue(a.report.exists())
        a.switch_record()
        self.assertEqual(a.tool,0)
        self.assertEqual(len(a.numbered),n)

    def test_review_in_plane_and_reset(self):
        a=self.ui
        folder=Path(__file__).resolve().parents[2]/'平面标定记录'/'20261215_124009_077224'
        if not folder.exists():self.skipTest('No phone fixture')
        a.apply_profile(folder)
        a.load_photo(folder/'原图.png')
        a.method.set('仅彩色纸片')
        with np.load(folder/'table.npz') as info:
            a.points=list(info['clicks'])
        a.redraw()
        def click_hit(h):
            x,y=a.origin+a.scale*studio.SCALE*h.center
            a.click(SimpleNamespace(x=x,y=y))
        self.assertEqual(len(a.rejected),3)
        click_hit(a.rejected[0])
        self.assertEqual(len(a.numbered),8)
        click_hit(next(h for h in a.numbered.values() if h.confirmed))
        self.assertEqual(len(a.numbered),7)
        for h in list(a.rejected):click_hit(h)
        a.quick_view()
        self.assertEqual(len(a.numbered),10)
        a.go(2)
        a.commit_plane()
        self.assertEqual(len(a.ref),10)
        self.assertEqual(sum(h.confirmed for h in a.ref),3)
        self.assertEqual(len(a.numbered),10)
        a.new_experiment()
        self.assertFalse(a.confirmations)
        self.assertFalse(a.points)

    def test_exposure_preview_and_camera_readback(self):
        a=self.ui
        raw=a.raw.copy()
        original=a.frame.copy()
        a.toggle_exposure()
        self.assertEqual(a.ev,-.7)
        self.assertLess(a.display_photo(original).mean(),original.mean())
        a.save_exposed()
        path=next(self.data.glob('取景记录/调光照片/*.png'))
        np.testing.assert_array_equal(studio.image_in(path),a.display_photo(original))
        a.toggle_mask()
        np.testing.assert_array_equal(a.display_photo(a.frame),a.frame)
        a.toggle_mask()
        a.set_ev(0)
        np.testing.assert_array_equal(a.display_photo(a.frame),original)
        np.testing.assert_array_equal(a.raw,raw)
        a.cap=Mock()
        a.cap.get.return_value=-1
        a.lower_camera_exposure()
        a.cap.set.assert_not_called()
        a.cap.get.side_effect=[-5,-5,-5,-6]
        a.lower_camera_exposure()
        self.assertIn('未确认',a.note.get())
        a.lower_camera_exposure()
        self.assertIn('-5 → -6',a.note.get())
        a.cap.set.reset_mock()
        a.bg=original
        a.lower_camera_exposure()
        a.auto_camera_exposure()
        a.cap.set.assert_not_called()

    def test_network_camera_source(self):
        a=self.ui
        if a.is_sample or not a.ref:self.skipTest('Need saved reference')
        self.assertEqual(studio.DEFAULT_URL,'http://10.221.244.107:8080')
        a.net_url.set(studio.DEFAULT_URL)
        self.assertEqual(a.net_url.get(),studio.DEFAULT_URL)
        fake=Mock()
        fake.mode='stream'
        fake.resolved_url=a.net_url.get()
        fake.requested_url=a.net_url.get()
        fake.read.return_value=(True,a.reference.copy())
        with patch.object(studio,'open_network_camera',return_value=fake) as opened:
            a.network_camera()
        opened.assert_called_once_with(studio.DEFAULT_URL)
        self.assertIs(a.cap,fake)
        self.assertEqual(a.cap_source,'network')
        self.assertEqual(str(a.net_button.cget('state')),'normal')
        self.assertEqual(a.net_button.cget('text'),'关闭网络相机')
        self.assertEqual(str(a.net_entry.cget('state')),'readonly')
        self.assertEqual(a.cam_button.cget('text'),'关闭相机')
        self.assertEqual(a.source,'网络相机')
        self.assertIsNone(a.raw)
        saved=json.loads((self.data/'工作台设置.json').read_text(encoding='utf8'))
        self.assertEqual(saved['network_camera'],studio.DEFAULT_URL)
        with patch.object(self.root,'after'):
            a.tick()
        self.assertIsNotNone(a.raw)
        self.assertEqual(a.source,'网络相机')
        self.assertIn('已连接网络相机',a.note.get())
        a.net_url.set('http://10.0.0.9:9000')
        a.save_preferences()
        a.net_url.set('')
        a.load_preferences()
        self.assertEqual(a.net_url.get(),'http://10.0.0.9:9000')
        a.network_camera()
        self.assertIsNone(a.cap)
        self.assertIsNone(a.cap_source)
        self.assertEqual(a.source,('示例图' if a.is_sample else '参考照片'))
        self.assertEqual(str(a.net_button.cget('state')),'normal')
        self.assertEqual(str(a.net_entry.cget('state')),'normal')
        self.assertEqual(a.cam_button.cget('text'),'打开相机')
        a.net_url.set('')
        with patch.object(studio.messagebox,'showerror') as alert:
            a.network_camera()
        self.assertIsNone(a.cap)
        self.assertEqual(alert.call_count,1)
        self.assertIn('请先填写',a.note.get())
        self.assertIn('连接失败',a.net_hint.get())
        with patch.object(studio,'open_network_camera',side_effect=ValueError('无法连接网络摄像头')) as opened, \
             patch.object(studio.messagebox,'showerror') as alert:
            a.net_url.set('http://10.0.0.9:9000')
            a.network_camera()
        opened.assert_called_once_with('http://10.0.0.9:9000')
        self.assertEqual(alert.call_count,1)
        self.assertIn('无法连接网络摄像头',a.note.get())
        self.assertEqual(str(a.net_button.cget('state')),'normal')
        self.assertFalse(a.cap or a.cap_source)

    def test_camera_calibration(self):
        a=self.ui
        paths=sorted((Path(__file__).resolve().parents[2]/'标定记录').glob('*/chess/*.png'))
        if len(paths)<12:self.skipTest('Need 12 chessboard photos')
        a.go(1)
        for p in paths[:12]:
            a.load_photo(p)
            a.snap()
        a.solve()
        self.assertTrue(a.intrinsic.exists())
        a.go(3)
        if not a.is_sample and a.raw.shape[1::-1]==a.rect.size:
            a.verify()
            self.assertEqual(len(list(self.data.glob('平面精度检查/*/calibration_check.csv'))),1)

    def test_motor_cancel_and_navigation(self):
        a=self.ui
        a.go(4)
        bus=VirtualPort()
        a.test_port.set('TEST')
        with patch.object(studio,'comports',return_value=[SimpleNamespace(device='TEST',vid=1)]), \
             patch.object(studio,'Link',return_value=Link(transport=bus)):
            a.test_move('yaw')
            a.go(0)
            self.assertIsNone(a.pending)
            self.assertFalse(bus.commands)
            a.go(4)
            a.test_move('center')
            self.root.after(350,self.root.quit)
            self.root.mainloop()
            self.assertEqual(len(bus.commands),1)
            a.stop()
            self.assertFalse(bus.armed)
            self.assertIsNone(a.test_link)
            self.assertIsNone(a.pending)

    def key(self,char,release=True,state=0,widget=None):
        a=self.ui
        e=SimpleNamespace(char=char,keysym=char,keycode=ord(char),state=state,widget=widget or a.canvas)
        a.shortcut(e)
        if release:a.release_number(e)

    def test_four_shape_keys_preview(self):
        a=self.ui
        a.open_shape_keys()
        self.root.update_idletasks()
        for key,kind in stage3.SHAPE_KEYS.items():
            self.key(key)
            if kind not in a.by_shape:continue
            self.assertEqual(a.ref[a.target.current()].kind,kind)
            self.assertIsNotNone(a.preview_point)
            self.assertLessEqual(np.linalg.norm(a.preview_point-a.ref[a.target.current()].center),2)
        self.assertFalse(a.armed or a.link or a.cap or a.field)
        triangles=[i for i,h in enumerate(a.ref) if h.kind=='triangle']
        if triangles:
            a.target.current(triangles[-1])
            a.assign_shape()
            self.key('2')
            self.key('1')
            self.assertEqual(a.target.current(),triangles[-1])
            self.key('6')
            self.assertEqual(a.target.current(),triangles[-1])

    def test_interleaved_shape_cycles(self):
        a=self.ui
        a.open_shape_keys()
        self.root.update_idletasks()
        groups={k:[i for i,h in enumerate(a.ref,1) if h.kind==kind]
                for k,kind in stage3.SHAPE_KEYS.items()}
        for pos in range(4):
            for key,ids in groups.items():
                if not ids:continue
                n=ids[pos%len(ids)]
                self.key(key,release=False)
                self.key(key)  # key repeat followed by release, never a second move
                self.assertEqual(a.target.current()+1,n)
                self.assertLessEqual(np.linalg.norm(a.preview_point-a.ref[n-1].center),2)
        if groups['1']:
            a.target.current(groups['1'][-1]-1)
            a.assign_shape()
            self.key('1')
            self.assertEqual(a.target.current()+1,groups['1'][-1])
            self.key('1')
            self.assertEqual(a.target.current()+1,groups['1'][0])
        self.assertFalse(a.armed or a.link or a.cap or a.field)

    def prepare_live(self, cancel=False):
        a=self.ui
        original=a.folder
        if a.is_sample or not a.ref:self.skipTest('Need saved reference')
        a.new_experiment()
        self.assertEqual(a.method.get(),studio.GLARE_MODE)
        self.assertIsNone(a.raw)
        self.assertFalse(a.live_ready())
        if a.cap is None:a.cap=Mock()
        a.raw=a.reference.copy()
        a.source='实时相机'
        a.redraw()
        with np.load(original/'table.npz') as info:
            corners=info['clicks']
            for _ in range(int(info['turns'])):
                w,h=a.frame.shape[1::-1]
                a.rotate()
                corners=np.column_stack((h-1-corners[:,1],corners[:,0]))
        for point in corners:
            x,y=a.origin+a.scale*point
            a.click(SimpleNamespace(x=x,y=y))
        if cancel:
            with patch.object(studio.messagebox,'askokcancel',return_value=False):
                a.commit_plane()
            self.assertFalse(a.field or a.live_ready())
            self.assertEqual(a.folder,original)
            return
        a.commit_plane()
        self.root.update_idletasks()
        self.assertNotEqual(a.folder,original)
        self.assertTrue(a.live_ready())
        self.assertEqual(a.mode,'glare')
        self.assertTrue(a.aligned())
        self.assertEqual((a.tool,a.page),(5,1))
        self.assertIsNone(a.bg)
        self.assertFalse(a.field.rows)
        self.assertIsNone(a.field.fit)

    def test_session_isolation(self):
        a=self.ui
        for method in (a.resume,a.connect,a.create_temporary,a.background,a.arm,a.execute):
            with self.assertRaises(ValueError):method()
        self.prepare_live()
        self.assertFalse(a.rect.confirmations)
        self.assertFalse(any(h.confirmed for h in a.ref))
        a.background()
        old=a.field
        old.record(0,*np.split(simulated_samples()[0],2))
        a.entries['x'].set('42')
        a.repeat_keys.set(True)
        self.prepare_live()
        self.assertNotEqual(a.field.path,old.path)
        self.assertTrue((old.path/'field_fit.csv').is_file())
        self.assertFalse(a.entries['x'].get() or a.repeat_keys.get())
        a.background()
        a.camera()
        self.assertFalse(a.live_ready() or a.bg is not None or a.field or a.hits)
        with self.assertRaises(ValueError):a.connect()
        a.switch_record()
        with self.assertRaises(ValueError):a.create_temporary()

    def test_cancel_and_recalibrate(self):
        a=self.ui
        self.prepare_live(cancel=True)
        a.new_experiment()
        self.assertFalse(a.points)
        self.prepare_live()
        a.background()
        a.views=[None]*12
        a.capture_folder=a.folder
        a.capture_size=a.lens.size
        with patch.object(studio.chess,'solve',return_value=0.5):
            a.solve()
        self.assertIsNone(a.bg)
        self.assertFalse(a.live_ready() or a.field)
        with self.assertRaises(ValueError):a.connect()

    def test_photo_cannot_authorize_control(self):
        a=self.ui
        a.new_experiment()
        a.load_photo(a.folder/'原图.png')
        self.assertFalse(a.preparing)
        with self.assertRaises(ValueError):a.create_temporary()
        a.cap=Mock()
        a.go(5)
        with self.assertRaises(ValueError):a.connect()
        self.assertFalse(a.hits)

    def test_automatic_calibration_and_stop(self):
        a=self.ui
        self.prepare_live()
        bus=VirtualPort()
        a.link=Link(transport=bus)
        a.rect=lambda x:x
        a.update_frame(a.ref_image)
        a.background()
        with patch.object(studio.messagebox,'askokcancel',return_value=False):
            a.start_calibration()
        self.assertFalse(a.armed or bus.armed or a.calibration)
        a.start_calibration()
        self.assertTrue(a.armed and bus.armed)
        a.freeze_until=0
        for _ in range(2):
            a.calibration_frame(stage3.time.monotonic(),None)
        self.assertFalse(bus.commands)
        for _ in range(5):
            a.calibration_frame(stage3.time.monotonic(),np.array([140.,100.]))
        self.assertEqual(len(bus.commands),1)
        a.jog(0,1)
        self.assertEqual(len(bus.commands),1)
        a.stop()
        self.assertFalse(a.armed or bus.armed or a.calibration)
        for _ in range(10):
            a.calibration_frame(stage3.time.monotonic(),np.array([140.,100.]))
        self.assertEqual(len(bus.commands),1)

    def start_search(self):
        a=self.ui
        self.prepare_live()
        bus=VirtualPort()
        a.link=Link(transport=bus)
        a.rect=lambda x:x
        a.update_frame(a.ref_image)
        a.background()
        a.start_calibration()
        self.assertIsNotNone(a.sweep)
        return a,bus

    def test_search_exhaustion_and_stop(self):
        a,bus=self.start_search()
        for _ in range(450):
            if not a.armed:break
            a.freeze_until=0
            a.calibration_frame(stage3.time.monotonic(),None)
        self.assertFalse(a.armed or bus.armed or a.sweep or a.calibration)
        self.assertIn('已扫完',a.progress.get())
        self.assertEqual(set(x[0] for x in bus.commands),set(range(60,121,5)))
        self.assertEqual(set(map(tuple,bus.commands)),{(x,y) for x in range(60,121,5) for y in range(90,136,5)})
        self.assertFalse(a.field.rows)

    def test_cancel_during_search(self):
        a,bus=self.start_search()
        a.freeze_until=0
        for _ in range(3):
            a.calibration_frame(stage3.time.monotonic(),None)
        a.stop()
        a.freeze_until=0
        for _ in range(8):
            a.calibration_frame(stage3.time.monotonic(),None)
        self.assertEqual(len(bus.commands),1)
        self.assertFalse(a.armed or bus.armed or a.sweep or a.calibration)

    def test_multiple_spots_prevent_search(self):
        a,bus=self.start_search()
        a.freeze_until=0
        frame=render_test_signal(a.ref_image,np.array([118.,105.]))
        a.update_frame(render_test_signal(frame,np.array([190.,105.])))
        self.assertFalse(a.armed or bus.armed or bus.commands)
        self.assertIn('多个',a.progress.get())

    def test_scan_stops_after_lock_without_reacquisition(self):
        a,bus=self.start_search()
        a.freeze_until=0
        for _ in range(3):
            a.calibration_frame(stage3.time.monotonic(),None)
        np.testing.assert_allclose(bus.commands,[[85.,90.]])
        for _ in range(10):
            a.calibration_frame(stage3.time.monotonic(),None)
        self.assertEqual(len(bus.commands),1)
        a.freeze_until=0
        for _ in range(5):
            a.calibration_frame(stage3.time.monotonic(),np.array([42.,100.]))
        self.assertIsNone(a.sweep)
        self.assertTrue(a.armed)
        a.freeze_until=0
        for _ in range(6):
            a.calibration_frame(stage3.time.monotonic(),None)
        self.assertFalse(a.armed or bus.armed or a.sweep)
        self.assertEqual(len(bus.commands),2)

    def test_search_to_twelve_point_fit(self):
        from control import Mount,valid_xy
        from spot_mount import _predict
        a,bus=self.start_search()
        physical=Mount(-107,117,177,76,122.8,-1,1)
        for _ in range(650):
            if not a.armed:break
            a.freeze_until=0
            point=_predict(physical,*a.command)
            if not valid_xy(point):point=None
            a.calibration_frame(stage3.time.monotonic(),point)
        self.assertFalse(a.armed or bus.armed or a.sweep)
        self.assertEqual(len(a.field.rows),12,a.progress.get())
        self.assertIsNotNone(a.field.fit)
        self.assertEqual(a.field.mount.pitch_sign,1)

    def test_auto_calibration_full_session(self):
        a=self.ui
        self.prepare_live()
        bus=VirtualPort()
        a.link=Link(transport=bus)
        a.rect=lambda x:x
        a.update_frame(a.ref_image)
        a.background()
        a.start_calibration()
        for i in range(500):
            if not a.armed:break
            a.freeze_until=0
            point=predicted_actual(a.command,np.zeros(2))
            a.update_frame(render_test_signal(a.ref_image,point))
        self.assertFalse(a.armed or bus.armed or a.calibration)
        self.assertIsNotNone(a.field.fit,a.progress.get())
        self.assertEqual(len(a.field.rows),12)
        self.assertEqual(a.read_mount(),a.field.mount)
        self.assertTrue((a.field.path/'拟合误差.json').exists())
        self.assertLessEqual(np.abs(np.diff(bus.commands,axis=0)).max(),2.00001)
        self.assertTrue(all(np.linalg.norm(row[:2]-a.field.marks[k])<=2 for k,row in a.field.rows.items()))

    def test_sequence_and_temporary_mount(self):
        a=self.ui
        if a.is_sample or len(a.by_shape)!=4:self.skipTest('Need a four-shape profile')
        self.prepare_live()
        self.assertIsNone(a.field.mount)
        self.assertEqual(a.field.path.parent.name,'临时摆位')
        bus=VirtualPort()
        a.link=Link(transport=bus)
        a.tabs.select(1)
        self.root.update_idletasks()
        a.update_frame(a.reference)
        a.background()
        a.rect=lambda x:x
        a.arm()
        a.freeze_until=0
        for i,row in enumerate(simulated_samples()):
            a.mark.set(i+1)
            a.command=row[2:]
            for _ in range(5):a.update_frame(render_test_signal(a.ref_image,row[:2]))
            a.record()
        a.fit()
        self.assertEqual(a.read_mount(),a.field.mount)
        with self.assertRaises(ValueError):
            Field(a.folder,a.field.mount).restore(a.field.path)
        a.tabs.select(2)
        self.root.update_idletasks()
        a.update_frame(a.ref_image)
        self.key('1')
        self.assertFalse(bus.commands)
        a.repeat_keys.set(True)
        a.arm()
        self.key('2')
        a.freeze_until=0
        self.key('2',state=4)
        self.key('2',widget=a.target)
        self.key('5')
        self.assertFalse(bus.commands)
        sequence=[(key,kind,n) for key,kind in stage3.SHAPE_KEYS.items()
                  for n,h in enumerate(a.ref,1) if h.kind==kind]
        sequence.append(sequence[0])
        for key,kind,n in sequence:
            a.update_frame(a.ref_image)
            self.key(key,release=False)
            self.assertIsNotNone(a.trial,a.note.get())
            self.assertEqual(a.trial.kind,f'{kind}#{n}')
            np.testing.assert_allclose(a.trial.goal,a.hits[n].center)
            count=len(bus.commands)
            self.key('2' if key=='1' else '1')
            self.assertEqual(count,len(bus.commands))
            for _ in range(40):
                if not a.trial:break
                a.trial.observe_after=0
                pos=predicted_actual(bus.commands[-1],np.array([-.35,.38]))
                a.update_frame(render_test_signal(a.ref_image,pos))
            self.assertIsNone(a.trial)
            self.assertTrue(a.armed and bus.armed,a.result.get())
            self.key(key)
            self.assertIsNone(a.trial)
        self.assertEqual((a.field.path/'field_runs.csv').read_text(encoding='utf-8-sig').count('settled'),len(sequence))
        a.key_deadline=0
        a.update_frame(a.ref_image)
        self.assertFalse(a.armed or bus.armed)
        a.arm()
        a.freeze_until=0
        self.key('1')
        self.assertIsNotNone(a.trial)
        interrupted=a.trial.kind
        a.stop()
        self.assertFalse(a.trial or a.armed or bus.armed)
        a.arm()
        a.freeze_until=0
        a.hits.pop(a.by_shape['triangle'])
        before=len(bus.commands)
        self.key('1')
        self.assertFalse(a.trial or a.armed or bus.armed)
        self.assertEqual(before,len(bus.commands))
        a.update_frame(a.ref_image)
        a.arm()
        a.freeze_until=0
        self.key('1')
        self.assertEqual(a.trial.kind,interrupted)
        a.stop()

    def test_virtual_closed_loop(self):
        a=self.ui
        if a.is_sample or not a.ref:self.skipTest('No live profile')
        self.prepare_live()
        for k,v in dict(x=-160,y=105,h=210,down=40,yaw_zero=90,yaw_sign=1,pitch_sign=1).items():a.entries[k].set(v)
        a.create()
        bus=VirtualPort()
        a.link=Link(transport=bus)
        a.tabs.select(1)
        self.root.update_idletasks()
        a.update_frame(a.reference)
        a.background()
        a.rect=lambda x:x
        a.arm()
        a.freeze_until=0
        for i,row in enumerate(simulated_samples()):
            a.mark.set(i+1)
            a.clear_samples()
            a.command=row[2:]
            for _ in range(5):a.update_frame(render_test_signal(a.ref_image,row[:2]))
            a.record()
            self.assertIn(i,a.field.rows)
        a.fit()
        a.tabs.select(2)
        self.root.update_idletasks()
        a.update_frame(a.ref_image)
        a.arm()
        a.freeze_until=0
        a.target.current(min(4,len(a.ref)-1))
        a.execute()
        for i in range(35):
            if not a.trial:break
            a.trial.observe_after=0
            pos=predicted_actual(bus.commands[-1],np.array([-.35,.38]))
            a.update_frame(render_test_signal(a.ref_image,pos))
        self.assertFalse(a.armed)
        self.assertIn('settled',(a.field.path/'field_runs.csv').read_text())
        a.rect=studio.Rectifier(a.folder/'intrinsic.npz',a.folder/'table.npz')
        a.go(0)
        self.assertIsNone(a.link)
        self.assertIsNone(a.bg)


    def test_l_key_toggles_laser_only_when_armed(self):
        a = self.ui
        bus = VirtualPort()
        a.link = Link(transport=bus)
        a.armed = True
        a.laser_on = False
        a.link.arm()
        self.key('l')
        self.assertTrue(a.laser_on and bus.laser)
        # Holding L repeats KeyPress events; only the first one may toggle.
        e = SimpleNamespace(char='l', keysym='l', keycode=ord('l'), state=0,
                            widget=a.canvas)
        a.shortcut(e)
        a.shortcut(e)
        self.assertFalse(a.laser_on or bus.laser)
        a.release_number(e)
        a.toggle_laser()
        self.assertTrue(a.laser_on and bus.laser)
        a.stop()
        self.assertFalse(a.laser_on or bus.laser or a.armed)
        a.toggle_laser()
        self.assertIn('仅在舵机使能时', a.note.get())
        self.assertFalse(bus.laser)


if __name__=='__main__':
    unittest.main()
