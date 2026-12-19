"""A4 Vision. One shared camera, explicit separation of file preview and live control."""
from pathlib import Path
import csv
import json
import os
import shutil
import sys
import tempfile
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from datetime import datetime

os.environ['OPENCV_OPENCL_RUNTIME']='disabled'
import cv2 as cv
import numpy as np
from serial.tools.list_ports import comports

from app import Link
from control import slew_time
import camera_calibration as chess
from check_plane import check
from fixed_board import ROOT, load_reference, match
from netcam import DEFAULT_URL, mask_url, normalize, open_network_camera
from preview_a4 import CORNERS, projection, original_corners
from stage3 import Bench, NAMES
from stage3_core import DATA
from stage3_report import generate
from studio_ui import Layout, PAGES, NAV, MINT, MUTED, TEAL, FONT, TEST_STEP
from vision import (BOARD, BOARD_CORNERS, GLARE_MODE, MODES, Rectifier, SCALE, annotate,
                    find_paper, image_in, image_out, saved_mode)

ASSETS = Path(__file__).resolve().parent
PDF = 'A4相机标定板_20mm.pdf'


def new_folder(kind):
    path=ROOT/kind/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    path.mkdir(parents=True)
    return path


def profiles():
    files=(ROOT/'平面标定记录').glob('*/table.npz')
    return [p.parent for p in sorted(files,key=lambda f:f.stat().st_mtime,reverse=True)]


def example(folder):
    """Self-contained offline sample for an empty data directory."""
    folder.mkdir()
    size=(1280,720)
    image=np.full((720,1280,3),38,np.uint8)
    yellow=(13,220,253)
    cv.circle(image,(450,220),41,yellow,-1)
    cv.rectangle(image,(770,182),(844,256),yellow,-1)
    cv.fillPoly(image,[np.int32([[450,439],[496,520],[404,520]])],yellow)
    a=np.arange(10)*np.pi/5-np.pi/2
    star=np.array([810,490])+np.column_stack((np.cos(a),np.sin(a)))*np.tile([53,23],5)[:,None]
    cv.fillPoly(image,[star.astype('int32')],yellow)
    image_out(folder/'原图.png',image)
    clicks=np.float32([[194,44],[1085,44],[1085,674],[194,674]])
    np.savez(folder/'intrinsic.npz',size=size,K=np.float64([[940,0,640],[0,940,360],[0,0,1]]),D=np.zeros(5))
    np.savez(folder/'table.npz',size=size,H=projection(clicks),clicks=clicks)
    (folder/'识别模式.txt').write_text('自动区分底纸',encoding='utf8')
    return folder


class Studio(Layout,Bench):
    shape_names=NAMES

    def __init__(self,root,scan=True):
        self.temp=tempfile.TemporaryDirectory()
        self.sample=Path(self.temp.name)/'示例'
        failed=[]
        for folder in profiles():
            try:
                self.init_state(root,folder)
                break
            except Exception:
                failed.append(folder.name)
        else:
            self.init_state(root,example(self.sample))
        self.tool=-1
        self.test_link=self.pending=None
        self.views=[]
        self.capture_folder=None
        self.numbered={}
        self.chosen=None
        self.show_mask=False
        self.turns=0
        self.points=[]
        self.quick=False
        self.preparing=False
        self.live_camera=None
        self.live_plane=None
        self.build()
        self.load_preferences()
        icon=ASSETS/'studio.ico'
        if icon.exists():
            root.iconbitmap(str(icon))
        self.load_settings()
        self.restore_ref()
        if scan:
            self.guard(self.refresh)
        if failed:
            self.note.set('无法读取，已跳过记录 '+', '.join(failed))
        if scan:
            root.after(40,self.tick)

    def clear_experiment(self):
        self.preparing=False
        self.live_camera=self.live_plane=None
        self.field=self.bg=self.preview_point=None
        self.plan=None
        self.auto_bar['value']=0
        self.auto_button.configure(state='normal',text='开始自动标定')
        self.hits={}
        self.clear_samples()
        self.reset_shape_keys()
        self.target.set('')
        self.closed.set(True)
        self.repeat_keys.set(False)
        self.result.set('等待执行')
        self.progress.set('未采集')
        self.validation.set('尚未检查')
        self.session_text.set('尚未建立本次记录')
        self.experiment_text.set('历史照片仅供预览与仿真。实机定位请先新建实验。')
        self.folder_label.set('历史平面 · 仅预览\n'+self.folder.name[:15].replace('_',' · ',1))
        for var in self.entries.values():
            var.set('')

    def new_experiment(self):
        if self.armed or self.link or self.test_link:
            raise ValueError('请先停止并断开串口，再新建实验。')
        if self.live_ready() and not messagebox.askokcancel('新建本次实验',
                '将结束当前实验并重新采集四角、背景和十二点。已保存的数据仍可查看。',default='cancel'):
            return
        self.clear_experiment()
        self.reset_points()
        self.chosen=None
        self.numbered={}
        self.board=None
        self.preparing=True
        self.method.set(GLARE_MODE)
        self.folder_label.set('本次实验\n等待实时四角')
        self.experiment_text.set('① 打开相机 → ② 点选四角并保存 → ③ 采背景与十二点 → ④ 定位')
        self.raw=None
        self.source='等待实时画面'
        self.point_text.set('0 / 4')
        self.plane_hint.set('选择本次相机，点「打开相机」。')
        self.tabs.select(0)
        self.go(2)
        self.note.set('请等待新的实时画面后点选四角。' if self.cap else '请选择顶部相机并点「打开相机」，确保底纸四角和纸片完整可见。')

    def live_ready(self):
        return (self.cap is not None and self.live_camera is self.cap
                and self.live_plane==self.folder and not self.preparing)

    def require_live(self):
        if not self.live_ready():
            raise ValueError('请从首页新建本次实验，在实时画面重新标定 A4 四角。')

    def create(self):
        self.require_live()
        super().create()

    def create_temporary(self):
        self.require_live()
        super().create_temporary()

    def resume(self):
        raise ValueError('历史记录仅供查看和仿真，请新建本次实验。')

    def background(self):
        self.require_live()
        if self.tool!=5 or self.field is None:
            raise ValueError('请先建立本次十二点记录。')
        super().background()
        self.experiment_text.set('已采集本次背景。进入「2 自动标定」，点击开始即可自动采集并拟合。' if self.field.fit is None else '背景已更新。进入「3 定位」核对目标。')

    def fit(self):
        self.require_live()
        super().fit()
        self.experiment_text.set('本次十二点标定完成。进入「闭环联调 → 3 定位」核对目标。')

    def arm(self):
        self.require_live()
        if self.tool!=5 or self.field is None or self.field.folder!=self.folder:
            raise ValueError('当前平面与实验记录不匹配。')
        super().arm()

    def execute(self):
        self.require_live()
        super().execute()

    def load_settings(self):
        self.is_sample=self.folder==self.sample
        self.reference=image_in(self.folder/'原图.png')
        self.clear_experiment()
        self.records['values']=[p.name for p in profiles()]
        self.records.set('' if self.is_sample else self.folder.name)
        self.method.set(next((k for k,v in MODES.items() if v==self.mode),next(iter(MODES))))
        self.target['values']=[f'{i:02d}   {NAMES[h.kind]}   ({h.center[0]:.1f}, {h.center[1]:.1f})'
                                for i,h in enumerate(self.ref,1)]
        self.chosen=None
        self.report=DATA/'离线仿真'/self.folder.name/'阶段三联调报告.html'
        self.summary()
        latest=max((ROOT/'标定记录').glob('*/intrinsic.npz'),key=lambda f:f.stat().st_mtime,default=None)
        fallback=None if self.is_sample else self.folder/'intrinsic.npz'
        try:self.set_lens(latest or fallback)
        except (ValueError,KeyError,OSError,cv.error):self.set_lens(fallback)

    def set_lens(self,path):
        self.intrinsic=path
        self.lens=None
        self.intr_text.set('暂无内参，请先采集棋盘格。')
        if path:
            self.lens=Rectifier(path)
            with np.load(path) as info:
                rms=f'   ·   RMS {float(info["rms"]):.3f} px' if 'rms' in info else ''
            w,h=self.lens.size
            self.intr_text.set(f'{w} × {h}{rms}\n{path.parent.name}')

    def refresh(self):
        if self.test_link:
            raise ValueError('请先停止云台测试。')
        super().refresh()
        if len(self.devices)==1:
            self.cameras.current(0)
        self.test_port['values']=self.ports['values']
        self.test_port.set(self.ports.get())

    def go(self,index):
        if self.tool!=index:
            self.preview_point=None
            if self.test_link:
                self.stop()
            if self.link:
                self.connect()
            if self.tool==5:
                self.bg=None
                self.hits={}
                self.clear_samples()
            if self.tool>=0:
                self.panels[self.tool].pack_forget()
            self.tool=index
            self.panels[index].pack(fill='x')
            self.scroller.yview_moveto(0)
            self.title_var.set(PAGES[index])
            for i,(row,strip,pic,label) in enumerate(self.navigation):
                color='#204856' if index==i else NAV
                row.configure(bg=color)
                strip.configure(bg=MINT if i==index else color)
                for child in (pic,label):
                    child.configure(bg=color,fg=MINT if i==index else '#dbe8ed')
            if not self.link_fault:
                self.note.set(('当前为预览。点击纸片查看中心坐标。','用 C 采集不同角度的棋盘格。',
                               '保持画面稳定，沿顺时针点选四个角。','检查结果使用当前平面记录。',
                               '选择串口和动作，确认后开始。','现场联调仅使用实时相机与当前平面记录。',
                               '仿真基于参考照片，误差只代表模型表现。')[index])
        self.redraw()

    def reset_points(self):
        self.confirmations=[]
        self.rejected=[]
        self.show_mask=False
        self.mask_button.configure(text='查看色块')
        self.points=[]
        self.turns=0
        self.quick=False

    def allow_source(self):
        if self.test_link or self.armed or self.link:
            raise ValueError('请先停止并断开串口，再切换图像来源。')

    def restore_ref(self):
        self.allow_source()
        if self.cap:
            self.camera()
        self.clear_experiment()
        self.reset_points()
        self.raw=self.reference
        self.source='示例图' if self.is_sample else '参考照片'
        self.go(0)
        self.note.set('当前使用模拟示例，请先完成相机标定和 A4 平面标定。' if self.is_sample else
                      '已加载标定照片。要看实时画面，请选择摄像头并点击「打开相机」。')

    def import_image(self):
        self.allow_source()
        name=filedialog.askopenfilename(title='载入图片',filetypes=[('照片','*.png *.jpg *.jpeg *.bmp *.tif *.webp')])
        if not name:return
        self.load_photo(Path(name))

    def load_photo(self,path):
        self.allow_source()
        raw=image_in(path)
        if self.cap:self.camera()
        self.clear_experiment()
        self.raw=raw
        self.source=path.name
        self.reset_points()
        self.go(self.tool if self.tool in (1,2,3) else 2)
        self.note.set('已载入本地图片。'+('请点选四角进行识别。' if self.tool==2 else ''))

    def toggle_exposure(self):
        if self.exposure_panel.winfo_manager():
            self.exposure_panel.pack_forget()
        else:
            self.exposure_panel.pack(fill='x',before=self.canvas)
            self.read_camera_exposure()
            self.note.set('滑块调整显示和另存的照片，识别保留原始颜色。拍摄过曝请调相机，纯白区域无法靠调暗恢复颜色。')

    def set_ev(self,value):
        self.ev=round(float(value),1)
        if abs(self.ev_slider.get()-self.ev)>.001:
            self.ev_slider.set(self.ev)
        self.exposure_button.configure(text=f'曝光 {self.ev:+.1f}')
        # Apply exposure in linear light. Do not change measurements, original
        # photographs, binary masks or the frames used to detect the spot.
        rgb=np.arange(256,dtype=float)/255
        linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)*2**self.ev
        srgb=np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)
        self.ev_lut=np.rint(255*srgb).clip(0,255).astype(np.uint8)
        if self.tool>=0:self.paint()

    def display_photo(self,frame):
        if not self.ev or (self.tool==0 and self.show_mask and self.board is not None):
            return frame
        return cv.LUT(frame,self.ev_lut)

    def save_exposed(self):
        if self.frame is None or (self.tool==6 and self.chart) or (self.tool==0 and self.show_mask):
            self.note.set('请先切回正常照片画面。')
            return
        folder=ROOT/'取景记录'/'调光照片'
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_{self.ev:+.1f}EV.png')
        image_out(path,self.display_photo(self.frame))
        self.note.set(f'已另存无标记照片到 取景记录 / 调光照片 / {path.name}')

    def read_camera_exposure(self):
        if self.cap is None:
            self.camera_ev.set('相机未打开')
            return None
        try:
            value=float(self.cap.get(cv.CAP_PROP_EXPOSURE))
        except (cv.error,TypeError,ValueError):
            value=-1
        if not -20<=value<=-2:
            self.camera_ev.set('无法读取，请在手机端调节')
            return None
        self.camera_ev.set(f'相机读数 {value:g}')
        return value

    def may_adjust_camera(self):
        if self.cap is None:
            self.note.set('请先打开相机。已有照片可以直接用滑块调暗。')
            return False
        if self.link or self.armed or self.test_link or self.bg is not None:
            self.note.set('请在连接串口和采背景前调整相机曝光。')
            return False
        return True

    def lower_camera_exposure(self):
        if not self.may_adjust_camera():return
        old=self.read_camera_exposure()
        if old is None:
            self.note.set('未读取到有效的相机曝光值，未改拍摄设置。请在手机端调低曝光或减弱照明。')
            return
        # DirectShow exposure writes select manual exposure. Verify what
        # the driver actually reports instead of assuming set() succeeded.
        ok=self.cap.set(cv.CAP_PROP_EXPOSURE,old-1)
        new=self.read_camera_exposure()
        if not ok or new is None or new>=old:
            self.note.set('未确认相机曝光降低，可能不支持或已到下限。请在手机端调节。')
            return
        self.note.set(f'相机曝光读数 {old:g} → {new:g}。请核对纸片颜色，待画面稳定后再标定。')

    def auto_camera_exposure(self):
        if not self.may_adjust_camera():return
        ok=self.cap.set(cv.CAP_PROP_AUTO_EXPOSURE,1)
        self.read_camera_exposure()
        self.note.set('已请求相机恢复自动曝光，请观察画面。' if ok else '相机未接受自动曝光设置，请在手机端调节。')

    def preferences_path(self):
        return ROOT/'工作台设置.json'

    def load_preferences(self):
        try:
            info=json.loads(self.preferences_path().read_text(encoding='utf8'))
            url=normalize(info.get('network_camera',DEFAULT_URL))
        except (OSError,ValueError,TypeError,AttributeError):
            return
        self.net_url.set(url)

    def save_preferences(self):
        path=self.preferences_path()
        try:
            info=json.loads(path.read_text(encoding='utf8'))
            if not isinstance(info,dict):info={}
        except (OSError,ValueError,TypeError):
            info={}
        info['network_camera']=self.net_url.get().strip()
        try:
            path.write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
        except OSError:
            pass

    def sync_camera_controls(self):
        if self.cap is not None:
            self.cameras.configure(state='disabled')
            self.cam_button.configure(text='关闭相机')
            self.net_entry.configure(state='readonly')
            if self.cap_source=='network':
                self.net_button.configure(text='关闭网络相机',state='normal')
            else:
                self.net_button.configure(text='打开网络相机',state='disabled')
        else:
            self.cameras.configure(state='readonly')
            self.cam_button.configure(text='打开相机')
            self.net_button.configure(text='打开网络相机',state='normal')
            self.net_entry.configure(state='normal')
            self.net_hint.set(self.net_default)
            self.net_notice.configure(fg=MUTED)

    def show_network_message(self, message, ok):
        self.net_hint.set(message)
        self.net_notice.configure(fg=TEAL if ok else '#ac3539')

    def network_camera(self):
        if self.test_link:
            raise ValueError('请先停止测试。')
        if self.cap is not None:
            self.camera()
            return
        if self.link:
            self.connect()
        try:
            url=normalize(self.net_url.get())
            self.note.set('正在连接网络摄像头 '+mask_url(url)+' …')
            self.show_network_message('正在连接 '+mask_url(url)+' …', True)
            self.root.update_idletasks()
            cam=open_network_camera(url)
        except Exception as exc:
            msg=str(exc) or '未知错误'
            self.note.set('网络相机未打开：'+msg)
            self.show_network_message('连接失败，请查看弹窗提示', False)
            self.root.update_idletasks()
            messagebox.showerror('无法打开网络相机', msg, parent=self.root)
            return
        self.cap=cam
        self.cap_source='network'
        self.net_url.set(getattr(cam,'requested_url',url))
        self.save_preferences()
        self.read_camera_exposure()
        self.reset_points()
        self.raw=None
        self.source='网络相机'
        self.hits={}
        self.sync_camera_controls()
        if self.tool==6:
            self.go(0)
        self.redraw()
        mode='快照轮询' if getattr(cam,'mode','')=='snapshot' else '视频流'
        self.show_network_message(f'已连接（{mode}）· 可用此按钮或「关闭相机」关闭', True)
        if not self.link_fault:
            self.note.set(f'等待网络相机画面（{mode}）…')

    def camera(self):
        if self.test_link:
            raise ValueError('请先停止测试。')
        if self.cap and self.link:
            self.connect()
        super().camera()
        self.sync_camera_controls()
        self.read_camera_exposure()
        if not self.cap:
            self.clear_experiment()
        self.reset_points()
        self.raw=None if self.cap else self.reference
        self.source='实时相机' if self.cap else ('示例图' if self.is_sample else '参考照片')
        self.hits={}
        if self.cap and self.tool==6:
            self.go(0)
        self.redraw()
        if not self.link_fault:
            self.note.set('等待相机画面。' if self.cap else '已关闭相机，本次实验结束。重新打开后请新建实验。')

    def tick(self):
        if not self.active:return
        try:
            self.keepalive()
            if self.cap:
                ok,frame=self.cap.read()
                if not ok or frame is None:raise RuntimeError('未收到画面。')
                first=self.raw is None
                self.raw=frame
                if self.tool!=6:self.redraw(fresh=True)
                if first:
                    network=self.cap_source=='network'
                    self.source='网络相机' if network else '实时相机'
                    if not self.link_fault:
                        self.note.set('请按左上、右上、右下、左下点选四角。' if self.preparing else
                                      ('已连接网络相机。实机定位请先新建本次实验。' if network else
                                       '已连接相机。实机定位请先新建本次实验。'))
        except Exception as exc:
            self.stop(reason='runtime_error')
            if self.link:self.connect()
            if self.cap:self.camera()
            if not self.link_fault:self.note.set('实时画面已暂停。'+str(exc))
        finally:
            if self.active:self.root.after(40 if self.cap else 160,self.tick)

    def redraw(self, *, fresh=False):
        i=self.tool
        self.source_text.set(self.source[:26])
        self.device.set('')
        self.readout.set('')
        self.frame=self.raw
        if i==6:
            self.source_text.set(('偏差对比' if self.chart else '仿真输入')+' · '+self.folder.name)
            self.frame=self.ref_image
            self.numbered=dict(enumerate(self.ref,1))
            self.device.set(f'{len(self.ref)} 个参考图形')
            self.readout.set('本页仅展示参考照片和仿真结果，不会发送串口指令。')
        elif i==5:
            if self.live_ready() and self.raw is not None:
                if fresh or not self.armed:
                    self.update_frame(self.raw)
                else:
                    self.frame=self.rect(self.raw)
                    self.paint()
                return
            self.source_text.set('历史预览 · 尚未标定本次平面' if self.cap else ('示例图' if self.is_sample else '参考照片'))
            self.frame=self.ref_image
        elif self.raw is None:
            self.numbered={}
            self.update_rows()
        else:
            size=self.raw.shape[1::-1]
            self.device.set(f'{size[0]} × {size[1]} px')
            if i in (0,2):
                self.recognize(size)
            elif i==1:
                self.readout.set('请让棋盘完整入镜。采集成功后会显示已采集的张数。')
            elif i==3:
                self.readout.set('当前平面  '+self.folder.name+'    ·    棋盘格四边需对齐底纸。')
            elif i==4:
                self.readout.set('请在现场观察运动。画面来源为「参考照片」时不会随云台更新。')
        self.paint()

    def recognize(self,size):
        plane=self.tool==2
        if plane or self.quick:
            calibrated=self.lens and self.lens.size==size
            self.corrected=self.lens.undistort(self.raw) if calibrated else self.raw
            self.frame=np.ascontiguousarray(np.rot90(self.corrected,-self.turns))
            self.plane_hint.set(('已去畸变  ·  '+self.intrinsic.parent.name) if calibrated else
                                '无匹配的镜头内参，仅可临时预览。')
            n=len(self.points)
            self.point_text.set(f'{n} / 4   ·   '+('四角齐全' if n==4 else '下一点  '+CORNERS[n]))
            if n<4:
                self.numbered={}
                self.board=None
                self.rejected=[]
                self.readout.set('点击 A4 纸张边缘的交点。')
                return
            self.board=cv.warpPerspective(self.frame,projection(self.points),BOARD)
        elif (self.cap and not self.live_ready()) or size!=self.rect.size or (self.is_sample and self.raw is not self.reference):
            self.numbered={}
            self.rejected=[]
            self.board=None
            self.update_rows()
            self.readout.set('请进入「A4 平面标定」点选四角并预览或保存。' if self.preparing else
                             '当前画面没有可用的平面标定。实机请先点「新建本次实验」。')
            return
        else:
            self.board=self.rect(self.raw)
        self.rejected=[]
        anchors=self.confirmations if plane or self.quick else self.rect.confirmations
        hits,self.mask=find_paper(self.board,preview_mode=MODES[self.method.get()],
                                  rejected=self.rejected,confirmations=anchors)
        self.frame=cv.cvtColor(self.mask,cv.COLOR_GRAY2BGR) if self.show_mask and not plane else self.board
        fixed={} if plane or self.quick else match(self.ref,hits)
        used={id(h) for h in fixed.values()}
        extra=sorted((h for h in hits if id(h) not in used),key=lambda h:(h.center[1],h.center[0]))
        self.numbered={**fixed,**{f'T{k}':obj for k,obj in enumerate(extra,1)}}
        if plane:
            self.device.set(f'校正预览  ·  {len(hits)} 个图形')
        else:
            self.update_rows()
            self.device.set('临时四角' if self.quick else f'固定编号   {len(fixed)} / {len(self.ref)}')
        self.readout.set('    '.join(f'{name}  {sum(h.kind==k for h in hits)}' for k,name in NAMES.items())
                         if hits else '未找到图形。请检查四角、光照或更换识别模式。')
        if self.method.get()==GLARE_MODE:
            recovered=sum(h.recovered for h in hits)
            self.readout.set(self.readout.get()+f'    自动补识别 {recovered} 张    排除亮斑候选 {len(self.rejected)} 处')
        elif self.rejected or any(h.confirmed for h in hits):
            hint='点橙框确认纸片，点绿框撤销' if plane else '在 A4 平面标定页核对'
            self.readout.set(self.readout.get()+f'   发白待核对 {len(self.rejected)} 处  ·  {hint}')
        if plane and self.confirmations and MODES[self.method.get()]=='color':
            found=sum(h.confirmed for h in hits)
            self.point_text.set(f'四角齐全  ·  手动确认匹配 {found} / {len(self.confirmations)}')

    def update_rows(self):
        table=self.listing
        self.stats.set(f'共 {len(self.numbered)} 个   ·   {len({h.kind for h in self.numbered.values()})} 种形状')
        keys=[str(k) for k in self.numbered]
        for old in table.get_children():
            if old not in keys:table.delete(old)
        for j,(key,h) in enumerate(self.numbered.items()):
            values=(str(key).zfill(2),NAMES[h.kind],*(f'{x:.1f}' for x in h.center))
            if table.exists(str(key)):
                table.item(str(key),values=values)
                table.move(str(key),'',j)
            else:table.insert('',j,iid=str(key),values=values)
        if self.chosen not in keys:self.chosen=None

    def choose_row(self,event=None):
        selection=self.listing.selection()
        if selection and self.tool==0:
            self.chosen=selection[0]
            if self.chosen.isdigit():self.target.current(int(self.chosen)-1)
            self.paint()

    def pick(self,key):
        self.listing.selection_set(str(key))
        self.listing.see(str(key))
        self.choose_row()

    def paint(self,spot=None,*,clean=None):
        if self.tool<0:return
        if self.tool==5:return super().paint(spot,clean=clean)
        c=self.canvas
        c.delete('all')
        w,h=c.winfo_width(),c.winfo_height()
        if w<2 or h<2:return
        if self.tool==6 and self.chart:
            self.draw_comparison(w,h)
            return
        if self.frame is None:
            c.create_text(w/2,h/2,text='等待相机画面…',fill='white')
            return
        fh,fw=self.frame.shape[:2]
        self.scale=min(w/fw,h/fh)
        W,H=max(1,round(fw*self.scale)),max(1,round(fh*self.scale))
        self.origin=np.array([(w-W)//2,(h-H)//2])
        buf=cv.imencode('.ppm',self.display_photo(cv.resize(self.frame,(W,H))))[1]
        self.photo=tk.PhotoImage(data=buf.tobytes(),format='PPM')
        c.create_image(*self.origin,image=self.photo,anchor='nw')
        if self.tool==2 and len(self.points)<4:
            points=[np.asarray(p)*self.scale+self.origin for p in self.points]
            if len(points)>1:c.create_line(*np.ravel(points),width=2,fill=MINT)
            for j,(x,y) in enumerate(points,1):
                c.create_oval(x-5,y-5,x+5,y+5,fill=MINT)
                c.create_text(x+14,y-12,text=j,fill='white')
        elif self.tool in (0,2,6):
            if self.tool in (0,2) and self.method.get()=='仅彩色纸片' and (self.tool==2 or not self.show_mask):
                for hit in getattr(self,'rejected',[]):
                    outline=(hit.contour[:,0]*self.scale+self.origin).ravel()
                    c.create_polygon(*outline,fill='',outline='#ff922f',width=3,dash=(6,3))
                    x,y=hit.center*SCALE*self.scale+self.origin
                    c.create_oval(x-10,y-10,x+10,y+10,fill=NAV,outline='#ffad52')
                    c.create_text(x,y,text='?',font=('Segoe UI',10,'bold'),fill='#ffad52')
            for key,hit in self.numbered.items():
                x,y=hit.center*SCALE*self.scale+self.origin
                selected=self.tool==0 and self.chosen==str(key)
                manual=hit.confirmed and self.tool in (0,2)
                color=MINT if selected or manual else ('#66d9ff' if hit.recovered else
                                                       '#ffe4a3' if isinstance(key,str) else '#ffffff')
                outline=(hit.contour[:,0]*self.scale+self.origin).ravel()
                c.create_polygon(*outline,fill='',outline=color,width=3 if selected or manual else 1)
                c.create_oval(x-3,y-3,x+3,y+3,fill=NAV,outline='white')
                tx=min(w-20,x+23)
                ty=max(13,y-21)
                c.create_rectangle(tx-16,ty-11,tx+16,ty+11,fill=NAV,outline=color)
                c.create_text(tx,ty,text=str(key).zfill(2),font=('Segoe UI',10,'bold'),fill=color)

    def click(self,event):
        if self.tool==5:return self.select(event)
        if self.frame is None or not hasattr(self,'origin'):return
        pt=(np.array([event.x,event.y])-self.origin)/self.scale
        if min(pt)<0 or np.any(pt>=self.frame.shape[1::-1]):return
        if self.tool==2 and len(self.points)<4:
            def add():
                if self.cap and not self.preparing:
                    raise ValueError('请先点「新建本次实验」，再用当前相机画面标定。')
                if len(self.points)==3:projection(self.points+[pt])
                self.points.append(pt)
                self.redraw()
            self.guard(add)
        elif self.tool==2 and MODES[self.method.get()]=='color':
            for h in [*self.rejected, *self.numbered.values()]:
                if cv.pointPolygonTest(h.contour,tuple(pt),False)<0:
                    continue
                if h.confirmed:
                    self.confirmations=[a for a in self.confirmations if not h.near(a)]
                    self.note.set('已撤销手动确认。仍符合颜色条件的纸片会自动识别。')
                elif any(h is r for r in self.rejected):
                    self.confirmations.append(h.anchor())
                    self.note.set(f'已手动确认{NAMES[h.kind]}。若点到反光，请再点一次撤销。')
                self.redraw()
                return
        elif self.tool==0:
            for key,h in self.numbered.items():
                delta=(pt-h.center*SCALE)*self.scale
                if np.linalg.norm(delta)<16 or np.linalg.norm(delta-[23,-21])<15 or cv.pointPolygonTest(h.contour,tuple(pt),False)>=0:
                    self.pick(key)
                    return

    def open_shape_keys(self):
        self.go(5)
        self.tabs.select(2)
        self.closed.set(True)
        self.canvas.focus_set()
        self.note.set('1 三角形 · 2 正方形 · 3 圆形 · 4 五角星。松开再按同一个键，切换到下一张同类纸片。')

    def shortcut(self,event):
        if isinstance(event.widget,(ttk.Entry,ttk.Combobox)):return
        if event.keysym.lower()=='l' and not (event.state & 0x0004):
            if event.keycode not in self.held_digits:
                self.held_digits.add(event.keycode)
                self.guard(self.toggle_laser)
            return 'break'
        if event.keysym.lower()=='c' and self.tool in (1,3):
            self.guard(self.snap if self.tool==1 else self.verify)
        elif event.char and event.char in '0123456789':
            n=int(event.char) or 10
            if self.tool==0 and n in self.numbered:self.pick(n)
            if self.tool==5:
                return self.number_key(event)

    def toggle_mask(self):
        self.show_mask=not self.show_mask
        self.mask_button.configure(text='返回识别图' if self.show_mask else '查看色块')
        self.redraw()

    def print_board(self):
        path=ROOT/'output'/'pdf'/PDF
        os.startfile(str(path if path.exists() else ASSETS/PDF))

    def reset_capture(self):
        self.views=[]
        self.capture_folder=None
        self.bar['value']=0
        self.chess_label.set('新采集   0 / 12')
        self.note.set('已开始新一组。原有照片和内参保持不变。')

    def snap(self):
        if self.raw is None or self.raw is self.reference:
            raise ValueError('请打开相机或载入棋盘格照片。')
        size=self.raw.shape[1::-1]
        if self.views and self.capture_size!=size:
            raise ValueError('本组图片尺寸不一致，请重新选图或开始新一组。')
        points=chess.inspect_frame(self.raw,self.views)
        if not self.views:
            self.capture_size=size
            self.capture_folder=new_folder('标定记录')
            (self.capture_folder/'chess').mkdir()
        n=len(self.views)+1
        image_out(self.capture_folder/'chess'/f'{n:02d}.png',self.raw)
        self.views.append(points)
        self.chess_label.set(f'已采集   {n} / 12')
        self.bar['value']=min(n,12)
        self.note.set('已采集 54 个角点。'+('可以计算内参了。' if n>=12 else '请移动棋盘格后再采集。'))

    def solve(self):
        if len(self.views)<12:raise ValueError('请先采集至少 12 张有效照片。')
        rms=chess.solve(self.capture_folder,self.views,self.capture_size)
        self.clear_experiment()
        self.set_lens(self.capture_folder/'intrinsic.npz')
        self.reset_points()
        self.note.set(f'内参已保存，RMS {rms:.3f} px。请重新标定平面后再用于识别。')

    def rotate(self):
        self.turns=(self.turns+1)%4
        self.clear_plane()

    def undo_corner(self):
        self.confirmations=[]
        if self.points:self.points.pop()
        self.quick=False
        self.redraw()

    def clear_plane(self):
        self.confirmations=[]
        self.points=[]
        self.quick=False
        self.redraw()

    def clear_confirmations(self):
        self.confirmations=[]
        self.redraw()
        self.note.set('已清空手动确认，保留四角和自动识别结果。')

    def quick_view(self):
        if len(self.points)!=4 or self.raw is None:raise ValueError('请先点选四角。')
        self.quick=True
        self.go(0)
        self.note.set('仅预览，标定记录没有更改。点击「参考照片」可恢复。')

    def save_images(self,path):
        image_out(path/'原图.png',self.raw)
        image_out(path/'校正画面.png',self.board)
        image_out(path/'颜色分割.png',self.mask)
        preview=annotate(self.board,list(self.numbered.values()))
        with (path/'纸片坐标.csv').open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.writer(stream)
            writer.writerow(['编号','图形','X_mm','Y_mm'])
            for k,h in self.numbered.items():
                writer.writerow([k,NAMES[h.kind],*(round(v,3) for v in h.center)])
                x,y=np.rint(h.center*SCALE).astype(int)
                cv.putText(preview,str(k),(max(x-32,0),y+21),cv.FONT_HERSHEY_SIMPLEX,.6,(100,255,220),2)
        image_out(path/'识别预览.png',preview)
        (path/'识别模式.txt').write_text(self.method.get(),encoding='utf8')

    def save_result(self):
        if self.raw is None or self.board is None:raise ValueError('请先打开画面并完成四角定位。')
        out=new_folder('取景记录')
        self.save_images(out)
        (out/'来源.txt').write_text(self.source+'\n'+('临时四角' if self.quick else self.folder.name),encoding='utf8')
        self.note.set('已保存图片和纸片坐标 CSV 到 取景记录 / '+out.name)

    def commit_plane(self):
        self.allow_source()
        if self.raw is None or len(self.points)!=4:raise ValueError('请先点选四角。')
        if not self.lens or self.raw.shape[1::-1]!=self.lens.size:
            raise ValueError('请先标定当前相机分辨率的内参，或选择仅预览。')
        if self.is_sample and self.raw is self.reference:raise ValueError('请使用实际相机或照片。')
        live=self.cap is not None
        if live:
            if not self.preparing or self.tool!=2:
                raise ValueError('请先从图形识别页新建本次实验，再用实时画面点选四角。')
            source=self.cap
            previous=list(self.numbered.values())
            summary=f'{self.method.get()} · 共 {len(previous)} 张'
            if self.method.get()==GLARE_MODE:
                summary+=f'，其中自动补识别 {sum(h.recovered for h in previous)} 张'
            elif MODES[self.method.get()]=='color':
                summary+=f'，含手动确认 {sum(h.confirmed for h in previous)} 张，未计入的橙框 {len(self.rejected)} 处'
            if not messagebox.askokcancel('确认本次相机与内参',
                summary+'。请核对数量。\n'
                f'当前内参 {self.intrinsic.parent.name}，分辨率 {self.lens.size[0]} × {self.lens.size[1]}。\n'
                '请确认相机、镜头、变焦与裁切设置匹配，且四角和纸片完整。\n'
                '只移动机位可以沿用内参。设置变化请取消并重新做相机标定。',default='cancel'):
                return
            if self.cap is not source or not self.preparing or self.raw is None:
                raise ValueError('相机已变化，请重新建实验。')
            self.redraw()
            if not self.numbered:
                raise ValueError('未识别到纸片，请检查四角和识别模式后重新保存。')
            current=list(self.numbered.values())
            if len(current)!=len(previous) or len(match(previous,current,tolerance=3))!=len(previous):
                raise ValueError('确认期间纸片数量、形状或位置变化，请等画面稳定后再核对保存。')
        anchors=self.confirmations if MODES[self.method.get()]=='color' else []
        if sum(h.confirmed for h in self.numbered.values())!=len(anchors):
            raise ValueError('有手动确认的纸片已不匹配。请检查画面或清空手动确认后重新点选。')
        out=new_folder('平面标定记录')
        clicks=original_corners(self.points,self.turns,self.lens.size)
        H=cv.getPerspectiveTransform(clicks,BOARD_CORNERS)
        self.numbered=dict(enumerate(self.numbered.values(),1))
        self.save_images(out)
        image_out(out/'去畸变.png',self.corrected)
        shutil.copyfile(self.intrinsic,out/'intrinsic.npz')
        np.savez(out/'table.npz',H=H,clicks=clicks,size=self.lens.size,turns=self.turns,
                 source=self.intrinsic.parent.name,confirmations=json.dumps(anchors))
        self.apply_profile(out)
        if live:
            self.live_plane=out
            self.live_camera=source
            self.folder_label.set('本次实验\n'+out.name[:15].replace('_',' · ',1))
            self.experiment_text.set(f'本次已识别 {len(self.ref)} 张纸片。采集无光背景后点击「开始自动标定」。')
            self.create_temporary()
            self.tabs.select(1)
            self.go(5)
            self.note.set(f'本次识别 {len(self.ref)} 张纸片，已新建空白十二点记录。核对编号，连接串口后关光采背景。')
            return
        self.note.set(f'已保存并应用新平面，固定编号共 {len(self.ref)} 个。'+
                      ('' if self.ref else '需要固定编号时，请用带纸片的画面重新标定。'))

    def apply_profile(self,folder):
        self.allow_source()
        picture,refs=load_reference(folder)
        rect=Rectifier(folder/'intrinsic.npz',folder/'table.npz')
        self.rect,self.ref_image,self.ref=rect,picture,refs
        self.folder=folder
        self.mode=saved_mode(folder/'table.npz')
        self.load_settings()
        self.reset_points()
        if not self.cap:
            self.raw=self.reference
            self.source='参考照片'
        self.go(0)

    def verify(self):
        if self.cap:self.require_live()
        if self.is_sample:raise ValueError('请先保存实际的 A4 平面标定。')
        if self.raw is None:raise ValueError('请先打开画面。')
        rows=check(self.raw,self.rect)
        err=rows[:,-1]
        result=f'54 点均方根误差 {np.sqrt(np.mean(err**2)):.2f} mm\n最大误差 {err.max():.2f} mm'
        out=new_folder('平面精度检查')
        image_out(out/'检查原图.png',self.raw)
        image_out(out/'校正画面.png',self.rect(self.raw))
        np.savetxt(out/'calibration_check.csv',rows,fmt='%.6f',delimiter=',',comments='',
                   header='u,v,x_mm,y_mm,measured_x_mm,measured_y_mm,error_mm')
        (out/'结果.txt').write_text(f'平面标定记录 {self.folder.name}\n{result}\n仅反映棋盘区域的平面检查结果。',
                                     encoding='utf-8-sig')
        self.validation.set(result)
        self.note.set('精度检查已保存到 平面精度检查 / '+out.name)

    def switch_record(self):
        folder=next((p for p in profiles() if p.name==self.records.get()),None)
        if folder is None:raise ValueError('请选择本机保存的平面记录。')
        if self.cap:self.camera()
        self.apply_profile(folder)

    def open_dir(self,sub):
        path=ROOT/sub
        path.mkdir(exist_ok=True)
        os.startfile(str(path))

    def summary(self):
        self.report_info.set('尚未生成报告。')
        self.comparison={}
        self.chart=False
        self.compare_button.configure(state='disabled',text='查看偏差对比')
        path=self.report.with_name('仿真对比.csv')
        if not path.exists() or not self.ref:return
        groups={}
        try:
            with path.open(encoding='utf-8-sig') as stream:
                for row in csv.DictReader(stream):
                    series=groups.setdefault(row['mode'],[])
                    if int(row['number'])!=len(series)+1:raise ValueError()
                    series.append(float(row['model_mm']))
            if len(groups)!=3 or any(len(v)!=len(self.ref) or not np.isfinite(v).all() for v in groups.values()):
                raise ValueError()
        except (OSError,TypeError,ValueError,KeyError,csv.Error):
            self.report_info.set('历史数据不完整，请重新运行仿真。')
            return
        self.comparison=groups
        self.chart=True
        self.compare_button.configure(state='normal',text='查看参考照片')
        self.report_info.set('平均误差  ·  仿真值\n'+'\n'.join(f'{k}   {np.mean(v):.2f} mm' for k,v in groups.items()))

    def toggle_chart(self):
        self.chart=not self.chart
        self.compare_button.configure(text='查看参考照片' if self.chart else '查看偏差对比')
        self.redraw()

    def run_demo(self):
        if not self.ref:raise ValueError('当前平面没有纸片，请选择其他记录。')
        self.report=generate(self.folder)
        self.summary()
        self.redraw()
        self.note.set('离线仿真完成，已保存对比表与交互报告。')

    def open_report(self):
        if not self.report.exists():self.run_demo()
        os.startfile(str(self.report))

    def connect(self):
        if not self.link:self.require_live()
        if not self.link and (self.tool!=5 or self.is_sample or not self.ref or self.test_link):
            raise ValueError('请先在实景中保存带纸片编号的平面标定。')
        super().connect()
        self.paint()

    def test_move(self,kind):
        if self.tool!=4 or self.link or self.test_link:raise ValueError('请先结束当前测试。')
        name=self.test_port.get()
        if not name or name not in [p.device for p in comports() if p.vid is not None]:
            raise ValueError('请选择在线的 UNO 串口。')
        home=(90,90)
        s=TEST_STEP
        path={'center':[home],'yaw':[home,(90+s,90),home],'pitch':[home,(90,90-s),home],
              'repeat':[home,(90-s,90),home,(90+s,90),home]}[kind]
        jumps=[max(abs(p[0]-q[0]),abs(p[1]-q[1])) for p,q in zip(path,path[1:])] or [0]
        self.test_hold=int(450+1000*slew_time(max(jumps)))
        if not messagebox.askokcancel('无光测试 · '+name,
           '确认光源已断电、供电接线已固定、手和线缆已离开转动范围。测试会先回中。是否继续？',default='cancel'):return
        if self.cap:self.camera()
        self.test_link=Link(name)
        self.link_fault=False
        self.test_port.configure(state='disabled')
        self.test_link.stop()
        self.motor_msg.set('已连接 '+name+'，即将开始测试。')
        self.pending=self.root.after(250,lambda:self.guard(lambda:self.test_step(path)))

    def test_step(self,path):
        self.pending=None
        if self.tool!=4 or not self.test_link:return
        if not path:
            self.stop()
            if not self.link_fault:self.motor_msg.set('回中与停止已收到回执。请观察支架实际位置。')
            return
        point=path[0]
        self.test_link.arm()
        self.test_link.move(point)
        self.motor_msg.set(f'已收到回执   {point[0]}° / {point[1]}°')
        def pause():
            self.pending=None
            if self.test_link:
                self.test_link.stop()
                self.pending=self.root.after(450,lambda:self.guard(lambda:self.test_step(path[1:])))
        self.pending=self.root.after(self.test_hold,lambda:self.guard(pause))

    def stop(self,event=None,reason='user_stop'):
        if self.pending:
            self.root.after_cancel(self.pending)
            self.pending=None
        if self.test_link:
            link,self.test_link=self.test_link,None
            try:
                link.stop()
                self.motor_msg.set('已停止测试，串口已关闭。')
            except Exception as exc:
                self.link_fault=True
                self.motor_msg.set('未收到停止回执。')
                self.note.set('请断开舵机电源。'+str(exc))
            finally:
                link.port.close()
                self.test_port.configure(state='readonly')
        super().stop(event,reason)


def enable_dpi_awareness():
    """Let the frozen exe use real pixels so the window fits above the taskbar."""
    if sys.platform!='win32':return
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def main():
    test='--self-test' in sys.argv
    log=ROOT/('工作台自检.txt' if test else '工作台错误日志.txt')
    enable_dpi_awareness()
    try:
        root=tk.Tk()
        if test:root.withdraw()
        app=Studio(root,scan=not test)
        if test:
            def fail(*args):raise args[1]
            root.report_callback_exception=fail
            app.canvas.winfo_width=lambda:720
            app.canvas.winfo_height=lambda:510
            count=len(app.numbered)
            for i in (1,2,3,4,5,6,0):
                app.go(i)
                root.update_idletasks()
            app.open_shape_keys()
            root.update_idletasks()
            from stage3 import SHAPE_KEYS
            keys=[]
            for key,kind in SHAPE_KEYS.items():
                if kind not in app.by_shape:
                    continue
                e=tk.Event()
                e.char=e.keysym=key
                e.state=0
                e.keycode=ord(key)
                e.widget=app.canvas
                ids=[n for n,h in enumerate(app.ref,1) if h.kind==kind]
                visited=[]
                for expected in ids+ids[:1]:
                    app.shortcut(e)
                    app.release_number(e)
                    if (app.target.current()!=expected-1 or app.preview_point is None
                            or np.linalg.norm(app.preview_point-app.ref[expected-1].center)>2
                            or app.armed or app.trial):
                        raise RuntimeError(f'按键 {key} 模拟失败，预期 {expected} 号：{app.note.get()}')
                    visited.append(str(app.target.current()+1))
                keys.append(f'{key}={kind}#'+'>'.join(visited))
            app.go(0)
            app.toggle_mask()
            app.toggle_mask()
            if count!=len(app.ref) or app.cap or app.link or app.test_link or not app.photo:
                raise RuntimeError('识别结果或连接状态异常')
            app.new_experiment()
            root.update_idletasks()
            if (app.tool!=2 or not app.preparing or app.live_ready() or app.raw is not None
                    or app.points or app.hits or app.bg is not None or app.field or app.armed):
                raise RuntimeError('新实验未清空现场数据')
            app.close()
            net=normalize(app.net_url.get())
            from vision import find_spot, suppress_halo
            bg=np.full((120,150,3),40,np.uint8)
            glow=bg.copy()
            cv.ellipse(glow,(78,60),(23,15),0,0,360,(75,80,230),-1)
            cv.circle(glow,(72,60),5,(245,245,255),-1)
            point=find_spot(glow,bg,None)
            if (point is None or np.linalg.norm(point-[24,20])>.1 or
                    not np.array_equal(suppress_halo(glow,bg,point),bg)):
                raise RuntimeError('抗光晕检测自检失败')
            from auto_calibration import AutoCalibration, StartSweep, select_marks
            from stage3_core import Field
            with tempfile.TemporaryDirectory() as directory:
                field=Field(app.folder,None,Path(directory))
                field.new()
                marks,backup=select_marks(np.zeros((BOARD[1],BOARD[0],3),np.uint8),[],alternatives=True)
                field.set_plan(marks)
                auto=AutoCalibration(field,backup)
                from control import Mount
                from spot_mount import _predict
                fixture=Mount(-107,117,177,76,122.8,-1,1)
                scan=StartSweep()
                if set(map(tuple,scan.path))!={(x,y) for x in range(60,121,5) for y in range(90,136,5)}:
                    raise RuntimeError('搜索行程验证失败')
                from control import valid_xy
                cmd=np.array([90.,90.])
                while not valid_xy(_predict(fixture,*cmd),24):
                    cmd=scan.next_pose(cmd)
                for _ in range(140):
                    cmd=auto.advance(_predict(fixture,*cmd),cmd)
                    if cmd is None:break
                field.finalize()
            log.write_text(f'OK | {app.folder.name} | {count} shapes | 7 pages | offline | fresh session | Broyden | anti-halo | sweep 60-120 pitch 90-135 | auto-cal 12/12 | '+', '.join(keys)+f' | net={net}',encoding='utf8')
        else:
            root.mainloop()
    except Exception:
        log.write_text(traceback.format_exc(),encoding='utf8')
        if not test:messagebox.showerror('工作台启动失败','请查看 '+str(log))
        raise


if __name__=='__main__':
    main()
