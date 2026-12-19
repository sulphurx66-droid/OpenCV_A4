"""Desktop console for the closed A4 teaching bench. Starts with a saved photograph."""
import os
import time
import tkinter as tk
from tkinter import messagebox, ttk
from collections import deque
from datetime import datetime
import json

import cv2 as cv
import numpy as np
from cv2_enumerate_cameras import enumerate_cameras
from serial.tools.list_ports import comports

from app import Link, Trial, write_log
from control import Mount, SCALE, SETTLE, feasible, nominal_commands, slew_time, valid_xy
from fixed_board import latest, load_reference, match
from stage3_core import DATA, Field, MARKS, unique_stable, write_csv, run_demo
from spot_mount import MarkMismatch
from auto_calibration import AutoCalibration, StartSweep, select_marks
from vision import AmbiguousSpot, Rectifier, find_spot, find_paper, saved_mode, suppress_halo

NAMES = dict(circle='圆形',square='正方形',triangle='三角形',star='五角星')
SHAPE_KEYS = {'1':'triangle','2':'square','3':'circle','4':'star'}


class Bench:
    def init_state(self, root, folder=None):
        self.root = root
        self.folder = folder or latest()
        self.ref_image, self.ref = load_reference(self.folder)
        self.rect = Rectifier(self.folder/'intrinsic.npz',self.folder/'table.npz')
        self.mode = saved_mode(self.folder/'table.npz')
        self.cap = self.link = self.bg = self.trial = self.field = None
        self.cap_source = None
        self.armed = False
        self.active = True
        self.trace = []
        self.samples = deque(maxlen=5)
        self.calibration = self.plan = None
        self.sweep = None
        self.backups = {}
        self.hits = {}
        self.command = np.array([90.,90.])
        self.last_move = self.last_ping = 0.
        self.laser_on = False
        self.link_fault = False
        self.freeze_until = 0.
        self.lost = 0
        self.frame = self.ref_image
        self.preview_point = None
        self.held_digits = set()
        self.sequence = False
        self.key_deadline = 0.
        self.last_frame = 0.
        self._keepalive_failures = 0

    def __init__(self, root):
        self.init_state(root)
        root.title('阶段三   /   A4 视觉与云台联调')
        root.geometry(f'{min(1210,root.winfo_screenwidth()-36)}x{min(820,root.winfo_screenheight()-92)}')
        root.minsize(910,585)
        root.configure(bg='#edf2f4')
        root.option_add('*Font', ('Microsoft YaHei UI',10))
        style = ttk.Style(root)
        style.configure('TButton',padding=(5,4),font=('Microsoft YaHei UI',10))
        style.configure('TNotebook.Tab',padding=(8,5))
        head = tk.Frame(root,bg='#102f3c',padx=15,pady=10)
        head.pack(fill='x')
        tk.Label(head,text='A4  /  视觉与云台联调',bg='#102f3c',fg='white',
                 font=('Microsoft YaHei UI',14,'bold')).pack(side='left')
        self.device = tk.StringVar()
        tk.Label(head,textvariable=self.device,bg='#102f3c',fg='#89e2d6').pack(side='right')
        frame = tk.Frame(root,bg='#edf2f4')
        frame.pack(fill='both',expand=True,padx=12,pady=10)
        self.note = tk.StringVar(value='当前显示已保存的照片。可先查看仿真对比，不会启动设备。')
        tk.Label(root,textvariable=self.note,anchor='w',bg='#d9e9ee',fg='#123946',pady=9,
                 padx=14,wraplength=870,justify='left').pack(side='bottom',fill='x')
        right = tk.Frame(frame,bg='#edf2f4',width=355)
        right.pack(side='right',fill='y',padx=(10,0))
        right.pack_propagate(False)
        left = tk.Frame(frame,bg='#edf2f4')
        left.pack(side='left',expand=True,fill='both')
        row = tk.Frame(left,bg='#edf2f4')
        row.pack(fill='x',pady=(0,7))
        self.cameras = ttk.Combobox(row,state='readonly',width=22)
        self.cameras.pack(side='left',fill='x',expand=True)
        self.btn(row,'刷新',self.refresh).pack(side='left',padx=3)
        self.cam_button = self.btn(row,'打开相机',self.camera)
        self.cam_button.pack(side='left')
        self.btn(row,'仿真对比',self.demo).pack(side='left',padx=(3,0))
        self.canvas = tk.Canvas(left,bg='#132a32',highlightthickness=0)
        self.canvas.pack(fill='both',expand=True)
        self.canvas.bind('<Button-1>',self.select)
        self.canvas.bind('<Configure>',lambda _:self.paint())
        self.readout = tk.StringVar()
        tk.Label(left,textvariable=self.readout,anchor='w',bg='#edf2f4',fg='#15495e',
                 justify='left',pady=5).pack(fill='x')
        self.tabs=ttk.Notebook(right)
        self.tabs.pack(fill='both',expand=True)
        self.pages = [ttk.Frame(self.tabs,padding=9) for _ in range(3)]
        for page,name in zip(self.pages,['1  安装','2  自动标定','3  定位']):
            self.tabs.add(page,text=name)
        self.tabs.bind('<<NotebookTabChanged>>', self.page_changed)
        self.setup_pages()
        self.refresh()
        self.canvas.focus_set()
        root.bind('<Escape>', self.stop)
        root.bind('<KeyPress>', self.laser_key, add='+')
        root.bind('<KeyPress>', self.number_key, add='+')
        root.protocol('WM_DELETE_WINDOW',self.close)
        root.update_idletasks()
        right.configure(width=max(355,self.tabs.winfo_reqwidth()+5))
        root.after(40,self.tick)

    def btn(self, parent, text, action):
        return ttk.Button(parent,text=text,command=lambda:self.guard(action),width=max(6,len(text)+2))

    def guard(self, action):
        try:
            action()
        except Exception as exc:
            self.stop(reason='runtime_error')
            if not self.link_fault:
                self.note.set(f'已暂停 · {exc}')

    def setup_pages(self):
        cfg, marks, run = self.pages
        def hint(page, message):
            ttk.Label(page,text=message,wraplength=316,justify='left').pack(anchor='w',pady=4)
        hint(cfg,'单位为 mm 和度。左上角为原点，右为 +X，下为 +Y。左侧安装的 X 填负值。')
        self.entries = {}
        grid=ttk.Frame(cfg)
        grid.pack(fill='x')
        grid.columnconfigure(1,weight=1)
        fields = [('x','轴心投影 X',''),('y','轴心投影 Y',''),('h','有效光源高度 H',''),
                  ('yaw_zero','朝 +X 时偏航角','90'),('down','中位时实际下俯角',''),
                  ('yaw_sign','偏航方向 ±1','1'),('pitch_sign','俯仰方向 ±1','1')]
        for i,(k,caption,value) in enumerate(fields):
            ttk.Label(grid,text=caption).grid(row=i,column=0,sticky='w',pady=2)
            var=tk.StringVar(value=value)
            ttk.Entry(grid,textvariable=var,width=10).grid(row=i,column=1,sticky='ew',padx=6)
            self.entries[k]=var
        self.btn(cfg,'临时摆位 · 免填尺寸采十二点',self.create_temporary).pack(fill='x',pady=(8,3))
        self.btn(cfg,'新建现场记录',self.create).pack(fill='x',pady=(0,3))
        if hasattr(self,'new_experiment'):
            self.btn(cfg,'新建本次实验 · 重选四角',self.new_experiment).pack(fill='x')
        else:
            self.btn(cfg,'继续最近一次记录',self.resume).pack(fill='x')
        hint(cfg,'手填安装参数仅用于几何解算，不改变搜索角度。调试用 LED，正式演示限封闭教学设备。')
        self.session_text=tk.StringVar(value='尚未建立现场记录')
        ttk.Label(cfg,textvariable=self.session_text,wraplength=300).pack(anchor='w',pady=4)
        self.mark=tk.IntVar(value=0)
        hint(marks,'① 连接串口，关光采背景。\n② 核对扫描范围，点击开始。')
        hint(marks,StartSweep.description+'\n每步 5°，逐行往返，找到稳定光斑后停止扫描。')
        self.auto_button=self.btn(marks,'开始自动标定',self.start_calibration)
        self.auto_button.pack(fill='x',pady=5)
        self.auto_bar=ttk.Progressbar(marks,maximum=len(MARKS))
        self.auto_bar.pack(fill='x',pady=3)
        self.progress=tk.StringVar(value='等待采集无光背景')
        ttk.Label(marks,textvariable=self.progress,wraplength=308).pack(anchor='w',pady=4)
        hint(marks,'自动避开彩纸和亮斑，采集 12 点后自动停止并拟合。绿色为已完成，白色为当前点。Esc 可随时停止。')
        ttk.Separator(marks).pack(fill='x',pady=6)
        hint(marks,'仅起步时搜索一次，找到稳定光斑即转入标定。下方点动仅供停止自动流程后调整。')
        row = ttk.Frame(marks)
        row.pack(fill='x',pady=5)
        self.step = tk.StringVar(value='0.3')
        ttk.Label(row,text='点动步幅').pack(side='left')
        for v in ('0.1','0.3','1.0'):
            ttk.Radiobutton(row,text=v+'°',value=v,variable=self.step).pack(side='left',padx=4)
        for label,axis in [('偏航',0),('俯仰',1)]:
            row=ttk.Frame(marks)
            row.pack(fill='x',pady=1)
            for sign,sym in [(-1,'－'),(1,'＋')]:
                self.btn(row, label+sym,lambda a=axis,s=sign:self.jog(a,s)).pack(side='left',expand=True,fill='x')
        self.key_text=tk.StringVar()
        self.reset_shape_keys()
        ttk.Label(run,textvariable=self.key_text,justify='left').pack(anchor='w',pady=3)
        hint(run,'松开再按同一键，循环切换同类纸片。点击可指定起点。相机、串口均断开时模拟，闭环使能后定位。')
        self.root.bind('<KeyRelease>',self.release_number,add='+')
        self.root.bind('<FocusOut>',self.check_focus,add='+')
        self.target=ttk.Combobox(run,state='readonly',width=27,
            values=[f'{i:02d}   {NAMES[h.kind]}   ({h.center[0]:.1f}, {h.center[1]:.1f})'
                    for i,h in enumerate(self.ref,1)])
        self.target.pack(fill='x',pady=5)
        self.target.bind('<<ComboboxSelected>>',lambda e:self.assign_shape())
        self.closed=tk.BooleanVar(value=True)
        for name,val in [('开环 · 只测初始落点',False),('闭环 · Broyden 拟牛顿 · 2 mm',True)]:
            ttk.Radiobutton(run,text=name,variable=self.closed,value=val,
                            command=self.mode_changed).pack(anchor='w',pady=4)
        self.repeat_keys=tk.BooleanVar(value=False)
        ttk.Checkbutton(run,text='连续按键定位（稳定后保持使能）',variable=self.repeat_keys,
                        command=self.mode_changed).pack(anchor='w',pady=3)
        self.btn(run,'执行一次定位',self.execute).pack(fill='x',pady=6)
        self.result=tk.StringVar(value='等待执行')
        ttk.Label(run,textvariable=self.result,wraplength=304).pack(anchor='w',pady=6)
        hint(run,'默认每轮停止。连续模式下，空闲 30 秒或按 Esc 停止。移动底座后重新标定。')
        self.btn(run,'打开现场记录',self.open_data).pack(fill='x',pady=4)
        panel=ttk.Frame(self.tabs.master,padding=(5,6))
        self.link_panel=panel
        panel.pack_configure(side='bottom',fill='x',before=self.tabs)
        self.ports=ttk.Combobox(panel,state='readonly',width=13)
        self.ports.grid(row=0,column=0,sticky='ew')
        for k in (0,1):
            panel.columnconfigure(k,weight=1)
        self.link_btn=self.btn(panel,'连接串口',self.connect)
        self.link_btn.grid(row=0,column=1,sticky='ew')
        self.btn(panel,'采集无光背景',self.background).grid(row=1,column=0,sticky='ew',pady=4)
        self.btn(panel,'使能舵机',self.arm).grid(row=1,column=1,sticky='ew',pady=4)
        tk.Button(panel,text='停止   Esc',command=self.stop,bg='#982f31',fg='white',
                  relief='flat',pady=5).grid(row=2,column=0,columnspan=2,sticky='ew')

    @property
    def page(self):
        return self.tabs.index('current')

    def demo(self):
        if self.armed:
            raise ValueError('请先停止。')
        from stage3_report import generate
        path = generate(self.folder)
        os.startfile(str(path))
        self.note.set('已重新运行离线仿真。结果独立于现场记录。')

    def open_data(self):
        if not self.field:
            raise ValueError('请先建立或恢复现场记录。')
        os.startfile(str(self.field.path))

    def page_changed(self, event):
        self.preview_point=None
        if self.armed:
            self.stop()
        self.clear_samples()
        self.paint()

    def refresh(self):
        if self.cap or self.link:
            raise ValueError('请先关闭相机并断开串口再刷新。')
        self.devices = list(enumerate_cameras(cv.CAP_DSHOW))
        self.cameras.set('')
        self.cameras['values'] = [f'{d.index}  {d.name}' for d in self.devices]
        for i,d in enumerate(self.devices):
            if 'iriun' in d.name.lower():
                self.cameras.current(i)
                break
        self.ports.set('')
        names=[p.device for p in comports() if p.vid is not None]
        self.ports['values']=names
        if len(names)==1:
            self.ports.current(0)

    def read_mount(self):
        try:
            values={k:float(v.get()) for k,v in self.entries.items()}
            down=values.pop('down')
            if not -90 <= down <= 90 or not 0 <= values['yaw_zero'] <= 180:
                raise ValueError('参考角度超出范围')
            values['pitch_at_40']=90+values['pitch_sign']*(40-down)
            return Mount(**values)
        except ValueError as exc:
            raise ValueError('检查 X、Y、高度、参考角和方向，均需填写有效数字。') from exc
    
    def create(self):
        if self.armed or self.link:
            raise ValueError('修改安装参数前请断开串口。')
        mount=self.read_mount()
        session=Field(self.folder,mount)
        session.new()
        self.set_field(session)

    def create_temporary(self):
        if self.armed or self.link:
            raise ValueError('重新摆位前请先停止并断开串口。')
        session=Field(self.folder,None)
        session.new()
        for var in self.entries.values():
            var.set('')
        self.set_field(session)

    def resume(self):
        if self.armed or self.link:
            raise ValueError('恢复记录前请断开串口。')
        paths=sorted((DATA/'现场').glob('*/安装参数.json'),reverse=True)
        for p in paths:
            info=json.loads(p.read_text(encoding='utf8'))
            if info['plane']==self.folder.name:
                session=Field(self.folder,Mount(**info['mount']))
                session.restore(p.parent)
                values=info['mount']
                values['down']=40-session.mount.pitch_sign*(session.mount.pitch_at_40-90)
                for k,v in self.entries.items():
                    v.set(str(values[k]))
                self.set_field(session)
                return
        raise ValueError('当前平面没有匹配的现场记录。')

    def set_field(self, session):
        self.field=session
        self.plan=session.marks if session.rows else None
        self.backups={}
        self.auto_bar['value']=len(session.rows)
        self.auto_button.configure(text='开始自动标定',state='disabled' if session.fit is not None else 'normal')
        self.bg=None
        self.session_text.set('已载入 '+session.path.name)
        self.progress.set(f'已采集 {len(session.rows)} / {len(MARKS)}'+('，已拟合' if session.fit is not None else ''))
        self.mark.set(0)
        if session.temporary:
            self.session_text.set('临时摆位 · 仅本次有效，移动底座后须重新采集。')
            self.note.set('临时摆位已建立。进入自动标定，连接串口后关光采背景。')
            return
        self.note.set('已保存的参数生效。修改安装位置后需要新建记录。')

    def camera(self):
        self.preview_point=None
        if self.cap is not None:
            self.stop()
            self.cap.release()
            self.cap=self.bg=None
            self.cap_source=None
            self.frame=self.ref_image
            self.hits={}
            self.cameras.configure(state='readonly')
            self.cam_button.configure(text='打开相机')
            self.paint()
            return
        i=self.cameras.current()
        if i<0:
            raise ValueError('请选择标定时使用的摄像头。')
        dev=self.devices[i]
        if not any(d.index==dev.index and d.path==dev.path for d in enumerate_cameras(cv.CAP_DSHOW)):
            raise ValueError('设备已变更，请刷新。')
        cap=cv.VideoCapture(dev.index,cv.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            raise ValueError('相机未打开，请关闭其他预览窗口。')
        cap.set(cv.CAP_PROP_FRAME_WIDTH,self.rect.size[0])
        cap.set(cv.CAP_PROP_FRAME_HEIGHT,self.rect.size[1])
        cap.set(cv.CAP_PROP_BUFFERSIZE,1)
        self.cap=cap
        self.cap_source='local'
        self.reset_shape_keys()
        self.cameras.configure(state='disabled')
        self.cam_button.configure(text='关闭相机')
        self.note.set('请核对图形编号和相机位置，再采集无光背景。')

    def connect(self):
        self.preview_point=None
        if self.link:
            self.stop()
            if self.link:
                self.link.port.close()
            self.link=None
            self.link_btn.configure(text='连接串口')
            self.ports.configure(state='readonly')
            self.bg=None
            return
        if not self.field or not self.ports.get():
            raise ValueError('请建立或恢复安装记录，并选择 UNO 串口。')
        if self.ports.get() not in [p.device for p in comports() if p.vid is not None]:
            raise ValueError('USB 串口已变化。')
        link=Link(self.ports.get())
        try:
            link.stop()
        except Exception:
            link.port.close()
            raise
        self.link=link
        self.link_fault=False
        self.command[:]=90.
        self.link_btn.configure(text='断开串口')
        self.ports.configure(state='disabled')
        self.note.set('已收到 STOP。串口就绪，尚未使能。')

    def clear_samples(self):
        self.samples.clear()

    def aligned(self):
        return bool(self.ref) and len(self.hits)==len(self.ref)

    def background(self):
        if self.armed or self.cap is None or not self.aligned():
            raise ValueError('需要相机实时画面、全部编号匹配且已停止。')
        self.bg=self.frame.copy()
        self.clear_samples()
        if self.field and self.page==1 and not self.field.rows:
            self.plan=None
            self.plan=select_marks(self.bg,self.hits.values(),self.field.mount)
            self.progress.set('已选好 12 个点。请核对扫描范围后开始。')
            self.paint()
        self.note.set('已记录背景。如果背景里有光斑请关光重拍。')

    def keepalive(self, now=None):
        """Send the firmware watchdog heartbeat independent of camera frames.

        The board holds after 1.5 s without a command, and a supply dip can
        reset it.  If a heartbeat finds it disarmed, re-arm and restore the
        last commanded pose so an automatic calibration run continues.
        """
        if not self.armed or self.link is None:
            return
        now = time.monotonic() if now is None else now
        if now - self.last_ping < 0.30:
            return
        try:
            self.link.ping()
        except Exception as exc:
            self._rescue_link(exc)
        self.last_ping = time.monotonic()

    def _rescue_link(self, exc):
        self._keepalive_failures += 1
        stamp = time.strftime('%H:%M:%S')
        logpath = DATA.parent / '工作台错误日志.txt'
        if self._keepalive_failures <= 3:
            try:
                self.link.arm()
                if self.laser_on:
                    self.link.laser(True)  # ARM forces the beam off; restore it.
                self.link.move(self.command)
            except Exception as retry:
                exc = retry
            else:
                self.last_ping = time.monotonic()
                try:
                    with logpath.open('a', encoding='utf8') as stream:
                        stream.write(f'[{stamp}] 保活恢复 {type(exc).__name__}: {exc} -> '
                                     f'{self.command[0]:.1f}/{self.command[1]:.1f}\n')
                except OSError:
                    pass
                self.note.set('串口短暂失联，已重新使能并保持当前姿态。')
                return
        self.link_fault = True
        try:
            with logpath.open('a', encoding='utf8') as stream:
                stream.write(f'[{stamp}] 保活失败 {type(exc).__name__}: {exc}\n')
        except OSError:
            pass
        raise RuntimeError(str(exc))

    def laser_key(self,event):
        """Press L once to toggle the D6 laser (armed only, held-key debounced)."""
        if event.keysym.lower()!='l' or isinstance(event.widget,(tk.Entry,ttk.Entry,ttk.Combobox,tk.Text)):
            return
        if event.keycode in self.held_digits:
            return 'break'
        self.held_digits.add(event.keycode)
        self.guard(self.toggle_laser)
        return 'break'

    def toggle_laser(self):
        if self.link is None or self.link_fault:
            self.note.set('请先连接串口并使能云台：激光仅在舵机使能时可用。')
            return
        if not self.armed:
            self.note.set('激光仅在舵机使能时可用：请先点“使能”，再按 L 开关。')
            return
        try:
            self.laser_on=self.link.laser(not self.laser_on)
        except Exception as exc:
            self.laser_on=False
            message=str(exc)
            if 'DISARMED' in message:
                self.note.set('云台已解除使能，激光保持关闭；请重新使能。')
            elif 'FORMAT' in message:
                self.note.set('固件不支持激光指令：请重新上传 firmware/desk_gimbal/desk_gimbal.ino。')
            else:
                self.note.set('激光开关失败（激光保持关闭）：'+message)
            self.paint()
            return
        self.note.set('激光已开启（D6），再按 L 关闭。' if self.laser_on
                      else '激光已关闭（D6）。')
        self.paint()

    def arm(self):
        if self.armed:
            return
        if not self.link or self.cap is None or self.bg is None or not self.aligned() or self.page==0:
            raise ValueError('请选择标定或定位页，确认相机、背景、图形编号和串口。')
        if self.page==2 and self.field.fit is None:
            raise ValueError('请完成十二点拟合。')
        if self.field.mount is None:
            if self.page!=1 or not self.field.temporary or any(v.get() for v in self.entries.values()):
                raise ValueError('临时标定时请保持安装栏空白，仅在十二点页采集。')
        elif not np.allclose(list(vars(self.read_mount()).values()),list(vars(self.field.mount).values()),
                             rtol=0,atol=1e-10):
            raise ValueError('安装参数已经改动，请先断开串口并新建现场记录。')
        consecutive=self.page==2 and self.closed.get() and self.repeat_keys.get()
        prompt='确认云台已夹稳、行程无阻挡，使用 LED 或教师管理的封闭设备。使能时云台可能转动。激光默认关闭，按 L 开/关。'
        if self.page==1 and self.calibration is not None:
            if self.sweep is not None:
                prompt+='\n未见可用光斑时，先移到扫描起点，再扫一遍。\n'+self.sweep.description
                prompt+='\n搜索范围只约束找光斑阶段，起步和后续标定可能超出该范围。停止指令不会关闭光源。'
            prompt+='\n找到光斑后将自动采集十二点。按 Esc 停止。'
        if self.page==2 and self.closed.get():
            prompt+='\n数字键将直接启动定位。'+('成功后继续使能，按 Esc 停止。' if consecutive else '本轮结束自动停止。')
        if not messagebox.askokcancel('确认工作区',prompt,default='cancel'):
            return
        if not self.link or not self.cap or self.bg is None or not self.aligned():
            raise ValueError('连接或画面发生变化。')
        self.link.arm()
        self.armed=True
        self.laser_on=False
        self._keepalive_failures=0
        self.last_ping=self.last_move=time.monotonic()
        self.freeze_until=self.last_move+1.6
        self.sequence=consecutive
        self.key_deadline=self.freeze_until+30
        self.canvas.focus_set()
        self.clear_samples()
        self.note.set('已使能。等待 1.6 秒后可点动或执行定位。按 L 开关激光；Esc 停止。')

    def start_calibration(self):
        if self.calibration is not None:
            return
        if (self.page!=1 or not self.field or self.bg is None or not self.cap or
                not self.link or self.link_fault or not self.aligned() or time.monotonic()-self.last_frame>.5):
            raise ValueError('请确认实时画面和编号，连接串口并采集无光背景。')
        if self.field.fit is not None:
            raise ValueError('本轮标定已完成，请进入定位页。')
        if self.armed:
            self.stop()
            if self.link_fault:
                return
        if not self.field.rows:
            marks,self.backups=select_marks(self.bg,self.hits.values(),self.field.mount,alternatives=True)
            self.field.set_plan(marks)
        self.plan=self.field.marks
        self.calibration=AutoCalibration(self.field,self.backups)
        self.sweep=StartSweep()
        self.auto_button.configure(state='disabled')
        self.auto_misses=self.auto_lost=0
        self.mark.set(0)
        self.auto_deadline=self.sample_deadline=float('inf')
        self.clear_samples()
        self.arm()
        if not self.armed or self.page!=1 or self.calibration is None:
            if self.armed:
                self.stop()
            self.calibration=None
            self.sweep=None
            self.auto_button.configure(state='normal')
            return
        self.auto_deadline=time.monotonic()+180
        self.sample_deadline=max(self.freeze_until,time.monotonic())+5
        self.progress.set('正在检查起始光斑，未找到将自动扫描')
        self.note.set('正在自动标定。请保持相机、底座和纸片不动，Esc 停止。')

    def calibration_move(self,dest):
        travel=slew_time(dest-self.command)
        self.link.move(dest)
        self.command=dest
        self.freeze_until=time.monotonic()+SETTLE+travel
        self.sample_deadline=self.freeze_until+5

    def sweep_next(self):
        sweep=self.sweep
        dest=sweep.next_pose(self.command)
        self.clear_samples()
        self.auto_misses=0
        self.progress.set(f'寻找光斑 {sweep.index}/{len(sweep.path)}\n'
                          f'水平指令 {dest[0]:.0f}° · 竖直指令 {dest[1]:.0f}°')
        self.calibration_move(dest)

    def calibration_frame(self, now, spot, *, ambiguous=False):
        if self.calibration is None or not self.armed or now < self.freeze_until:
            return
        try:
            if ambiguous:
                raise ValueError('多个光斑或亮峰，已停止扫描。请检查反光和背景。')
            if now>=self.auto_deadline or now>=self.sample_deadline:
                raise ValueError('等待稳定画面超时，请检查光斑与手机视频。')
            if not self.aligned() or any(np.linalg.norm(self.ref[n-1].center-h.center)>2 for n,h in self.hits.items()):
                self.clear_samples()
                self.auto_lost+=1
                if self.auto_lost>=3:
                    raise ValueError('纸片移动或编号不全，请核对画面。')
                return
            self.auto_lost=0
            if spot is None:
                self.clear_samples()
                self.auto_misses+=1
                if self.sweep is not None and self.auto_misses>=3:
                    self.sweep_next()
                    return
                if self.auto_misses>=6:
                    raise ValueError('未见唯一光斑。请确认光斑在底纸上且无遮挡。')
                return
            self.auto_misses=0
            self.samples.append(spot)
            stable=unique_stable(self.samples)
            if stable is None:
                return
            self.clear_samples()
            if self.sweep is not None:
                if not valid_xy(stable,24 if self.field.mount is None else 8):
                    self.sweep_next()
                    return
                self.sweep=None
                self.auto_deadline=now+180
                self.note.set('已锁定起始光斑，开始十二点标定。Esc 停止。')
            run=self.calibration
            dest=run.advance(stable,self.command)
            count=len(self.field.rows)
            self.auto_bar['value']=count
            self.mark.set(0 if run.index is None else run.index+1)
            if dest is None:
                self.stop()
                if self.link_fault:
                    return
                self.fit()
                self.auto_button.configure(text='标定完成',state='disabled')
                self.note.set('12 点已自动采集并验证。已停止，请进入「3 定位」。')
                return
            self.progress.set(f'已采 {count}/12 · {run.message}')
            self.calibration_move(dest)
        except (ValueError,OSError,RuntimeError) as exc:
            if self.armed:
                self.stop()
            if not self.link_fault:
                self.auto_bar['value']=len(self.field.rows)
                self.progress.set(f'已停止 · 已采 {len(self.field.rows)}/12\n{exc}')
                if len(self.field.rows)==len(MARKS) and self.field.retry_mark is None:
                    self.auto_button.configure(text='验证失败，请新建实验',state='disabled')
                    self.note.set('标定未通过。请检查摆位后新建实验。')
                else:
                    self.note.set('摆位未变可继续自动标定。相机或底座移动后需新建实验。')

    def jog(self,axis,sign):
        if self.calibration is not None:
            self.note.set('自动标定进行中，点动已锁定。Esc 停止。')
            return
        if not self.armed or self.page!=1 or self.trial:
            raise ValueError('只在自动标定页使能后调整起点。')
        if time.monotonic()<self.freeze_until:
            self.note.set('等待云台稳定。')
            return
        dest=self.command.copy()
        dest[axis]+=sign*float(self.step.get())
        if not feasible(dest):
            raise ValueError('已到角度边界。')
        self.link.move(dest)
        self.command=np.round(dest,1)
        self.freeze_until=time.monotonic()+SETTLE
        self.clear_samples()
        self.note.set('已发送点动指令。')

    def record(self):
        """Legacy programmatic input for previously recorded data, no UI binding."""
        if not self.armed or self.page!=1 or self.calibration is not None:
            raise ValueError('当前状态不可写入记录。')
        spot=unique_stable(self.samples)
        i=self.mark.get()-1
        if i not in range(len(MARKS)) or not self.aligned() or spot is None or np.linalg.norm(spot-self.field.marks[i])>2:
            self.note.set('等待连续 5 帧唯一、稳定的光斑进入参考点 2 mm 范围。')
            return
        if i in self.field.rows and i != self.field.retry_mark:
            self.note.set('这个点已记录，请选下一个参考点。')
            return
        self.field.record(i,spot,self.command.copy())
        self.progress.set(f'已采集 {len(self.field.rows)} / {len(MARKS)}，已记录 {i+1} 号')
        self.clear_samples()
        if len(self.field.rows)==len(MARKS):
            self.stop()
            self.note.set('已采集十二个点。')

    def fit(self):
        if self.armed:
            self.stop()
        if not self.field or len(self.field.rows)!=len(MARKS):
            raise ValueError('需要 12 个不同位置的有效记录。')
        try:
            train, val=self.field.finalize()
        except MarkMismatch as exc:
            self.mark.set(exc.index+1)
            self.clear_samples()
            self.progress.set(f'请复核 {exc.index+1} 号。摆位未变时点「继续自动标定」重采。')
            raise
        if self.field.temporary:
            m=self.field.mount
            for k,v in self.entries.items():
                value=40-m.pitch_sign*(m.pitch_at_40-90) if k=='down' else getattr(m,k)
                v.set(str(value))
            peak=max(self.field.mount_stats['leave_one_out_mm'])
            self.progress.set(f'临时估计（mm）  X {m.x:.1f}  Y {m.y:.1f}  H {m.h:.1f}\n留一预测最大偏差 {peak:.2f} mm')
            self.note.set('估计已写入本次临时记录。先核对位置和方向，移动后重采十二点。')
            return
        self.progress.set(f'已拟合 · 偏航 / 俯仰\n训练 RMS {train[0]:.3f}° / {train[1]:.3f}°\n留一 RMS {val[0]:.3f}° / {val[1]:.3f}°')
        self.note.set('已保存修正矩阵，请在定位页测试。角度拟合误差与桌面定位误差分别统计。')

    def reset_shape_keys(self):
        # Keep a stable order even when detection order changes between frames.
        groups={}
        for n,hit in enumerate(self.ref,1):
            groups.setdefault(hit.kind,[]).append(n)
        self.by_shape={kind:ids[0] for kind,ids in groups.items()}
        self.successor={n:next_n for ids in groups.values()
                        for n,next_n in zip(ids,ids[1:]+ids[:1])}
        self.advance_shapes=set()
        self.update_key_text()

    def update_key_text(self):
        labels=[f'{key}  {NAMES[kind]}  →  '+(f'{self.by_shape[kind]:02d} 号' if kind in self.by_shape else '缺失')
                for key,kind in SHAPE_KEYS.items()]
        self.key_text.set('     '.join(labels[:2])+'\n'+'     '.join(labels[2:]))

    def assign_shape(self):
        n=self.target.current()+1
        if self.trial or not 1<=n<=len(self.ref):
            return
        kind=self.ref[n-1].kind
        self.by_shape[kind]=n
        self.advance_shapes.discard(kind)
        self.update_key_text()
        self.result.set(f'{NAMES[kind]}已选 {n} 号，按对应键定位')
        self.canvas.focus_set()
        self.select_only()

    def mode_changed(self):
        if self.armed:
            self.stop()
        self.select_only()

    def select_only(self):
        self.preview_point=None
        self.paint()

    def check_focus(self,event):
        if self.armed and (self.page==2 or self.calibration is not None):
            self.root.after_idle(self.stop_if_unfocused)

    def stop_if_unfocused(self):
        if self.active and self.armed and (self.page==2 or self.calibration is not None) and not self.root.tk.call('focus','-displayof',self.root):
            self.stop()

    def release_number(self,event):
        self.held_digits.discard(event.keycode)

    def number_key(self,event):
        if (self.page!=2 or event.char not in SHAPE_KEYS
                or isinstance(event.widget,(tk.Entry,ttk.Entry,ttk.Combobox,tk.Text))
                or event.state & (0x0001|0x0004|0x20000)):
            return
        if event.keycode not in self.held_digits:
            self.held_digits.add(event.keycode)
            if not self.trial:
                kind=SHAPE_KEYS[event.char]
                if kind in self.by_shape:
                    self.guard(lambda:self.locate_shape(kind))
                else:
                    self.note.set(f'参考图中没有{NAMES[kind]}，未发出定位指令。')
        return 'break'

    def locate_shape(self,kind):
        if self.page!=2 or self.trial:
            return
        n=self.by_shape[kind]
        if kind in self.advance_shapes:
            n=self.successor[n]
            self.advance_shapes.discard(kind)
            self.by_shape[kind]=n
            self.update_key_text()
        self.target.current(n-1)
        self.preview_point=None
        name=f'{n} 号{NAMES[kind]}'
        if self.link_fault:
            raise ValueError('上次未收到停止回执，请先断开舵机电源并检查串口。')
        if not self.cap and not self.link and not self.armed and self.closed.get():
            rows,trace=run_demo(self.folder,preview_number=n)
            row=rows[0]
            if row['status']=='settled':
                self.preview_point=np.asarray(trace[-1][6:8],float)
                self.advance_shapes.add(kind)
                self.result.set(f'离线模拟 · {name}\n模型偏差 {row["model_mm"]:.2f} mm，修正 {row["steps"]} 次')
                self.note.set(f'离线模拟 · 再按同一键定位到 {self.successor[n]} 号{NAMES[kind]}。')
            else:
                self.result.set('离线模拟未收敛 · '+name)
                self.note.set('再按同一键重试当前目标。')
        elif self.armed and self.closed.get():
            self.execute()
        else:
            self.note.set('已选中'+name+'。仅在闭环模式使能后按数字键才会移动。')
        self.paint()

    def execute(self):
        if self.trial:
            return
        if self.page!=2 or not self.armed or not self.field or self.field.fit is None:
            raise ValueError('请先完成十二点拟合，在定位页使能。')
        now=time.monotonic()
        if (not self.cap or not self.link or self.bg is None or now-self.last_frame>.5
                or (self.sequence and now>=self.key_deadline)):
            raise ValueError('画面或使能已失效，请检查后重新使能。')
        if now<self.freeze_until:
            self.note.set('请等待使能后的初始动作完成，再按一次。')
            return
        n=self.target.current()+1
        if n not in self.hits or not self.aligned():
            raise ValueError('选择一个可见编号，并确保所有纸片与参考图一致。')
        hit=self.hits[n]
        goal=hit.center.copy()
        dest=nominal_commands(self.field.mount,goal,self.field.fit)
        if not valid_xy(goal,5) or not feasible(dest):
            raise ValueError('超出工作区或舵机允许范围。')
        self.trial=Trial(f'{hit.kind}#{n}',goal,dest,self.closed.get(),previous=self.command)
        self.target.configure(state='disabled')
        self.trace=[]
        self.link.move(self.trial.command)
        self.command=self.trial.command.copy()
        self.lost=0
        self.result.set(f'定位中 · {n} 号{NAMES[hit.kind]}')
        self.note.set('正在定位，其他按键不会排队。按 Esc 停止。')

    def stop(self,event=None,reason='user_stop'):
        if self.calibration is not None:
            self.calibration=None
            self.sweep=None
            self.mark.set(0)
            self.auto_button.configure(text='继续自动标定',state='normal')
            self.progress.set(f'已停止 · 已采 {len(self.field.rows)}/12')
        self.sequence=False
        self.preview_point=None
        trial,self.trial=self.trial,None
        self.armed=False
        self.laser_on=False
        self.clear_samples()
        try:
            if self.link:
                self.link.stop()
        except Exception as exc:
            self.link_fault=True
            self.note.set('未收到停止回执，请断开舵机电源。'+str(exc))
            self.link.port.close()
            self.link=None
            self.link_btn.configure(text='连接串口')
            self.ports.configure(state='readonly')
        else:
            if not self.link_fault:
                self.note.set('已停止。激光已关闭；舵机通电时仍可能保持力矩。')
        if trial is not None:
            self.log_trial(trial,reason)

    def log_trial(self,trial,reason):
        self.target.configure(state='readonly')
        if trial is not None:
            text={'settled':'闭环稳定','open_measured':'开环观测完成','user_stop':'手动停止',
                  'spot_missing_or_ambiguous':'光斑丢失或不唯一','timeout':'超时','target_lost':'纸片位置变化',
                  'invalid_jacobian':'标定方向不可靠，请复核十二点','no_progress':'落点无明显进展，已停止',
                  'step_limit_or_quantization':'达到步数或精度限制','runtime_error':'设备异常'}.get(reason,reason)
            duration=time.monotonic()-trial.t0
            error='暂无' if trial.final_error is None else f'{trial.final_error:.2f} mm'
            kind,num=trial.kind.split('#')
            if reason=='settled':
                self.by_shape[kind]=int(num)
                self.advance_shapes.add(kind)
                self.update_key_text()
            self.result.set(f'{text} · {num} 号{NAMES[kind]}\n末次误差 {error}，修正 {trial.iterations} 次，{duration:.2f} s')
            write_log(self.field.path/'field_runs.csv',trial,reason)
            path=self.field.path/'轨迹'
            path.mkdir(exist_ok=True)
            name=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+trial.kind+'.csv'
            write_csv(path/name,('t_s','yaw_deg','pitch_deg','target_x_mm','target_y_mm',
                                 'spot_x_mm','spot_y_mm','iteration','action',
                                 'solver','model_event','updates','gain'),self.trace)

    def update_frame(self,raw):
        self.frame=self.rect(raw)
        now=time.monotonic()
        self.last_frame=now
        if self.sequence and not self.trial and now>=self.key_deadline:
            self.stop()
        self.keepalive(now)
        spot=None
        ambiguous=False
        if self.bg is not None:
            try:
                spot=find_spot(self.frame,self.bg,self.trial.goal if self.trial else None,strict=self.sweep is not None)
            except AmbiguousSpot:
                ambiguous=True
        detected=suppress_halo(self.frame,self.bg,spot)
        hits,_=find_paper(detected,preview_mode=self.mode,confirmations=getattr(self.rect,'confirmations',()))
        self.hits=match(self.ref,hits)
        if self.sequence and not self.trial and not self.aligned():
            self.stop()
        if self.calibration is not None and self.page==1:
            self.calibration_frame(now,spot,ambiguous=ambiguous)
        elif self.armed and self.page==1 and now>=self.freeze_until:
            self.samples.append(spot)
        if self.trial:
            n=int(self.trial.kind.split('#')[1])
            if n not in self.hits or np.linalg.norm(self.hits[n].center-self.trial.goal)>2:
                self.lost+=1
                self.trial.trail.clear()
                self.trial.stable=0
                if self.lost>=3:
                    self.stop(reason='target_lost')
            else:
                self.lost=0
                previous=self.trial.command.copy()
                before=self.trial.iterations
                waiting=now<self.trial.observe_after
                state=self.trial.update(now,spot,self.link,self.field.mount,self.field.fit)
                action=state or ('wait' if waiting else 'correct' if before!=self.trial.iterations else 'observe')
                observed=spot if spot is not None else ('','')
                solver=self.trial.solver
                detail=('broyden',solver.event if action=='correct' else '',solver.updates,round(solver.gain,3)) if solver else ('open','','','')
                self.trace.append((round(now-self.trial.t0,4),*previous,*self.trial.goal,*observed,before,action,*detail))
                self.command=self.trial.command.copy()
                if state=='settled' and self.sequence:
                    finished,self.trial=self.trial,None
                    self.log_trial(finished,state)
                    self.key_deadline=time.monotonic()+30
                    self.note.set('已稳定，仍使能。按 1–4 切换图形，Esc 停止。')
                elif state:
                    self.stop(reason=state)
                elif self.trial.final_error is not None:
                    self.result.set(f'误差 {self.trial.final_error:.2f} mm，修正 {self.trial.iterations} 次')
        self.paint(spot,clean=detected)

    def paint(self,spot=None,*,clean=None):
        if not hasattr(self,'target'):
            return
        c=self.canvas
        w,h=c.winfo_width(),c.winfo_height()
        if w<2 or h<2:
            return
        c.delete('all')
        frame=self.frame if clean is None else clean
        self.scale=min(w/frame.shape[1],h/frame.shape[0])
        W,H=max(1,round(frame.shape[1]*self.scale)),max(1,round(frame.shape[0]*self.scale))
        self.origin=np.array([(w-W)//2,(h-H)//2])
        preview=cv.resize(frame,(W,H))
        if hasattr(self,'display_photo'):
            preview=self.display_photo(preview)
        buf=cv.imencode('.ppm',preview)[1]
        self.photo=tk.PhotoImage(data=buf.tobytes(),format='PPM')
        c.create_image(*self.origin,anchor='nw',image=self.photo)
        def xy(pt):
            return np.asarray(pt)*SCALE*self.scale+self.origin
        visible = self.hits if self.cap else dict(enumerate(self.ref,1))
        if self.page==1:
            for i,pt in enumerate(self.plan if self.plan is not None else ()):
                x,y=xy(pt)
                active=self.mark.get()==i+1
                color='#62f7ce' if self.field and i in self.field.rows else ('#fff' if active else '#85b4d4')
                r=2*SCALE*self.scale if active else 4
                c.create_oval(x-r,y-r,x+r,y+r,outline=color,width=2)
                c.create_text(x+14,y-12,text=str(i+1),fill=color)
                if active:
                    c.create_line(x-16,y,x+16,y,fill=color)
                    c.create_line(x,y-16,x,y+16,fill=color)
        else:
            for n,obj in visible.items():
                x,y=xy(obj.center)
                color='#70f7dc' if self.target.current()==n-1 else '#ffffff'
                c.create_oval(x-4,y-4,x+4,y+4,outline='#132633',fill=color)
                label=f'{n:02d}'
                if self.page==2 and self.by_shape.get(obj.kind)==n:
                    key=next(k for k,kind in SHAPE_KEYS.items() if kind==obj.kind)
                    label=f'[{key}]'
                    color='#70f7dc'
                c.create_text(x+22,y-16,text=label,font=('Arial',12,'bold'),fill=color)
        if self.page==2 and self.preview_point is not None and not self.cap and not self.link:
            x,y=xy(self.preview_point)
            c.create_oval(x-6,y-6,x+6,y+6,fill='#fa3547',outline='white',width=2)
            c.create_text(16,16,text='离线模拟',anchor='nw',fill='#ffb9b9',font=('Microsoft YaHei UI',12,'bold'))
        if spot is not None:
            x,y=xy(spot)
            c.create_oval(x-9,y-9,x+9,y+9,outline='#fe6458',width=2)
            c.create_oval(x-3,y-3,x+3,y+3,outline='white',fill='#f92e37',width=1)
        self.device.set(('实时相机' if self.cap and self.frame is not self.ref_image else '已存照片')+f'   ·   {len(visible)}/{len(self.ref)}   ·   '+
                        ('已使能' if self.armed else '未使能')+('   ·   '+self.ports.get() if self.link else '   ·   串口未连接')+
                        (('   ·   激光'+('开' if self.laser_on else '关')) if self.link else ''))
        text='抗光晕已开启' if self.bg is not None else '采集无光背景后自动抗光晕'
        if self.cap and self.frame is not self.ref_image and len(visible)<len(self.ref):
            missing=[f'{i}号{NAMES[h.kind]}' for i,h in enumerate(self.ref,1) if i not in visible]
            text+='    未匹配 '+ '、'.join(missing[:3])+('等' if len(missing)>3 else '')
        if self.link:
            text+=f'    指令 {self.command[0]:.1f}° / {self.command[1]:.1f}°'
        if spot is not None:
            text+=f'    光斑 ({spot[0]:.1f}, {spot[1]:.1f}) mm'
            if self.page==1 and self.mark.get() and self.plan is not None:
                text+=f'    距参考点 {np.linalg.norm(spot-self.plan[self.mark.get()-1]):.2f} mm'
        self.readout.set(text)

    def select(self,event):
        if not hasattr(self,'origin') or self.trial or self.page!=2:
            return
        pt=(np.array([event.x,event.y])-self.origin)/(self.scale*SCALE)
        visible=self.hits if self.cap else dict(enumerate(self.ref,1))
        for n,hit in visible.items():
            if np.linalg.norm(hit.center-pt)<9 or cv.pointPolygonTest(hit.contour,tuple(pt*SCALE),False)>=0:
                self.target.current(n-1)
                self.assign_shape()
                return

    def tick(self):
        if not self.active:
            return
        if self.cap is not None:
            try:
                ok,raw=self.cap.read()
                if not ok:
                    raise RuntimeError('摄像头无画面。')
                self.update_frame(raw)
            except Exception as exc:
                self.stop(reason='runtime_error')
                self.cap.release()
                self.cap=self.bg=None
                self.cap_source=None
                self.cameras.configure(state='readonly')
                self.cam_button.configure(text='打开相机')
                self.frame=self.ref_image
                if not self.link_fault:
                    self.note.set(f'已暂停，请检查相机、供电及串口。{exc}')
                self.paint()
        else:
            self.paint()
        self.root.after(35 if self.cap else 400,self.tick)

    def close(self):
        self.active=False
        try:
            self.stop()
        finally:
            if self.link:
                self.link.port.close()
            if self.cap:
                self.cap.release()
            self.root.destroy()


if __name__=='__main__':
    window=tk.Tk()
    Bench(window)
    window.mainloop()
