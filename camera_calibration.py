"""Interactive chessboard acquisition using the same camera backend as preview_a4."""
from datetime import datetime
import os
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

os.environ['OPENCV_OPENCL_RUNTIME'] = 'disabled'
import cv2 as cv
import numpy as np
from cv2_enumerate_cameras import enumerate_cameras
from vision import image_out

ROOT = Path(__file__).resolve().parents[2] / '标定记录'
PATTERN = (9, 6)
MIN_VIEWS = 12
cv.ocl.setUseOpenCL(False)


def inspect_frame(frame, views):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    ok, points = cv.findChessboardCornersSB(gray, PATTERN)
    if not ok:
        raise ValueError('没找到完整的 54 个内角点。让棋盘四周留白、避免反光，拿稳后再拍。')
    for old in views:
        shift = min(np.linalg.norm(points-p, axis=2).mean() for p in (old, old[::-1]))
        if shift < min(gray.shape)*.03:
            raise ValueError('与已有照片太相似。请移动标定板或换一边抬起再拍。')
    return points


def solve(folder, views, size):
    if len(views) < MIN_VIEWS:
        raise ValueError('至少需要 12 张有效照片。')
    grid = np.zeros((54, 3), np.float32)
    grid[:, :2] = np.mgrid[:9, :6].T.reshape(-1, 2) * 20
    rms, K, D, rotations, translations = cv.calibrateCamera([grid]*len(views), views, size, None, None)
    if not np.isfinite(rms) or not np.isfinite(K).all() or not np.isfinite(D).all():
        raise ValueError('计算不稳定。请补拍向不同方向倾斜的标定板。')
    errors = []
    for p, r, t in zip(views, rotations, translations):
        estimated, _ = cv.projectPoints(grid, r, t, K, D)
        errors.append(np.sqrt(np.mean(np.sum((p-estimated)**2, axis=2))))
    np.savez(folder/'intrinsic.npz', K=K, D=D, size=size, rms=rms, errors=errors)
    lines = [f'图像尺寸 {size[0]} × {size[1]}', f'有效照片 {len(views)} 张',
             f'整体重投影均方根误差 {rms:.3f} 像素', '每张图像的重投影均方根误差（像素）']
    lines.extend(f'{i:02d}.png   {e:.3f}' for i, e in enumerate(errors, 1))
    (folder/'标定结果.txt').write_text('\n'.join(lines), encoding='utf-8-sig')
    return rms


class Capture:
    shoot_label = '拍一张 (C)'
    guide = '固定摄像头和焦距。移动棋盘到中心和四周，分别抬起不同的边，保持板面平整、格子完整。'
    ready_msg = '请把棋盘放在画面中央。等画面稳定后点「拍一张」。'

    def __init__(self, root):
        self.root = root
        root.title('相机标定  |  9 × 6 内角点，20 mm 方格')
        root.geometry(f'{min(1040,root.winfo_screenwidth()-50)}x{min(760,root.winfo_screenheight()-100)}')
        self.cap = self.frame = self.folder = self.size = None
        self.views = []
        self.devices = list(enumerate_cameras(cv.CAP_DSHOW))
        top = ttk.Frame(root, padding=10)
        top.pack(fill='x')
        self.choice = ttk.Combobox(top, width=23, state='readonly',
                                   values=[f'{d.index}  {d.name}' for d in self.devices])
        self.choice.pack(side='left')
        for i, dev in enumerate(self.devices):
            if 'iriun' in dev.name.lower():
                self.choice.current(i)
                break
        self.start_btn = ttk.Button(top, text='打开摄像头', command=self.start)
        self.start_btn.pack(side='left', padx=6)
        ttk.Button(top, text=self.shoot_label, command=self.take).pack(side='left')
        self.count = tk.StringVar(value='有效照片  0 / 12')
        ttk.Label(top, textvariable=self.count, padding=8).pack(side='left')
        self.fit = ttk.Button(top, text='计算并保存', command=self.finish, state='disabled')
        self.fit.pack(side='left')
        self.note = tk.StringVar(value='先关闭图形识别窗口，再打开摄像头。只在点击拍照或按 C 时保存合格照片。')
        ttk.Label(root, textvariable=self.note, foreground='#085367', padding=(10,4),
                  font=('Microsoft YaHei UI',11,'bold'), wraplength=810).pack(anchor='w')
        self.canvas = tk.Canvas(root, bg='#152835', highlightthickness=0)
        self.canvas.pack(expand=True, fill='both', padx=10,pady=6)
        ttk.Label(root, text=self.guide, padding=8).pack()
        root.bind('<KeyPress-c>', self.take)
        root.bind('<KeyPress-C>', self.take)
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.bind('<Escape>', self.close)

    def start(self):
        i = self.choice.current()
        if i < 0:
            self.note.set('请先选择摄像头。如果列表为空，请连接后重新启动本工具。')
            return
        device = self.devices[i]
        if not any(d.index == device.index and d.path == device.path for d in enumerate_cameras(cv.CAP_DSHOW)):
            self.note.set('摄像头列表有变化，请重新启动本工具。')
            return
        self.cap = cv.VideoCapture(device.index, cv.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            self.note.set('未打开摄像头。请检查 Iriun 连接并关闭占用摄像头的其他程序。')
            return
        self.cap.set(cv.CAP_PROP_FRAME_WIDTH,1280)
        self.cap.set(cv.CAP_PROP_FRAME_HEIGHT,720)
        self.start_btn.configure(state='disabled')
        self.choice.configure(state='disabled')
        self.note.set(self.ready_msg)
        self.canvas.focus_set()
        self.tick()

    def tick(self):
        ok, frame = self.cap.read()
        self.frame = frame if ok else None
        if ok:
            w,h = self.canvas.winfo_width(), self.canvas.winfo_height()
            scale = min(w/frame.shape[1], h/frame.shape[0])
            small = cv.resize(frame, (max(1,round(frame.shape[1]*scale)),max(1,round(frame.shape[0]*scale))))
            self.photo = tk.PhotoImage(data=cv.imencode('.ppm',small)[1].tobytes(),format='PPM')
            self.canvas.delete('all')
            self.canvas.create_image(w//2,h//2,image=self.photo)
        else:
            self.note.set('未收到画面，请检查摄像头连接。')
        self.root.after(40,self.tick)

    def take(self, event=None):
        if self.frame is None:
            self.note.set('请先打开摄像头，等实时画面出现。')
            return
        size = self.frame.shape[1::-1]
        if self.size and size != self.size:
            self.note.set('相机分辨率发生变化。请恢复原分辨率后继续。')
            return
        try:
            points = inspect_frame(self.frame, self.views)
            if self.folder is None:
                self.folder = ROOT/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                (self.folder/'chess').mkdir(parents=True)
            image_out(self.folder/'chess'/f'{len(self.views)+1:02d}.png',self.frame)
        except (ValueError, cv.error, OSError) as exc:
            self.note.set(str(exc))
            return
        self.size = size
        self.views.append(points)
        self.count.set(f'有效照片  {len(self.views)} / 12')
        self.note.set('已保存。请改变棋盘位置或倾斜方向，保持摄像头不动。')
        if len(self.views)>=MIN_VIEWS:
            self.fit.configure(state='normal')
            self.note.set('已够 12 张。若已覆盖中心、四周和不同倾角，请点「计算并保存」。')

    def finish(self):
        try:
            rms = solve(self.folder,self.views,self.size)
        except (ValueError, cv.error, OSError) as exc:
            messagebox.showerror('计算未完成', str(exc))
            return
        self.note.set(f'已保存。重投影均方根误差 {rms:.3f} 像素。')
        messagebox.showinfo('内参已保存', f'重投影均方根误差 {rms:.3f} 像素\n{self.folder}\n请保留相机位置，下一步标定 A4 平面。')

    def close(self, event=None):
        if self.cap is not None:
            self.cap.release()
        self.root.destroy()


if __name__ == '__main__':
    window = tk.Tk()
    Capture(window)
    window.mainloop()
