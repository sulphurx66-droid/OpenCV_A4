"""Local A4 framing and paper recognition. No serial or motion control."""
from datetime import datetime
from pathlib import Path
import shutil
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2 as cv
from cv2_enumerate_cameras import enumerate_cameras
import numpy as np

from vision import BOARD, BOARD_CORNERS, KINDS, MODES, Rectifier, annotate, find_paper, image_in, image_out

ROOT = Path(__file__).resolve().parents[2]
LABELS = dict(zip(KINDS, ('圆形', '三角形', '正方形', '五角星')))
CORNERS = ('左上', '右上', '右下', '左下')


def projection(points):
    pts = np.float32(points)
    if (pts.shape != (4, 2) or not cv.isContourConvex(pts)
            or cv.contourArea(pts, oriented=True) < 1000
            or pts[[0, 3], 0].mean() >= pts[[1, 2], 0].mean()
            or pts[:2, 1].mean() >= pts[2:, 1].mean()):
        raise ValueError('请按左上、右上、右下、左下的顺序重新点选四角。')
    edges = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    if edges[0]+edges[2] < edges[1]+edges[3]:
        raise ValueError('请先旋转画面，让 A4 长边横向放置，再点选四角。')
    return cv.getPerspectiveTransform(pts, BOARD_CORNERS)


def recognize(frame, matrix, mode='auto'):
    board = cv.warpPerspective(frame, matrix, BOARD)
    hits, mask = find_paper(board, preview_mode=mode)
    return annotate(board, hits), mask, hits


def original_corners(points, turns, size):
    """Map display clicks back to unrotated undistorted camera pixels."""
    w, h = size if turns % 2 == 0 else size[::-1]
    pts = np.float32(points).copy()
    for _ in range(turns):
        pts = np.column_stack((pts[:,1], w-1-pts[:,0]))
        w,h = h,w
    return pts


class Preview:
    def __init__(self, root, intrinsic=None):
        self.root = root
        self.intrinsic = intrinsic
        self.rect = Rectifier(intrinsic) if intrinsic else None
        self.guide = ('A4 横放，依次点左上、右上、右下、左下。'
                      + ('已校正镜头畸变。点完四角后按「保存平面」。' if self.rect else '仅预览，未校正镜头畸变。Esc 退出。'))
        root.title('A4 平面标定  |  内参 '+intrinsic.parent.name if intrinsic else 'A4 工作区  |  图形识别预览  2.0')
        root.geometry(f'{min(1110,root.winfo_screenwidth()-50)}x{min(800,root.winfo_screenheight()-100)}')
        root.minsize(740, 510)
        root.configure(bg='#f1f5f8')
        self.cap = self.raw = self.matrix = self.mask = self.output = None
        self.turns = self.missed = 0
        self.points = []
        self.view_mask = False
        self.devices = []
        bar = tk.Frame(root, bg='#f1f5f8')
        bar.pack(fill='x', padx=14, pady=12)
        self.choice = ttk.Combobox(bar, width=24, state='readonly')
        self.choice.pack(side='left')
        for caption, action in [('刷新', self.refresh), ('打开摄像头', self.start),
                                ('关闭', self.stop), ('本地图片', self.load)]:
            ttk.Button(bar, text=caption, width=max(len(caption)+3, 6),
                       command=action).pack(side='left', padx=(5,0))
        tools = tk.Frame(root, bg='#f1f5f8')
        tools.pack(fill='x', padx=14, pady=(0,10))
        self.mode = ttk.Combobox(tools, width=19, state='readonly', values=list(MODES))
        self.mode.current(0)
        self.mode.pack(side='left')
        self.mode.bind('<<ComboboxSelected>>', lambda event: self.draw())
        for caption, action in [('旋转 90°', self.rotate), ('重选四角', self.reset),
                                ('查看色块', self.toggle), ('保存平面' if self.rect else '保存结果', self.save)]:
            btn = ttk.Button(tools, text=caption, width=11, command=action)
            btn.pack(side='left', padx=(5,0))
            if caption == '查看色块':
                self.toggle_button = btn
        self.tip = tk.StringVar(value=self.guide)
        self.status = tk.StringVar(value='选择摄像头并点击「打开摄像头」，也可以用本地照片测试。')
        tk.Label(root, textvariable=self.status, font=('Microsoft YaHei UI', 12, 'bold'),
                 bg='#f1f5f8', fg='#114b5b', anchor='w').pack(fill='x', padx=14, pady=(0,9))
        self.canvas = tk.Canvas(root, bg='#142633', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True, padx=14)
        self.canvas.bind('<Button-1>', self.click)
        self.canvas.bind('<Configure>', lambda e: self.draw() if self.cap is None else None)
        tk.Label(root, bg='#f1f5f8', fg='#334f60', anchor='w', font=('Microsoft YaHei UI', 10),
                 textvariable=self.tip, wraplength=740).pack(fill='x', padx=14, pady=10)
        self.refresh()
        root.protocol('WM_DELETE_WINDOW', self.quit)
        root.bind('<Escape>', lambda e: self.quit())
        root.after(50, self.tick)

    def refresh(self):
        self.devices = list(enumerate_cameras(cv.CAP_DSHOW))
        self.choice['values'] = [f'{d.index}  {d.name}' for d in self.devices]
        self.choice.set('')
        for i, d in enumerate(self.devices):
            if 'iriun' in d.name.lower():
                self.choice.current(i)
                break
        if not self.devices:
            self.status.set('未找到摄像头。请检查连接后点「刷新」，或打开本地图片。')

    def stop(self):
        if self.cap is not None:
            self.cap.release()
        self.cap = self.raw = None
        self.turns = self.missed = 0
        self.reset()
        self.status.set('已关闭。选择摄像头或打开本地照片。')

    def start(self):
        i = self.choice.current()
        if i < 0:
            self.status.set('请先从左侧列表选中要使用的摄像头。')
            return
        dev = self.devices[i]
        self.stop()
        if not any((d.index, d.path, d.name) == (dev.index, dev.path, dev.name)
                   for d in enumerate_cameras(cv.CAP_DSHOW)):
            self.refresh()
            self.status.set('设备列表已变化，请重新选择后打开。')
            return
        self.status.set('正在打开 '+dev.name+' …')
        self.root.update_idletasks()
        self.cap = cv.VideoCapture(dev.index, cv.CAP_DSHOW)
        if not self.cap.isOpened():
            self.stop()
            self.status.set('无法打开摄像头。关闭其他占用它的软件，确认 Iriun 已连接后重试。')
            return
        w,h = self.rect.size if self.rect else (1280,720)
        self.cap.set(cv.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv.CAP_PROP_FRAME_HEIGHT, h)

    def tick(self):
        if self.cap is not None:
            ok, frame = self.cap.read()
            if ok and frame is not None:
                if self.rect and frame.shape[1::-1] != self.rect.size:
                    self.stop()
                    self.status.set(f'分辨率不符，请将摄像头恢复到 {self.rect.size[0]} × {self.rect.size[1]} 后重新打开。')
                    self.root.after(35, self.tick)
                    return
                if self.raw is not None and self.raw.shape != frame.shape:
                    self.reset()
                self.raw = frame
                self.missed = 0
                self.draw()
            else:
                self.missed += 1
                if self.missed >= 35:
                    self.stop()
                    self.status.set('没有收到画面。请先确认手机与电脑端 Iriun 已连接，再打开摄像头。')
        self.root.after(35, self.tick)

    def quit(self):
        self.stop()
        self.root.destroy()

    def load(self):
        path = filedialog.askopenfilename(filetypes=[('图片', '*.jpg *.jpeg *.png *.bmp')])
        if path:
            self.stop()
            try:
                self.raw = image_in(path)
                if self.rect and self.raw.shape[1::-1] != self.rect.size:
                    self.raw = None
                    raise ValueError(f'照片分辨率必须与标定时一致，要求 {self.rect.size}。')
                self.draw()
            except (OSError, ValueError, cv.error) as exc:
                messagebox.showerror('图片读取失败', str(exc))

    def reset(self):
        self.points.clear()
        self.view_mask = False
        self.toggle_button.configure(text='查看色块')
        self.tip.set(self.guide)
        self.output = self.mask = self.matrix = None
        self.draw()

    def toggle(self):
        if self.matrix is not None:
            self.view_mask = not self.view_mask
            self.toggle_button.configure(text='返回识别' if self.view_mask else '查看色块')
            self.draw()
        else:
            self.status.set('先点完四角，再查看颜色分割结果。')

    def rotate(self):
        self.turns = (self.turns+1) % 4
        self.reset()

    def click(self, event):
        if self.raw is None or self.matrix is not None:
            return
        x = (event.x-self.left)/self.scale
        y = (event.y-self.top)/self.scale
        if not (0 <= x < self.w and 0 <= y < self.h):
            return
        self.points.append((x,y))
        if len(self.points) == 4:
            try:
                self.matrix = projection(self.points)
            except ValueError as exc:
                self.reset()
                messagebox.showinfo('请重新点选', str(exc))
                return
        self.draw()

    def draw(self):
        c = self.canvas
        c.delete('all')
        cw, ch = c.winfo_width(), c.winfo_height()
        if self.raw is None:
            c.create_text(cw/2, ch/2, text='等待打开画面', font=('Microsoft YaHei UI', 17),
                          fill='#bdd4db')
            return
        self.corrected = self.rect.undistort(self.raw) if self.rect else self.raw
        frame = np.ascontiguousarray(np.rot90(self.corrected, -self.turns))
        if self.matrix is None:
            self.status.set(f'第 {len(self.points)+1} / 4 步    请点击 A4 纸的{CORNERS[len(self.points)]}角')
        else:
            self.output, self.mask, hits = recognize(frame, self.matrix, MODES[self.mode.get()])
            frame = cv.cvtColor(self.mask, cv.COLOR_GRAY2BGR) if self.view_mask else self.output
            counts = [sum(h.kind == k for h in hits) for k in KINDS]
            status = '四类各 1 个' if counts == [1]*4 else f'识别到 {len(hits)} 个'
            if self.view_mask:
                status = '白色区域为候选色块'
            if cv.countNonZero(self.mask) > self.mask.size*.55:
                self.tip.set('背景也被选中了。请切换第二行的识别模式，让纸片变白、底纸变黑。')
            elif not cv.countNonZero(self.mask):
                self.tip.set('没分出纸片。检查画面、光照，或切换第二行的识别模式。')
            elif not hits:
                self.tip.set('已有色块，但未匹配形状。请检查纸片是否粘连、贴边或有遮挡，可点「保存结果」排查。')
            elif self.view_mask:
                self.tip.set('每张纸片应为独立的白色区域。可切换识别模式，点「返回识别」查看形状。')
            else:
                self.tip.set('漏识别时点「查看色块」检查轮廓。显示坐标为预览估计值，单位毫米。')
            summary = '     '.join(f'{LABELS[k]} {n}' for k,n in zip(KINDS,counts))
            self.status.set(status+'     '+summary)
            if self.rect and not self.view_mask:
                self.tip.set('确认画面恰好覆盖整张 A4 纸，点击「保存平面」。此步骤无需放置图形，识别到 0 个也可以保存。')
        self.h,self.w = frame.shape[:2]
        self.scale = min(cw/self.w, ch/self.h)
        width,height = max(1,round(self.w*self.scale)),max(1,round(self.h*self.scale))
        self.left,self.top = (cw-width)//2,(ch-height)//2
        small = cv.resize(frame, (width,height), interpolation=cv.INTER_LINEAR)
        ok, buf = cv.imencode('.ppm', small)
        if not ok:
            return
        self.photo = tk.PhotoImage(data=buf.tobytes(), format='PPM')
        c.create_image(self.left,self.top,anchor='nw',image=self.photo)
        if self.matrix is None:
            for i,(x,y) in enumerate(self.points,1):
                x,y = x*self.scale+self.left, y*self.scale+self.top
                c.create_oval(x-5,y-5,x+5,y+5,fill='#ffcc42',outline='black')
                c.create_text(x+13,y+12,text=str(i),fill='#ffcc42',font=('Arial',13,'bold'))

    def save(self):
        if self.raw is None:
            self.status.set('请先打开画面。')
            return
        if self.rect and self.matrix is None:
            self.status.set('请先依次点击 A4 纸的左上、右上、右下、左下四角。')
            return
        out = ROOT/('平面标定记录' if self.rect else '取景记录')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        try:
            out.mkdir(parents=True)
            image_out(out/'原图.png', self.raw)
            if self.output is not None:
                turned = np.ascontiguousarray(np.rot90(self.corrected, -self.turns))
                image_out(out/'校正画面.png', cv.warpPerspective(turned, self.matrix, BOARD))
                image_out(out/'识别预览.png', self.output)
                image_out(out/'颜色分割.png', self.mask)
                (out/'识别模式.txt').write_text(self.mode.get(), encoding='utf-8')
                if self.rect:
                    clicks = original_corners(self.points, self.turns, self.rect.size)
                    H = cv.getPerspectiveTransform(clicks, BOARD_CORNERS)
                    image_out(out/'去畸变.png', self.corrected)
                    shutil.copyfile(self.intrinsic, out/'intrinsic.npz')
                    np.savez(out/'table.npz', H=H, clicks=clicks, size=self.rect.size,
                             turns=self.turns, source=self.intrinsic.parent.name)
        except (OSError, cv.error) as exc:
            messagebox.showerror('保存失败', str(exc))
            return
        messagebox.showinfo('已保存到本机', str(out))


if __name__ == '__main__':
    window = tk.Tk()
    intrinsic = None
    if '--plane' in sys.argv:
        intrinsic = max((ROOT/'标定记录').glob('*/intrinsic.npz'),
                        key=lambda p:p.stat().st_mtime, default=None)
        if intrinsic is None:
            messagebox.showerror('缺少内参','请先完成相机标定并计算保存。')
            sys.exit(1)
    Preview(window, intrinsic)
    window.mainloop()
