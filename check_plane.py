"""Check the existing plane transform against a flat, edge-aligned printed sheet."""
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import messagebox

from camera_calibration import Capture, inspect_frame
import cv2 as cv
import numpy as np
from vision import Rectifier, SCALE, image_out
from fixed_board import ROOT


def check(frame, rect):
    if frame.shape[1::-1] != rect.size:
        raise ValueError(f'相机分辨率必须与标定时一致，要求 {rect.size}。')
    corrected = rect.undistort(frame)
    pixels = inspect_frame(corrected, []).reshape(6, 9, 2)
    measured = cv.perspectiveTransform(pixels, rect.H) / SCALE
    # Canonical order without re-fitting the mapping to these check points.
    if measured[0,:,1].mean() > measured[-1,:,1].mean():
        measured, pixels = measured[::-1], pixels[::-1]
    if measured[:,0,0].mean() > measured[:,-1,0].mean():
        measured, pixels = measured[:,::-1], pixels[:,::-1]
    # 10 x 7 squares, centred on 297 x 210 mm paper. First inner corner is one square in.
    reference = np.mgrid[:9, :6].T.reshape(-1, 2) * 20. + [68.5, 55.]
    error = np.linalg.norm(measured.reshape(-1,2)-reference, axis=1)
    return np.column_stack((pixels.reshape(-1,2), reference, measured.reshape(-1,2), error))


class Check(Capture):
    shoot_label = '检查并保存 (C)'
    guide = '棋盘格纸平铺在黑色 A4 底纸上，四边对齐，不能垫厚板。请先确认打印校验线长 100 mm。'
    ready_msg = '保持相机和底纸固定，棋盘放平后点「检查并保存」。只需一张。'

    def __init__(self, root, table):
        super().__init__(root)
        self.table = table
        self.rect = Rectifier(table.with_name('intrinsic.npz'), table)
        root.title('A4 平面精度检查  |  '+table.parent.name)
        self.fit.pack_forget()
        self.count.set('54 个内角点')
        self.note.set('关闭其他摄像头窗口后，选择标定时用的摄像头。检查不会更改已有标定。')

    def take(self, event=None):
        if self.frame is None:
            self.note.set('请先打开摄像头，等待画面稳定。')
            return
        try:
            rows = check(self.frame, self.rect)
            err = rows[:, -1]
            rms = np.sqrt(np.mean(err**2))
            summary = f'54 点均方根误差 {rms:.2f} mm，最大误差 {err.max():.2f} mm'
            folder = ROOT/'平面精度检查'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            folder.mkdir(parents=True)
            image_out(folder/'检查原图.png',self.frame)
            image_out(folder/'校正画面.png',self.rect(self.frame))
            np.savetxt(folder/'calibration_check.csv', rows, fmt='%.6f', delimiter=',',
                       header='u,v,x_mm,y_mm,measured_x_mm,measured_y_mm,error_mm',comments='')
            (folder/'结果.txt').write_text(
                f'平面标定记录 {self.table.parent.name}\n{summary}\n'
                '参考坐标采用居中、100% 打印的 20 mm 棋盘格设计值。误差包括打印偏移与纸张对齐偏差。'
                '本检查只覆盖棋盘内角点范围，不代表云台定位误差。', encoding='utf-8-sig')
            self.note.set(summary)
            messagebox.showinfo('检查结果已保存', f'{summary}\n{folder}')
        except (ValueError, cv.error, OSError) as exc:
            self.note.set(str(exc))


if __name__ == '__main__':
    root = tk.Tk()
    table = max((ROOT/'平面标定记录').glob('*/table.npz'),key=lambda t:t.stat().st_mtime,default=None)
    if table is None:
        messagebox.showerror('缺少平面标定记录','请先在 A4 平面标定工具中保存平面。')
    else:
        Check(root,table)
        root.mainloop()
