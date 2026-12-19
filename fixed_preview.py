"""Launch camera-only preview of the latest calibrated fixed board."""
from pathlib import Path
import sys
import cv2 as cv
from cv2_enumerate_cameras import enumerate_cameras
from fixed_board import latest
import app

if __name__ == '__main__':
    devices = [d for d in enumerate_cameras(cv.CAP_DSHOW) if 'iriun' in d.name.lower()]
    if len(devices) != 1:
        sys.exit('没有找到唯一的 Iriun 摄像头，请检查连接。')
    folder = latest()
    print('标定记录', folder.name)
    sys.argv = [sys.argv[0], '--fixed', '--camera', str(cv.CAP_DSHOW + devices[0].index),
                '--intrinsic', str(folder/'intrinsic.npz'), '--perspective', str(folder/'table.npz'),
                '--mount', str(Path(__file__).with_name('mount.json'))]
    app.cli()
