"""Rebuild the portable exe with the project venv, PyInstaller and Pillow."""
from pathlib import Path
import os
import ssl
import sys
from PIL import Image, ImageDraw
import PyInstaller.__main__ as installer

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BUILD=ROOT/'tmp'/'studio-build'
DIST=BUILD/'release' if '--stage' in sys.argv else ROOT
BUILD.mkdir(parents=True,exist_ok=True)
os.environ['PYINSTALLER_CONFIG_DIR']=str(BUILD/'cache')
icon=HERE/'studio.ico'
im=Image.new('RGBA',(256,256))
d=ImageDraw.Draw(im)
d.rounded_rectangle((4,4,252,252),radius=54,fill='#102735')
for x,y,dx,dy in [(48,48,1,1),(208,48,-1,1),(48,208,1,-1),(208,208,-1,-1)]:
    d.line([(x+dx*48,y),(x,y),(x,y+dy*48)],fill='#5fe3c3',width=16,joint='curve')
d.ellipse((85,85,171,171),outline='white',width=16)
d.ellipse((117,117,139,139),fill='#5fe3c3')
im.save(icon,format='ICO')
pdf=ROOT/'output'/'pdf'/'A4相机标定板_20mm.pdf'
extras=[]
# Some Python builds load a companion CA list next to ssl.py; ship it so the
# frozen program can create a TLS context (needed by urllib for https URLs).
pem=Path(ssl.__file__).with_name('codex-rejected-cas.pem')
if pem.exists():
    extras=['--add-data',str(pem)+':.']
installer.run(['--name','Sulphur的云台视觉工作台','--onefile','--windowed','--noconfirm','--noupx',
               '--distpath',str(DIST),'--specpath',str(BUILD),'--workpath',str(BUILD/'work'),
               '--icon',str(icon),'--add-data',str(icon)+':.','--add-data',str(pdf)+':.',*extras,
               '--collect-all','cv2_enumerate_cameras','--hidden-import','serial.tools.list_ports_windows',
               '--log-level','WARN',str(HERE/'studio.py')])
