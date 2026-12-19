"""Real photo, simulated plant and serial port. No cameras or physical devices opened."""
import csv
import json
from pathlib import Path
import numpy as np
from app import Trial, Link
from control import Mount, feasible, nominal_commands, valid_xy, SCALE
from simulate import predicted_actual
from fixed_board import latest, load_reference, match, ROOT

NAMES = dict(circle='圆形', square='正方形', triangle='三角形', star='五角星')


class VirtualPort:
    """Serial transport mirroring the Uno firmware, including the D6 laser."""

    def __init__(self):
        self.armed = False
        self.laser = False
        self.laser_level = 255
        self.commands = []

    def write(self, data):
        text = data.decode('ascii').strip()
        if text == 'ARM':
            self.armed, self.answer, self.laser = True, 'READY', False
        elif text == 'S':
            self.armed, self.answer, self.laser = False, 'STOP', False
        elif text == 'H':
            self.answer = 'OK' if self.armed else 'ERR DISARMED'
        elif text == 'B' or text.startswith('B '):
            if not self.armed:
                self.answer = 'ERR DISARMED'
            elif text == 'B':
                self.answer = f'BRIGHT {self.laser_level}'
            else:
                parts = text.split()
                level = int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else 0
                if 1 <= level <= 255:
                    self.laser_level = level
                    self.answer = f'BRIGHT {level}'
                else:
                    self.answer = 'ERR RANGE'
        elif text in ('L', 'L 0', 'L 1'):
            if not self.armed:
                self.answer = 'ERR DISARMED'
            else:
                self.laser = (not self.laser) if text == 'L' else (text == 'L 1')
                self.answer = 'LASER 1' if self.laser else 'LASER 0'
        else:
            if not self.armed:
                raise RuntimeError('Unarmed replay')
            code, seq, yaw, pitch = text.split()
            command = np.array([int(yaw), int(pitch)]) / 10
            if code != 'M' or not feasible(command):
                raise ValueError(text)
            self.commands.append(command)
            self.answer = 'ACK ' + seq

    def readline(self):
        return (self.answer+'\n').encode('ascii')

    def close(self):
        self.armed = False
        self.laser = False


def replay(ref):
    mount = Mount(**json.loads(Path(__file__).with_name('mount.json').read_text(encoding='utf-8-sig')))
    link = Link(transport=VirtualPort())
    rows = []
    for n, item in match(ref, list(reversed(ref))).items():
        goal = item.center
        if not valid_xy(goal, 5):
            raise ValueError(f'纸片 {n} 靠近边缘')
        cmd = nominal_commands(mount,goal)
        trial = Trial(item.kind, goal,cmd,True)
        link.arm()
        link.move(trial.command)
        bias = np.array([.35*(-1)**n, .38*(-1)**(n//2)])
        start = np.linalg.norm(predicted_actual(link.port.commands[-1],bias)-goal)
        for i in range(1,251):
            spot = predicted_actual(link.port.commands[-1],bias)
            state = trial.update(trial.t0+i/25,spot,link,mount,None)
            if state:
                break
        link.stop()
        rows.append([n,NAMES[item.kind], *np.round(goal,2), round(start,3),
                     round(float(np.linalg.norm(spot-goal)),3),trial.iterations,state])
    return rows


def report(ref, rows, folder):
    labels = ['编号','形状','图像 X (mm)','图像 Y (mm)','初始仿真偏差 (mm)','最终仿真偏差 (mm)','修正次数','仿真状态']
    out = ROOT/'联调记录'/folder.name
    out.mkdir(exist_ok=True,parents=True)
    with (out/'固定图形离线仿真.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(labels)
        w.writerows(rows)
    marks,body=[],[]
    for row, hit in zip(rows,ref):
        n,kind,x,y,initial,err,updates,state=row
        pts=' '.join(f'{a},{b}' for a,b in hit.contour[:,0])
        x0,y0=np.round(hit.center*SCALE).astype(int)
        marks.append(f'<g data-n="{n}" tabindex="0" role="button" aria-label="{n}号{kind}"><polygon points="{pts}"/><circle cx="{x0}" cy="{y0}" r="3"/><text x="{x0+32}" y="{y0+7}">{n:02d}</text></g>')
        body.append(f'<tr tabindex="0" data-n="{n}"><td>{n:02d}</td><td>{kind}</td><td>{x:.1f}</td><td>{y:.1f}</td><td>{err:.2f}</td></tr>')
    passed=sum(row[-1]=='settled' for row in rows)
    html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>A4 固定图形联调</title><style>
*{box-sizing:border-box}body{background:#f6f6ef;color:#183338;font:16px/1.65 "Microsoft YaHei",sans-serif;margin:4vw auto;max-width:1240px;padding:0 3vw}
h1{font-size:clamp(22px,3vw,36px);line-height:1.3;margin:8px 0}small{color:#256b66;font-weight:700}
main{display:grid;grid-template-columns:1.55fr 1fr;align-items:center;gap:3vw;margin:24px auto}
svg{background:#13292d;width:100%;display:block;border-radius:5px}g{fill:#f5c94a;cursor:pointer}text{font:600 21px Arial;fill:#fff}circle{fill:#173332}
g.on{fill:#45ebd4;stroke:#45ebd4;stroke-width:3}g.on text,g.on circle{stroke:none}
table{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:7px 6px;border-bottom:1px solid #d2ded8}td:first-child,th:first-child{text-align:left}
tr[data-n]{cursor:pointer}tr.on{background:#bdece1}p{font-size:14px;color:#416364;margin:8px 0}
output{font-weight:bold;color:#176861}footer{border-top:1px solid #c3d0c6;padding-top:14px}
@media(max-width:830px){main{grid-template-columns:1fr}}
</style><small>机电系统测控综合性实践　 /　 离线联调</small><h1>固定纸片的编号与中心坐标</h1>
<p>点击轮廓或表格行查看对应纸片。左上角为原点，X 向右，Y 向下。坐标和偏差单位均为毫米。</p>
<main><section><svg viewBox="0 0 891 630">""" + ''.join(marks) + """</svg>
<p>根据校正后的实拍图提取轮廓　·　297 × 210 mm</p><output></output></section>
<table><thead><tr><th>编号</th><th>形状</th><th>X</th><th>Y</th><th>仿真偏差</th></tr></thead><tbody>""" + ''.join(body) + f"""</tbody></table></main>
<footer><b>闭环仿真中有 {passed} / {len(rows)} 个图形达到 2 mm 以内的稳定判定。</b>
<p>识别坐标取自平面标定记录 {folder.name}。仿真采用工程默认安装尺寸、模拟偏差和模拟串口。未测量实物误差或响应时间。</p></footer>""" + """
<script>
function show(n){
 document.querySelectorAll('[data-n]').forEach(el=>el.classList.toggle('on',el.dataset.n===n));
 const a=[...document.querySelector('tr[data-n="'+n+'"]').cells].map(c=>c.textContent);
 document.querySelector('output').textContent=a[0]+' 号 '+a[1]+'　 X '+a[2]+' mm　 Y '+a[3]+' mm';
}
document.querySelectorAll('[data-n]').forEach(el=>{el.onclick=el.onfocus=()=>show(el.dataset.n);});
show('1');
</script></html>"""
    (out/'图形编号与联调结果.html').write_text(html,encoding='utf8')
    print(out)


if __name__ == '__main__':
    folder=latest()
    _, ref=load_reference(folder)
    rows=replay(ref)
    for row in rows:
        print(row)
    report(ref,rows,folder)
