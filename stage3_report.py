"""Rebuild an offline, self-contained comparison from a calibrated A4 photograph."""
import json
import numpy as np
from fixed_board import latest, load_reference
from stage3_core import run_demo, MODES, DATA
from fixed_replay import NAMES


def generate(folder):
    out = DATA/'离线仿真'/folder.name
    rows, traces = run_demo(folder,out)
    _, refs = load_reference(folder)
    summary=[]
    for mode in MODES:
        group=[r for r in rows if r['mode']==mode]
        errors = np.array([r['model_mm'] for r in group])
        passed=sum(r['status'] in ('settled','open_measured') and r['model_mm']<=2 for r in group)
        summary.append(f'<article><div>{mode}</div><strong>{errors.mean():.2f}</strong> mm'
                       f'<small>最大 {errors.max():.2f} mm　·　达标 {passed}/{len(group)}</small></article>')
    targets=[]
    for i,ref in enumerate(refs,1):
        sub=[r for r in rows if r['number']==i]
        steps=[dict(step=t[2],time=t[3],yaw=t[4],pitch=t[5],x=t[6],y=t[7],error=t[8],status=t[9])
               for t in traces if t[0]==i and t[1]==MODES[2]]
        outline=' '.join(f'{x},{y}' for x,y in ref.contour[:,0])
        targets.append(dict(n=i,name=NAMES[ref.kind],x=ref.center[0],y=ref.center[1],outline=outline,
                            modes=sub,track=steps))
    result=out/'阶段三联调报告.html'
    page=TEMPLATE.replace('@@DATA@@',json.dumps(targets,ensure_ascii=False,allow_nan=False))
    page=page.replace('@@CARDS@@',''.join(summary)).replace('@@PLANE@@',folder.name)
    result.write_text(page,encoding='utf-8')
    return result


TEMPLATE="""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>A4 工作区 · 阶段三闭环仿真</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f6f4;color:#183541;font:15px/1.6 "Microsoft YaHei UI",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1180px;margin:auto;padding:34px 4vw}header,section,footer{margin:0 0 24px}
header div,small,p{color:#526977}header div{font-weight:700;letter-spacing:.1em;color:#0a7467}
h1{font-size:clamp(24px,3vw,36px);letter-spacing:-.04em;margin:5px 0 8px}h2{margin:0 0 8px;font-size:19px}p{margin:5px 0 12px}
.metrics,.pair{display:grid;gap:15px}.metrics{grid-template-columns:repeat(3,1fr)}article{background:#fff;border:1px solid #dfe6e5;border-radius:12px;padding:18px 21px}
.metrics strong{font-size:32px;font-weight:600}.metrics small{display:block;font-size:13px}.metrics article:last-child{background:#0d534d;color:white}.metrics article:last-child small{color:#d7f3ec}
.pair{grid-template-columns:1.2fr 1fr;align-items:start}svg{width:100%;display:block;background:#152e39;border-radius:7px}g{fill:#f4cc65;cursor:pointer}g.on{fill:#61edc2;stroke:#61edc2;stroke-width:3px}text{fill:white;font:bold 23px Arial;stroke:none}
circle{fill:#16323e;stroke:none}button{cursor:pointer;font:inherit;background:white;color:#0d534d;border:1px solid #b6d0c7;border-radius:5px;padding:3px 10px;margin:3px 4px 3px 0}
button.active{color:white;background:#0d534d}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:7px 5px;border-bottom:1px solid #e0e7e5;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{font-weight:500;color:#465d66}tr.on{background:#e0f4eb}.select{cursor:pointer}.bar{height:9px;background:#edf1f0;margin:3px 0 10px;border-radius:4px}
.bar i{display:block;height:100%;background:#91adbd;border-radius:4px}.bar:last-child i{background:#0d7468}em{font-style:normal;float:right;font-weight:700}
small{display:block;margin:9px 0}footer{border-top:1px solid #ccd8d8;padding-top:14px;color:#526977;font-size:13px}
.scroll{overflow:auto}@media(max-width:810px){.pair{grid-template-columns:1fr}.metrics{gap:5px}.metrics article{padding:10px}.metrics strong{font-size:20px}.metrics small{font-size:11px}main{padding:16px 10px}article{padding:13px}}
@media print{body{background:white}main{padding:4px}.pair{grid-template-columns:1fr 1fr}article{break-inside:avoid}svg{print-color-adjust:exact}.metrics article:last-child,.metrics article:last-child small{background:white;color:#0d534d}}
</style></head><body><main>
<header><div>机电系统测控综合性实践　/　阶段三　·　离线仿真</div>
<h1>从几何开环到视觉闭环</h1>
<p>纸片轮廓与中心来自实拍。十二点数据、光斑、执行机构误差和时间均由模型生成。下方比较各方法的平均终点偏差。</p></header>
<section class="metrics">@@CARDS@@</section>
<section class="pair"><article><h2>固定纸片分布</h2>
<p>点击编号查看修正记录。原点在左上角，X 向右，Y 向下。</p>
<svg viewBox="0 0 891 630" id="board" aria-label="按实拍轮廓绘制的 A4 工作区"></svg>
<small>297 × 210 mm　·　轮廓取自平面标定记录 @@PLANE@@</small>
<div id="pick"></div></article>
<article><h2 id="title"></h2><p id="pos"></p><div id="bars"></div>
<h2 style="margin-top:18px">闭环观测记录</h2>
<div class="scroll"><table><thead><tr><th>轮次</th><th>时间 / s</th><th>偏航 / °</th><th>俯仰 / °</th><th>偏差 / mm</th></tr></thead><tbody id="steps"></tbody></table></div>
<small id="state"></small>
<small>观测偏差由模拟光斑图像检测得到，受像素量化和噪声影响。上方三项指标采用模型实际终点与目标中心的距离。</small></article></section>
<section><article><h2>逐点对照</h2><p>误差单位为 mm，时间为仿真时钟读数。点击任意一行切换图形。</p>
<div class="scroll"><table><thead><tr><th>图形</th><th>X</th><th>Y</th><th>几何开环</th><th>标定开环</th><th>标定闭环</th><th>修正次数</th><th>闭环耗时 / s</th></tr></thead><tbody id="all"></tbody></table></div>
</article></section>
<footer>以 25 帧/秒模拟观测。十二点拟合与纸片验证使用不同坐标。闭环采用 Broyden 拟牛顿法，三帧稳定滤波后连续三次满足 2 mm 死区才判定稳定。现场记录与此报告分开保存，实际安装参数和实物精度均待测。</footer>
</main><script>
const data=@@DATA@@, el=id=>document.getElementById(id), fmt=n=>n==null?'—':n.toFixed(2);
const max=Math.max(...data.flatMap(d=>d.modes.map(m=>m.model_mm)),2);
el('board').innerHTML=data.map(d=>'<g data-id="'+d.n+'"><polygon points="'+d.outline+'"/><circle cx="'+3*d.x+'" cy="'+3*d.y+'" r="3"/><text x="'+(3*d.x+30)+'" y="'+(3*d.y-10)+'">'+d.n+'</text></g>').join('');
el('pick').innerHTML=data.map(d=>'<button data-id="'+d.n+'">'+d.n+'</button>').join('');
el('all').innerHTML=data.map(d=>'<tr class="select" data-id="'+d.n+'"><td>'+d.n+'　'+d.name+'</td><td>'+fmt(d.x)+'</td><td>'+fmt(d.y)+'</td>'+d.modes.map(m=>'<td>'+fmt(m.model_mm)+'</td>').join('')+'<td>'+d.modes[2].steps+'</td><td>'+fmt(d.modes[2].model_s)+'</td></tr>').join('');
function select(n){
const d=data[n-1];
el('title').textContent=n+' 号　'+d.name;
el('pos').textContent='纸片中心　('+fmt(d.x)+', '+fmt(d.y)+') mm';
el('bars').innerHTML=d.modes.map(m=>'<div>'+m.mode+'<em>'+fmt(m.model_mm)+' mm</em></div><div class="bar"><i style="width:'+100*m.model_mm/max+'%"></i></div>').join('');
el('steps').innerHTML=d.track.map(t=>'<tr><td>'+(t.step||'初始')+'</td><td>'+fmt(t.time)+'</td><td>'+t.yaw.toFixed(1)+'</td><td>'+t.pitch.toFixed(1)+'</td><td>'+fmt(t.error)+'</td></tr>').join('');
el('state').textContent=d.modes[2].status==='settled'?'本次仿真已稳定进入死区。':'未稳定，状态为 '+d.modes[2].status;
document.querySelectorAll('[data-id]').forEach(e=>e.classList.toggle(e.tagName==='BUTTON'?'active':'on',+e.dataset.id===n));
}
document.querySelectorAll('[data-id]').forEach(e=>e.onclick=()=>select(+e.dataset.id));select(1);
</script></body></html>"""


if __name__=='__main__':
    print(generate(latest()))
