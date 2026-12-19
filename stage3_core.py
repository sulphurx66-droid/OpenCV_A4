"""Field records and the same image-feedback loop used by the offline A4 bench."""
import csv
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from app import Trial
from control import Mount, SCALE, fit_correction, nominal_commands, feasible, valid_xy
from fixed_board import ROOT, load_reference
from fixed_replay import VirtualPort
from vision import find_spot
from simulate import PHYSICAL, predicted_actual
from spot_mount import MarkMismatch, estimate_mount

DATA = ROOT / '阶段三记录'
# Reproducible simulation and legacy records only. The live UI generates a
# separate plan from the current unlit frame, saved with its observations.
MARKS = np.array([
    (48.0, 32.0), (112.0, 30.0), (190.0, 30.0), (262.0, 28.0),
    (60.0, 98.0), (130.0, 94.0), (194.0, 98.0), (268.0, 96.0),
    (68.0, 176.0), (128.0, 178.0), (196.0, 180.0), (258.0, 180.0),
])
COUNT = len(MARKS)
COLUMNS = ('x_mm','y_mm','yaw_deg','pitch_deg','mark','ref_x_mm','ref_y_mm')
MODES = ('几何开环','标定开环','标定闭环')


def write_csv(path, header, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def fingerprint(folder):
    h = hashlib.sha256()
    for file in ('table.npz','intrinsic.npz','原图.png','识别模式.txt'):
        h.update((folder/file).read_bytes())
    return h.hexdigest()


def fit_field(rows, mount, marks=MARKS):
    rows = np.asarray(rows, float)
    if rows.shape != (COUNT,4):
        raise ValueError('请先完成全部十二个点。')
    if not np.all(np.linalg.norm(rows[:,:2]-marks, axis=1) <= 2.0):
        raise ValueError('存在偏离参考点超过 2 mm 的记录，请复核。')
    fit, residual = fit_correction(rows, mount)
    # One honest out-of-sample prediction per calibration mark.
    errors = []
    for i, row in enumerate(rows):
        partial, _ = fit_correction(np.delete(rows, i, axis=0), mount)
        errors.append(nominal_commands(mount,row[:2],partial) - row[2:])
    validation = np.sqrt(np.mean(np.square(errors), axis=0))
    return fit, residual, validation


class Field:
    """Persist actual observations. Never fall back to synthetic fit data."""
    def __init__(self, folder, mount, records=DATA):
        self.mount = mount
        self.temporary = mount is None
        self.mount_stats = None
        self.folder = folder
        self.records = records
        self.signature = fingerprint(folder)
        self.marks = MARKS.copy()
        self.retry_mark = None
        self.path = None
        self.rows = {}
        self.fit = None

    def new(self):
        self.marks = MARKS.copy()
        self.retry_mark = None
        if self.temporary:
            self.mount = self.mount_stats = None
        group = '临时摆位' if self.temporary else '现场'
        self.path = self.records/group/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.path.mkdir(parents=True)
        info = dict(plane=self.folder.name, fingerprint=self.signature,
                    mount=asdict(self.mount) if self.mount else None, temporary=self.temporary)
        (self.path/'安装参数.json').write_text(json.dumps(info,indent=2), encoding='utf8')
        self.rows = {}
        self.fit = None
        self.flush()

    def restore(self, path):
        info = json.loads((path/'安装参数.json').read_text(encoding='utf8'))
        if self.temporary or info.get('temporary'):
            raise ValueError('临时摆位不能跨会话复用，请重新采集十二点。')
        if info['fingerprint'] != self.signature or info['mount'] != asdict(self.mount):
            raise ValueError('相机、平面或安装参数不一致，请新建标定。')
        with (path/'field_fit.csv').open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        self.path, self.rows, self.fit = path, {}, None
        self.marks = MARKS.copy()
        plan = path/'自动选点.npy'
        if plan.is_file():
            self.marks = np.load(plan, allow_pickle=False)
            if self.marks.shape != MARKS.shape or not all(valid_xy(p, 10) for p in self.marks):
                raise ValueError('自动选点记录无效。')
        for r in rows:
            self.record(int(r['mark'])-1, [float(r[k]) for k in COLUMNS[:2]],
                        [float(r[k]) for k in COLUMNS[2:4]], persist=False)
        if len(self.rows)==COUNT and (path/'fit.npy').is_file():
            calc, _, _ = self.estimate()
            if np.allclose(calc, np.load(path/'fit.npy', allow_pickle=False)):
                self.fit = calc

    def set_plan(self, marks):
        marks = np.asarray(marks, float)
        if self.rows or marks.shape != MARKS.shape or not all(valid_xy(p,10) for p in marks):
            raise ValueError('标定已开始或点位无效，不可替换选点方案。')
        np.save(self.path/'自动选点.npy', marks)
        self.marks = marks.copy()

    def change_mark(self, index, point):
        if index not in range(COUNT) or index in self.rows or not valid_xy(point,10):
            raise ValueError('只能重新选择未记录的空白点。')
        updated = self.marks.copy()
        updated[index] = point
        tmp = self.path/'候选点.npy'
        np.save(tmp,updated)
        tmp.replace(self.path/'自动选点.npy')
        self.marks[index] = point

    def flush(self):
        tmp = self.path/'field_fit.tmp'
        write_csv(tmp, COLUMNS, [(*row, i+1, *self.marks[i]) for i,row in sorted(self.rows.items())])
        tmp.replace(self.path/'field_fit.csv')

    def record(self, i, spot, angles, persist=True):
        if i not in range(COUNT) or not valid_xy(spot) or not feasible(angles):
            raise ValueError('标定点或角度超出范围。')
        if np.linalg.norm(self.marks[i]-spot)>2:
            raise ValueError('光斑离参考点超过 2 mm。')
        old = self.rows.get(i)
        if old is not None and i != self.retry_mark:
            raise ValueError('该点已记录。')
        self.fit = None
        self.rows[i] = np.r_[spot,angles]
        if persist:
            try:
                self.flush()
            except OSError:
                if old is None:
                    self.rows.pop(i)
                else:
                    self.rows[i] = old
                raise
        self.retry_mark = None

    def estimate(self):
        return fit_field([row for _,row in sorted(self.rows.items())], self.mount, self.marks)

    def finalize(self):
        if self.temporary:
            rows = [row for _,row in sorted(self.rows.items())]
            try:
                mount, metrics = estimate_mount(rows)
            except MarkMismatch as exc:
                self.retry_mark = exc.index
                raise
            fit, training, validation = fit_field(rows, mount, self.marks)
            info = dict(plane=self.folder.name, fingerprint=self.signature, temporary=True,
                        mount=asdict(mount), estimation=metrics)
            (self.path/'安装参数.json').write_text(json.dumps(info,indent=2), encoding='utf8')
        else:
            fit, training, validation = self.estimate()
        np.save(self.path/'fit.npy', fit)
        stats = dict(training_rms_deg=training.tolist(), leave_one_out_rms_deg=validation.tolist())
        (self.path/'拟合误差.json').write_text(json.dumps(stats,indent=2), encoding='utf8')
        if self.temporary:
            self.mount, self.mount_stats = mount, metrics
        self.fit = fit
        return training, validation


def unique_stable(samples, count=5, spread=0.8):
    if len(samples) < count or any(p is None for p in samples):
        return None
    center = np.median(samples, axis=0)
    return center if np.max(np.linalg.norm(np.asarray(samples)-center,axis=1)) <= spread else None


def render_test_signal(background, point):
    """Synthetic red sensor input for image-processing tests only."""
    frame = background.copy()
    center = tuple(np.rint(point*SCALE).astype(int))
    cv.circle(frame, center, 4, (42,54,248), -1)
    return frame


def simulated_samples():
    rng = np.random.default_rng(20261202)
    result = []
    for point in MARKS:
        angles = np.round(PHYSICAL.angles(point) + rng.normal(0,.05,2),1)
        result.append([*point,*angles])
    return np.asarray(result)


def run_demo(folder, output=None, *, preview_number=None):
    """Replay detections, not a real field test. This function never opens a port."""
    from app import Link
    background, refs = load_reference(folder)
    if not refs:
        raise ValueError('保存的 A4 图像里没有识别到纸片。')
    samples = simulated_samples()
    mount = Mount() if preview_number is None else estimate_mount(samples)[0]
    fit, train, validation = fit_field(samples, mount)
    rows, traces = [], []
    for n, hit in enumerate(refs, 1):
        if preview_number is not None and n != preview_number:
            continue
        goal = hit.center.copy()
        bias = np.array([.35*(-1)**n, .38*(-1)**(n//2)])
        for mode in MODES if preview_number is None else (MODES[2],):
            corr = None if mode == MODES[0] else fit
            start = nominal_commands(mount, goal, corr)
            t = 0.
            trial = Trial(hit.kind, goal, start, mode==MODES[2], clock=lambda:t, previous=np.array([90.,90.]))
            link = Link(transport=VirtualPort())
            link.arm()
            link.move(trial.command)
            rng = np.random.default_rng(1220+n)
            history = []
            for k in range(1,251):
                t = k/25
                if t < trial.observe_after:
                    continue
                angles = link.port.commands[-1]
                landing = predicted_actual(angles, bias)
                signal = render_test_signal(background,landing+rng.normal(0,.17,2))
                spot = find_spot(signal, background, goal)
                before = trial.iterations
                result = trial.update(t, spot, link, mount, corr)
                if trial.iterations != before or result:
                    history.append((n,mode,before,round(t,2),*angles,
                                    *(trial.spot if trial.spot is not None else ('','')),
                                    trial.final_error,result or 'correct'))
                if result:
                    break
            link.stop()
            traces += history
            rows.append(dict(number=n,kind=hit.kind,mode=mode,x_mm=float(goal[0]),y_mm=float(goal[1]),
                             status=result,initial_mm=trial.initial_error,measured_mm=trial.final_error,
                             model_mm=float(np.linalg.norm(landing-goal)),steps=trial.iterations,model_s=t))
    if output is not None:
        output.mkdir(parents=True,exist_ok=True)
        write_csv(output/'仿真十二点.csv', COLUMNS, [(*r,i+1,*MARKS[i]) for i,r in enumerate(samples)])
        write_csv(output/'仿真对比.csv',rows[0].keys(),[r.values() for r in rows])
        write_csv(output/'仿真轨迹.csv',('number','mode','step','model_s','yaw_deg','pitch_deg',
                  'observed_x_mm','observed_y_mm','error_mm','status'),traces)
        meta = dict(source=folder.name, simulation_only=True, solver='damped_broyden', mount=asdict(mount),
                    physical_model=asdict(PHYSICAL), correction=fit.tolist(),
                    training_rms_deg=train.tolist(),leave_one_out_rms_deg=validation.tolist())
        (output/'仿真参数.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    return rows,traces
