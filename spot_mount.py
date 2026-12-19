"""Infer the effective pivot from A4 observations only. No device I/O."""
import numpy as np

from control import HEIGHT, WIDTH, Mount, feasible, valid_xy

POINTS = 12  # same hand-picked calibration marks as stage3_core.MARKS
# Real rigs fit the ideal pinhole+gimbal model only to ~3.5-5 mm RMS (servo
# backlash, partial steps converged by the local Broyden loop leave ~0.5-2 deg
# angle scatter at each mark). Held-out extrapolation roughly doubles that RMS,
# so good runs already peak at 7-10 mm; a 10 mm gate rejected usable fields at
# the boundary. Keep the gate for catching genuinely mislabelled marks
# (typically 25-70 mm off), with margin for the model residual.
HOLD_OUT_LIMIT_MM = 15.0


class MarkMismatch(ValueError):
    def __init__(self, errors, limit=HOLD_OUT_LIMIT_MM):
        self.index = int(np.argmax(errors))
        super().__init__(f'{self.index+1} 号留一偏差 {errors[self.index]:.1f} mm 超过 {limit:g} mm。'
                         '摆位未变可单独重采该点，移动过底座请重采全部。')
        self.limit = float(limit)


def _solve(rows):
    # For fixed pitch offset and signs, z = pivot + scale * ray is linear
    # over complex numbers. |scale| is height, arg(scale) is heading at 90°.
    x, y, yaw, pitch = rows.T
    z = x + 1j*y
    centered = z - z.mean()
    candidates = []
    for sy in (1, -1):
        heading = np.exp(1j*np.deg2rad(sy*(yaw-90)))
        for sp in (1, -1):
            offset = sp*(pitch-90)
            lo, hi = 0.01-offset.min(), 89.99-offset.max()
            if hi <= lo:
                continue
            # Scan the full admissible interval, then refine around its minimum.
            for count in (361, 51, 51, 51):
                grid = np.linspace(lo, hi, count)
                rays = heading / np.tan(np.deg2rad(grid[:, None]+offset))
                u = rays - rays.mean(axis=1, keepdims=True)
                norm = np.sum(np.abs(u)**2, axis=1)
                scales = np.sum(u.conj()*centered, axis=1)/norm
                errors = np.mean(np.abs(centered-scales[:, None]*u)**2, axis=1)
                k = int(np.argmin(errors))
                lo, hi = grid[max(0,k-1)], grid[min(count-1,k+1)]
            b = scales[k]
            origin = z.mean()-b*rays[k].mean()
            zero = (90-sy*np.angle(b, deg=True)) % 360.0
            if abs(b) < 1e-6:
                continue
            # The gimbal must stand beyond one of the two long edges of the
            # sheet. In the paper frame it can appear on the right (x>WIDTH)
            # as well as on the left (x<0): after the phone was re-fixed the
            # rectified frame is mirrored, so the same physical left-hand
            # gimbal lives at x~+360 mm with yaw_sign=-1. Only pivots on the
            # sheet itself (or far off the bench) are rejected.
            if not (origin.real <= 0 or origin.real >= WIDTH):
                continue
            if not (-HEIGHT <= origin.imag <= 2*HEIGHT):
                continue
            m = Mount(float(origin.real), float(origin.imag), float(abs(b)),
                      float(zero), float(90+sp*(40-grid[k])), sy, sp)
            candidates.append((float(errors[k]), m))
    if not candidates:
        raise ValueError('没有符合安装位置的解（光源应位于纸的左侧或右侧之外），请检查点位和角度。')
    return min(candidates, key=lambda item:item[0])


def _predict(m, yaw, pitch):
    angle = np.deg2rad(m.yaw_sign*(yaw-m.yaw_zero))
    down = 40+m.pitch_sign*(pitch-m.pitch_at_40)
    if not 0 < down < 90:
        raise ValueError('预测俯角无效，请检查十二点记录。')
    return [m.x, m.y] + m.h/np.tan(np.deg2rad(down))*np.array([np.cos(angle),np.sin(angle)])


def estimate_mount(rows):
    """Return effective Mount and held-out spot errors for one stationary layout."""
    rows = np.asarray(rows, dtype=float)
    if rows.shape != (POINTS,4) or not np.isfinite(rows).all():
        raise ValueError('需要十二组有效的光斑坐标和双轴指令。')
    if not all(valid_xy(r[:2]) and feasible(r[2:]) for r in rows):
        raise ValueError('落点或角度超出范围。')
    for pair in (rows[:,:2], rows[:,2:]):
        if np.linalg.matrix_rank(pair-pair.mean(axis=0), tol=1e-6) < 2:
            raise ValueError('十二点应覆盖两个方向。')
    mse, mount = _solve(rows)
    errors = []
    for i, row in enumerate(rows):
        _, other = _solve(np.delete(rows,i,axis=0))
        if (mount.yaw_sign,mount.pitch_sign) != (other.yaw_sign,other.pitch_sign):
            raise ValueError('十二点推算的方向不一致，请检查底座和记录。')
        errors.append(float(np.linalg.norm(_predict(other,*row[2:])-row[:2])))
    # Reject unreliable seeds before acquisition uses the geometry model.
    if max(errors) > HOLD_OUT_LIMIT_MM:
        raise MarkMismatch(errors)
    return mount, dict(training_rms_mm=float(np.sqrt(mse)), leave_one_out_mm=errors)
