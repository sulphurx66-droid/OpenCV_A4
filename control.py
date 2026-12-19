"""Table-plane geometry and two-axis controller. Units: mm and degrees."""
from dataclasses import dataclass
import math

import numpy as np

WIDTH, HEIGHT, SCALE = 297, 210, 3
AXIS_LIMITS = (45.0, 135.0)
DEADBAND = 2.0
SETTLE = 0.30
VERIFY = 3
MAX_TIME = 8.0
# Fine grid used for every logged command.  Bench tests on this rig show that
# 0.1-degree commands do produce repeatable intermediate landings once the
# gear slack is taken up by approach(), so the old 0.2-degree restriction only
# coarsened the final trim (~3-5 mm per tick) and made targets fall between
# adjacent landings.
COMMAND_STEP = 0.1
# Firmware motion profile (desk_gimbal.ino): one 0.1-degree step per 20 ms
# tick, top speed 10 steps/tick (50 deg/s), acceleration 1.5 steps/tick^2
# (375 deg/s^2).  Wait times below must never be shorter than the real slew.
SLEW_MAX_DPS = 50.0
SLEW_ACCEL_DPS2 = 375.0


def slew_time(delta_deg):
    """Seconds the firmware needs to slew the larger axis by delta_deg."""
    d = float(np.max(np.abs(delta_deg)))
    if d <= 0.0:
        return 0.0
    t_acc = SLEW_MAX_DPS / SLEW_ACCEL_DPS2
    d_acc = 0.5 * SLEW_MAX_DPS * t_acc
    if d >= 2.0 * d_acc:
        return d / SLEW_MAX_DPS + t_acc
    return 2.0 * math.sqrt(d / SLEW_ACCEL_DPS2)


def quantize_command(command):
    """Snap an angle pair to the fine command grid (COMMAND_STEP degrees)."""
    q = np.round(np.asarray(command, dtype=float) / COMMAND_STEP) * COMMAND_STEP
    return np.round(q, 1)


@dataclass(frozen=True)
class Mount:
    x: float = -160.0
    y: float = 105.0
    h: float = 210.0
    yaw_zero: float = 90.0
    pitch_at_40: float = 90.0
    yaw_sign: int = 1
    pitch_sign: int = 1

    def __post_init__(self):
        if not np.isfinite([self.x, self.y, self.h, self.yaw_zero, self.pitch_at_40]).all() or self.h <= 0:
            raise ValueError('安装尺寸必须有效，光源高度必须大于零。')
        if self.yaw_sign not in (-1,1) or self.pitch_sign not in (-1,1):
            raise ValueError('方向只能取 +1 或 -1。')

    def angles(self, xy):
        dx, dy = np.asarray(xy, dtype=float) - [self.x, self.y]
        yaw = self.yaw_zero + self.yaw_sign * math.degrees(math.atan2(dy, dx))
        # atan2 is only defined modulo 360 deg: a pivot placed to the right of
        # the sheet (x > WIDTH, heading ~180 deg) crosses the +-180 branch cut
        # across the sheet. Unwrap onto the servo's command band (centred on
        # 90 deg) so nearby points map to nearby commands.
        yaw -= 360.0 * round((yaw - 90.0) / 360.0)
        down = math.degrees(math.atan2(self.h, math.hypot(dx, dy)))
        return np.array([yaw,
                         self.pitch_at_40 + self.pitch_sign * (down - 40)])


def nominal_commands(mount, xy, correction=None):
    ideal = mount.angles(xy)
    if correction is not None:
        if np.shape(correction) != (3,2) or not np.isfinite(correction).all():
            raise ValueError('修正矩阵必须是 3 × 2 的有限数值。')
        ideal += np.r_[1.0, (ideal - 90.0) / 45.0] @ correction
    return ideal


def fit_correction(rows, mount):
    rows = np.asarray(rows, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 4 or len(rows) < 6 or not np.isfinite(rows).all():
        raise ValueError('Need at least six finite rows: x,y,yaw,pitch')
    if not all(valid_xy(row[:2]) and feasible(row[2:]) for row in rows):
        raise ValueError('落点或角度超出范围。')
    ideal = np.array([mount.angles(xy) for xy in rows[:, :2]])
    design = np.column_stack((np.ones(len(rows)), (ideal - 90.0) / 45.0))
    if np.linalg.matrix_rank(design) < 3 or np.linalg.cond(design) > 30:
        raise ValueError('Calibration points must cover both table axes')
    correction = np.linalg.lstsq(design, rows[:, 2:] - ideal, rcond=None)[0]
    rms = np.sqrt(np.mean((design @ correction - (rows[:, 2:] - ideal)) ** 2, axis=0))
    return correction, rms


def valid_xy(xy, margin=0.0):
    x, y = xy
    return margin <= x <= WIDTH - margin and margin <= y <= HEIGHT - margin


def feasible(command):
    low, high = AXIS_LIMITS
    command = np.asarray(command, dtype=float)
    return command.shape == (2,) and bool(np.all((low <= command) & (command <= high)))


def inverse_jacobian(mount, feedforward, spot):
    """Local slope of the calibrated command map, in degrees/mm."""
    delta_mm = 0.5
    columns = []
    for axis in np.eye(2) * delta_mm:
        columns.append((nominal_commands(mount, spot + axis, feedforward)
                        - nominal_commands(mount, spot - axis, feedforward)) / (2 * delta_mm))
    return np.column_stack(columns)


def correction_step(mount, feedforward, target, spot, command):
    """Original fixed-gain baseline for offline comparisons."""
    error = np.asarray(target) - spot
    if np.linalg.norm(error) <= DEADBAND:
        return command
    slope = inverse_jacobian(mount, feedforward, spot)
    gain, step = (0.65, 5.0) if np.linalg.norm(error) > 8.0 else (0.45, 1.5)
    change = np.clip(gain * (slope @ error), -step, step)
    return np.round(np.clip(command + change, *AXIS_LIMITS), 1)
