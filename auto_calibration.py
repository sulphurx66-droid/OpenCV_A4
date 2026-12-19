"""Per-session point selection and nonblocking calibration, without device I/O."""
import cv2 as cv
import numpy as np

from control import (AXIS_LIMITS, COMMAND_STEP, SCALE, feasible, inverse_jacobian,
                     quantize_command, valid_xy)
from positioning import conditioned
from spot_mount import _solve, _predict


class StartSweep:
    """One bounded raster in raw servo command degrees, independent of mounting."""
    YAW = range(60,121,5)
    PITCH = range(90,136,5)
    description = '扫描指令 · 水平 60°–120° · 竖直 90°–135°'

    def __init__(self):
        # Walk from the initial centre to the first row's edge in 5° steps.
        path = [(yaw,self.PITCH[0]) for yaw in range(90,self.YAW[0],-self.YAW.step)]
        for i,pitch in enumerate(self.PITCH):
            row = self.YAW if i%2==0 else self.YAW[::-1]
            path.extend((yaw,pitch) for yaw in row)
        self.path = np.array(path,float)
        self.index = 0

    def next_pose(self, current):
        while self.index < len(self.path):
            pose = self.path[self.index].copy()
            self.index += 1
            if np.allclose(pose,current,atol=.001):
                continue
            if not (feasible(pose) and 60 <= pose[0] <= 120 and 90 <= pose[1] <= 135):
                raise ValueError('扫描角度越界，已停止。')
            return pose
        raise ValueError('已扫完整个可达范围，未找到稳定的起始光斑。请核对安装角和画面。')


def select_marks(background, hits, mount=None, *, alternatives=False):
    """One accessible blank patch per cell. Avoid paper, highlights and borders."""
    free = np.full(background.shape[:2],255,np.uint8)
    cv.drawContours(free,[hit.contour for hit in hits],-1,0,cv.FILLED)
    free[cv.cvtColor(background,cv.COLOR_BGR2GRAY) >= 178] = 0
    free[[0,-1],:] = 0
    free[:,[0,-1]] = 0
    clearance = cv.distanceTransform(free,cv.DIST_L2,5)/SCALE
    plan, backups = [], {}
    for y in (32,105,178):
        # Keep the last column inside the pitch reach measured on the bench
        # (pitch is limited to 135 deg: at y=30 the beam only reaches x~227,
        # so the old x=254 column was unreachable and stalled calibration).
        for x in (58,108,158,206):
            options = []
            upper = x + (12 if x >= 200 else 20)
            for yy in range(y-14,y+15,2):
                for xx in range(max(54,x-20),min(284,upper)+1,2):
                    space = clearance[yy*SCALE,xx*SCALE]
                    if space < 11:
                        continue
                    if mount is not None and not feasible(mount.angles((xx,yy))):
                        continue
                    score = min(space,23) - .32*np.hypot(xx-x,yy-y)
                    options.append((score,xx,yy))
            if not options:
                raise ValueError(f'第 {len(plan)+1} 区没有可用空白点，请检查纸片、反光和行程。')
            plan.append(max(options)[1:])
            if alternatives:
                px,py = plan[-1]
                nearby = [o for o in options if 9 <= np.hypot(o[1]-px,o[2]-py) <= 16]
                if nearby:
                    # Prefer the inner side: a left-hand mount typically
                    # gives smaller mm per tick closer to the pivot.
                    best = max(nearby,key=lambda o:o[0]-.20*o[1]-.08*abs(o[2]-105))
                    backups[len(plan)-1] = np.array(best[1:],float)
    points = np.array(plan,float)
    return (points,backups) if alternatives else points


class AutoCalibration:
    """Advance once per *stable* measurement. The caller owns timing and STOP.

    ``allow_jump`` switches the headless bat runner to a one-step-then-trim
    policy: it takes the full model/Broyden correction toward each mark and
    only makes small trims afterwards. The GUI keeps its original <=2
    degree-per-step pacing.
    """
    def __init__(self, field, backups=None, *, allow_jump=False):
        self.field = field
        self.backups = backups if backups is not None else {}
        self.allow_jump = allow_jump
        self.index = None
        self.jac = None
        self.prev = None
        self.columns = []
        self.samples = []
        self.geometry = field.mount
        self.steps = self.stalls = 0
        self.best = np.inf
        self.jump = None
        self.expected_motion = None
        self.probe_attempts = 0
        self.lost_retries = 0
        # The bat probes with 2 degrees: a 1-degree request can sit inside the
        # servo deadband or the camera noise floor and gives a useless slope.
        self.probe_step = 2.0 if allow_jump else 1.0
        self.probe_dir = 1.0
        self.probe_sync = False
        self.cond_retries = 0
        self.retry_note = None
        self.message = '等待起始光斑稳定'

    @staticmethod
    def _inward(axis, spot):
        """Prefer the probe direction that moves the spot toward the sheet centre.

        For the A4 bench the yaw axis shifts the spot mostly along y and the
        pitch axis mostly along x (verified on the rig: yaw+ -> +y, pitch+ -> +x).
        Starting a probe from an edge-hugging spot must not push it off the
        sheet, so each axis first steps inward; the measured column still
        carries its real sign.
        """
        if axis == 0:
            return 1.0 if spot[1] < 105.0 else -1.0
        return 1.0 if spot[0] < 148.5 else -1.0

    def retry_lost(self, spot, cmd):
        """A probe lost the beam (off the sheet): reverse and retry from the base pose."""
        if self.jac is not None or self.prev is None or self.lost_retries >= 2:
            return False
        self.lost_retries += 1
        self.probe_dir *= -1.0
        # The next advance() call reports the pose we just returned to, which
        # becomes the fresh baseline; clearing prev keeps _response() from
        # mistaking "no command change" for a failed motion.
        self.prev = None
        self.expected_motion = None
        self.message = '试动后光斑消失，退回原位改向另一侧试动'
        self.retry_note = None
        return True

    def _response(self, spot, cmd):
        if self.prev is None:
            return
        dq, ds = cmd-self.prev[0], spot-self.prev[1]
        movement = np.linalg.norm(ds)
        if self.jump is not None:
            # A planned geometry jump may cross several cells in one command:
            # validate it against the temporary model instead of the local
            # Broyden Jacobian, then let the next advance refine locally.
            expected = self.jump
            self.jump = None
            if movement < .5:
                raise ValueError('指令发出后光斑未移动，请检查舵机。')
            predicted_move = np.linalg.norm(expected-self.prev[1])
            off = float(np.linalg.norm(spot-expected))
            if off > max(35., .30*predicted_move):
                # The interim mount fit can extrapolate poorly to a corner it
                # has not sampled yet (four clustered marks bias the pivot
                # distance: the first 5-point fit here moved h from 558 to
                # 187 mm). The landing is still a real, on-sheet measurement;
                # rejecting the whole run for a stale open-loop guess is
                # wasteful. Accept it as long as it is a plausible move on
                # the sheet, update the local slope and let the refreshed
                # model/trims converge.
                plausible = (valid_xy(spot, 1) and movement > .5
                             and .30*predicted_move <= movement <= 2.9*predicted_move)
                if not plausible:
                    raise ValueError(f'大步落点与预测偏差过大（落点偏差 {off:.1f} mm，'
                                     f'实测位移 {movement:.1f} mm，预计 {predicted_move:.1f} mm），'
                                     '请检查安装和光斑。')
                dq = cmd - self.prev[0]
                if self.jac is not None and dq @ dq > 0:
                    ds = spot - self.prev[1]
                    candidate = self.jac + .65*np.outer(ds-self.jac@dq, dq)/(dq @ dq)
                    if conditioned(candidate) and np.linalg.cond(candidate) <= 10:
                        self.jac = candidate
            return
        if dq @ dq < .005 or (movement > 42 and not self.allow_jump):
            raise ValueError('落点跳变或指令无变化，请检查画面和舵机。')
        if self.jac is None:
            axis = len(self.columns)
            if self.allow_jump and self.probe_sync:
                # The previous probe gave an implausible displacement (stale
                # video frame, deadband or overshoot). Treat this observation
                # as a clean baseline; the next move is measured against it.
                self.probe_sync = False
                return
            span = max(1., abs(float(dq[axis])))
            low, high = (.7 * span, 40. * span) if self.allow_jump else (1., 25.)
            if not low <= movement <= high:
                # A one-degree probe can land on a stale video frame (WiFi
                # camera lag), on the board border or on a mechanical deadband.
                # In the headless bat, adapt the probe instead of aborting the
                # whole run: larger if tiny, smaller/reversed if huge.
                if self.allow_jump and self.probe_attempts < 3:
                    self.probe_attempts += 1
                    self.probe_sync = True
                    if movement < low:
                        self.probe_step = min(4., max(2., self.probe_step * 2))
                    else:
                        self.probe_step = max(.4, self.probe_step / 2)
                        self.probe_dir *= -1.
                    self.message = (f'试动位移 {movement:.1f} mm 异常，'
                                    f'改用 {self.probe_step:g}° 重试两轴方向')
                    self.retry_note = self.message
                    return
                raise ValueError(f'起始试动响应异常（实测位移 {movement:.1f} mm，'
                                 f'光斑 ({spot[0]:.1f}, {spot[1]:.1f}) mm），'
                                 '请检查光斑、舵机和行程。')
            self.columns.append(ds / dq[axis])
            if len(self.columns) < 2:
                self.probe_attempts = 0
                self.probe_dir = 1.0
                return
            jac = np.column_stack(self.columns)
            if conditioned(jac) and np.linalg.cond(jac) <= 10:
                self.jac = jac
                self.probe_attempts = 0
                self.probe_step = 1.0
                self.probe_dir = 1.0
                return
            yaw = float(np.linalg.norm(jac[:, 0]))
            pitch = float(np.linalg.norm(jac[:, 1]))
            if self.allow_jump and self.cond_retries < 2:
                # Small or noisy probes (camera latency, servo deadband) give
                # two nearly parallel response vectors. A larger probe step
                # lifts the real displacement above the noise floor.
                self.cond_retries += 1
                self.columns = []
                self.probe_attempts = 0
                self.probe_dir = 1.0
                self.probe_step = min(3.0, max(2.0, self.probe_step * 2.0))
                self.probe_sync = True
                self.message = (f'偏航 {yaw:.1f}/俯仰 {pitch:.1f} mm/° 响应难以区分，'
                                f'改用 {self.probe_step:g}° 重新确认两轴方向')
                self.retry_note = self.message
                return
            raise ValueError(f'两轴响应无法区分（偏航 {yaw:.1f}、俯仰 {pitch:.1f} mm/°），'
                             '请检查安装和光斑。')
        prediction = self.jac @ dq
        pred_norm = float(np.linalg.norm(prediction))
        off = float(np.linalg.norm(ds - prediction))
        if self.allow_jump:
            # During the first marks the only slope available is the two-point
            # probe Jacobian measured near the starting spot.  Across the sheet
            # the projection is strongly nonlinear (a 45 mm predicted move can
            # really be 80-90 mm near the far edge).  A real on-sheet landing
            # that still travels in the predicted direction is therefore
            # accepted and used to refresh the local slope; only an implausible
            # measurement (off-sheet, reversed, or absurd distance) aborts.
            if movement > max(42., 1.8*pred_norm) or off > max(10., .85*pred_norm):
                plausible = (valid_xy(spot, 1) and movement > .5
                             and movement <= 130.
                             and (pred_norm < .5 or ds @ prediction > 0))
                if not plausible:
                    if movement > max(42., 1.8*pred_norm):
                        raise ValueError(f'落点跳变或指令无变化（实测位移 {movement:.1f} mm，'
                                         f'预测 {pred_norm:.1f} mm，'
                                         f'Δ指令 {dq[0]:+.1f}°/{dq[1]:+.1f}°），请检查画面和舵机。')
                    raise ValueError(f'光斑运动与预测不符（实测位移 {movement:.1f} mm，'
                                     f'预测 {pred_norm:.1f} mm，'
                                     f'Δ指令 {dq[0]:+.1f}°/{dq[1]:+.1f}°），请复核摆位和相机。')
                if dq @ dq > 0:
                    candidate = self.jac + .65*np.outer(ds-prediction,dq)/(dq @ dq)
                    if conditioned(candidate) and np.linalg.cond(candidate) <= 20:
                        self.jac = candidate
                return
            if movement < .5:
                # A deadband step can genuinely leave the spot where it was;
                # let the stall/backup logic handle it instead of aborting.
                return
            if (dq @ dq >= .04 and movement >= 1.2
                    and ds @ prediction > .4*(prediction @ prediction)):
                if dq @ dq < 1.0:
                    # Near the target the trims are small, yet they are where
                    # the local slope matters most: the probe Jacobian holds
                    # the slope near the start (pitch ~4 mm/deg) while at yaw
                    # 74 deg/pitch 132 deg pitch moves x ~9.5 mm/deg.  Leaving
                    # small moves out of the update kept that stale slope, so
                    # the controller kept jumping to the same wrong pitch
                    # (132.2 <-> 131.7) and bounced around the mark until the
                    # stall guard aborted the run.  Trust a trim move that is
                    # clearly above spot noise, with a gentler gain.
                    candidate = self.jac + .45*np.outer(ds-prediction,dq)/(dq @ dq)
                    if conditioned(candidate) and np.linalg.cond(candidate) <= 15:
                        self.jac = candidate
                    return
                candidate = self.jac + .65*np.outer(ds-prediction,dq)/(dq @ dq)
                if conditioned(candidate) and np.linalg.cond(candidate) <= 10:
                    self.jac = candidate
            return
        if movement < .5:
            if pred_norm>9:
                raise ValueError(f'指令发出后光斑未移动（Δ指令 {dq[0]:+.1f}°/{dq[1]:+.1f}°，'
                                 f'预测 {pred_norm:.1f} mm），请检查舵机或回差。')
            return
        if off>max(10,.85*pred_norm):
            raise ValueError(f'光斑运动与预测不符（实测位移 {movement:.1f} mm，'
                             f'预测 {pred_norm:.1f} mm，'
                             f'Δ指令 {dq[0]:+.1f}°/{dq[1]:+.1f}°），请复核摆位和相机。')
        if dq @ dq >= .09 and ds @ prediction > .4*(prediction @ prediction):
            candidate = self.jac + .65*np.outer(ds-prediction,dq)/(dq @ dq)
            if conditioned(candidate) and np.linalg.cond(candidate) <= 10:
                self.jac = candidate

    def _refresh_geometry(self, spot, cmd):
        # A local secant cannot predict the changing slope over the entire
        # board. Use only well-separated live measurements for an interim
        # estimate. Final validation still uses the twelve accepted points.
        if all(np.linalg.norm(spot-row[:2])>=12 for row in self.samples):
            self.samples.append(np.r_[spot,cmd])
            rows = np.asarray(self.samples)
            # Five well-spread marks pin the interim mount model far better
            # than four: with only the top row sampled, the pivot distance is
            # under-constrained and a jump to the opposite corner missed by
            # 40 mm. Final validation still uses the twelve accepted points.
            need = 5 if self.allow_jump else 6
            if len(rows)>=need and np.linalg.svd(rows[:,:2]-rows[:,:2].mean(0),compute_uv=False)[1]>28:
                try:
                    mse, model = _solve(rows)
                except ValueError:
                    pass
                else:
                    if mse <= (10 if self.allow_jump else 25) and np.linalg.norm(model.angles(spot)-cmd)<2:
                        self.geometry = model
        if self.geometry is not None:
            slope = inverse_jacobian(self.geometry,None,spot)
            if conditioned(slope):
                seed = np.linalg.inv(slope)
                if self.allow_jump:
                    self.jac = seed
                elif np.linalg.det(seed)*np.linalg.det(self.jac)>0:
                    self.jac = .8*seed + .2*self.jac
                    if not conditioned(self.jac):
                        raise ValueError('两轴模型不稳定，请复核摆位。')

    def _swap_backup(self, spot, cmd):
        """Replace the current unreached mark with this cell's backup patch."""
        if (self.index is None or self.index in self.field.rows
                or self.index not in self.backups):
            return False
        point = self.backups.pop(self.index)
        self.field.change_mark(self.index, point)
        self.steps = self.stalls = 0
        self.best = np.inf
        self.prev = None
        self.jump = None
        self.expected_motion = None
        self.message = f'{self.index+1} 号点不可达，改用同区备用点 ({point[0]:.0f}, {point[1]:.0f})'
        self.retry_note = self.message
        return True

    def advance(self, spot, cmd):
        spot,cmd = np.asarray(spot,float),np.asarray(cmd,float)
        # Before the first probe the spot must sit well inside the sheet; once
        # calibrating, a slightly edge-hugging landing is still usable because
        # the next correction brings the beam back toward the marks.
        # The laser's reachable patch can meet the backing sheet right at an
        # edge; once a motion model exists the next step heads for an interior
        # mark, so a spot touching the border is still a usable starting point.
        margin = 8 if self.jac is None else (0 if self.allow_jump else 2)
        if not valid_xy(spot,margin) or not feasible(cmd):
            raise ValueError('起始光斑或落点过于靠边，请先让光斑进入底纸中部。')
        if self.prev is None and self.field.mount is not None:
            slope = inverse_jacobian(self.field.mount,None,spot)
            if not conditioned(slope):
                raise ValueError('请检查安装参数。')
            self.jac = np.linalg.inv(slope)
        self._response(spot,cmd)
        self.prev = (cmd.copy(),spot.copy())
        self.expected_motion = None
        if self.jac is None:
            inner = 8 if self.allow_jump else 24
            if not valid_xy(spot, inner):
                raise ValueError(f'初始光斑太靠边，请先移到距纸边 {inner} mm 以上的位置。')
            axis = len(self.columns)
            dest = cmd.copy()
            if self.allow_jump:
                # Step inward from the edge first, then keep the base step;
                # probe_dir only flips after an implausible or lost probe.
                step = self.probe_step
                direction = self._inward(axis, spot) * self.probe_dir
            else:
                step = 1.
                direction = 1. if cmd[axis] <= 90 else -1.
            dest[axis] += step * direction
            self.message = (self.retry_note
                            or '确认两轴方向 · '+('偏航' if axis==0 else '俯仰'))
            self.retry_note = None
            if self.allow_jump:
                dest = quantize_command(dest)
            return np.round(dest,1)

        self._refresh_geometry(spot,cmd)
        marks = self.field.marks
        while True:
            if self.index is None:
                todo = [i for i in range(len(marks)) if i not in self.field.rows or i==self.field.retry_mark]
                if not todo:
                    return None
                self.index = min(todo,key=lambda i:np.linalg.norm(marks[i]-spot))
                self.steps = self.stalls = 0
                self.best = np.inf
            error = marks[self.index]-spot
            distance = np.linalg.norm(error)
            if distance > 2.:
                break
            self.field.record(self.index,spot,cmd)
            self.index = None

        if distance < self.best-.25:
            self.best, self.stalls = distance, 0
        else:
            self.stalls += 1
        # Two adjacent actuator positions may straddle an unreachable mark.
        # Switch once to a different preselected blank patch in the same cell.
        # Never promote the latest observation itself to a reference point.
        if (self.stalls>=4 and distance<6 and self.index in self.backups
                and self.index not in self.field.rows):
            self.field.change_mark(self.index,self.backups.pop(self.index))
            error = marks[self.index]-spot
            distance = np.linalg.norm(error)
            self.stalls = 0
            self.best = distance
        if self.steps >= 32 or self.stalls >= 6:
            raise ValueError(f'{self.index+1} 号点未收敛，请检查回差或行程。')
        # Once a live movement model exists, jump straight to the predicted
        # command for the next mark instead of crawling there in 2-degree
        # steps. The following measurements still refine it to the 2 mm mark.
        if (self.allow_jump and self.steps == 0 and distance > 2.
                and self.geometry is not None):
            try:
                jump = quantize_command(np.clip(self.geometry.angles(marks[self.index]),
                                                *AXIS_LIMITS))
                expected = np.asarray(_predict(self.geometry, *jump), float)
            except (ValueError, AttributeError):
                jump = None
            if (jump is not None and feasible(jump)
                    and valid_xy(expected, 5)
                    and np.max(np.abs(jump-cmd)) >= .2):
                self.steps += 1
                self.jump = expected
                self.expected_motion = float(np.linalg.norm(expected-spot))
                self.message = f'跨格前往 {self.index+1} 号 · 预计还差 {distance:.1f} mm'
                return jump
        # Bound both the predicted image displacement and the angular change.
        if self.allow_jump:
            # Headless bat: take the direct Broyden step instead of crawling in
            # 2-degree increments; the next measurement trims the landing.
            gain = .85 if distance > 5 else .80
            change = np.linalg.solve(self.jac, error*gain)
            limit = 18. if distance > 12 else (4. if distance > 4 else .8)
        else:
            gain = .8 if distance > 5 else .65
            change = np.linalg.solve(self.jac,error*min(gain,21./distance))
            limit = 2. if distance>12 else (.8 if distance>4 else .4)
        change *= limit/max(limit,np.max(np.abs(change)))
        if self.allow_jump and self.geometry is None:
            # The probe Jacobian is only a local slope: the real projection is
            # nonlinear, so a long open-loop move overshoots (and can throw the
            # spot off the sheet). Until a fitted geometry model exists, cap
            # the predicted displacement per step to about one cell so the
            # next observation refreshes the slope.
            span = float(np.linalg.norm(self.jac @ change))
            if span > 45.:
                change *= 45. / span
        dest = np.round(np.clip(cmd+change,*AXIS_LIMITS),1)
        if self.allow_jump:
            dest = quantize_command(dest)
        predicted = spot+self.jac@(dest-cmd)
        if distance<=5 and np.linalg.norm(marks[self.index]-predicted)>=distance:
            # A damped update can round to zero. Compare adjacent protocol
            # ticks without guessing a direction in image coordinates.
            step = COMMAND_STEP if self.allow_jump else .1
            grid = np.mgrid[-1:2,-1:2].reshape(2,-1).T * step
            options = cmd + grid
            if self.allow_jump:
                options = quantize_command(options)
            else:
                options = np.round(np.clip(options,*AXIS_LIMITS),1)
            options = options[np.isfinite(options).all(axis=1)]
            cost = np.linalg.norm(error-(options-cmd)@self.jac.T,axis=1)
            dest = options[np.argmin(cost)]
            predicted = spot+self.jac@(dest-cmd)
        if (not valid_xy(predicted,8) or np.linalg.norm(marks[self.index]-predicted) >= distance):
            # The planned blank point can sit just beyond the servo travel
            # (e.g. past pitch 135 near a corner). Swap once to the backup
            # patch of the same cell instead of aborting the whole run.
            if self._swap_backup(spot, cmd):
                return self.advance(spot, cmd)
            detail = ''
            if self.geometry is not None:
                try:
                    need = self.geometry.angles(marks[self.index])
                except (ValueError, AttributeError):
                    need = None
                if need is not None:
                    low, high = AXIS_LIMITS
                    over = []
                    for name, value in (('偏航', need[0]), ('俯仰', need[1])):
                        if value > high:
                            over.append(f'{name} {value:.1f}° 超过上限 {high:g}°')
                        elif value < low:
                            over.append(f'{name} {value:.1f}° 低于下限 {low:g}°')
                    tail = ('；'.join(over) if over else
                            f'按当前模型需要 偏航 {need[0]:.1f}°/俯仰 {need[1]:.1f}°，无法再靠近')
                    detail = f'（{tail}，当前指令 {cmd[0]:.1f}°/{cmd[1]:.1f}°，请重新摆位云台）'
            raise ValueError(f'{self.index+1} 号点超出可用行程或精度受限{detail}。')
        self.steps += 1
        self.expected_motion = float(np.linalg.norm(predicted-spot))
        self.message = f'正在对准 {self.index+1} 号 · 还差 {distance:.1f} mm'
        return dest
