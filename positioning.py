"""Per-target damped Broyden visual feedback. No device I/O or motion probes."""
import numpy as np

from control import AXIS_LIMITS, COMMAND_STEP, DEADBAND, inverse_jacobian


class PositioningError(ValueError):
    """A controlled stop, with a reason for the trial log."""


FINE_STEP_MM = 2.0


def point_in_polygon(point, polygon):
    """True if a board-millimetre point lies inside a contour (even/odd rule)."""
    polygon = np.asarray(polygon, float).reshape(-1, 2)
    if len(polygon) < 3:
        return False
    x, y = float(point[0]), float(point[1])
    x1, y1 = polygon[:, 0], polygon[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    cross = (y1 > y) != (y2 > y)
    with np.errstate(divide='ignore', invalid='ignore'):
        edge_x = (x2 - x1) * (y - y1) / (y2 - y1) + x1
    return bool(np.count_nonzero(cross & (x < edge_x)) % 2)


def conditioned(matrix):
    if not np.isfinite(matrix).all():
        return False
    high, low = np.linalg.svd(matrix, compute_uv=False)
    return low > 1e-6 and high <= 30 * low


class Broyden:
    """Estimate mm per degree from consecutive settled observations of one goal.

    ``direct`` is the bat's one-step mode: the first correction applies the
    full predicted turn instead of the GUI's conservative 2-degree pacing,
    and subsequent observations only trim the remaining millimetres.
    """
    def __init__(self, direct=False, tolerance=DEADBAND, accept=None):
        self.direct = direct
        self.tolerance = float(tolerance)
        self.accept = max(self.tolerance, float(self.tolerance if accept is None else accept))
        self.jac = None
        self.previous = None
        self.gain = .84
        self.best = np.inf
        self.stalls = self.updates = 0
        self.unresponsive = np.zeros(2)
        self.event = 'initial'
        self.coarse_done = False

    def _learn(self, seed, command, spot, distance):
        prev_cmd, prev_spot, prev_distance = self.previous
        # Use the change of the acknowledged, rounded command. No angle encoder.
        dq = command - prev_cmd
        ds = spot - prev_spot
        predicted = self.jac @ dq
        residual = ds - predicted
        mismatch = np.linalg.norm(residual)
        if np.linalg.norm(ds) < .50:
            # Backlash or quantisation. Do not interpret sensor noise as a
            # reversal, or integrate a long run of unobserved movements.
            # One-shot locating starts with tight trims (0.2-0.5 deg) and the
            # gear slack measured on this rig is ~1 deg, so allow a full slack
            # worth of unobserved command before giving up.
            self.unresponsive += np.abs(dq)
            stalled = 1.6 if self.direct else .8
            if np.max(self.unresponsive) >= stalled - 1e-8:
                raise PositioningError('no_progress')
            if distance < 5:
                self.gain = min(1., self.gain + .10)
            self.event = 'small_response'
            return
        self.unresponsive.fill(0.)
        if distance >= prev_distance - .15:
            self.gain = max(.35, self.gain * .60)
        else:
            self.gain = min(.60 if distance < 5 else .90, self.gain + .10)
        if mismatch > 6 or ds @ predicted < 0:
            self.jac = seed
            self.gain = min(.5, self.gain)
            self.event = 'reset'
            return
        if dq @ dq < .09 or ds @ predicted < .55 * (predicted @ predicted):
            self.event = 'small_response'
            return
        # Relax the good-Broyden rank-one update to limit sensitivity to noise.
        candidate = self.jac + .50 * np.outer(residual, dq) / (dq @ dq)
        # Reject flips and large distortions relative to this point's geometry.
        change = np.linalg.solve(seed, candidate)
        if conditioned(candidate) and np.linalg.norm(change - np.eye(2), ord=2) <= .75:
            self.jac = candidate
            self.updates += 1
            self.event = 'learn'
        else:
            self.jac = seed
            self.event = 'reject'

    def step(self, mount, fit, goal, spot, command, *, inside=False):
        error = np.asarray(goal) - spot
        distance = float(np.linalg.norm(error))
        if distance <= self.tolerance:
            return command
        slope = inverse_jacobian(mount, fit, spot)
        if not conditioned(slope):
            raise PositioningError('invalid_jacobian')
        seed = np.linalg.inv(slope)
        if distance < self.best - .15:
            self.best, self.stalls = distance, 0
        else:
            self.stalls += 1
            if self.stalls >= 8:
                raise PositioningError('no_progress')
        if self.previous is None:
            self.jac = seed
        else:
            self._learn(seed, command, spot, distance)

        # Damped least squares, with damping scaled to the current response.
        j = self.jac
        damping = .06 * np.linalg.norm(j)
        normal = j.T @ j + damping**2 * np.eye(2)
        if self.direct:
            # One-shot positioning: a large residual takes the full model
            # prediction in one move.  Once the beam is already inside the
            # target paper piece, every trim is a small inward nudge of at
            # most 2 mm (predicted): the spot visibly creeps towards the
            # centre inside the paper instead of jumping/bouncing across it.
            if inside:
                gain = min(self.gain, .65)
                limit = None
            elif not self.coarse_done and distance > 12:
                gain = 1.0
                limit = 24.
            else:
                gain = min(self.gain, .72)
                limit = 4. if (not self.coarse_done or distance > 4) else .8
        else:
            gain = self.gain
            limit = 2.0 if distance > 12 else (.8 if distance > 4 else .4)
        delta = np.linalg.solve(normal, j.T @ (gain * error))
        if limit is None:
            # Clip the smooth prediction to the 2 mm fine-adjustment range
            # while the spot sits inside the paper.
            pushed = j @ delta
            size = float(np.linalg.norm(pushed))
            if size > FINE_STEP_MM:
                delta = delta * (FINE_STEP_MM / size)
        else:
            delta *= limit / max(limit, np.max(np.abs(delta)))
        if self.direct:
            # Snap the predicted turn onto the actuator grid and test its
            # immediate neighbours, so the recorded command is the applied one.
            base = np.round((command + delta) / COMMAND_STEP) * COMMAND_STEP
            # Search a small box around the predicted tick: the model slope
            # can be off by ~40%, so the best achievable tick may be a few
            # steps short of (or past) the smooth prediction.
            cells = np.mgrid[-3:4, -3:4].reshape(2, -1).T * COMMAND_STEP
            choices = np.round(np.clip(base[None, :] + cells, *AXIS_LIMITS), 1)
            choices = np.vstack([choices, np.round(np.clip(command, *AXIS_LIMITS), 1)])
        else:
            # Pick the best neighbouring 0.1 degree grid point jointly for both axes.
            ticks = delta * 10
            a, b = np.floor(ticks), np.ceil(ticks)
            grid = np.array([a, b, [a[0], b[1]], [b[0], a[1]], [0., 0.]])
            choices = np.round(np.clip(command + grid / 10, *AXIS_LIMITS), 1)
        motion = choices - command
        predicted = motion @ j.T
        costs = np.sum((predicted - gain * error)**2, axis=1)
        costs += damping**2 * np.sum(motion**2, axis=1)
        if self.direct and inside:
            # Hard guard after grid snapping: never choose a tick whose
            # predicted beam displacement leaves the 2 mm fine range.
            within = np.linalg.norm(predicted, axis=1) <= FINE_STEP_MM + 1e-9
            if within.any():
                costs = np.where(within, costs, np.inf)
        best = int(np.argmin(costs))
        if not np.any(motion[best]):
            # With a small gain even the closest tick may round to zero.
            # Only accept an adjacent tick if the full residual would decrease
            # clearly; otherwise stop rather than hop over the target.
            full = np.linalg.norm(motion @ j.T - error, axis=1)
            margin = .15 if self.direct else .15
            if self.direct:
                # The servo's real step can be larger than the smooth model
                # predicts; demand a clear predicted gain before risking an
                # overshoot to the opposite side.
                margin = max(.15, .18 * distance)
            if full.min() < distance - margin:
                best = int(np.argmin(full))
        if self.direct:
            self.coarse_done = True
        self.previous = (command.copy(), spot.copy(), distance)
        return choices[best]
