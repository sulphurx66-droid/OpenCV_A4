"""Reproducible numerical bench model. No camera, controller or light source is used."""
import argparse
import csv
from pathlib import Path

import numpy as np

from control import DEADBAND, Mount, fit_correction, nominal_commands
from positioning import Broyden, PositioningError

MOUNT = Mount()
PHYSICAL = Mount(x=-158.5, y=103.5, h=213, yaw_zero=91.85, pitch_at_40=88.65)
FIT_POINTS = [(x,y) for x in (30,148.5,267) for y in (25,105,185)]
TEST_POINTS = [(x,y) for x in (55,114,183,241) for y in (47,105,164)]


def predicted_actual(command, bias):
    """Map a quantized command to a model spot with an approach-dependent bias."""
    angle = np.round(np.asarray(command) / .1) * .1 + bias
    yaw = np.radians(angle[0] - PHYSICAL.yaw_zero)
    down = np.radians(angle[1] - PHYSICAL.pitch_at_40 + 40)
    r = PHYSICAL.h / np.tan(down)
    return np.array([PHYSICAL.x + r*np.cos(yaw), PHYSICAL.y + r*np.sin(yaw)])


def summarize(items):
    errors = [item['error_mm'] for item in items]
    return dict(mean=np.mean(errors), max=max(errors), rmse=np.sqrt(np.mean(np.square(errors))),
                count=sum(e <= DEADBAND for e in errors))


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261025)
    fit_rows = [(*xy, *(PHYSICAL.angles(xy) + rng.normal(0,.07,2))) for xy in FIT_POINTS]
    fit, residual = fit_correction(fit_rows, MOUNT)
    rows = []
    for n, xy in enumerate(TEST_POINTS, 1):
        target = np.array(xy, dtype=float)
        bias = np.array([.35*(-1)**n, .38*(-1)**(n//2)])
        baseline = nominal_commands(MOUNT, target)
        opened = nominal_commands(MOUNT, target, fit)
        for name, command in (('nominal', baseline), ('field_fit', opened), ('closed', opened)):
            command = np.round(command,1)
            start = predicted_actual(command, bias)
            rounds = 0
            if name == 'closed':
                solver = Broyden()
                while rounds < 12:
                    observed = predicted_actual(command,bias) + np.median(rng.normal(0,.29,(3,2)),axis=0)
                    if np.linalg.norm(target-observed) <= DEADBAND:
                        break
                    try:
                        updated = solver.step(MOUNT, fit, target, observed, command)
                    except PositioningError:
                        break
                    if np.array_equal(updated, command):
                        break
                    command = updated
                    rounds += 1
            actual = predicted_actual(command, bias)
            rows.append(dict(id=n, mode=name, x_mm=xy[0], y_mm=xy[1], spot_x_mm=actual[0],
                             spot_y_mm=actual[1], error_mm=np.linalg.norm(target-actual),
                             initial_mm=np.linalg.norm(target-start), updates=rounds))
    with (output/'control_simulation.csv').open('w',newline='',encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for mode in ('nominal','field_fit','closed'):
        items = [item for item in rows if item['mode'] == mode]
        s = summarize(items)
        print(f"{mode}: mean {s['mean']:.3f} mm, max {s['max']:.3f} mm, RMSE {s['rmse']:.3f} mm, "
              f"<=2 mm {s['count']}/{len(items)}, max updates {max(x['updates'] for x in items)}")
    print('Fit RMS in degrees:', residual)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results'))
    run(parser.parse_args().output)
