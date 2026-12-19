"""Intrinsic calibration, four-corner rectification and field-fit utility."""
import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from control import Mount, SCALE, fit_correction, valid_xy, nominal_commands
from vision import BOARD_CORNERS, Rectifier, image_in


def intrinsics(args):
    board = (args.cols, args.rows)
    coordinates = np.zeros((args.rows*args.cols, 3), np.float32)
    coordinates[:, :2] = np.mgrid[:args.cols, :args.rows].T.reshape(-1, 2) * args.square_mm
    points, images, names = [], [], []
    size = None
    for path in sorted(Path(args.folder).iterdir()):
        if path.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.bmp'):
            continue
        gray = cv.cvtColor(image_in(path), cv.COLOR_BGR2GRAY)
        if size is None:
            size = gray.shape[1::-1]
        if gray.shape[1::-1] != size:
            raise ValueError(f'Resolution mismatch: {path}')
        ok, corners = cv.findChessboardCornersSB(gray, board)
        if ok:
            points.append(coordinates.copy())
            images.append(corners)
            names.append(path.name)
    if len(points) < 12:
        raise ValueError(f'Found {len(points)} usable views. Capture at least twelve distinct poses.')
    rms, K, D, rvecs, tvecs = cv.calibrateCamera(points, images, size, None, None)
    for name, XYZ, uv, r, t in zip(names, points, images, rvecs, tvecs):
        projected, _ = cv.projectPoints(XYZ, r, t, K, D)
        error = np.sqrt(np.mean(np.sum((uv-projected)**2, axis=2)))
        print(f'{name}: {error:.3f} px RMS')
    np.savez(args.output, K=K, D=D, size=size, rms=rms)
    print(f'{len(points)} views, global reprojection RMS {rms:.3f} px')


def perspective(args):
    rectifier = Rectifier(args.intrinsic)
    frame = rectifier.undistort(image_in(args.image))
    window, clicks = 'Undistorted: TL, TR, BR, BL | Enter=save, R=reset', []
    if args.points:
        clicks = [tuple(row) for row in np.asarray(args.points, dtype=float).reshape(4, 2)]
    else:
        cv.namedWindow(window, cv.WINDOW_AUTOSIZE)
        def on_mouse(event, x, y, _flags, _data):
            if event == cv.EVENT_LBUTTONDOWN and len(clicks) < 4:
                clicks.append((x, y))
        cv.setMouseCallback(window, on_mouse)
        try:
            while True:
                display = frame.copy()
                for index, point in enumerate(clicks, start=1):
                    cv.circle(display, point, 5, (0, 255, 255), -1)
                    cv.putText(display, str(index), (point[0]+7, point[1]-7), cv.FONT_HERSHEY_SIMPLEX, .65,
                               (0, 255, 255), 2)
                cv.imshow(window, display)
                key = cv.waitKey(25) & 255
                if key == 27 or cv.getWindowProperty(window, cv.WND_PROP_VISIBLE) < 1:
                    return
                if key == ord('r'):
                    clicks.clear()
                if key in (10, 13) and len(clicks) == 4:
                    break
        finally:
            cv.destroyAllWindows()
    corners = np.array(clicks, np.float32)
    if (not cv.isContourConvex(corners) or cv.contourArea(corners, oriented=True) < 1000 or
        np.any(corners < 0) or np.any(corners >= np.asarray(rectifier.size)) or
        np.mean(corners[:2, 1]) >= np.mean(corners[2:, 1]) or corners[0, 0] >= corners[1, 0]):
        raise ValueError('Use four well-separated image points ordered TL, TR, BR, BL')
    H = cv.getPerspectiveTransform(corners, BOARD_CORNERS)
    np.savez(args.output, H=H, clicks=corners, size=rectifier.size)
    print('Saved. Verify independent marks with the check subcommand.')


def check(args):
    rectifier = Rectifier(args.intrinsic, args.perspective)
    with open(args.csv, newline='', encoding='utf-8-sig') as file:
        rows = [tuple(float(r[k]) for k in ('u','v','x_mm','y_mm')) for r in csv.DictReader(file)]
    if not rows:
        raise ValueError('Enter independent marks in the CSV')
    rows = np.array(rows)
    estimated = cv.perspectiveTransform(rows[:, :2].astype(np.float32)[None], rectifier.H)[0] / SCALE
    deviations = np.linalg.norm(estimated - rows[:, 2:], axis=1)
    for number, (estimate, error) in enumerate(zip(estimated, deviations), start=1):
        print(f'{number:02d} {estimate[0]:.2f} {estimate[1]:.2f} mm; error {error:.2f} mm')
    print(f'RMSE {np.sqrt(np.mean(deviations**2)):.2f} mm; maximum {max(deviations):.2f} mm')


def fit(args):
    with open(args.mount, encoding='utf-8-sig') as file:
        mount = Mount(**json.load(file))
    with open(args.csv, newline='', encoding='utf-8-sig') as file:
        rows = [tuple(float(r[k]) for k in ('x_mm','y_mm','yaw_deg','pitch_deg')) for r in csv.DictReader(file)]
    if any(not valid_xy(row[:2]) or not all(45 <= a <= 135 for a in row[2:]) for row in rows):
        raise ValueError('Calibration rows must fall in the A4/servo working range')
    correction, rms = fit_correction(rows, mount)
    np.save(args.output, correction)
    print(f'Training angle RMS: yaw {rms[0]:.3f}°, pitch {rms[1]:.3f}°')
    if args.holdout:
        with open(args.holdout, newline='', encoding='utf-8-sig') as file:
            points = [tuple(float(r[k]) for k in ('x_mm','y_mm','yaw_deg','pitch_deg')) for r in csv.DictReader(file)]
        for i, row in enumerate(points, start=1):
            residual = nominal_commands(mount, row[:2], correction) - row[2:]
            print(f'Holdout {i}: yaw residual {residual[0]:+.3f}°, pitch {residual[1]:+.3f}°')


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser('intrinsics')
    p.add_argument('folder')
    p.add_argument('output')
    p.add_argument('--cols', type=int, default=9)
    p.add_argument('--rows', type=int, default=6)
    p.add_argument('--square-mm', type=float, default=20)
    p.set_defaults(run=intrinsics)
    p = sub.add_parser('perspective')
    p.add_argument('intrinsic')
    p.add_argument('image')
    p.add_argument('output')
    p.add_argument('--points', nargs=8, type=float)
    p.set_defaults(run=perspective)
    p = sub.add_parser('check')
    for name in ('intrinsic','perspective','csv'):
        p.add_argument(name)
    p.set_defaults(run=check)
    p = sub.add_parser('fit')
    for name in ('mount','csv','output'):
        p.add_argument(name)
    p.add_argument('--holdout')
    p.set_defaults(run=fit)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    cli()
