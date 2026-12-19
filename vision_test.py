"""Synthetic fixture test: randomized paper geometry, illumination and spot candidates."""
import argparse
import csv
from pathlib import Path
import math

import cv2 as cv
import numpy as np

from control import SCALE
from vision import BOARD, KINDS, annotate, find_paper, find_spot, image_out

COLORS = np.array([[240,155,25], [39,217,249], [55,219,75], [215,212,22]])
CONDITIONS = [('normal',1.0,0,0), ('dim',.50,0,2), ('gradient',.85,.33,3), ('blur_noise',.81,.14,6)]


def polygon(center, radii, angle):
    phases = np.linspace(angle, angle+2*np.pi, len(radii), endpoint=False)
    return np.rint(center + np.array(radii)[:,None]*np.column_stack((np.cos(phases),np.sin(phases)))).astype(np.int32)


def fixture(rng, condition):
    _, intensity, gradient, sigma = condition
    image = np.full((BOARD[1],BOARD[0],3), 19, np.uint8)
    truth = []
    base = np.array([[230,218],[624,209],[663,405],[276,464]])
    palette = COLORS[rng.permutation(len(COLORS))]
    for k, kind in enumerate(KINDS):
        hue = tuple(int(c) for c in palette[k])
        center = base[k]+rng.integers(-64,65,2)
        angle = rng.uniform(-math.pi, math.pi)
        radius = rng.uniform(16.5,19.5)
        if kind == 'circle':
            cv.circle(image, center, int(round(radius*.86)), hue, -1)
        else:
            radii = {'triangle': [radius]*3, 'square': [radius]*4, 'star': [radius,radius*.48]*5}[kind]
            cv.fillPoly(image, [polygon(center,radii,angle)], hue)
        truth.append(center / SCALE)
    slope = np.linspace(-gradient,gradient,image.shape[1])[None,:,None]
    degraded = np.clip(image*(intensity+slope) + rng.normal(0,sigma,image.shape),0,255).astype('uint8')
    if sigma >= 6:
        degraded = cv.GaussianBlur(degraded,(5,5),1.05)
    return degraded, np.array(truth)


def run(output, seed):
    output.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for condition in CONDITIONS:
        label, *_ = condition
        for trial in range(1,21):
            frame, truth = fixture(rng,condition)
            hits, mask = find_paper(frame)
            if trial == 1 and label == 'normal':
                image_out(output/'fixture.png',frame)
                image_out(output/'fixture_mask.png',mask)
                image_out(output/'fixture_labeled.png',annotate(frame,hits))
            matched = set()
            for kind, expected in zip(KINDS,truth):
                nearby = [(np.linalg.norm(item.center-expected),i,item) for i,item in enumerate(hits) if i not in matched]
                best = min(nearby,key=lambda item: item[0],default=None)
                if best is None or best[0] > 5:
                    rows.append((label,trial,kind,'missing',''))
                else:
                    distance, index, item = best
                    matched.add(index)
                    rows.append((label,trial,kind,item.kind,round(distance,4)))
            for index, hit in enumerate(hits):
                if index not in matched:
                    rows.append((label,trial,'extra',hit.kind,''))
    with (output/'vision_synthetic.csv').open('w',newline='',encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(('condition','scene','expected','prediction','center_error_mm'))
        writer.writerows(rows)
    for label, *_ in CONDITIONS:
        items = [row for row in rows if row[0] == label]
        error = [row[4] for row in items if row[2] == row[3]]
        print(label, f'{len(error)}/80 correct, {sum(row[2] == "extra" for row in items)} extras',
              f' average/max {np.mean(error):.3f}/{max(error):.3f} mm' if error else '')
    background, _ = fixture(rng,CONDITIONS[0])
    copy = background.copy()
    cv.circle(copy, (330,300),4,(100,105,252),-1)
    close = find_spot(copy, background, (110,100))
    assert close is not None and np.linalg.norm(close - (110,100)) < .34
    assert find_spot(copy, background, (150,120)) is None
    cv.circle(copy, (363,300),4,(100,105,252),-1)
    assert find_spot(copy, background, (110,100)) is None
    assert find_spot(background, background, (110,100)) is None
    print('Spot cases: valid, outside ROI, ambiguous, absent passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--seed', type=int, default=20261202)
    args = parser.parse_args()
    run(args.output, args.seed)
