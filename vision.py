"""Fixed camera, A4 rectification, contour classification and spot detection."""
from dataclasses import dataclass
from pathlib import Path
import math
import json

import cv2 as cv
import numpy as np

from control import HEIGHT, SCALE, WIDTH

BOARD = (WIDTH * SCALE + 1, HEIGHT * SCALE + 1)
BOARD_CORNERS = np.float32([[0, 0], [BOARD[0]-1, 0], [BOARD[0]-1, BOARD[1]-1], [0, BOARD[1]-1]])
# One laser bloom can break into several small fragments a few millimetres
# apart (glossy film, beam near the sheet edge, phone compression).  They are
# one spot; only candidates farther apart than this are rival beams.
SPOT_MERGE_MM = 5.0
# Minimum number of pink/red halo pixels touching a white core.  A laser core
# is always wrapped in a pink ring; pale paper that only brightens with the
# camera's exposure drift (or catches the diffuse glow a few mm away) has none.
WHITE_CORE_MIN_BORDER = 14
KINDS = ('circle', 'triangle', 'square', 'star')
GLARE_MODE = '彩纸 · 自动抗反光'
MODES = {'自动区分底纸': 'auto', GLARE_MODE: 'glare', '仅彩色纸片': 'color', '浅色纸片 · 深底': 'light',
         '深色纸片 · 浅底': 'dark'}


def saved_mode(perspective):
    """Older CLI calibrations have no companion file and retain the original thresholds."""
    path = Path(perspective).with_name('识别模式.txt')
    if not path.exists():
        return None
    name = path.read_text(encoding='utf-8-sig').strip()
    if name not in MODES:
        raise ValueError(f'无法识别 {path} 中的模式 {name}')
    return MODES[name]


KERNEL = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))


@dataclass
class Detection:
    kind: str
    center: np.ndarray
    contour: np.ndarray
    area: float
    vertices: int
    circularity: float
    defects: int
    confirmed: bool = False
    recovered: bool = False

    def anchor(self):
        return (self.kind, float(self.center[0]), float(self.center[1]), self.area)

    def near(self, anchor):
        kind, x, y, area = anchor
        return (self.kind == kind and .75*area <= self.area <= 1.25*area and
                np.linalg.norm(self.center - (x,y)) <= 3.0)


def image_in(path):
    image = cv.imdecode(np.fromfile(path, dtype=np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot read image: {path}')
    return image


def image_out(path, image):
    ok, encoded = cv.imencode(Path(path).suffix, image)
    if not ok:
        raise ValueError(f'Cannot encode image: {path}')
    encoded.tofile(path)


class Rectifier:
    def __init__(self, intrinsic, perspective=None):
        with np.load(intrinsic) as data:
            self.size = tuple(int(x) for x in data['size'])
            self.maps = cv.initUndistortRectifyMap(data['K'], data['D'], None, data['K'], self.size, cv.CV_16SC2)
        self.H = None
        self.confirmations = ()
        if perspective:
            with np.load(perspective) as data:
                if tuple(data['size']) != self.size:
                    raise ValueError('Perspective and intrinsic resolution mismatch')
                self.H = data['H']
                if 'confirmations' in data:
                    self.confirmations = json.loads(str(data['confirmations']))

    def undistort(self, frame):
        if frame.shape[1::-1] != self.size:
            raise ValueError(f'Camera gives {frame.shape[1::-1]}, calibration requires {self.size}')
        return cv.remap(frame, *self.maps, cv.INTER_LINEAR)

    def __call__(self, frame):
        return cv.warpPerspective(self.undistort(frame), self.H, BOARD)


def paper_mask(frame):
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, (18, 70, 55), (140, 255, 255))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, KERNEL)
    return cv.morphologyEx(mask, cv.MORPH_CLOSE, KERNEL)


def classify(contour, *, preview=False):
    area = cv.contourArea(contour)
    perimeter = cv.arcLength(contour, True)
    low, high = (85, 100 * 100 * SCALE**2) if preview else (160, 2200)
    if not (low <= area <= high) or perimeter <= 0:
        return None
    poly = cv.approxPolyDP(contour, 0.024 * perimeter, True)
    vertices = len(poly)
    circ = 4 * math.pi * area / perimeter**2
    hull = cv.convexHull(contour, returnPoints=False)
    try:
        gaps = cv.convexityDefects(contour, hull) if len(hull) >= 4 else None
    except cv.error:
        # A contour crossing itself has no well-defined convexity defects.
        return None
    depths = [] if gaps is None else [gap[0, 3] / 256 for gap in gaps]
    defects = sum(value >= max(2.0, 0.027 * perimeter) for value in depths)
    rect = cv.minAreaRect(contour)[1]
    aspect = min(rect) / max(rect) if max(rect) else 0
    hull_area = cv.contourArea(cv.convexHull(contour))
    solidity = area / hull_area if hull_area else 0

    kind = None
    if 8 <= vertices <= 12 and 4 <= defects <= 5 and solidity < 0.80:
        kind = 'star'
    elif preview and 3 <= vertices <= 9 and solidity >= .87 and aspect >= .55 and not defects:
        # A soft tip can split into two vertices. Test how much of the
        # tightest enclosing triangle the actual foreground occupies.
        try:
            triangle_area, _ = cv.minEnclosingTriangle(cv.convexHull(contour))
        except cv.error:
            triangle_area = 0  # Use the original polygon tests for degenerate hulls.
        box_area = rect[0]*rect[1]
        if triangle_area > 0 and area >= .76*triangle_area and area <= .78*box_area:
            kind = 'triangle'
        elif (aspect >= .82 and area >= .86*box_area and
              len(cv.approxPolyDP(contour, .043*perimeter, True)) == 4):
            kind = 'square'
    if kind is None and solidity >= 0.90 and circ < 0.73:
        # A rounded paper tip can survive the main epsilon as two vertices.
        coarse = cv.approxPolyDP(contour, 0.038 * perimeter, True)
        if len(coarse) == 3 and cv.isContourConvex(coarse):
            kind = 'triangle'
    if kind is None and vertices == 4 and cv.isContourConvex(poly) and aspect >= 0.82 and solidity >= 0.90:
        points = poly[:, 0, :].astype(float)
        vectors = np.roll(points, -1, axis=0) - points
        adjacent = np.roll(vectors, -1, axis=0)
        denominators = np.linalg.norm(vectors, axis=1) * np.linalg.norm(adjacent, axis=1)
        if np.all(denominators > 0) and np.max(np.abs(np.sum(vectors * adjacent, axis=1) / denominators)) <= 0.26:
            kind = 'square'
    elif kind is None and vertices >= 6 and circ >= 0.78 and aspect >= 0.84 and defects == 0 and solidity >= 0.92:
        kind = 'circle'

    if preview and kind is None:
        # Hand-cut shapes may have rough edges and rounded corners.
        coarse = cv.approxPolyDP(contour, .043 * perimeter, True)
        triangular = len(coarse) == 3 or (
            len(coarse) == 4 and len(cv.approxPolyDP(contour, .06 * perimeter, True)) == 3)
        if triangular and solidity >= .82 and circ < .73:
            kind = 'triangle'
        elif len(coarse) == 4 and aspect >= .77 and solidity >= .84 and area >= .79 * rect[0]*rect[1]:
            kind = 'square'
        elif vertices >= 6 and aspect >= .79 and circ >= .64 and solidity >= .88 and defects == 0:
            _, radius = cv.minEnclosingCircle(contour)
            if area >= .72 * math.pi * radius**2:
                kind = 'circle'
        elif 8 <= vertices <= 13 and solidity < .83:
            # Slight blur can shorten two of the five valleys of a small star.
            valleys = sum(v >= max(1.8, .022 * perimeter) for v in depths)
            if 4 <= valleys <= 6:
                kind = 'star'
    m = cv.moments(contour)
    if kind is None or m['m00'] == 0:
        return None
    center = np.array([m['m10'], m['m01']]) / m['m00'] / SCALE
    return Detection(kind, center, contour, area, vertices, circ, defects)


def _foreground_mask(frame, mode):
    """Find paper that differs from the dominant A4 background, including neutral paper."""
    smooth = cv.GaussianBlur(frame, (5, 5), 1)
    if mode in ('light', 'dark'):
        gray = cv.cvtColor(smooth, cv.COLOR_BGR2GRAY)
        flag = cv.THRESH_BINARY if mode == 'light' else cv.THRESH_BINARY_INV
        _, mask = cv.threshold(gray, 0, 255, flag | cv.THRESH_OTSU)
    else:
        # Fit a low-resolution background plane to tolerate uneven lighting.
        lab = cv.cvtColor(smooth, cv.COLOR_BGR2LAB)
        sample = cv.resize(lab, (60, 42), interpolation=cv.INTER_AREA).astype(np.float32)
        y, x = np.mgrid[-1:1:42j, -1:1:60j].astype(np.float32)
        basis = np.column_stack((np.ones(x.size, np.float32), x.ravel(), y.ravel()))
        pixels = sample.reshape(-1, 3)
        residual = pixels - np.median(pixels, axis=0)
        for _ in range(2):
            dist = np.max(np.abs(residual) / [42, 16, 16], axis=1)
            use = dist <= np.percentile(dist, 70)
            plane = np.linalg.lstsq(basis[use], pixels[use], rcond=None)[0]
            estimate = basis @ plane
            residual = pixels - estimate
        background = cv.resize(estimate.reshape(sample.shape).clip(0,255).astype(np.uint8),
                               frame.shape[1::-1], interpolation=cv.INTER_LINEAR)
        diff = cv.absdiff(lab, background)
        mask = cv.bitwise_not(cv.inRange(diff, (0, 0, 0), (43, 15, 15)))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, KERNEL)
    return cv.morphologyEx(mask, cv.MORPH_CLOSE, KERNEL, iterations=2)


def _local_outlines(frame):
    """Isolate bright pieces even across a sharp change in desk illumination."""
    gray=cv.GaussianBlur(cv.cvtColor(frame,cv.COLOR_BGR2GRAY),(5,5),1)
    # Work at quarter resolution for the illumination estimate only. The
    # opening spans about 28 mm, wider than the small classroom paper pieces.
    small=cv.resize(gray,None,fx=.25,fy=.25,interpolation=cv.INTER_AREA)
    kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(21,21))
    base=cv.morphologyEx(small,cv.MORPH_OPEN,kernel)
    peak=cv.dilate(cv.subtract(small,base),kernel)
    contrast=cv.subtract(gray,cv.resize(base,gray.shape[::-1]))
    levels=cv.resize(cv.convertScaleAbs(peak,alpha=.44),gray.shape[::-1])
    local=cv.compare(contrast,cv.max(levels,29),cv.CMP_GT)
    local=cv.morphologyEx(local,cv.MORPH_OPEN,KERNEL)
    return cv.findContours(local,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]


def _colored_core(frame, contour, bounds):
    """Measure interior colour, excluding edge bleed from the A4 sheet."""
    x,y,w,h=bounds
    if min(w,h)<8 or min(w,h)<.38*max(w,h):
        return False
    roi=frame[y:y+h,x:x+w]
    region=np.zeros((h,w),np.uint8)
    cv.drawContours(region,[contour],-1,255,-1,offset=(-x,-y))
    core=cv.erode(region,KERNEL,iterations=max(1,min(4,min(w,h)//12)),
                  borderType=cv.BORDER_CONSTANT,borderValue=0)
    pixels=roi[core!=0]
    if len(pixels)<12:
        return False
    # A narrow coloured fringe, noise or one small spot on a white highlight
    # should not qualify. Require a consistent channel difference over the core.
    median=np.median(pixels,axis=0)
    hi,lo=int(median.argmax()),int(median.argmin())
    spread=median[hi]-median[lo]
    difference=pixels[:,hi].astype(np.int16)-pixels[:,lo]
    if median[hi]<45:
        return False
    # A faint but consistent tint survives on clipped yellow paper.
    faint=(median[hi]>=245 and spread>=12 and np.mean(difference>=8)>=.80)
    if not faint and (spread<max(13,.055*median[hi]) or np.mean(difference>=max(10,.45*spread))<.60):
        # Phone auto-exposure can clip one side of a sheet completely.
        # Require a substantial, coherent colour patch well inside the
        # contour, with the rest largely clipped, never just a tinted edge.
        if np.mean(pixels.min(axis=1)>=235)<.25:
            return False
        vivid=np.ptp(pixels,axis=1)>=24
        if np.mean(vivid)<.26:
            return False
        median=np.median(pixels[vivid],axis=0)
        hi,lo=int(median.argmax()),int(median.argmin())
        difference=pixels[:,hi].astype(np.int16)-pixels[:,lo]
        if median[hi]-median[lo]<24 or np.mean(difference[vivid]>=20)<.90:
            return False
        patch_mask=np.zeros_like(core)
        patch_mask[core!=0]=(difference>=20).astype(np.uint8)
        _,_,stats,_=cv.connectedComponentsWithStats(patch_mask)
        if stats[1:,cv.CC_STAT_AREA].max(initial=0)<.22*len(pixels):
            return False
    # Glints on a tinted sheet may retain its colour. Compare to nearby paper
    # using chromaticity so a brightness change alone cannot pass.
    pad=6
    patch=frame[max(y-pad,0):y+h+pad,max(x-pad,0):x+w+pad]
    border=np.concatenate((patch[0],patch[-1],patch[:,0],patch[:,-1]))
    bg=np.median(border,axis=0)
    if bg.max()>=35:
        contrast=median/median.max()-bg/bg.max()
        if np.ptp(contrast)<.10:
            return False
    return True


def preview_mask(frame, mode='auto'):
    if mode in ('color','glare'):
        return find_paper(frame,preview_mode=mode)[1]
    return _foreground_mask(frame,mode)


def _cut_crease(frame, contour):
    """Separate a long, narrow neutral reflection from shapes along its edge."""
    x,y,w,h=cv.boundingRect(contour)
    if max(w,h)<100 or max(w,h)<2.2*min(w,h):
        return None
    region=np.zeros((h,w),np.uint8)
    cv.drawContours(region,[contour],-1,255,-1,offset=(-x,-y))
    roi=frame[y:y+h,x:x+w]
    if h>w:
        region=region.T
        roi=roi.transpose(1,0,2)
    # Fit only thin columns, never the wider paper silhouettes.
    a=region.argmax(axis=0)
    b=len(region)-region[::-1].argmax(axis=0)
    mid=(a+b-1)*.5
    cols=np.arange(len(mid))
    rgb=roi[mid.astype(int),cols]
    use=(b-a<=6*SCALE)&(rgb.min(axis=1)>=160)&(np.ptp(rgb,axis=1)<=16)
    if use.sum()<.40*len(cols) or np.ptp(cols[use])<.65*len(cols):
        return None
    slope,offset=np.polyfit(cols[use],mid[use],1)
    line=slope*cols+offset
    if np.percentile(np.abs(mid[use]-line[use]),90)>1.5:
        return None
    radius=np.percentile((b-a)[use],90)/2+1
    region[np.abs(np.arange(len(region))[:,None]-line)<=radius]=0
    parts,_=cv.findContours(region.copy(),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    separated=[]
    for part in parts:
        u,v,pw,ph=cv.boundingRect(part)
        if min(pw,ph)<8 or min(pw,ph)<.72*max(pw,ph) or cv.contourArea(part)<85:
            continue
        # If the reflection cuts through a piece, the other side still
        # contains foreground. Do not turn the two halves into new IDs.
        strip=region[:,u:u+pw]
        dist=np.arange(len(region))[:,None]-line[u:u+pw]
        other=dist if v+ph/2<line[u+pw//2] else -dist
        contact=np.any((strip!=0)&(other<0)&(other>=-radius-2),axis=0)
        if contact.sum()>.80*pw and cv.contourArea(part)<.85*pw*ph:
            continue
        if np.count_nonzero((strip!=0)&(other>radius)&(other<radius+ph))>.08*pw*ph:
            continue
        if h>w:
            part=part[:,:,::-1].copy()
        part+=np.int32([x,y])
        separated.append(part)
    return separated


def _split_glare(frame, contour, bounds):
    """Recover coloured islands when a bright crease joins multiple outlines."""
    x,y,w,h=bounds
    if min(w,h)<10 or cv.contourArea(contour)<160:
        return
    region=np.zeros((h,w),np.uint8)
    cv.drawContours(region,[contour],-1,255,-1,offset=(-x,-y))
    roi=cv.GaussianBlur(frame[y:y+h,x:x+w],(3,3),.8)
    b,g,r=cv.split(roi)
    high=cv.max(cv.max(b,g),r)
    spread=high-cv.min(cv.min(b,g),r)
    neutral=(high>=120)&(spread<=12)&(region!=0)
    if np.count_nonzero(neutral)<60:
        return
    region[(spread<20)|(high<45)]=0
    region=cv.morphologyEx(region,cv.MORPH_OPEN,KERNEL)
    parts,_=cv.findContours(region,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE,offset=(x,y))
    for part in parts:
        px,py,pw,ph=cv.boundingRect(part)
        if px<2 or py<2 or px+pw>=frame.shape[1]-1 or py+ph>=frame.shape[0]-1:
            continue
        hit=classify(part,preview=True)
        # A clipped square can look triangular or circular. Do not promote
        # ambiguous fragments of a merged region to new paper IDs.
        if hit and ((hit.kind=='triangle' and hit.circularity>.70) or
                    (hit.kind=='circle' and hit.circularity<.85)):
            continue
        if hit is not None and _colored_core(frame,part,(px,py,pw,ph)):
            yield hit


def _refine_outline(frame, contour, bounds):
    """Recheck a ragged bright shape at the local paper/background midpoint."""
    x,y,w,h=bounds
    area=cv.contourArea(contour)
    if min(w,h)<12 or min(w,h)<.55*max(w,h) or area<.25*w*h or area>100*100*SCALE**2:
        return None
    gray=cv.cvtColor(frame[y-2:y+h+2,x-2:x+w+2],cv.COLOR_BGR2GRAY)
    shape=np.zeros_like(gray)
    cv.drawContours(shape,[contour],-1,255,-1,offset=(2-x,2-y))
    level=np.median(gray[shape!=0])
    outside=np.median(gray[cv.dilate(shape,KERNEL,iterations=2)!=shape])
    if level-outside<55:
        return None
    _,binary=cv.threshold(cv.GaussianBlur(gray,(3,3),.8),(level+outside)/2,255,cv.THRESH_BINARY)
    binary=cv.bitwise_and(binary,shape)
    parts,_=cv.findContours(binary,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE,offset=(x-2,y-2))
    # Reject split fragments and large changes of silhouette.
    parts=[p for p in parts if cv.contourArea(p)>.06*area]
    if len(parts)==1 and cv.contourArea(parts[0])>=.72*area:
        return classify(parts[0],preview=True)
    return None


def _washed_out(frame, item, bounds):
    """Only offer a compact, bright shape on a contrasting background for review."""
    x,y,w,h=bounds
    if min(w,h)<12 or min(w,h)<.58*max(w,h) or item.area<.25*w*h:
        return False
    # Sample beyond the blurred transition, including near a board edge.
    x0,y0=max(0,x-5),max(0,y-5)
    roi=frame[y0:y+h+5,x0:x+w+5]
    shape=np.zeros(roi.shape[:2],np.uint8)
    cv.drawContours(shape,[item.contour],-1,255,-1,offset=(-x0,-y0))
    core=roi[cv.erode(shape,KERNEL,iterations=3)!=0]
    if len(core)<32 or np.mean(core.min(axis=1)>=225)<.75:
        return False
    rim=roi[cv.dilate(shape,KERNEL,iterations=5)!=shape]
    return np.median(rim)<170


def _paper_edge(frame, item, colored):
    """Recover a clipped silhouette only with local evidence of a raised paper edge.

    Use the scale of independently coloured pieces from this frame. A reflection
    can be just as bright as paper but usually lacks a narrow shadow around it.
    """
    c=item.contour
    a,b=cv.minAreaRect(c)[1]
    short,long=sorted((a,b))
    if short<12 or short<.79*long:
        return False
    fill=item.area/(short*long)
    if item.kind=='circle':
        if short<.89*long or not .71<=fill<=.86 or item.circularity<.77:
            return False
    elif item.kind=='square':
        if short<.87*long or fill<.87:
            return False
    elif item.kind=='triangle':
        if not .44<=fill<=.69 or item.circularity>.76:
            return False
    elif not .30<=fill<=.62 or item.defects<4:
        return False
    peers=[h for h in colored if h.kind==item.kind]
    if peers:
        if not any(.64*h.area<=item.area<=1.48*h.area for h in peers):
            return False
    else:
        # Shapes cut to a common nominal length have different areas.
        sizes=[math.sqrt(math.prod(cv.minAreaRect(h.contour)[1])) for h in colored]
        if sum(.76*s<=math.sqrt(a*b)<=1.24*s for s in sizes)<2:
            return False

    x,y,w,h=cv.boundingRect(c)
    pad=17
    x0,y0=max(0,x-pad),max(0,y-pad)
    roi=frame[y0:y+h+pad,x0:x+w+pad]
    gray=cv.cvtColor(roi,cv.COLOR_BGR2GRAY)
    shape=np.zeros_like(gray)
    cv.drawContours(shape,[c],-1,255,-1,offset=(-x0,-y0))
    inside=gray[cv.erode(shape,KERNEL,iterations=4)!=0]
    if len(inside)<24 or np.percentile(inside,90)-np.percentile(inside,15)>30:
        return False
    # A regular five-point silhouette has much more shape information
    # than a round highlight. Use the alternating tips and valleys even
    # when the phone has clipped both the colour and the shadow.
    if item.kind=='star' and item.defects==5 and item.vertices==10:
        poly=cv.approxPolyDP(c,.024*cv.arcLength(c,True),True)[:,0]
        radii=np.linalg.norm(poly-item.center*SCALE,axis=1)
        tips=radii>np.roll(radii,1)
        regular_tips=np.ptp(radii[tips])<.16*np.mean(radii[tips]) if tips.any() else False
        if (np.all(tips!=np.roll(tips,1)) and
                radii[tips].min()>1.25*radii[~tips].max() and
                any(.64*p.area<=item.area<=1.48*p.area and
                    cv.matchShapes(c,p.contour,cv.CONTOURS_MATCH_I1,0)<(.18 if regular_tips else .15) for p in peers)):
            return True
    # Partially clipped paper may still have a faint tint well inside its
    # boundary. Check it against the colour of a similarly sized peer,
    # independently of the desk coordinates or the previous image.
    core=roi[cv.erode(shape,KERNEL,iterations=6)!=0].astype(np.float32)
    if len(core)>=40 and np.median(inside)>=232:
        for peer in peers:
            if not .72*peer.area<=item.area<=1.35*peer.area:
                continue
            px,py,pw,ph=cv.boundingRect(peer.contour)
            peer_mask=np.zeros((ph,pw),np.uint8)
            cv.drawContours(peer_mask,[peer.contour],-1,255,-1,offset=(-px,-py))
            inner=cv.erode(peer_mask,KERNEL,iterations=4,borderType=cv.BORDER_CONSTANT,borderValue=0)
            pixels=frame[py:py+ph,px:px+pw][inner!=0]
            if len(pixels)<24:
                continue
            tint=np.median(pixels,axis=0)
            if np.ptp(tint)<24:
                continue
            tint-=tint.mean()
            projection=core@(tint/tint[tint>0].sum())
            q25,q50,q90=np.percentile(projection,[25,50,90])
            if q25>=2.5 and q50>=4 and q90>=6:
                return True
    distance=cv.distanceTransform(255-shape,cv.DIST_L2,5)
    # Compare sectors independently so a dark fold on just one side cannot
    # qualify. Ignore the very first pixels mixed by the phone's edge blur.
    yy,xx=np.indices(gray.shape,dtype=np.float32)
    cx,cy=item.center*SCALE
    angle=cv.phase(xx+float(x0-cx),yy+float(y0-cy))
    sector=(angle*(4/math.pi)).astype(np.uint8)%8
    def ring(lo,hi):
        use=(distance>lo)&(distance<=hi)
        groups=sector[use]
        pixels=gray[use]
        return np.array([np.median(pixels[groups==k]) if np.count_nonzero(groups==k)>=6
                         else np.nan for k in range(8)])
    bg=ring(11,16)
    near=ring(2,5)
    outer=ring(5,9)
    # A soft lens can move the dark band several pixels outwards.
    dip=bg-np.minimum(near,outer)
    good=(bg<175)&(dip>=2.5)&((bg-outer>=.5)|(bg-near>=7))
    if np.count_nonzero(good)>=5 and np.nanmedian(dip)>=3:
        return True
    # A blurred edge spreads a weak shadow across the two rings. Require
    # the same silhouette and size elsewhere, plus a dip around most of it.
    regular = ((item.kind=='circle' and item.circularity>=.84) or
               (item.kind=='square' and item.vertices==4 and fill>=.90))
    if regular and any(.78*h.area<=item.area<=1.25*h.area for h in peers):
        broad=(bg<175)&(dip>=2)&(bg-outer>=.5)
        distributed=(np.count_nonzero(dip>=1.5)>=7 or
                     (np.count_nonzero(dip>=2)>=6 and np.count_nonzero(dip>=3)>=4) or
                     (item.kind=='circle' and item.circularity>=.87 and
                      np.count_nonzero((bg-outer)>=1)>=6))
        if (np.count_nonzero(broad)>=5 and distributed
                and np.nanmedian(dip)>=2 and np.count_nonzero(dip>=3)>=2):
            return True
    # In sharper phone feeds the shadow can be only 1–2 pixels wide.
    # Require a pronounced dip relative to BOTH the local and distant
    # background, plus a same-shape coloured peer.
    if not peers:
        return False
    narrow=np.minimum(ring(1,2.6),ring(2,3.6))
    dark=(bg<175)&(bg-narrow>=3)&(outer-narrow>=3)
    return np.count_nonzero(dark)>=5 and np.nanmedian(bg-narrow)>=4


def find_paper(frame, *, preview_mode=None, rejected=None, confirmations=()):
    automatic=preview_mode=='glare'
    if automatic:
        preview_mode='color'
        confirmations=()
    mask = paper_mask(frame) if preview_mode is None else _foreground_mask(frame,preview_mode)
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    hits = []
    review = []
    if preview_mode=='color':
        mask=np.zeros_like(mask)
        separated=[]
        for c in contours:
            parts=_cut_crease(frame,c)
            separated.extend([c] if parts is None else parts)
        contours=separated
    for contour in contours:
        x, y, w, h = cv.boundingRect(contour)
        if x < 2 or y < 2 or x+w >= frame.shape[1]-1 or y+h >= frame.shape[0]-1:
            continue
        item = classify(contour, preview=preview_mode is not None)
        # On an unevenly lit board, soft square corners can mimic a circle.
        if preview_mode=='color' and (item is None or
                (item.kind in ('circle','square') and item.circularity<.76) or
                (automatic and item.kind=='circle' and item.circularity<.84)):
            refined=_refine_outline(frame,contour,(x,y,w,h))
            if refined is not None and (item is None or refined.kind=='square'):
                item=refined
                contour=item.contour
                x,y,w,h=cv.boundingRect(contour)
        if item is None and preview_mode=='color':
            for part in _split_glare(frame,contour,(x,y,w,h)):
                hits.append(part)
                cv.drawContours(mask,[part.contour],-1,255,-1)
        if item is not None:
            if preview_mode=='color':
                if not _colored_core(frame,contour,(x,y,w,h)):
                    if (automatic or rejected is not None or confirmations) and _washed_out(frame,item,(x,y,w,h)):
                        review.append(item)
                    continue
                cv.drawContours(mask,[contour],-1,255,-1)
            hits.append(item)
    if automatic:
        colored=tuple(hits)
        for item in review:
            if _paper_edge(frame,item,colored):
                item.recovered=True
                hits.append(item)
                cv.drawContours(mask,[item.contour],-1,255,-1)
            elif rejected is not None:
                rejected.append(item)
        # A global mask can join a paper to a whole strip of lit background.
        # Recheck the current frame only. Never fill a missing ID from history.
        for contour in _local_outlines(frame):
            x,y,w,h=cv.boundingRect(contour)
            if (min(w,h)<12 or x<2 or y<2 or x+w>=frame.shape[1]-1 or y+h>=frame.shape[0]-1):
                continue
            center=(x+w//2,y+h//2)
            if mask[center[1],center[0]]:
                continue
            item=classify(contour,preview=True)
            if item is None or any(cv.pointPolygonTest(h0.contour,tuple(item.center*SCALE),True)
                                   >= -min(w,h)*.25 for h0 in hits):
                continue
            bounds=(x,y,w,h)
            if not _colored_core(frame,contour,bounds):
                if not (_washed_out(frame,item,bounds) and _paper_edge(frame,item,hits)):
                    continue
            item.recovered=True
            hits.append(item)
            cv.drawContours(mask,[contour],-1,255,-1)
            if rejected is not None:
                rejected[:]=[h0 for h0 in rejected if np.linalg.norm(h0.center-item.center)>3]
    elif preview_mode=='color':
        # An anchor never creates a contour. Recheck shape, size, location
        # and brightness on each frame, rejecting ambiguous associations.
        candidates=hits+review
        for anchor in confirmations:
            choices=[h for h in candidates if h.near(anchor)]
            if len(choices)==1 and sum(choices[0].near(a) for a in confirmations)==1:
                choices[0].confirmed=True
        for item in review:
            if item.confirmed:
                hits.append(item)
                cv.drawContours(mask,[item.contour],-1,255,-1)
            elif rejected is not None:
                rejected.append(item)
    return sorted(hits, key=lambda item: (item.center[0], item.center[1])), mask


def _halo_cores(frame, background, rim, red_labels, support):
    """Pair a new white/pink highlight with the red rim immediately around it."""
    b, g, r = cv.split(frame)
    # The blue channel rises sharply in the white core but only slightly
    # on yellow paper that is washed out by scattered light.
    hot = ((r >= 228) & (b >= 205) & (g >= 205) &
           (cv.subtract(b,background[:,:,0]) >= 80)).astype(np.uint8)
    n, labels, stats, centers = cv.connectedComponentsWithStats(hot, connectivity=8)
    cores, used = [], set()
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (11,11))
    for k in range(1,n):
        x, y, w, h, area = stats[k]
        if not (5 <= area <= 600 and max(w,h) <= 34 and
                max(w,h) <= 2.6*min(w,h) and area >= .36*w*h):
            continue
        left, top = max(0,x-44), max(0,y-44)
        roi = np.s_[top:y+h+44, left:x+w+44]
        core = labels[roi] == k
        ring = (cv.dilate(core.astype(np.uint8),kernel) > 0) & ~core & rim[roi]
        yy,xx = np.nonzero(ring)
        if len(xx) < max(10, .6*(w+h)):
            continue
        cx,cy = centers[k] - [left,top]
        angles = np.arctan2(yy-cy,xx-cx)
        sectors = np.floor(angles * (4/np.pi)).astype(int) % 8
        if np.count_nonzero(np.bincount(sectors) >= 2) < 4:
            continue
        # Only the bright centre determines position. A tail on one side of
        # the red rim must not drag the estimate or vote as a second spot.
        cores.append(centers[k])
        # One rim can break up where it crosses a paper edge. Group only
        # islands connected to it through a continuous redward change.
        joined = cv.morphologyEx(support[roi].astype(np.uint8),cv.MORPH_CLOSE,KERNEL)
        _, groups = cv.connectedComponents(joined)
        connected = np.unique(groups[ring])
        used.update(np.unique(red_labels[roi][np.isin(groups,connected[connected!=0])]))
    return cores, used


class AmbiguousSpot(ValueError):
    """The search must not treat multiple returns as an empty board."""


def match_exposure(frame, background):
    """Scale the stored background to the live frame's auto-exposure/white balance.

    The phone camera keeps adjusting exposure while the laser is on; a raw
    frame-minus-background difference then lights up every pale piece and the
    red-spot test is swamped.  Dark board pixels (the bulk of the background)
    give a robust per-channel gain; the laser spot and papers do not move it.
    """
    if frame.shape != background.shape:
        return background
    dark = background.max(axis=2) < 120
    if np.count_nonzero(dark) < 500:
        return background
    gains = []
    for c in range(3):
        live = float(np.median(frame[..., c][dark]))
        base = float(np.median(background[..., c][dark]))
        gains.append(float(np.clip(live / base, 0.5, 2.0)) if base > 5 else 1.0)
    gains = np.asarray(gains, np.float32)
    if np.max(np.abs(gains - 1.0)) <= 0.025:
        return background
    return np.clip(background.astype(np.float32) * gains, 0, 255).astype(np.uint8)


def find_spot(frame, background, expected, radius=28.0, *, strict=False):
    # Requiring both a red excess and a local change rejects steady reflections.
    if frame.shape != background.shape:
        raise ValueError('光斑帧与背景帧分辨率不一致。')
    background = match_exposure(frame, background)
    offset = np.zeros(2, dtype=int)
    if expected is not None:
        cx, cy = np.rint(np.asarray(expected)*SCALE).astype(int)
        pad = int(np.ceil(radius*SCALE)) + 42
        x0,y0 = max(0,cx-pad),max(0,cy-pad)
        if x0 >= frame.shape[1] or y0 >= frame.shape[0] or cx+pad < 0 or cy+pad < 0:
            return None
        roi = np.s_[y0:cy+pad+1,x0:cx+pad+1]
        frame, background = frame[roi], background[roi]
        offset = np.array([x0,y0])
    b, g, r = (channel.astype(np.int16) for channel in cv.split(frame))
    bg_red = background[:, :, 2].astype(np.int16)
    rise = r - bg_red
    excess = r - np.maximum(b, g)
    # On bright paper the red channel has too little headroom for a +35 rise.
    # Require a new, pronounced red excess there, never a static red object.
    bg_excess = bg_red - np.maximum(background[:,:,0], background[:,:,1])
    delta = excess - bg_excess
    bright_change = (bg_red >= 205) & (r >= 240) & (rise >= -10) & (excess >= 45) & (delta >= 45)
    signal = np.where(bright_change, delta, rise)
    mask = ((r >= 205) & (excess >= 25) & (signal >= 35)).astype(np.uint8)
    count, labels, stats, centers = cv.connectedComponentsWithStats(mask, connectivity=8)
    # Yellow/green paper can saturate the green channel. A redward shift
    # there can be strong even when absolute red dominance is weak. Only use
    # that evidence as a rim around a new core, never as a spot on its own.
    rim = (mask != 0) | ((r >= 235) & (rise >= 30) & (delta >= 24) & (excess >= -4) & (b < 205))
    mn_core = np.minimum(np.minimum(b, g), r)
    bg_min = background.astype(np.int16).min(axis=2)

    def white_cores():
        """Compact clipped-white cores inside a red fringe, with energy.

        The laser's hottest centre is white on every paper colour (on yellow
        paper it lifts the blue channel, on white paper it clips all three).
        The diffuse red bloom around it can break into several disconnected
        fragments and may also throw faint lens ghosts elsewhere; the core
        blob's integrated brightness separates the direct hit.
        """
        # The background must be clearly below white before the core counts
        # as new: a glossy pale-yellow paper already sits near white in the
        # reference, and phone auto-exposure shifting it by ~40 levels would
        # otherwise turn every paper centre into a fake "laser core".
        core = ((r >= 225) & (mn_core >= 150) & (mn_core - bg_min >= 40)
                & (bg_min <= 200)).astype(np.uint8)
        if not core.any():
            return []
        halo = cv.dilate(rim.astype(np.uint8), np.ones((11, 11), np.uint8)) != 0
        # A laser core is wrapped in a pink/red halo.  Pale paper that merely
        # brightens with the camera's exposure drift (or catches the diffuse
        # glow a few mm away) also turns into a white blob, so score each core
        # by how many pink pixels touch its border and drop cores without a
        # real ring: raw brightness alone let those paper blobs outvote the
        # much smaller laser core.
        soft = (r >= 150) & (excess >= 15) & (rise >= 40)
        pink = (rim | soft) & (excess >= 15)
        ring_kernel = np.ones((5, 5), np.uint8)
        n, labels_c, stats_c, _ = cv.connectedComponentsWithStats(core, connectivity=8)
        found = []
        for label in range(1, n):
            x, y, width, height, area = stats_c[label]
            if area < 5 or area > 3000 or max(width, height) > 90:
                continue
            y0, y1 = max(0, y-2), min(core.shape[0], y+height+2)
            x0, x1 = max(0, x-2), min(core.shape[1], x+width+2)
            region = (labels_c[y0:y1, x0:x1] == label).astype(np.uint8)
            ring = (cv.dilate(region, ring_kernel) != 0) & (region == 0)
            border = int((pink[y0:y1, x0:x1] & ring).sum())
            if border < WHITE_CORE_MIN_BORDER:
                continue
            weights = (mn_core - bg_min)[y0:y1, x0:x1][region != 0].astype(float)
            yy, xx = np.nonzero(region)
            centroid = np.average(np.column_stack((x0+xx, y0+yy)), axis=0, weights=weights)
            found.append((centroid, float(weights.sum()), border))
        if expected is not None:
            found = [item for item in found
                     if np.linalg.norm((item[0]+offset)/SCALE-expected) <= radius]
        return found

    def saturated_blobs():
        """Near-white cores on clipped bright paper (no red excess left).

        The lift must be far larger than the camera's automatic exposure
        drift: a pale paper brightening by ~50 levels must not pose as a hit.
        """
        bright_paper = background.astype(np.int16).max(axis=2) >= 170
        glow = ((mn_core >= 200) & (mn_core - bg_min >= 90) & (r >= 240)
                & bright_paper).astype(np.uint8)
        n, labels_g, stats_g, _ = cv.connectedComponentsWithStats(glow, connectivity=8)
        blobs = []
        for label in range(1, n):
            x, y, width, height, area = stats_g[label]
            if area < 6 or max(width, height) > 48:
                continue
            region = labels_g[y:y+height, x:x+width] == label
            weights = (mn_core - bg_min)[y:y+height, x:x+width][region].astype(float)
            yy, xx = np.nonzero(region)
            centroid = np.average(np.column_stack((x+xx, y+yy)), axis=0, weights=weights)
            blobs.append(centroid)
        if expected is not None:
            blobs = [c for c in blobs
                     if np.linalg.norm((c+offset)/SCALE-expected) <= radius]
        return blobs

    def paper_hotspots():
        """Beam centre when the beam burns a white patch into bright paper.

        On yellow/pale paper the beam clips a compact patch of the piece to
        white while the bloom over the dark board washes out around it.  The
        generic white-core rules then merge that board halo into the centroid
        (drifting several millimetres) or split the halo into rival cores and
        report ambiguity.  The whitened patch confined to the paper stays
        centred on the beam, so its lift-weighted centroid is the reliable
        measurement.  Auto-exposure bleached paper corners stay tiny (<100 px)
        and never reach the area floor.
        """
        paper = background.astype(np.int16).max(axis=2) >= 150
        hot = ((mn_core >= 160) & (g >= 190) & (r >= 215)
               & (mn_core - bg_min >= 55) & paper).astype(np.uint8)
        n, labels_h, stats_h, _ = cv.connectedComponentsWithStats(hot, connectivity=8)
        spots = []
        for label in range(1, n):
            x, y, width, height, area = stats_h[label]
            if area < 120 or area > 2600 or max(width, height) > 80:
                continue
            region = labels_h[y:y+height, x:x+width] == label
            weights = (mn_core - bg_min)[y:y+height, x:x+width][region].astype(float)
            yy, xx = np.nonzero(region)
            centroid = np.average(np.column_stack((x+xx, y+yy)), axis=0, weights=weights)
            spots.append((centroid, float(weights.sum())))
        if expected is not None:
            spots = [item for item in spots
                     if np.linalg.norm((item[0]+offset)/SCALE-expected) <= radius]
        return spots

    hot = paper_hotspots()
    if hot:
        hot.sort(key=lambda item: -item[1])
        main, energy = hot[0]
        rival = sum(e for _, e in hot[1:] if e >= 0.5 * energy)
        if rival == 0:
            return (main + offset) / SCALE
        if strict:
            raise AmbiguousSpot('检测到多个亮点，请检查反光或重采背景。')
        return None
    cores_w = white_cores()
    if cores_w:
        # Merge fragments of one saturated core (close together), then
        # accept only if no rival core shows a comparable pink border.
        cores_w.sort(key=lambda item: -item[2])
        main, energy, border = cores_w[0]
        cluster, rival = [(main, energy)], 0
        for c, e, b in cores_w[1:]:
            if np.linalg.norm(c - main) <= SPOT_MERGE_MM * SCALE:
                cluster.append((c, e))
            else:
                rival = max(rival, b)
        total = sum(e for _, e in cluster)
        if rival < 0.6 * border:
            center = sum(c * e for c, e in cluster) / total
            return (center + offset) / SCALE
        if strict:
            raise AmbiguousSpot('检测到多个亮点，请检查反光或重采背景。')
        return None
    if not rim.any():
        blobs = saturated_blobs()
        if len(blobs) == 1:
            return (blobs[0]+offset)/SCALE
        if strict and len(blobs) > 1:
            raise AmbiguousSpot('检测到多个亮点，请检查反光或重采背景。')
        return None
    support = rim | ((rise >= 20) & (delta >= 15) & (r >= 190))
    cores, used = _halo_cores(frame, background, rim, labels, support)
    candidates = list(cores)
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        if label in used or area < 3 or max(width,height) > 44:
            continue
        region = labels[y:y+height, x:x+width] == label
        local_red = r[y:y+height, x:x+width]
        if area > 130 or max(width,height) > 20:
            # Red-only bloom: require one compact, distinctly brighter peak.
            peak = int(local_red[region].max())
            if peak < 240:
                continue
            region &= local_red >= peak-10
            n, peak_labels, stats_peak, _ = cv.connectedComponentsWithStats(region.astype(np.uint8))
            peaks = [i for i in range(1,n) if stats_peak[i,4] >= 3]
            if len(peaks) > 1:
                if expected is None or np.linalg.norm((centers[label]+offset)/SCALE-expected) <= radius:
                    if strict:
                        raise AmbiguousSpot('检测到多个亮峰，请检查反光或重采背景。')
                    # Not fatal on its own: the white-core fallback at the end
                    # still has a chance to name the beam, and other labels may
                    # supply a clean candidate.
                    continue
                continue
            if not peaks or stats_peak[peaks[0],4] > 130 or max(stats_peak[peaks[0],2:4]) > 20:
                continue
            region = peak_labels == peaks[0]
        yy, xx = np.nonzero(region)
        weights = signal[y:y+height, x:x+width][region]
        weighted = np.average(np.column_stack((x+xx, y+yy)), axis=0, weights=weights)
        strength = excess[y:y+height,x:x+width][region].max()
        if area < 8 and strength < 35:
            continue
        weak = strength < 60 or (len(xx) < 10 and local_red[region].max() < 235)
        if weak and any(np.linalg.norm(weighted-core) <= 44 for core in cores):
            continue  # A warm, weakly red fringe of the illuminated yellow paper.
        candidates.append(weighted)
    candidates = [(p+offset)/SCALE for p in candidates]
    if not candidates:
        # A beam sitting on bright/saturated paper has no red excess left:
        # the yellow/green paper clips R and G, yet the laser still turns a
        # compact core near-white (its lowest channel jumps up).  Accept that
        # core only when the red-based detector found nothing at all.
        blobs = saturated_blobs()
        if len(blobs) == 1:
            # saturated_blobs() reports ROI pixels; candidates are board mm.
            candidates.append((blobs[0] + offset) / SCALE)
        elif strict and len(blobs) > 1:
            raise AmbiguousSpot('检测到多个亮点，请检查反光或重采背景。')
    if expected is not None:
        candidates = [p for p in candidates if np.linalg.norm(p-expected) <= radius]
    # Merge fragments of the same bloom before judging uniqueness: a visibly
    # clear beam on glossy/edge areas often splits into 2-3 pieces; treating
    # them as rival spots made scan/calibration read it as "no unique spot".
    clusters = []
    for p in candidates:
        for item in clusters:
            if np.linalg.norm(p - item[0] / item[1]) <= SPOT_MERGE_MM:
                item[0] = item[0] + p
                item[1] += 1
                break
        else:
            clusters.append([np.asarray(p, float).copy(), 1])
    centers = [item[0] / item[1] for item in clusters]
    if strict and len(centers) > 1:
        raise AmbiguousSpot('检测到多个光斑，请检查反光或重采背景。')
    if not strict:
        # On bright yellow paper the red bloom is clipped by the piece and
        # leaks around its rim as fragments that can sit several mm off the
        # beam (or split into several clusters). The beam's own white core is
        # compact and unique, so prefer it whenever it exists; the 12-point
        # marks are kept >=20 mm clear of every piece, so a beam on the board
        # can never burn such a core on a paper.
        blobs = saturated_blobs()
        if len(blobs) == 1:
            return (blobs[0] + offset) / SCALE
    if len(centers) == 1:
        return centers[0]
    return None


def suppress_halo(frame, background, spot, *, pad=68):
    """Clean only the local light footprint for paper segmentation and preview.

    ``pad`` is the footprint radius in BOARD pixels (3 px/mm).  The default
    covers the tight positioning halo; the live preview passes a larger pad
    because a 100 % beam paints a diffuse bloom up to ~60 mm wide, which the
    segmenter would otherwise outline as one huge fake paper piece.
    """
    if spot is None:
        return frame
    x,y = np.rint(np.asarray(spot)*SCALE).astype(int)
    x0,y0 = max(0,x-pad), max(0,y-pad)
    roi = np.s_[y0:y+pad+1,x0:x+pad+1]
    current, base = frame[roi], background[roi]
    b,g,r = (c.astype(np.int16) for c in cv.split(current))
    bb,gb,rb = (c.astype(np.int16) for c in cv.split(base))
    yy,xx = np.ogrid[:r.shape[0],:r.shape[1]]
    d2 = (xx+x0-x)**2 + (yy+y0-y)**2
    excess = r - np.maximum(b,g)
    new_red = excess - (rb - np.maximum(bb,gb))
    red = ((r-rb >= 12) & (new_red >= 10)) | ((r >= 230) & (new_red >= 30))
    white = (r >= 220) & (np.minimum(b,g) >= 180) & (d2 <= 18**2)
    changed = ((red | white) & (d2 <= pad**2)).astype(np.uint8)
    # Ignore disconnected changes. Never restore a large rectangle from a
    # previous frame: the paper may have moved away since background capture.
    joined = cv.morphologyEx(changed, cv.MORPH_CLOSE, KERNEL)
    _, labels = cv.connectedComponents(joined)
    near = np.unique(labels[d2 <= 5**2])
    footprint = np.isin(labels,near[near!=0]) & (changed != 0)
    # Compare non-red channels too. A bright piece that has gone dark or a
    # new bright piece on a dark background is evidence of motion, not light.
    compatible = (g >= gb-40) & ((g <= gb+75) | (gb >= 135))
    compatible |= white & (d2 <= 14**2)
    # A saturated red core can suppress green even on a bright paper tip.
    # Exempt just the measured core, not a larger darkened/missing piece.
    compatible |= (d2 <= 5**2) & (r >= 240) & (excess >= 90) & (new_red >= 70)
    footprint &= compatible
    if not footprint.any():
        return frame
    # Feather only the outside of the glow. Never blur the paper outline.
    alpha = np.clip((pad-np.sqrt(d2))/30.,0.,1.) * footprint
    clean = frame.copy()
    clean[roi] = np.rint(current + alpha[:,:,None]*(base.astype(np.int16)-current)).astype(np.uint8)
    return clean


def annotate(frame, hits, target=None, spot=None):
    canvas = frame.copy()
    for hit in hits:
        cv.drawContours(canvas, [hit.contour], -1, (235, 235, 235), 1, cv.LINE_AA)
        x, y = np.round(hit.center * SCALE).astype(int)
        cv.drawMarker(canvas, (x, y), (255, 255, 255), cv.MARKER_CROSS, 10, 1)
        caption = f'{hit.kind}: {hit.center[0]:.1f}, {hit.center[1]:.1f}'
        cv.putText(canvas, caption, (max(4, min(x+12, canvas.shape[1]-255)), max(20,y-13)),
                   cv.FONT_HERSHEY_SIMPLEX, 0.56, (250, 250, 250), 1, cv.LINE_AA)
    for point, color in ((target, (30, 235, 255)), (spot, (25, 35, 255))):
        if point is not None:
            cv.circle(canvas, np.round(point * SCALE).astype(int), 8, color, 2, cv.LINE_AA)
    return canvas
