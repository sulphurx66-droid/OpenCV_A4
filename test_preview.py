"""Offline checks for A4 preview. No camera or serial access."""
import math
import unittest

import cv2 as cv
import numpy as np

from vision import BOARD, KINDS, SCALE, find_paper
from vision_test import CONDITIONS, fixture, polygon


def sample(size_mm, palette, background):
    frame = np.full(BOARD[::-1] + (3,), background, np.uint8)
    centers = np.array([[210, 145], [640, 145], [210, 450], [640, 450]])
    r = size_mm * SCALE / 2
    cv.circle(frame, centers[0], round(r), palette[0], -1)
    for i, radii in enumerate(([1.16*r]*3, [1.414*r]*4, [r, r*.45]*5), 1):
        points = polygon(centers[i], radii, math.pi/4 if i == 2 else -math.pi/2)
        cv.fillPoly(frame, [points], palette[i])
    blur = cv.GaussianBlur(frame, (7, 7), 1.3)
    noise = np.random.default_rng(1).normal(0, 3, frame.shape)
    return np.clip(blur + noise, 0, 255).astype('uint8'), centers / SCALE


class PreviewTest(unittest.TestCase):
    def test_left_pieces_under_uneven_phone_light(self):
        from fixed_board import ROOT,load_reference,match
        path=ROOT/'平面标定记录'/'20261215_210930_877098'
        if not path.exists():self.skipTest('No side-lit phone capture')
        base,ref=load_reference(path)
        self.assertEqual(len(ref),10)
        self.assertEqual((ref[4].kind,ref[7].kind),('triangle','circle'))
        for gain,blur in ((1.11,.8),(1.15,1.5),(1.3,0),(1.4,1.5)):
            frame=cv.convertScaleAbs(base,alpha=gain)
            if blur:frame=cv.GaussianBlur(frame,(0,0),blur)
            noise=np.random.default_rng(79).normal(0,2,frame.shape)
            frame=np.clip(frame+noise,0,255).astype(np.uint8)
            hits,_=find_paper(frame,preview_mode='glare')
            found=match(ref,hits,tolerance=2)
            self.assertEqual(len(hits),10)
            self.assertEqual(len(found),10,(gain,blur))
            # Even at the expected locations a neutral reflection alone
            # cannot restore an absent triangle or circle.
            for i in (4,7):
                x,y=np.rint(ref[i].center*SCALE).astype(int)
                frame[y-36:y+36,x-36:x+36]=frame[y-36:y+36,x-156:x-84]
            cv.circle(frame,(258,451),24,(255,)*3,-1)
            cv.fillConvexPoly(frame,np.int32([[207,334],[245,312],[245,356]]),(255,)*3)
            hits,_=find_paper(frame,preview_mode='glare')
            self.assertEqual(set(match(ref,hits)),set(range(1,11))-{5,8})
            self.assertEqual(len(hits),8)

    def test_clipped_star_and_square_live(self):
        from fixed_board import ROOT
        from vision import image_in
        p=ROOT/'取景记录'/'20261215_134327_725954'/'校正画面.png'
        if not p.exists():self.skipTest('No clipped star capture')
        f=image_in(p)
        for shift in (-10,0,6,12):
            img=np.clip(f.astype(np.int16)+shift,0,255).astype(np.uint8)
            hits,_=find_paper(img,preview_mode='glare')
            self.assertEqual(len(hits),10)
            self.assertCountEqual([h.kind for h in hits if h.recovered],['square','star'])
            # Remove the star without moving other pieces. No remembered ID.
            img[85:175,325:410]=img[85:175,435:520]
            left,_=find_paper(img,preview_mode='glare')
            self.assertEqual(len(left),9)
            self.assertEqual(sum(h.kind=='star' for h in left),1)

    def test_phone_narrow_shadow_and_faint_tint(self):
        from fixed_board import ROOT
        from vision import image_in
        p=ROOT/'取景记录'/'20261215_134057_714938'/'校正画面.png'
        if not p.exists():self.skipTest('No narrow shadow capture')
        f=image_in(p)
        for sigma in (0,.7,1,1.5,2):
            img=cv.GaussianBlur(f,(0,0),sigma) if sigma else f.copy()
            cv.rectangle(img,(85,322),(130,367),(255,)*3,-1)
            hits,mask=find_paper(img,preview_mode='glare')
            self.assertCountEqual([h.kind for h in hits],['square']*3+['triangle']*3+['circle']*2+['star']*2)
            self.assertEqual(mask[345,110],0)
            self.assertEqual(mask[277,442],255)
            self.assertTrue(any(h.recovered and h.kind=='square' for h in hits))

    def test_auto_glare_on_phone_without_anchors(self):
        from fixed_board import ROOT,load_reference,match
        from vision import image_in
        folder=ROOT/'平面标定记录'/'20261215_124009_077224'
        snap=ROOT/'取景记录'/'20261215_130415_475057'/'校正画面.png'
        if not folder.exists() or not snap.exists():self.skipTest('No Iriun captures')
        base,truth=load_reference(folder)
        self.assertEqual(len(truth),10)
        for f,n in [(base,3),(image_in(snap),2)]:
            for sig in (0,1,2):
                for shift in (-10,0,6):
                    img=np.clip(f.astype(np.int16)+shift,0,255).astype(np.uint8)
                    if sig:img=cv.GaussianBlur(img,(0,0),sig)
                    hits,mask=find_paper(img,preview_mode='glare')
                    self.assertEqual(len(hits),10,(n,sig,shift))
                    self.assertEqual(len(match(truth,hits)),10)
                    self.assertFalse(any(h.confirmed for h in hits))
                    if not sig and not shift:
                        self.assertEqual(sum(h.recovered for h in hits),n)
                        for h in hits:
                            x,y=np.rint(h.center*SCALE).astype(int)
                            self.assertEqual(mask[y,x],255)
            # A same-sized white disk or square without a shadow is glare.
            img=f.copy()
            cv.circle(img,(72,345),24,(255,)*3,-1)
            cv.rectangle(img,(345,340),(390,385),(255,)*3,-1)
            cv.line(img,(170,552),(670,573),(248,250,251),9)
            hits,mask=find_paper(img,preview_mode='glare')
            self.assertEqual(len(hits),10)
            self.assertEqual(mask[345,72],0)
            self.assertEqual(mask[365,370],0)

    def test_auto_glare_requires_visual_evidence(self):
        # Synthetic scene with a clean silhouette, a fold and a similarly
        # sized white glint. No saved centres or assumptions about quantity.
        base=np.full(BOARD[::-1]+(3,),93,np.uint8)
        cv.circle(base,(190,160),24,(35,236,250),-1)
        cv.circle(base,(620,150),24,(255,)*3,-1)
        cv.line(base,(100,350),(725,360),(240,)*3,7)
        for x,y in [(350,135),(475,425)]:
            img=base.copy()
            cv.circle(img,(x,y),31,(72,)*3,-1)
            cv.circle(img,(x,y),24,(255,)*3,-1)
            hits,_=find_paper(img,preview_mode='glare')
            self.assertEqual(len(hits),2)
            recovered=[h for h in hits if h.recovered]
            self.assertEqual(len(recovered),1)
            np.testing.assert_allclose(recovered[0].center*SCALE,(x,y),atol=1)
            # An old manual annotation must never admit a reflection.
            fake=('circle',620/SCALE,150/SCALE,1800)
            hits,_=find_paper(base,preview_mode='glare',confirmations=[fake])
            self.assertEqual(len(hits),1)
            self.assertFalse(hits[0].recovered)

    def test_partial_clipping_and_reflection(self):
        f=np.full(BOARD[::-1]+(3,),(82,72,62),np.uint8)
        cv.rectangle(f,(110,110),(170,170),(255,255,255),-1)
        cv.rectangle(f,(110,110),(133,170),(102,249,251),-1)
        cv.rectangle(f,(220,110),(280,170),(255,255,255),-1)
        cv.rectangle(f,(220,110),(227,170),(102,249,251),-1)
        cv.line(f,(20,260),(580,300),(248,250,251),9)
        rejected=[]
        hits,mask=find_paper(f,preview_mode='color',rejected=rejected)
        self.assertEqual([h.kind for h in hits],['square'])
        self.assertEqual(mask[140,155],255)
        self.assertEqual(mask[140,250],0)
        self.assertEqual(len(rejected),1)

    def test_confirmation_requires_fresh_matching_outline(self):
        bg=np.full(BOARD[::-1]+(3,),65,np.uint8)
        f=bg.copy()
        cv.circle(f,(175,180),24,(255,255,255),-1)
        rejected=[]
        self.assertFalse(find_paper(f,preview_mode='color',rejected=rejected)[0])
        pins=[rejected[0].anchor()]
        def seen(frame,anchors=pins):
            return find_paper(frame,preview_mode='color',confirmations=anchors)[0]
        self.assertTrue(seen(f)[0].confirmed)
        self.assertFalse(seen(f,pins*2))
        self.assertFalse(seen(bg))
        for x,r,level in [(190,24,255),(175,14,255),(175,24,165)]:
            self.assertFalse(seen(cv.circle(bg.copy(),(x,180),r,(level,)*3,-1)))
        self.assertFalse(seen(cv.rectangle(bg.copy(),(154,159),(196,201),(255,)*3,-1)))

    def test_iriun_bright_board(self):
        from fixed_board import ROOT,match
        from vision import image_in
        path=ROOT/'取景记录'/'20261215_130415_475057'/'校正画面.png'
        if not path.exists():self.skipTest('No Iriun capture')
        f=image_in(path)
        review=[]
        hits,_=find_paper(f,preview_mode='color',rejected=review)
        self.assertCountEqual([h.kind for h in hits],['triangle']*3+['star']*2+['circle']+['square']*2)
        self.assertCountEqual([h.kind for h in review],['circle','square'])
        pins=[h.anchor() for h in review]
        for shift in (-12,0,6):
            for sigma in (0,1,2):
                img=np.clip(f.astype(np.int16)+shift,0,255).astype(np.uint8)
                if sigma:img=cv.GaussianBlur(img,(0,0),sigma)
                for glare in (False,True):
                    if glare:
                        cv.line(img,(300,320),(520,360),(251,251,251),8)
                        cv.circle(img,(75,345),24,(255,)*3,-1)
                    found,_=find_paper(img,preview_mode='color',confirmations=pins)
                    self.assertEqual(len(found),10,(sigma,shift,glare))
                    self.assertEqual(len(match(hits+review,found,1.5)),10)

    def test_long_crease_near_and_across_paper(self):
        from fixed_board import match
        base=np.full(BOARD[::-1]+(3,),60,np.uint8)
        for x in (200,360,520):
            cv.rectangle(base,(x,220),(x+48,268),(40,245,244),-1)
        for image in (base,cv.transpose(base)):
            reference=find_paper(image,preview_mode='color')[0]
            self.assertEqual(len(reference),3)
            for y in (272,244):
                test=cv.line(base.copy(),(100,y),(700,y),(252,)*3,8)
                if image is not base:test=cv.transpose(test)
                hits,_=find_paper(test,preview_mode='color')
                self.assertEqual(len(match(reference,hits,2)),len(hits))
                self.assertEqual(len(hits),3 if y==272 else 0)

    def test_glare_on_tinted_sheet(self):
        frame=np.full(BOARD[::-1]+(3,),(108,105,78),np.uint8)
        cv.circle(frame,(125,110),26,(250,250,250),-1)
        cv.rectangle(frame,(260,80),(315,135),(216,210,156),-1)
        cv.line(frame,(50,260),(570,220),(248,250,251),6)
        cv.circle(frame,(125,110),4,(5,5,250),-1)
        cv.fillConvexPoly(frame,np.int32([[420,80],[390,135],[450,135]]),(237,254,254))
        cv.circle(frame,(610,115),27,(45,225,100),-1)
        cv.line(frame,(590,115),(630,115),(255,255,255),5)
        hits,mask=find_paper(frame,preview_mode='color')
        self.assertCountEqual([h.kind for h in hits],['triangle','circle'])
        self.assertEqual(mask[110,125],0)
        self.assertEqual(mask[110,290],0)
        self.assertEqual(mask[115,610],255)
        self.assertEqual(mask[115,420],255)

    def test_phone_color_selection(self):
        from fixed_board import ROOT,load_reference,match
        for folder,expected in [('20261214_195408_503146',list(range(1,11))),
                                ('20261215_124009_077224',[1,2,3,6,7,8,10])]:
            path=ROOT/'平面标定记录'/folder
            if not path.exists():continue
            frame,ref=load_reference(path)
            for sigma in (0,1,2):
                image=cv.GaussianBlur(frame,(0,0),sigma) if sigma else frame
                rejected=[]
                hits,_=find_paper(image,preview_mode='color',rejected=rejected)
                self.assertEqual(list(match(ref,hits)),expected)
                self.assertEqual(len(hits),len(expected))
                self.assertEqual(len(rejected),10-len(expected))
            for y in (356,540):
                for tilt in (-10,0,8):
                    image=frame.copy()
                    cv.line(image,(293,y),(507,y+tilt),(225,225,225),8,cv.LINE_AA)
                    cv.ellipse(image,(355,y),(19,21),0,0,360,(225,225,225),-1)
                    cv.circle(image,(80,322),19,(223,224,225),-1)
                    image=cv.GaussianBlur(image,(7,7),1.2)
                    hits,_=find_paper(image,preview_mode='color')
                    self.assertEqual(len(match(ref,hits)),len(hits))
                    if y==540:self.assertEqual(len(hits),len(expected))

    def test_soft_triangle_tips_and_real_absence(self):
        from fixed_board import ROOT, load_reference, match
        folder=ROOT/'平面标定记录'/'20261215_124009_077224'
        if not folder.exists():self.skipTest('No phone fixture')
        frame,ref=load_reference(folder)
        self.assertEqual(len(ref),10)
        for sigma in (1.4,2.8,4):
            blurred=cv.GaussianBlur(frame,(0,0),sigma)
            seen=match(ref,find_paper(blurred,preview_mode='auto')[0])
            for number in (2,6,10):
                self.assertEqual(seen[number].kind,'triangle')
                self.assertLess(np.linalg.norm(seen[number].center-ref[number-1].center),1)
        frame[106:182,163:242]=frame[106:182,74:153]
        seen=match(ref,find_paper(frame,preview_mode='auto')[0])
        self.assertNotIn(2,seen)
        self.assertEqual(len(seen),9)

    def check_targets(self, frame, truth, mode='auto'):
        hits, _ = find_paper(frame, preview_mode=mode)
        self.assertCountEqual([hit.kind for hit in hits], KINDS)
        for hit in hits:
            self.assertLess(np.linalg.norm(hit.center-truth[KINDS.index(hit.kind)]), 1.0)

    def test_size_and_contrast(self):
        cases = [
            ([(0,210,255), (0,178,40), (240,175,45), (235,60,15)], 24, 'color'),
            ([(25,25,210)]*4, 205, 'color'),
            ([(235,230,230)]*4, 25, 'light'),
            ([(35,32,36)]*4, 230, 'dark'),
        ]
        for palette, bg, mode in cases:
            for size in (10,20,35,60):
                with self.subTest(size=size, color=palette[0]):
                    f, centers = sample(size, palette, bg)
                    self.check_targets(f, centers)
                    self.check_targets(f, centers, mode)

    def test_existing_fixtures(self):
        rng = np.random.default_rng(20261202)
        for case in CONDITIONS:
            for index in range(20):
                with self.subTest(scene=index, condition=case[0]):
                    self.check_targets(*fixture(rng, case))

    def test_empty_and_gradient(self):
        for start, end in [(24,24), (230,230), (25,155)]:
            row = np.linspace(start, end, BOARD[0], dtype=np.uint8)
            frame = np.tile(row[None,:,None], (BOARD[1],1,3))
            hits, _ = find_paper(frame, preview_mode='auto')
            self.assertFalse(hits)


if __name__ == '__main__':
    unittest.main()
