"""Regression tests for the workbench's spot and paper measurements."""
import unittest

import cv2 as cv
import numpy as np

from vision import SCALE, find_paper, find_spot, suppress_halo


class HaloTest(unittest.TestCase):
    def setUp(self):
        self.bg = np.full((210,360,3), (55,51,40), np.uint8)
        self.xy = np.array([80.,35.])
        self.px = (240,105)

    def glow(self, base):
        frame = base.copy()
        cv.ellipse(frame,(249,105),(25,14),0,0,360,(88,89,232),-1)
        cv.circle(frame,self.px,6,(242,244,255),-1)
        return frame

    def test_asymmetric_white_core_and_search_window(self):
        frame = self.glow(self.bg)
        for expected in (None, self.xy, self.xy-[27,0]):
            np.testing.assert_allclose(find_spot(frame,self.bg,expected),self.xy,atol=.1)
        self.assertIsNone(find_spot(frame,self.bg,self.xy-[29,0]))
        self.assertIsNone(find_spot(frame,frame,self.xy))

    def test_no_feedback_on_white_reflection_or_two_cores(self):
        frame = self.bg.copy()
        cv.circle(frame,self.px,7,(255,255,255),-1)
        self.assertIsNone(find_spot(frame,self.bg,None))
        frame = self.glow(self.bg)
        cv.circle(frame,(258,105),5,(250,248,255),-1)
        self.assertIsNone(find_spot(frame,self.bg,self.xy))
        # A weak red-only fleck beside the laser spot does not move the
        # reported centre: the saturated white core decides the position.
        frame = self.glow(self.bg)
        cv.circle(frame,(214,105),4,(32,42,251),-1)
        np.testing.assert_allclose(find_spot(frame,self.bg,self.xy),self.xy,atol=.1)

    def test_red_only_bloom_and_flat_patch(self):
        frame = self.bg.copy()
        cv.circle(frame,self.px,16,(70,64,220),-1)
        self.assertIsNone(find_spot(frame,self.bg,None))
        cv.circle(frame,self.px,4,(55,55,250),-1)
        np.testing.assert_allclose(find_spot(frame,self.bg,None),self.xy)

    def test_paper_edge_not_replaced_when_piece_is_removed(self):
        base = self.bg.copy()
        cv.rectangle(base,(217,82),(263,128),(48,222,181),-1)
        frame = self.glow(self.bg)
        clean = suppress_halo(frame,base,self.xy)
        self.assertFalse(find_paper(clean,preview_mode='glare')[0])
        np.testing.assert_array_equal(clean[85,220],self.bg[85,220])

    def test_yellow_paper_low_red_contrast_and_unchanged_input(self):
        base = self.bg.copy()
        cv.rectangle(base,(217,82),(263,128),(48,222,181),-1)
        frame = base.copy()
        cv.circle(frame,self.px,19,(92,238,255),-1)
        cv.circle(frame,self.px,6,(248,242,255),-1)
        original = frame.copy()
        spot = find_spot(frame,base,None)
        np.testing.assert_allclose(spot,self.xy,atol=.1)
        clean = suppress_halo(frame,base,spot)
        np.testing.assert_array_equal(frame,original)
        np.testing.assert_array_equal(clean,base)
        hits,_ = find_paper(clean,preview_mode='glare')
        self.assertEqual([h.kind for h in hits],['square'])
        np.testing.assert_allclose(hits[0].center,self.xy,atol=1/SCALE)

    def test_red_core_on_bright_paper_edge(self):
        base = self.bg.copy()
        cv.rectangle(base,(240,85),(280,135),(207,250,237),-1)
        frame = base.copy()
        cv.circle(frame,self.px,4,(42,54,248),-1)
        point = find_spot(frame,base,self.xy)
        self.assertIsNotNone(point)
        np.testing.assert_array_equal(suppress_halo(frame,base,point),base)

    def test_clipped_halo_at_corner(self):
        frame = self.bg.copy()
        cv.circle(frame,(9,10),17,(70,90,242),-1)
        cv.circle(frame,(9,10),4,(255,246,253),-1)
        point = find_spot(frame,self.bg,None)
        np.testing.assert_allclose(point,[9/SCALE,10/SCALE],atol=.1)
        np.testing.assert_array_equal(suppress_halo(frame,self.bg,point),self.bg)

    def test_exposure_brightened_paper_does_not_outvote_laser(self):
        # Newer phone drivers lift pale papers toward white when the laser
        # turns on (exposure/HDR drift).  Those paper blobs have no pink ring
        # around them and must not hide the true laser core nearby.
        base = self.bg.copy()
        cv.rectangle(base,(40,120),(110,190),(185,215,220),-1)
        frame = base.copy()
        cv.rectangle(frame,(40,120),(110,190),(232,244,255),-1)
        self.assertIsNone(find_spot(frame,base,None))
        spot = self.glow(frame)
        np.testing.assert_allclose(find_spot(spot,base,None),self.xy,atol=.1)

    def test_beam_on_paper_uses_whitened_patch_centre(self):
        # A beam burning into a yellow piece whitens a compact patch on the
        # paper while the bloom above it washes out the board.  The patch
        # centre is the beam; the board bloom must not drag the estimate up.
        base = self.bg.copy()
        cv.rectangle(base,(150,60),(235,160),(63,253,247),-1)
        frame = base.copy()
        cv.ellipse(frame,(192,78),(60,34),0,0,360,(190,185,248),-1)
        cv.ellipse(frame,(192,110),(26,20),0,0,360,(228,249,253),-1)
        spot = find_spot(frame,base,np.array([192/SCALE,110/SCALE]))
        np.testing.assert_allclose(spot,[192/SCALE,110/SCALE],atol=.4)
