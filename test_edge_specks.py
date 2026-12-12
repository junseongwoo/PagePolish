import unittest

import cv2
import numpy as np

from restore import clean_edge_specks


def page(h=1200, w=900):
    rng = np.random.default_rng(1)
    img = np.full((h, w, 3), 238, np.uint8)
    img = np.clip(img.astype(np.int16) + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    return img


class EdgeSpeckTests(unittest.TestCase):
    def test_removes_rim_line_and_small_specks(self):
        img = page()
        img[100:400, 0:2] = 60                                   # 재단면 검은 줄
        cv2.circle(img, (5, 600), 6, (40, 40, 40), -1)            # 가장자리 먼지
        cv2.circle(img, (img.shape[1] - 4, 800), 5, (50, 50, 50), -1)
        out, changed = clean_edge_specks(img)
        self.assertGreater(changed, 0)
        g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        self.assertGreater(g[100:400, 0:2].min(), 200)
        self.assertGreater(g[590:610, 0:12].min(), 200)
        self.assertGreater(g[790:810, -10:].min(), 200)

    def test_keeps_print(self):
        img = page()
        img[200:320, -40:] = (40, 40, 230)                        # 빨간 탭(가장자리까지 인쇄)
        cv2.putText(img, "TEXT", (60, 500), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)  # 본문
        img[700:760, 0:200] = 150                                 # 가장자리까지 오는 회색 박스
        out, _ = clean_edge_specks(img)
        diff = np.any(cv2.absdiff(out, img) > 8, axis=2)
        self.assertFalse(diff[200:320, -40:].any())
        self.assertFalse(diff[450:520, 50:300].any())
        self.assertLess(diff[705:755, 5:195].mean(), .01)

    def test_leaves_whole_finger_to_engine(self):
        img = page()
        cv2.ellipse(img, (0, 600), (70, 130), 0, -90, 90, (90, 130, 190), -1)   # 남아 있는 손가락
        out, _ = clean_edge_specks(img)
        diff = np.any(cv2.absdiff(out, img) > 8, axis=2)
        self.assertLess(diff[470:730, :75].mean(), .05)


if __name__ == "__main__":
    unittest.main()
