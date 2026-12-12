import unittest

import cv2
import numpy as np

from restore import shading_flatten, fill_outside


def shadowed_page(h=1400, w=1000):
    rng = np.random.default_rng(2)
    img = np.full((h, w, 3), 245, np.float32)
    ramp = np.clip((np.arange(w) - w * .7) / (w * .3), 0, 1) ** 1.5     # 오른쪽 제본부 그림자
    img *= (1 - .3 * ramp)[None, :, None]
    img += rng.normal(0, 1.5, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    cv2.rectangle(img, (100, 300), (500, 600), (200, 200, 200), -1)          # 인쇄된 회색 박스
    cv2.rectangle(img, (100, 300), (500, 600), (60, 60, 60), 2)
    cv2.rectangle(img, (0, 80), (w, 160), (60, 70, 225), -1)                   # 빨간 띠
    for y in range(700, 1200, 40):
        cv2.putText(img, "TEXT LINE SAMPLE", (120, y), cv2.FONT_HERSHEY_SIMPLEX, 1, (25, 25, 25), 2)
    return img


class FlattenTests(unittest.TestCase):
    def test_removes_shadow_keeps_print(self):
        img = shadowed_page()
        out = shading_flatten(img)
        g0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(int)
        g1 = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(int)
        self.assertLess(g0[1250:1350, 960:990].mean(), 200)                   # 원래는 어두운 그림자
        self.assertGreater(g1[1250:1350, 960:990].mean(), 235)                # 평탄화 뒤 종이색
        box = g1[400:500, 200:400].mean()
        self.assertLess(box, 225)                                              # 회색 박스는 그대로 회색
        self.assertGreater(box, 180)
        self.assertLess(np.abs(out[100:140, 50:900].astype(int) - img[100:140, 50:900]).mean(), 15)  # 빨간 띠 유지
        ink0 = (g0[690:1210, 110:700] < 90).sum()
        ink1 = (g1[690:1210, 110:700] < 90).sum()
        self.assertGreater(ink1, ink0 * .85)                                   # 글자 유지

    def test_plain_page_barely_changes(self):
        img = np.full((1200, 900, 3), 250, np.uint8)
        cv2.putText(img, "TEXT", (100, 500), cv2.FONT_HERSHEY_SIMPLEX, 2, (20, 20, 20), 4)
        out = shading_flatten(img)
        self.assertLess(np.abs(out.astype(int) - img).mean(), 2)
        out2, n = fill_outside(img)
        self.assertEqual(n, 0)


if __name__ == "__main__":
    unittest.main()
