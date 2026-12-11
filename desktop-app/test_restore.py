import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import batch
import restore
from engine import Settings, finish_restore, Result


def synthetic_page() -> np.ndarray:
    h, w = 1400, 1000
    page = np.full((h, w, 3), 236, np.uint8)
    # uneven lighting: darker toward the right edge
    ramp = np.linspace(0, -40, w, dtype=np.float32)[None, :, None]
    page = np.clip(page.astype(np.float32) + ramp, 0, 255).astype(np.uint8)
    for row in range(10):
        cv2.putText(page, "Edge scan text line %d" % row, (120, 200 + row * 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (25, 25, 25), 3, cv2.LINE_AA)
    # printed gray box with text on it
    cv2.rectangle(page, (120, 860), (880, 1100), (150, 150, 150), -1)
    cv2.putText(page, "boxed text", (200, 1000), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (30, 30, 30), 3, cv2.LINE_AA)
    # scan artifacts: black ticks on the right border, a dark strip at the bottom
    for y in (300, 500, 700):
        page[y:y + 40, w - 8:] = 20
    page[h - 10:, :] = 40
    return page


class RestoreTests(unittest.TestCase):
    def setUp(self):
        self.page = synthetic_page()

    def test_b_cleans_border_keeps_text_and_lightens_box(self):
        out, applied = restore.restore(self.page, "b")
        self.assertEqual(applied, "b")
        self.assertEqual(out.shape, self.page.shape)
        g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        self.assertGreater(g[300:340, -8:].mean(), 200)          # border ticks gone
        self.assertGreater(g[-10:, 50:-50].mean(), 200)          # bottom strip gone
        text = cv2.cvtColor(self.page, cv2.COLOR_BGR2GRAY)[180:230, 120:700] < 90
        self.assertLess(g[180:230, 120:700][text].mean(), 70)     # body text stays dark
        box_before = cv2.cvtColor(self.page, cv2.COLOR_BGR2GRAY)[880:920, 140:860].mean()
        box_after = g[880:920, 140:860].mean()
        self.assertGreater(box_after, box_before + 15)           # box lighter
        self.assertLess(box_after, 245)                          # but still visible

    def test_box_lift_controls_box_brightness(self):
        low, _ = restore.restore(self.page, "b", box_lift=.2)
        high, _ = restore.restore(self.page, "b", box_lift=.9)
        region = np.s_[880:920, 140:860]
        self.assertLess(cv2.cvtColor(low, cv2.COLOR_BGR2GRAY)[region].mean(),
                        cv2.cvtColor(high, cv2.COLOR_BGR2GRAY)[region].mean())

    def test_hybrid_uses_super_resolution_and_size_option(self):
        fake = lambda img: cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        with mock.patch.object(restore, "super_resolve", side_effect=fake):
            big, applied = restore.restore(self.page, "hybrid", keep_2x=True)
            small, _ = restore.restore(self.page, "hybrid", keep_2x=False)
        self.assertEqual(applied, "hybrid")
        self.assertEqual(big.shape[:2], (self.page.shape[0] * 2, self.page.shape[1] * 2))
        self.assertEqual(small.shape, self.page.shape)

    def test_hybrid_falls_back_to_b_when_model_unavailable(self):
        with mock.patch.object(restore, "super_resolve", side_effect=RuntimeError("PyTorch 없음")):
            out, applied = restore.restore(self.page, "hybrid")
        self.assertTrue(applied.startswith("b_fallback:"))
        self.assertEqual(out.shape, self.page.shape)

    def test_hybrid_falls_back_when_torch_missing(self):
        with mock.patch.object(restore, "super_resolve", side_effect=ImportError("No module named 'torch'")):
            out, applied = restore.restore(self.page, "hybrid")
        self.assertEqual(applied, "b_fallback:PyTorch가 설치되지 않음")
        self.assertEqual(out.shape, self.page.shape)

    def test_finish_restore_marks_review_page_partial(self):
        result = Result("review", "왼쪽·오른쪽 쪽번호 위치가 불분명합니다.", width=1000, height=1400)
        finish_restore(self.page, Settings(restore="b"), result)
        self.assertEqual(result.status, "partial")
        self.assertGreater(result.changed, 0)
        self.assertEqual(result.restore_state, "b")
        self.assertIn("글자 선명", result.note)

    def test_light_box_with_uneven_light_becomes_even(self):
        h, w = 1600, 1200
        page = np.full((h, w, 3), 252, np.uint8)
        for row in range(4):
            cv2.putText(page, "question text %d" % row, (100, 150 + row * 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (30, 30, 30), 2)
        # light gray box whose right half is washed out by lighting (232 -> 250)
        ramp = np.linspace(232, 250, 1000).astype(np.uint8)
        page[500:640, 100:1100] = ramp[None, :, None]
        cv2.putText(page, "boxed explanation text", (130, 585), cv2.FONT_HERSHEY_SIMPLEX, 1, (30, 30, 30), 2)
        _, boxes = restore.find_light_panels(page)
        self.assertEqual(len(boxes), 1)
        x0, y0, x1, y1 = boxes[0]
        self.assertLess(abs(x0 - 100), 20); self.assertLess(abs(x1 - 1100), 30)
        out, _ = restore.restore(page, "b")
        g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        left, right = np.median(g[510:530, 150:300]), np.median(g[510:530, 900:1050])
        self.assertLess(abs(float(left) - float(right)), 4)      # even tint
        self.assertLess(right, 250)                               # box still visible

    def test_dark_color_bar_with_white_text_is_kept(self):
        page = synthetic_page()
        page[300:360, 120:880] = (180, 90, 20)                   # dark blue header bar
        cv2.putText(page, "HEADER", (400, 345), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        out, _ = restore.restore(page, "b")
        before = page[310:350, 140:380].astype(int).mean(axis=(0, 1))
        after = out[310:350, 140:380].astype(int).mean(axis=(0, 1))
        self.assertLess(np.abs(before - after).max(), 25)       # colour bar not washed out

    def test_settings_validation(self):
        with self.assertRaises(ValueError):
            Settings(restore="magic")
        with self.assertRaises(ValueError):
            Settings(box_lift=120)

    def test_existing_job_folders_unchanged_when_restore_off(self):
        source, output = Path(tempfile.gettempdir()) / "src", Path(tempfile.gettempdir()) / "out"
        plain = batch.job_dir(source, output, Settings())
        self.assertEqual(plain, batch.job_dir(source, output, Settings(box_lift=30, keep_2x=False)))
        self.assertNotEqual(plain, batch.job_dir(source, output, Settings(restore="b")))
        self.assertNotEqual(batch.job_dir(source, output, Settings(restore="b")),
                            batch.job_dir(source, output, Settings(restore="hybrid")))


if __name__ == "__main__":
    unittest.main()
