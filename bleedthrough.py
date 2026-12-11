"""Suppress print showing through from a scan of the opposite side of the same leaf."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from paper_tone import ramp, to_lab

ALIGNMENT_SIZE = (820, 1150)
SHOWTHROUGH_VERSION = "1.8"


@dataclass
class Registration:
    matrix: np.ndarray
    points: np.ndarray
    residuals: np.ndarray
    scores: np.ndarray
    coarse_count: int = 0


def front_evidence(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lightness, a, b = np.moveaxis(to_lab(image), -1, 0)
    darkness = cv2.GaussianBlur(lightness, (0, 0), 4) - cv2.GaussianBlur(lightness, (0, 0), .72)
    warm = cv2.GaussianBlur(b, (0, 0), .72) - cv2.GaussianBlur(b, (0, 0), 4)
    horizontal = cv2.morphologyEx((darkness > 3).astype(np.uint8), cv2.MORPH_OPEN,
                                  np.ones((1, 25), np.uint8))
    ink = (lightness < 74) | (b < -10) | (np.abs(a) > 19) | (horizontal > 0)
    free = 1 - cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8))
    return np.clip(.70 * darkness + .57 * warm, 0, 24) * free, free


def reverse_detail(image: np.ndarray) -> np.ndarray:
    lightness = to_lab(image)[:, :, 0]
    low = cv2.GaussianBlur(lightness, (0, 0), 4)
    high = cv2.GaussianBlur(lightness, (0, 0), .72)
    detail = np.clip(low - high, 0, 55)
    rules = cv2.morphologyEx((detail > 8).astype(np.uint8), cv2.MORPH_OPEN,
                             np.ones((1, 35), np.uint8))
    return detail * (1 - rules)


def match_patch(
    search: np.ndarray, feature: np.ndarray, visible: np.ndarray, minimum: float, gap: float, radius: int,
) -> tuple[int, int, float] | None:
    correlation = cv2.matchTemplate(search, feature, cv2.TM_CCOEFF_NORMED, mask=visible)
    correlation[~np.isfinite(correlation)] = -1
    _, best, _, (u, v) = cv2.minMaxLoc(correlation)
    if best < minimum:
        return None
    correlation[max(0, v - radius):v + radius + 1, max(0, u - radius):u + radius + 1] = -1
    if best - correlation.max() < gap:
        return None
    return u, v, best


def register(front: np.ndarray, rear: np.ndarray) -> Registration | None:
    evidence, mask = front_evidence(front)
    height, width = rear.shape
    points, matched, quality = [], [], []
    for y in range(247, height - 65, 60):
        for x in range(84, width - 63, 74):
            top, left = y - 39, x - 44
            feature = evidence[top:y + 39, left:x + 44]
            visible = mask[top:y + 39, left:x + 44]
            if np.count_nonzero(feature > 1.2) < 90:
                continue
            origin_y, origin_x = max(0, top - 79), max(0, left - 55)
            search = rear[origin_y:y + 118, origin_x:x + 99]
            match = match_patch(search, feature, visible, .32, .033, 5)
            if match is None:
                continue
            u, v, best = match
            points.append((x, y))
            matched.append((x + origin_x + u - left, y + origin_y + v - top))
            quality.append(best)

    if len(points) < 8:
        return None
    points = np.array(points, dtype=np.float32)
    matched = np.array(matched, dtype=np.float32)
    matrix, found = cv2.estimateAffine2D(points, matched, ransacReprojThreshold=4.5,
                                         maxIters=2500, confidence=.995, refineIters=10)
    if matrix is None:
        return None
    selected = found.ravel().astype(bool)
    support = points[selected]
    if len(support) < max(8, .35 * len(points)) or min(np.ptp(support, axis=0)) < 105:
        return None
    scale = np.linalg.svd(matrix[:, :2], compute_uv=False)
    if scale.min() < .87 or scale.max() > 1.14 or np.linalg.det(matrix[:, :2]) <= 0:
        return None
    expected = support @ matrix[:, :2].T + matrix[:, 2]
    scores = np.asarray(quality, dtype=np.float32)[selected]
    coarse = Registration(matrix.astype(np.float32), support, (matched[selected] - expected).astype(np.float32),
                          scores, len(support))
    return refine_registration(evidence, mask, rear, coarse)


def local_alignment(fit: Registration, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dx = x[..., None] - fit.points[:, 0]
    dy = y[..., None] - fit.points[:, 1]
    distance_sq = dx * dx + dy * dy
    influence = np.exp(-distance_sq / (2 * 48**2)) * fit.scores
    local = (influence @ fit.residuals) / np.maximum(influence.sum(axis=-1, keepdims=True), .01)
    confidence = (np.exp(-distance_sq / (2 * 101**2)) * fit.scores).max(axis=-1)
    return local, confidence


def refine_registration(
    evidence: np.ndarray, mask: np.ndarray, rear: np.ndarray, coarse: Registration,
) -> Registration:
    # The global transform is established first. Smaller patches near those
    # matches can then follow shifts due to curvature without searching pages
    # for unrelated printed text.
    height, width = rear.shape
    ty, tx = np.mgrid[185:height - 42:39, 50:width - 42:40]
    nearby, confidence = local_alignment(coarse, tx.astype(np.float32), ty.astype(np.float32))
    points, offsets, scores = [], [], []
    for x, y, offset in zip(tx[confidence >= .22], ty[confidence >= .22], nearby[confidence >= .22]):
        feature = evidence[y - 24:y + 24, x - 27:x + 27]
        visible = mask[y - 24:y + 24, x - 27:x + 27]
        if np.count_nonzero(feature > 1.2) < 54 or visible.mean() < .52:
            continue
        point = np.array([x, y], dtype=np.float32)
        expected = coarse.matrix[:, :2] @ point + coarse.matrix[:, 2]
        cx, cy = np.rint(expected + offset).astype(int)
        if not (38 <= cx <= width - 38 and 35 <= cy <= height - 35):
            continue
        left, top = cx - 37, cy - 34
        search = rear[top:cy + 34, left:cx + 37]
        match = match_patch(search, feature, visible, .37, .045, 3)
        if match is None:
            continue
        u, v, score = match
        displacement = np.array([left + u + 27, top + v + 24]) - expected
        if np.linalg.norm(displacement - offset) <= 8:
            points.append(point)
            offsets.append(displacement)
            scores.append(score)
    if not points:
        return coarse
    return Registration(coarse.matrix, np.vstack((coarse.points, points)),
                        np.vstack((coarse.residuals, np.asarray(offsets, dtype=np.float32))),
                        np.r_[coarse.scores, np.asarray(scores, dtype=np.float32)], coarse.coarse_count)


def aligned_guides(detail: np.ndarray, fit: Registration) -> tuple[np.ndarray, np.ndarray]:
    height, width = detail.shape
    y, x = np.mgrid[:height, :width].astype(np.float32)
    # Interpolate small local offsets around the affine fit where verified
    # matches exist. Farther away the support fades to zero.
    ty, tx = np.meshgrid(np.linspace(0, height - 1, 38, dtype=np.float32),
                         np.linspace(0, width - 1, 28, dtype=np.float32), indexing="ij")
    local, confidence = local_alignment(fit, tx, ty)
    confidence = cv2.resize(confidence, (width, height), interpolation=cv2.INTER_LINEAR)
    local = cv2.resize(local, (width, height), interpolation=cv2.INTER_LINEAR)
    a, b, c = fit.matrix[0]
    d, e, f = fit.matrix[1]
    aligned = cv2.remap(detail, a * x + b * y + c + local[:, :, 0],
                        d * x + e * y + f + local[:, :, 1], cv2.INTER_LINEAR)
    aligned = cv2.dilate(aligned, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return cv2.GaussianBlur(aligned, (0, 0), .62), confidence


def correct_showthrough(
    front: np.ndarray, rear_ink: np.ndarray, support: np.ndarray, scale: float,
) -> np.ndarray | None:
    lab = to_lab(front)
    lightness, a, b = np.moveaxis(lab, -1, 0)
    sigma = 3.6 * scale
    nearby = cv2.GaussianBlur(lab, (0, 0), sigma)
    paper_l, paper_a, paper_b = np.moveaxis(nearby, -1, 0)
    darkness = paper_l - lightness
    warm = np.maximum(np.abs(a - paper_a), np.abs(b - paper_b))

    white = (lightness >= 99.8) & (np.abs(a) < .8) & (np.abs(b) < .8)
    protected = (lightness <= 75) | (b <= -9) | (np.abs(a) > 19) | white
    # The blue/cyan seed finds printed bands even where their fill becomes
    # pale. Protect the band as a connected strip, including light lettering.
    blue = ((b <= -5) & (lightness >= 34) & (lightness <= 98)).astype(np.uint8)
    band = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((3, round(13 * scale)), np.uint8))
    band = cv2.morphologyEx(band, cv2.MORPH_OPEN, np.ones((max(2, round(3 * scale)),
                                                           round(34 * scale)), np.uint8))
    protected |= cv2.dilate(band, np.ones((5, 5), np.uint8)).astype(bool)
    fine_edges = ((darkness > 2.2) & (lightness < 98)).astype(np.uint8)
    for kernel in ((1, round(23 * scale)), (round(18 * scale), 1)):
        rule = cv2.morphologyEx(fine_edges, cv2.MORPH_OPEN, np.ones(kernel, np.uint8))
        protected |= rule.astype(bool)
    protected = cv2.dilate(protected.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    weight = ramp(.26, .49, support) * ramp(4.0, 18.0, rear_ink) * ramp(75, 85, lightness)
    weight *= ramp(.7, 3.0, np.maximum(darkness, warm * .7)) * ~protected
    active = weight >= .065
    if not active.any():
        return None

    # Estimate the local paper from pixels away from the mirrored strokes.
    # A plain blur includes the bleed itself and tends to leave its contrast.
    clean = (1 - ramp(3, 13, rear_ink)) * ramp(79, 94, lightness)
    clean *= ramp(-14, -6, b) * (1 - ramp(12, 21, np.abs(a)))
    clean_mass = cv2.GaussianBlur(clean, (0, 0), sigma)
    clean_mean = cv2.GaussianBlur(lab * clean[:, :, None], (0, 0), sigma)
    broad_sigma = 6.6 * scale
    broad_mass = cv2.GaussianBlur(clean, (0, 0), broad_sigma)[active]
    broad_mean = cv2.GaussianBlur(lab * clean[:, :, None], (0, 0), broad_sigma)[active]
    broad_mean /= np.maximum(broad_mass[:, None], .01)
    near_mass = clean_mass[active]
    near_mean = clean_mean[active] / np.maximum(near_mass[:, None], .01)
    # A wider sample is useful between dense ghost strokes. Its influence
    # is bounded so it cannot replace the tone of a nearby gray panel.
    base = nearby[active]
    wide_weight = ramp(.12, .40, broad_mass) * (1 - ramp(.22, .57, near_mass))
    target = base + wide_weight[:, None] * np.clip(broad_mean - base, (-3, -4, -5), (7, 4, 5))
    near_weight = ramp(.11, .40, near_mass)[:, None]
    target += near_weight * np.clip(near_mean - target, (-3, -5, -6), (13, 5, 6))

    weight = np.minimum(1, weight[active] * 1.14)
    adjustment = lab[active].copy()
    delta = target - adjustment
    adjustment[:, 0] = np.minimum(100, adjustment[:, 0] + np.clip(delta[:, 0] + .9, 0, 19) * weight)
    adjustment[:, 1:] += np.clip(delta[:, 1:], -12, 12) * (.91 * weight[:, None])
    color = cv2.cvtColor(adjustment[:, None, :], cv2.COLOR_Lab2BGR)[:, 0, :]
    output = front.copy()
    output[active] = np.rint(color * 255).astype(np.uint8)
    return output


def sample_guide(field: np.ndarray, area: tuple[int, int, int, int], size: tuple[int, int]) -> np.ndarray:
    left, top, right, bottom = area
    width, height = size
    rows, cols = field.shape
    if max(right - left, bottom - top) >= 32767:
        return cv2.resize(field, size, interpolation=cv2.INTER_LINEAR)[top:bottom, left:right]
    x = (np.arange(left, right, dtype=np.float32) + .5) * (cols / width) - .5
    y = (np.arange(top, bottom, dtype=np.float32) + .5) * (rows / height) - .5
    grid_x, grid_y = np.meshgrid(x, y)
    return cv2.remap(field, grid_x, grid_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def find_showthrough(
    front: np.ndarray, reverse: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, Registration] | None:
    reference = cv2.resize(front, ALIGNMENT_SIZE, interpolation=cv2.INTER_AREA)
    rear = cv2.resize(reverse, ALIGNMENT_SIZE, interpolation=cv2.INTER_AREA)
    rear_signal = reverse_detail(np.ascontiguousarray(rear[:, ::-1]))
    fit = register(reference, rear_signal)
    if fit is None:
        return None
    hint, confidence = aligned_guides(rear_signal, fit)
    evidence, _ = front_evidence(reference)
    ink = ramp(5, 21, hint)
    agreement = cv2.GaussianBlur(ink * ramp(1, 4.5, evidence), (0, 0), 6)
    agreement /= np.maximum(cv2.GaussianBlur(ink, (0, 0), 6), .07)
    confidence *= .81 + .31 * ramp(.035, .24, agreement)
    return hint, confidence, fit


def apply_showthrough(front: np.ndarray, hint: np.ndarray, confidence: np.ndarray) -> np.ndarray | None:
    x, y, w, h = cv2.boundingRect(((hint > 4) & (confidence > .26)).astype(np.uint8))
    if not w or not h:
        return None
    height, width = front.shape[:2]
    sx, sy = width / ALIGNMENT_SIZE[0], height / ALIGNMENT_SIZE[1]
    scale = float(np.clip(sx, .75, 4))
    halo = int(np.ceil(27 * scale)) + 3
    left = max(0, int((x - 2) * sx) - halo)
    right = min(width, int(np.ceil((x + w + 2) * sx)) + halo)
    start = max(0, int((y - 2) * sy))
    end = min(height, int(np.ceil((y + h + 2) * sy)))
    band_height = max(1, 450_000 // (right - left))
    output = None
    for a in range(start, end, band_height):
        b = min(end, a + band_height)
        top, bottom = max(0, a - halo), min(height, b + halo)
        area = left, top, right, bottom
        band = front[top:bottom, left:right]
        rear_band = sample_guide(hint, area, (width, height))
        support = sample_guide(confidence, area, (width, height))
        result = correct_showthrough(band, rear_band, support, scale)
        if result is None:
            continue
        core = result[a-top:b-top]
        if np.array_equal(core, front[a:b, left:right]):
            continue
        if output is None:
            output = front.copy()
        output[a:b, left:right] = core
    return output


def suppress_bleedthrough(
    front: np.ndarray, reverse: np.ndarray, uncorrected: np.ndarray | None = None,
) -> tuple[np.ndarray | None, Registration | None]:
    match = find_showthrough(front if uncorrected is None else uncorrected, reverse)
    if match is None:
        return None, None
    hint, confidence, fit = match
    return apply_showthrough(front, hint, confidence), fit


def main() -> None:
    from engine import Settings, read_and_analyze, read_image

    parser = argparse.ArgumentParser(description="앞뒷면 스캔을 맞춰 뒷장 비침을 줄이는 실험 도구")
    parser.add_argument("front", type=Path, help="보정할 앞면 스캔")
    parser.add_argument("reverse", type=Path, help="같은 종이의 뒷면 스캔")
    parser.add_argument("output", type=Path, help="다른 파일에 저장할 PNG 경로")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".png":
        parser.error("새 PNG 경로를 지정해 주세요.")
    original, result = read_and_analyze(args.front, Settings(20, paper_tone=True))
    front = result.corrected if result.corrected is not None else original
    output, fit = suppress_bleedthrough(front, read_image(args.reverse), original)
    if output is None or fit is None:
        parser.exit(1, "같은 뒷면과 일치하는 비침 패턴을 충분히 확인하지 못했습니다.\n")
    ok, encoded = cv2.imencode(".png", output, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        parser.exit(1, "PNG를 저장할 수 없습니다.\n")
    with args.output.open("xb") as file:
        encoded.tofile(file)
    print(f"일치한 구역 {len(fit.points)}곳, 뒷장 비침 보정본 {args.output}")


if __name__ == "__main__":
    main()
