from __future__ import annotations

import cv2
import numpy as np


def to_lab(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)


def ramp(start: float, end: float, values: np.ndarray) -> np.ndarray:
    fraction = np.clip((values - start) / (end - start), 0, 1)
    return fraction * fraction * (3 - 2 * fraction)


def tile_counts(mask: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    integral = cv2.integral(mask.astype(np.uint8), sdepth=cv2.CV_32S)
    return np.diff(np.diff(integral[np.ix_(rows, columns)], axis=0), axis=1)


def lightness_thresholds(lightness: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    heights, widths = np.diff(rows), np.diff(columns)
    thresholds = np.empty((len(heights), len(widths)), dtype=np.float32)
    # The linear percentile lies between two ranked samples. For a >= test
    # on the same raster, the upper of those two samples is equivalent.
    for height in np.unique(heights):
        row_ids = np.flatnonzero(heights == height)
        ys = rows[row_ids, None] + np.arange(height)
        for width in np.unique(widths):
            column_ids = np.flatnonzero(widths == width)
            xs = columns[column_ids, None] + np.arange(width)
            count = height * width
            rank = (65 * (count - 1) + 99) // 100
            tiles = lightness[ys[:, None, :, None], xs[None, :, None, :]].reshape(-1, count)
            tiles.partition(rank, axis=1)
            thresholds[np.ix_(row_ids, column_ids)] = tiles[:, rank].reshape(len(row_ids), len(column_ids))
    return np.maximum(thresholds, 69)


def paper_grid(image: np.ndarray, neutral_gray: bool = False) -> np.ndarray | None:
    height, width = image.shape[:2]
    max_samples = 280_000 if neutral_gray else 1_200_000
    step = max(2, int(np.ceil(np.sqrt(height * width / max_samples))))
    sample = to_lab(image[::step, ::step])
    row_count = max(2, min(48, round(height / 66)))
    col_count = max(2, min(40, round(width / 66)))
    rows = np.linspace(0, sample.shape[0], row_count + 1, dtype=int)
    columns = np.linspace(0, sample.shape[1], col_count + 1, dtype=int)
    sizes = np.diff(rows)[:, None] * np.diff(columns)[None, :]
    minimum = np.clip(sizes // 5, 4, 15)
    lightness, a, b = np.moveaxis(sample, -1, 0)
    cast = (b >= 2.5) if not neutral_gray else ((a <= -2.8) | (b <= -3) | (b >= 3))
    tinted = (lightness >= 69) & cast & (np.abs(a) < 18)
    if not tinted.any():
        return None
    thresholds = lightness_thresholds(lightness, rows, columns)
    floor = np.repeat(np.repeat(thresholds, np.diff(rows), axis=0), np.diff(columns), axis=1)
    eligible = (lightness >= floor) & (b >= (-21 if neutral_gray else -7)) & (np.abs(a) < 18)
    counts = tile_counts(eligible, rows, columns)
    tinted_counts = tile_counts(eligible & tinted, rows, columns)
    if not np.any((counts >= minimum) & (tinted_counts >= (counts + 1) // 2)):
        return None

    grid = np.full((row_count, col_count, 3), np.nan, dtype=np.float32)
    for row, (top, bottom) in enumerate(zip(rows, rows[1:])):
        for column, (left, right) in enumerate(zip(columns, columns[1:])):
            if counts[row, column] >= minimum[row, column]:
                paper = sample[top:bottom, left:right][eligible[top:bottom, left:right]]
                grid[row, column] = np.median(paper, axis=0)

    missing = np.isnan(grid[:, :, 0])
    if missing.mean() > .60 or (not neutral_gray and np.nanmax(grid[:, :, 2]) < 2.5):
        return None
    if missing.any():
        mask = missing.astype(np.uint8)
        for channel in range(3):
            values = np.nan_to_num(grid[:, :, channel])
            grid[:, :, channel] = cv2.inpaint(values, mask, 3, cv2.INPAINT_NS)
    smooth = cv2.GaussianBlur(cv2.medianBlur(grid, 3), (0, 0), .85)
    if neutral_gray:
        if (np.maximum.reduce((-smooth[:, :, 1], -smooth[:, :, 2], smooth[:, :, 2])) >= 2.5).any():
            return smooth
        return None
    return smooth if smooth[:, :, 2].max() >= 2.5 else None


def correct_band(image: np.ndarray, estimate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lightness, a, b = np.moveaxis(to_lab(image), -1, 0)
    paper_l, paper_a, paper_b = np.moveaxis(estimate, -1, 0)
    # Brightness, local chroma, and the strength of the warm background
    # together keep ink, saturated colors and neutral paper out of the mask.
    weight = .94 * ramp(1, 5, paper_b) * ramp(46, 74, lightness)
    weight *= ramp(-46, -13, lightness - paper_l) * ramp(.9, 4, b)
    weight *= (1 - ramp(13, 29, b - paper_b)) * (1 - ramp(7, 19, np.abs(a - paper_a)))

    local_cast = np.maximum(0, paper_b - 1)
    excess = np.maximum(0, b - 1)
    variation = .35 * np.clip(excess - local_cast, 0, 15)
    correction = np.minimum(local_cast + variation, excess)
    delta_b = correction * weight
    active = delta_b >= .22
    if not active.any():
        return image, active

    ratio = np.minimum(correction, local_cast) / np.maximum(local_cast, 1)
    delta_a = np.clip(-paper_a, -4, 4) * ratio * weight
    delta_l = np.minimum(correction * .28, 5.2) * weight * ramp(0, 3, 100 - lightness)
    lab = np.stack((np.minimum(lightness + delta_l, 100), a + delta_a, b - delta_b), axis=2)
    converted = np.rint(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR) * 255).astype(np.uint8)
    active &= np.any(converted != image, axis=2)
    return converted, active


def neutralize_gray(image: np.ndarray, estimate: np.ndarray, strength: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lightness, a, b = np.moveaxis(to_lab(image), -1, 0)
    paper_l, paper_a, paper_b = np.moveaxis(estimate, -1, 0)
    weight = strength * ramp(65, 82, lightness) * ramp(-21, -8, lightness-paper_l)
    # Color and small print stay protected even when their panel shares the tint.
    weight *= (1-ramp(3, 10, a)) * (1-ramp(5, 14, np.abs(a-paper_a)))
    weight *= (1-ramp(4, 13, np.abs(b-paper_b)))
    green = np.minimum(np.maximum(-a-0.8, 0), np.maximum(-paper_a-1.0, 0))
    blue = np.minimum(np.maximum(-b-0.8, 0), np.maximum(-paper_b-1.0, 0))
    yellow = np.minimum(np.maximum(b-1.1, 0), np.maximum(paper_b-1.4, 0))
    a_delta = .82 * green * weight * ramp(1.6, 4.3, -paper_a)
    b_delta = .82 * (blue-yellow) * weight * ramp(1.8, 4.6, np.abs(paper_b))
    active = (np.abs(a_delta)+np.abs(b_delta)) >= .23
    if not active.any():
        return image, active
    lab = np.stack((lightness, a+a_delta, b+b_delta), axis=2)
    converted = np.rint(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)*255).astype(np.uint8)
    active &= np.any(converted != image, axis=2)
    return converted, active


def repair_paper_tone(
    original: np.ndarray, edge_output: np.ndarray | None, *,
    neutral_gray: bool = False, side_bands: tuple[int, int] = (0, 0),
) -> tuple[np.ndarray | None, int, int]:
    """Return the output, the tone edits, and the change to the total edit count."""
    image = original if edge_output is None else edge_output
    grid = paper_grid(image, neutral_gray)
    if grid is None:
        return edge_output, 0, 0

    height, width = image.shape[:2]
    grid_height = grid.shape[0]
    grid = cv2.resize(grid, (width, grid_height), interpolation=cv2.INTER_LINEAR)
    row_position = (np.arange(height, dtype=np.float32) + .5) * (grid_height / height) - .5
    np.clip(row_position, 0, grid_height - 1, out=row_position)
    lower = row_position.astype(np.intp)
    upper = np.minimum(lower + 1, grid_height - 1)
    fraction = (row_position - lower.astype(np.float32))[:, None, None]
    output = edge_output
    tone_changed = total_delta = 0
    if neutral_gray:
        x = np.arange(width, dtype=np.float32)
        feather = max(8, round(width*.027))
        strength = np.ones(width, np.float32)
        left, right = side_bands
        if left:
            strength *= ramp(left, left+feather, x)
        if right:
            strength *= ramp(right, right+feather, width-1-x)
        cast = np.maximum(np.abs(grid[:, :, 2]), -grid[:, :, 1])
    else:
        cast = grid[:, :, 2]
    # Use bounded bands so a parallel batch never needs full-resolution Lab
    # arrays for all of its pages. The sampled grid spans the whole image.
    band_height = max(1, 250_000 // width)
    for top in range(0, height, band_height):
        end = min(top + band_height, height)
        start_row, stop_row = lower[top], upper[end - 1] + 1
        columns = np.flatnonzero(cast[start_row:stop_row].max(axis=0) > (1.6 if neutral_gray else 1))
        if not len(columns):
            continue
        x0, x1 = columns[0], columns[-1] + 1
        rows = slice(top, end)
        left = grid[lower[rows], x0:x1]
        right = grid[upper[rows], x0:x1]
        estimate = left + (right - left) * fraction[rows]
        area = np.s_[top:end, x0:x1]
        source = image[area]
        if neutral_gray:
            converted, modified = neutralize_gray(source, estimate, strength[x0:x1])
        else:
            converted, modified = correct_band(source, estimate)
        count = int(np.count_nonzero(modified))
        if not count:
            continue
        tone_changed += count
        if edge_output is None:
            total_delta += count
        else:
            raw = original[area][modified]
            before = np.count_nonzero(np.any(source[modified] != raw, axis=1))
            after = np.count_nonzero(np.any(converted[modified] != raw, axis=1))
            total_delta += int(after - before)
        if output is None:
            output = original.copy()
        output[area][modified] = converted[modified]
    return output, tone_changed, total_delta
