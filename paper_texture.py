from __future__ import annotations

import cv2
import numpy as np


def nearby_paper_texture(
    source: np.ndarray, paper: np.ndarray, eligible: np.ndarray, replace: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Transfer small patches of actual paper grain from the same margin."""
    h, w = replace.shape
    field = np.zeros((h, w, 3), np.float32)
    if min(h, w) < 13 or not replace.any():
        return field, 0
    pixels = source.astype(np.float32)
    background = cv2.GaussianBlur(pixels, (0, 0), 4.2)
    grain = pixels - background
    difference = background - paper
    exclusion = cv2.dilate(replace.astype(np.uint8), np.ones((7, 7), np.uint8))
    usable = eligible & (exclusion == 0)
    usable &= (np.abs(cv2.cvtColor(difference, cv2.COLOR_BGR2GRAY)) <= 31)
    usable &= (np.ptp(difference, axis=2) <= 23)
    usable &= (np.max(np.abs(grain), axis=2) <= 21)
    lightness = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    dx = cv2.Sobel(lightness, cv2.CV_32F, 1, 0, scale=.125)
    dy = cv2.Sobel(lightness, cv2.CV_32F, 0, 1, scale=.125)
    usable &= np.maximum(np.abs(dx), np.abs(dy)) < 2.5
    # A complete donor patch must fit inside clean paper, including the
    # filter footprint just outside that patch.
    size, step = 13, 7
    centers = cv2.erode(usable.astype(np.uint8), np.ones((size+4, size+4), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0)
    ys, xs = np.nonzero(centers[::3, ::3])
    if not ys.size:
        return field, 0
    ys *= 3
    xs *= 3
    colors = background[ys, xs]
    r = size//2
    weight = np.ones(size, np.float32)
    phase = np.arange(1, size-step+1)/(size-step+1)
    weight[:size-step] = .5-.5*np.cos(np.pi*phase)
    weight[-(size-step):] = weight[:size-step][::-1]
    window = weight[:, None]*weight[None, :]
    weights = np.zeros((h, w), np.float32)
    rng = np.random.default_rng(h*653+w*193+int(source[h//2, w//2].sum()))
    left, top, width, height = cv2.boundingRect(replace.astype(np.uint8))
    for y in range(top//step*step, top+height, step):
        bottom = min(y+size, h)
        middle = min(y+r, h-1)
        low, high = ys.searchsorted((max(0, middle-120), middle+121))
        if low == high:
            continue
        vertical = (ys[low:high]-middle).astype(np.float32)
        delta = colors[low:high] - paper[middle, 0]
        score = np.abs(delta).mean(axis=1) + .055*np.abs(vertical)
        offset = int(rng.integers(step))
        first = (left-offset)//step*step+offset
        for column in range(first, left+width, step):
            x = max(0, column)
            end = min(x+size, w)
            patch = np.s_[y:bottom, x:end]
            if not replace[patch].any():
                continue
            columns = xs[low:high]
            cost = score + .013*np.abs(columns-x-r)
            matches = np.flatnonzero(cost < cost.min()+3.8)
            best = low+int(rng.choice(matches))
            donor_y, donor_x = ys[best], xs[best]
            sample = grain[donor_y-r:donor_y-r+size, donor_x-r:donor_x-r+size]
            sample = sample[:bottom-y, :end-x]-sample.mean(axis=(0, 1))
            blend = window[:bottom-y, :end-x]
            field[patch] += sample*blend[:, :, None]
            weights[patch] += blend*blend

    hit = weights > 0
    # Overlap independent samples without losing grain contrast at their seams.
    field[hit] /= np.sqrt(weights[hit, None])
    return np.clip(field, -15, 15), np.count_nonzero(hit & replace)/np.count_nonzero(replace)
