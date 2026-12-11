"""글자·페이지 복원 (2.4).

vFlat 저장본에 기존 엣지 보정 다음 단계로 적용한다.
  1. 조명 평탄화: 글자를 지운 바탕을 추정해 나눈다. 큰 회색 박스는 따로 찾아 원래 진하기를 되돌린다.
  2. 가장자리 정리: 본문 블록 바깥에서 페이지 끝에 붙은 자국·얇은 띠·옆 장 그림자만 교체한다.
     쪽번호 위치와 무관하게 동작한다.
  3-B. 지역 대비: 바탕은 밝게, 글자는 진하게 (회색 박스 위 글자에 강하다).
  3-H. 혼합: 흰 종이 위 글자는 Real-ESRGAN x2plus로 2배 복원, 회색 바탕 영역만 3-B로 처리해 합친다.
"""
from __future__ import annotations

import os
import sys
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np

RESTORE_VERSION = "2"
RESTORE_MODES = ("off", "b", "hybrid")
MODEL_NAME = "RealESRGAN_x2plus.pth"
MODEL_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
MODEL_BYTES = 67_061_725


def background(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    f = 4
    small = cv2.resize(img, (w // f, h // f), interpolation=cv2.INTER_AREA)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k)          # wipe ink (dark, thin)
    bg = cv2.medianBlur(bg, 21)
    bg = cv2.GaussianBlur(bg, (0, 0), 6)
    return cv2.resize(bg, (w, h), interpolation=cv2.INTER_CUBIC)


def find_panels(img: np.ndarray) -> np.ndarray:
    """Printed tint panels: big, rectangular, clearly darker than paper, crisp edges."""
    h, w = img.shape[:2]
    f = 4
    g = cv2.cvtColor(cv2.resize(img, (w // f, h // f), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))  # drop text
    paper = np.percentile(g, 95)
    m = (g < paper - 14).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = np.zeros_like(m)
    for i in range(1, n):
        x, y, ww, hh, a = st[i]
        if a > g.size * .04 and a / (ww * hh) > .80 and ww > g.shape[1] * .3:
            out[y:y + hh, x:x + ww] = 1                         # use the box itself (tint fills it)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_NEAREST)


def _runs(row, min_len):
    out = []; start = None
    for i, v in enumerate(np.append(row, 0)):
        if v and start is None: start = i
        elif not v and start is not None:
            if i - start >= min_len: out.append((start, i))
            start = None
    return out

def find_light_panels(img):
    """연한 회색 박스: 위(종이→회색)와 아래(회색→종이) 가로 경계선 한 쌍으로 찾는다."""
    h, w = img.shape[:2]; f = 4
    full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(cv2.resize(img, (w // f, h // f), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.int16)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    labf = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.int16)
    g = cv2.cvtColor(cv2.resize(img, (w // f, h // f), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    raw = g.astype(np.float32)
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    sh, sw = g.shape
    up = g[2:] - g[:-2]                     # +: 아래로 갈수록 밝아짐(박스 아래 경계), -: 어두워짐(위 경계)
    lines = []
    for sign in (-1, 1):
        e = (sign * up > 1.2).astype(np.uint8)
        e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((1, 21), np.uint8))
        for y in range(e.shape[0]):
            for x0, x1 in _runs(e[y], int(sw * .22)):
                lines.append((sign, y + 1, x0, x1))
    tops = [l for l in lines if l[0] < 0]; bots = [l for l in lines if l[0] > 0]
    out = np.zeros((sh, sw), np.uint8); boxes = []
    used = set()
    for _, yt, a0, a1 in sorted(tops, key=lambda l: l[1]):
        if any(abs(yt - u) <= 3 for u in used):
            continue
        best = None
        for _, yb, b0, b1 in bots:
            if not (sh * .024 < yb - yt < sh * .3): continue
            ov = min(a1, b1) - max(a0, b0)
            if ov < .6 * min(a1 - a0, b1 - b0): continue
            if abs(a0 - b0) > sw * .03: continue                  # 왼쪽 끝이 맞아야 박스
            if best is None or yb < best[0]: best = (yb, b0, b1)
        if best is None: continue
        yb, b0, b1 = best
        x0, x1 = min(a0, b0), max(a1, b1)
        inner = g[yt + 2:yb - 1, x0:x1]
        above = g[max(0, yt - 6):yt - 1, x0:x1]; below = g[yb + 2:yb + 7, x0:x1]
        if inner.size == 0 or above.size == 0 or below.size == 0: continue
        mi, ref = np.median(inner), min(np.median(above), np.median(below))
        if not (ref - 40 < mi < ref - 1.5) or mi < 195: continue          # 연한 회색 바탕만 (굵은 제목·진한 표 머리 제외)
        if np.percentile(inner, 10) < 150: continue                           # 진한 덩어리(굵은 글자 줄)가 많으면 박스 아님
        # 글자 사이 바탕(밝은 쪽 70%)끼리 비교: 글자만 있는 흰 종이 줄은 여기서 걸러진다
        bg_in = np.percentile(raw[yt + 2:yb - 1, x0:x1], 75)
        bg_out = np.percentile(np.vstack([raw[max(0, yt - 6):yt - 1, x0:x1], raw[yb + 2:yb + 7, x0:x1]]), 75)
        if bg_in > bg_out - 1.5: continue
        if np.median(chroma[yt + 2:yb - 1, x0:x1]) > 4: continue           # 색이 있는 칸(표 색칠)은 제외, 회색 박스만
        prof = cv2.GaussianBlur(np.median(g[yt + 2:yb - 1, x0:x1], axis=0).reshape(1, -1), (0, 0), 1).ravel()
        if len(prof) > 30:
            step = np.abs(prof[10:] - prof[:-10]); n_ = len(step)
            if np.max(step[int(n_ * .15):int(n_ * .85)]) > 11: continue   # 가운데서 바탕이 칸처럼 뚝 바뀌면 표
        # 세로 괘선이 있는 표는 제외
        reg = cv2.GaussianBlur(full[(yt + 2) * f:(yb - 1) * f, x0 * f:x1 * f], (0, 0), 1).astype(np.int16)
        gx = np.abs(reg[:, 2:] - reg[:, :-2])
        vline = (gx > 18).mean(axis=0)
        vline[:12] = 0; vline[-12:] = 0
        if (vline > .7).any(): continue                                   # 세로 괘선(표) 제외
        gy = np.abs(reg[2:] - reg[:-2])
        hline = (gy > 18).mean(axis=1)
        hline[:12] = 0; hline[-12:] = 0
        if (hline > .55).any(): continue                                  # 안쪽 가로 괘선(표 행 구분) 제외
        used.add(yt)
        out[yt:yb + 1, x0:x1 + 1] = 1; boxes.append((x0 * f, yt * f, (x1 + 1) * f, (yb + 1) * f))
    # 같은 박스가 위아래 경계 조각으로 여러 번 잡히면 한 행으로 합친다
    merged = []
    for b in sorted(boxes, key=lambda b: (b[1], b[0])):
        for i, m in enumerate(merged):
            vo = min(m[3], b[3]) - max(m[1], b[1])
            ho = min(m[2], b[2]) - max(m[0], b[0])
            if vo > .5 * min(m[3] - m[1], b[3] - b[1]) and ho > -8 * f:
                merged[i] = (min(m[0], b[0]), min(m[1], b[1]), max(m[2], b[2]), max(m[3], b[3])); break
        else:
            merged.append(b)
    # 오른쪽/왼쪽으로 옅어지는 부분까지 넓힌다: 박스 행의 바탕이 위아래 종이보다 조금이라도 어두운 열
    final = []
    for x0, y0, x1, y1 in merged:
        a, b = y0 // f, y1 // f
        inner = np.percentile(raw[a + 2:b - 1], 75, axis=0)
        outer = np.percentile(np.vstack([raw[max(0, a - 6):max(1, a - 1)], raw[min(sh - 1, b + 2):min(sh, b + 7)]]), 75, axis=0)
        paper_ok = outer > np.percentile(outer, 90) - 3                  # 위아래가 종이인 열만 (페이지 끝 그림자 제외)
        darker = cv2.morphologyEx((((outer - inner) > .8) & paper_ok).astype(np.uint8).reshape(1, -1), cv2.MORPH_CLOSE,
                                  np.ones((1, 15), np.uint8)).ravel()
        lo, hi = x0 // f, min(sw - 1, x1 // f)
        while hi < sw - 3 and darker[hi + 1]: hi += 1
        while lo > 2 and darker[lo - 1]: lo -= 1
        if (hi - lo) < sw * .5:                                   # 본문 폭의 절반 이상인 박스만 (표 칸 조각 제외)
            continue
        # 위아래로도 같은 방식으로 넓힌다(경계 한쪽만 잡힌 경우)
        rows = np.percentile(raw[:, lo:hi + 1], 75, axis=1)
        paper = np.percentile(rows, 90)
        top, bot = a, b
        while top > 1 and rows[top - 1] < paper - 1.5 and rows[top - 1] > 190: top -= 1
        while bot < sh - 2 and rows[bot + 1] < paper - 1.5 and rows[bot + 1] > 190: bot += 1
        X0, Y0, X1, Y1 = lo * f, top * f, (hi + 1) * f, (bot + 1) * f
        L = labf[Y0:Y1, X0:X1, 0]; c = np.hypot(labf[Y0:Y1, X0:X1, 1] - 128, labf[Y0:Y1, X0:X1, 2] - 128)
        if (c[L > 180] > 5).mean() > .045: continue                  # 옅은 색칠 칸이 섞인 표 행 제외
        final.append((X0, Y0, X1, Y1))
    # 이 책의 박스는 같은 본문 폭을 공유한다: 왼쪽 끝이 같으면 오른쪽 끝도 가장 넓은 박스에 맞춘다
    if final:
        right = int(np.median([b[2] for b in final]))
        left = np.median([b[0] for b in final])
        final = [(x0, y0, max(x1, right) if abs(x0 - left) < w * .03 else x1, y1) for x0, y0, x1, y1 in final]
    merged = final
    out = np.zeros((h, w), np.uint8)
    for x0, y0, x1, y1 in merged:
        out[y0:y1, x0:x1] = 1
    return out, merged


def even_panels(img: np.ndarray, boxes) -> np.ndarray:
    """조명 때문에 한쪽만 하얗게 날아간 연한 박스를 박스 전체가 같은 회색이 되도록 바탕만 고른다(글자는 그대로)."""
    if not boxes:
        return img
    out = img.astype(np.int16)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    for x0, y0, x1, y1 in boxes:
        reg = img[y0:y1, x0:x1]
        g = cv2.cvtColor(reg, cv2.COLOR_BGR2GRAY)
        B = cv2.morphologyEx(g, cv2.MORPH_CLOSE, k)
        B = cv2.GaussianBlur(cv2.medianBlur(B, 9), (0, 0), 4).astype(np.int16)
        m = 10
        core = B[m:-m, m:-m] if B.shape[0] > 3 * m and B.shape[1] > 3 * m else B
        tint = int(np.percentile(core, 35))
        out[y0:y1, x0:x1] += (tint - B)[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def flatten(img: np.ndarray, panels: np.ndarray) -> np.ndarray:
    bg = background(img).astype(np.float32)
    paper = np.percentile(bg.reshape(-1, 3), 90, axis=0)
    bg_open = np.maximum(bg, paper * .30)
    bg = np.maximum(bg, paper * .72)                           # only undo shading, never invert big fills
    if panels.any():
        pm0 = cv2.GaussianBlur(panels.astype(np.float32), (0, 0), 8)[..., None]
        bg = bg * (1 - pm0) + bg_open * pm0                     # inside panels: follow the blotches fully
    out = img.astype(np.float32) / bg * 245.0
    if panels.any():
        # inside a tint panel the estimate followed the tint; put the printed tint back, uniform
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        inner = cv2.erode(panels, np.ones((25, 25), np.uint8)) > 0
        outer = (cv2.dilate(panels, np.ones((61, 61), np.uint8)) > 0) & ~(panels > 0) & (g > 120)
        ref = np.median(img[outer], axis=0) if outer.sum() > 500 else paper
        tint = np.median(img[inner & (g > np.percentile(g[inner], 40))], axis=0)
        ratio = np.clip(tint / np.maximum(ref, 1), .5, 1.0)
        pm = cv2.GaussianBlur(panels.astype(np.float32), (0, 0), 1.5)[..., None]
        out = out * (1 - pm) + out * ratio * pm
    return np.clip(out, 0, 255).astype(np.uint8)


def content_box(gray: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Return (artifact mask, content bbox x0,y0,x1,y1)."""
    h, w = gray.shape
    ink = (gray < 175).astype(np.uint8)
    # merge glyphs into words/lines/blocks
    blk = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (31, 17)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(blk, 8)
    bx, by = round(w * .035), round(h * .025)                  # border zone
    keep = np.zeros(n, bool)
    art = np.zeros(n, bool)
    for i in range(1, n):
        x, y, ww, hh, a = st[i]
        if a < 400:
            # small specks: artifact only if inside border zone
            cx, cy = x + ww / 2, y + hh / 2
            if cx < bx or cx > w - bx or cy < by or cy > h - by:
                art[i] = True
            continue
        x1, y1 = x + ww, y + hh
        touches = x <= 2 or y <= 2 or x1 >= w - 2 or y1 >= h - 2
        in_band = (x1 < bx * 1.6) or (x > w - bx * 1.6) or (y1 < by * 1.6) or (y > h - by * 1.6)
        thin_v = ww < w * .03 and hh > ww * 2
        thin_h = hh < h * .02 and ww > hh * 2
        if (touches and (thin_v or thin_h or in_band)) or (in_band and (thin_v or thin_h)):
            art[i] = True
        elif touches and (ww > w * .9 or hh > h * .9):
            art[i] = True                                       # page-long shadow strip
        else:
            keep[i] = True
    if keep.any():
        ys, xs = np.where(keep[lab])
        box = (xs.min(), ys.min(), xs.max(), ys.max())
    else:
        box = (bx, by, w - bx, h - by)
    amask = art[lab].astype(np.uint8)
    return amask, box


def clean_edges(img: np.ndarray, panels: np.ndarray, pad_frac: float = .012):
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    amask, (x0, y0, x1, y1) = content_box(gray)
    pad = round(max(h, w) * pad_frac)
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
    outside = np.ones((h, w), np.uint8)
    outside[y0:y1, x0:x1] = 0
    pan = panels > 0
    dirty = (((gray < 236) & (outside > 0)) | ((amask > 0) & (gray < 236))) & ~pan
    paper_px = (outside > 0) & (gray >= 236) & ~pan
    paper = np.median(img[paper_px], axis=0) if paper_px.sum() > 200 else np.array([250., 250., 250.])
    fill = np.empty((h, w, 3), np.float32)
    fill[:] = paper
    if pan.any():
        inner = cv2.erode(panels, np.ones((31, 31), np.uint8)) > 0
        tint = np.median(img[inner], axis=0) if inner.any() else np.median(img[pan], axis=0)
        fill[pan] = tint
        # vFlat finger-erase holes (too white) and finger remnants (too dark / skin hue)
        # on a panel near the page border: repaint with the panel tint
        bx = round(w * .06)
        border = np.zeros((h, w), bool); border[:, :bx] = True; border[:, -bx:] = True
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.int16)
        tl = cv2.cvtColor(tint.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2LAB)[0, 0].astype(np.int16)
        off = ((lab[..., 0] - tl[0]) > 16) | ((tl[0] - lab[..., 0]) > 30) | (np.hypot(lab[..., 1] - tl[1], lab[..., 2] - tl[2]) > 14)
        off &= pan & border
        off = cv2.morphologyEx(off.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lb, st, _ = cv2.connectedComponentsWithStats(off, 8)
        for i in range(1, n):                                   # only blobs touching the page edge
            x, y, ww, hh, a = st[i]
            px0 = np.where(pan.any(axis=0))[0]
            if a > 150 and (x <= px0[0] + 6 or x + ww >= px0[-1] - 6):
                dirty |= lb == i
    dirty = cv2.dilate(dirty.astype(np.uint8), np.ones((5, 5), np.uint8))
    pdirty = (dirty > 0) & pan
    if pdirty.any():
        # on a panel, rebuild from surrounding panel pixels (downscaled inpaint, then upsample)
        f = 4
        sm = cv2.resize(img, (w // f, h // f), interpolation=cv2.INTER_AREA)
        mk = cv2.resize(cv2.dilate(pdirty.astype(np.uint8), np.ones((9, 9), np.uint8)), (w // f, h // f),
                        interpolation=cv2.INTER_NEAREST)
        ip = cv2.inpaint(sm, mk, 9, cv2.INPAINT_TELEA)
        ip = cv2.GaussianBlur(ip, (0, 0), 2)
        ip = cv2.resize(ip, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        fill[pdirty] = ip[pdirty]
    rng = np.random.default_rng(0)
    grain = cv2.GaussianBlur(rng.normal(0, 1.6, (h, w)).astype(np.float32), (0, 0), .7)
    fill = np.clip(fill + grain[..., None], 0, 255)
    alpha = cv2.GaussianBlur(dirty.astype(np.float32), (0, 0), 2.0)[..., None]
    out = img.astype(np.float32) * (1 - alpha) + fill * alpha
    return out.astype(np.uint8), dirty


def local_ink(img: np.ndarray, lift: float = .55, scale: int = 1, return_fill: bool = False, denoise: bool = True,
              panels: np.ndarray | None = None):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    if denoise:
        L = cv2.fastNlMeansDenoising(lab[..., 0], None, h=9, templateWindowSize=7, searchWindowSize=15).astype(np.float32)
    else:                                                       # Real-ESRGAN 출력은 이미 깨끗하다: 2배 크기 NLM(느림) 생략
        L = cv2.bilateralFilter(lab[..., 0], 5, 12, 3).astype(np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17 * scale, 17 * scale))
    B = cv2.morphologyEx(L, cv2.MORPH_CLOSE, k)               # 글자 지운 지역 바탕
    B = cv2.GaussianBlur(cv2.medianBlur(B.astype(np.uint8), 7 if scale == 1 else 13).astype(np.float32), (0, 0), 3 * scale)
    B = np.maximum(B, L)
    d = B - L                                                  # 바탕 대비 글자 진하기
    d = np.maximum(0, d - 7) * (d / (d + 3))                   # 바탕 잡티(작은 d) 제거
    fill = np.clip((242 - B) / 90, 0, 1)                       # 0 = 흰 종이, 1 = 회색 박스
    # 진한 색 띠(파란 표 머리 등, 흰 글자)는 손대지 않는다: 넓게 어두운 바탕 + 색
    solid = (cv2.morphologyEx(lab[..., 0], cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (15 * scale, 9 * scale))) < 175)
    chroma0 = np.hypot(lab[..., 1].astype(np.float32) - 128, lab[..., 2].astype(np.float32) - 128)
    solid |= cv2.morphologyEx((chroma0 > 12).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9 * scale, 9 * scale), np.uint8)) > 0
    solid = cv2.dilate(solid.astype(np.uint8), np.ones((5 * scale, 5 * scale), np.uint8))
    fill = np.where(solid > 0, 0, fill)
    Bn = B + (255 - B) * lift * fill                           # 박스 색을 밝게(사라지진 않게)
    Bn = np.where(B > 236, 254, Bn)                            # 흰 종이 = 순백
    gain = 1.3 + 1.1 * fill                                   # 박스 위 글자는 더 강하게
    if panels is not None and panels.any():
        # 찾아낸 박스 안: 종이로 날려 보내지 않고 박스 색을 고르게 유지(밝기만 lift 비율로 올림)
        pm = cv2.GaussianBlur(cv2.resize(panels, (L.shape[1], L.shape[0]), interpolation=cv2.INTER_NEAREST)
                              .astype(np.float32), (0, 0), 2 * scale)
        Bp = np.minimum(B + (255 - B) * lift * .6, 250)
        Bn = Bn * (1 - pm) + Bp * pm
        gain = gain * (1 - pm) + np.maximum(gain, 1.75) * pm
    out = np.clip(Bn - d * gain, 0, 255)
    # 획 경계만 약하게 선명화
    blur = cv2.GaussianBlur(out, (0, 0), 1.0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0); gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1)
    edge = np.clip((np.hypot(gx, gy) - 40) / 120, 0, 1)
    out = np.clip(out + .5 * (out - blur) * edge, 0, 255)
    orig_L = lab[..., 0].astype(np.float32)
    keep = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), 1.5 * scale)
    lab[..., 0] = (out * (1 - keep) + orig_L * keep).astype(np.uint8)
    # 색 잡티: 무채색에 가까운 곳(회색 박스·종이)만 색을 걷어내고, 실제 색(파란 띠·색 글자)은 그대로
    for c in (1, 2):
        lab[..., c] = cv2.medianBlur(lab[..., c], 5)
    a = lab[..., 1].astype(np.float32) - 128; b = lab[..., 2].astype(np.float32) - 128
    weak = np.clip((np.hypot(a, b) - 4) / 6, 0, 1)            # 채도 4 이하 → 0, 10 이상 → 원래대로
    lab[..., 1] = (128 + a * weak).astype(np.uint8); lab[..., 2] = (128 + b * weak).astype(np.uint8)
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return (out, fill) if return_fill else out



def _paper_lut() -> np.ndarray:
    return np.clip(np.interp(np.arange(256), [0, 225, 240, 255], [0, 225, 254, 255]), 0, 255).astype(np.uint8)


def box_mask(fill: np.ndarray, scale: int) -> np.ndarray:
    """넓게 퍼진 회색 바탕(박스)만. 글자 하나 크기의 얼룩은 뺀다."""
    m = (fill > .25).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((13 * scale, 13 * scale), np.uint8))
    return cv2.dilate(m, np.ones((5 * scale, 5 * scale), np.uint8))


# ---- Real-ESRGAN 모델 관리 (스레드 사이에서 모델 하나를 공유) ----
_lock = threading.Lock()
_model = None


def model_dir() -> Path:
    base = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
    return base / "models"


def ensure_model() -> Path:
    path = model_dir() / MODEL_NAME
    if path.is_file() and path.stat().st_size == MODEL_BYTES:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp)
        if tmp.stat().st_size != MODEL_BYTES:
            raise RuntimeError("Real-ESRGAN 모델 크기가 맞지 않습니다.")
        os.replace(tmp, path)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Real-ESRGAN 모델을 받지 못했습니다: {exc}. "
                           f"{MODEL_URL} 파일을 {path.parent} 폴더에 넣어 주세요.") from exc
    return path


def device_name() -> str:
    try:
        import torch
    except ImportError:
        return "PyTorch 없음"
    if torch.cuda.is_available():
        return "GPU · " + torch.cuda.get_device_name(0)
    return "CPU"


def _load():
    global _model
    if _model is None:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch가 설치되지 않아 Real-ESRGAN을 쓸 수 없습니다.") from exc
        from esrgan import load
        cuda = torch.cuda.is_available()
        net = load(str(ensure_model()), 2)
        if cuda:
            net = net.half().cuda()
        else:
            torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
        _model = (net, "cuda" if cuda else "cpu", cuda)
    return _model


def super_resolve(image: np.ndarray) -> np.ndarray:
    from esrgan import upscale
    with _lock:                                                 # GPU 하나를 여러 작업 스레드가 번갈아 쓴다
        net, device, half = _load()
        return upscale(net, image, tile=512 if device == "cuda" else 256, device=device, half=half)


def restore(image: np.ndarray, mode: str, box_lift: float = .55, keep_2x: bool = True) -> tuple[np.ndarray, str]:
    """반환: (복원된 이미지, 실제 적용 방식 'b' | 'hybrid' | 'b_fallback:<이유>')"""
    if mode not in ("b", "hybrid"):
        raise ValueError(mode)
    panels = find_panels(image)
    light, boxes = find_light_panels(image)
    panels = np.maximum(panels, light)
    base = flatten(even_panels(image, boxes), panels)
    base, _ = clean_edges(base, panels)
    if mode == "hybrid":
        try:
            sr = super_resolve(base)
        except (RuntimeError, ImportError, OSError) as exc:              # PyTorch 없음·모델 없음 → B로 대신
            reason = "PyTorch가 설치되지 않음" if isinstance(exc, ImportError) else str(exc)
            return local_ink(base, box_lift, panels=panels), "b_fallback:" + reason
        boxed, fill = local_ink(sr, box_lift, scale=2, return_fill=True, denoise=False, panels=panels)
        known = cv2.resize(panels, (sr.shape[1], sr.shape[0]), interpolation=cv2.INTER_NEAREST)
        a = cv2.GaussianBlur(np.maximum(box_mask(fill, 2), known).astype(np.float32), (0, 0), 4)[..., None]
        white = cv2.LUT(sr, _paper_lut())
        out = (white.astype(np.float32) * (1 - a) + boxed.astype(np.float32) * a).astype(np.uint8)
        if not keep_2x:
            out = cv2.resize(out, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)
        return out, "hybrid"
    return local_ink(base, box_lift, panels=panels), "b"
