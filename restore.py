"""글자·페이지 복원 (2.4).

2.3의 엣지 보정 결과 위에 "필요한 곳만" 손댄다. 본문 글자와 종이톤은 2.3 그대로 둔다.
  1. 회색 박스 고르게: 조명 때문에 한쪽이 날아가거나 얼룩진 회색 박스(연한 해설 박스·진한 설명 박스)를
     찾아 바탕만 한 가지 색으로 맞춘다. 글자는 바탕과의 차이를 그대로 유지한다.
  2. 제본부 띠 정리: 페이지 바깥쪽에 찍힌 책 가운데(옆 페이지·제본 그림자) 띠를 찾아
     페이지 끝을 종이색으로 마감한다. 접힌 선(가는 세로 골) 너머로 옆 페이지가 찍힌 띠도 지운다.
  2-1. 가장자리 홈 메우기: vFlat이 손가락 자리를 흰 배경으로 지우면서 페이지 가장자리가 파먹힌 곳을
     곧은 가장자리 선까지 위아래 종이색·결로 메운다.
  2-1. 종이 평탄화: 종이 바탕 밝기를 종이 픽셀에서만 추정해 고르게 만든다(제본부·책 가운데 그림자,
     조명 얼룩, 탁한 바탕, 반쯤만 하얗게 된 여백 경계 제거). 인쇄된 회색 박스·색 띠는 보존하고,
     인쇄된 회색 세로 칸은 칸 고유색으로 고르게, 회색 칸 안에 하얗게 뚫린 자리는 칸 색으로 메운다.
     이어서 좌우 맨 끝에 보이는 페이지 바깥(책 가운데 접힘·옆 페이지 조각)을 경계 안쪽 종이색으로 채운다.
  2-2. 맨 끝 엣지 이물질: 좌우 맨 끝 몇 px의 검은 선(재단면 그림자·책 옆면 줄)과, 가장자리에 붙은
     작은 검은 점·먼지·손가락 지운 자리의 갈색 찌꺼기를 주변 색으로 메운다. 인쇄 빨강·안쪽까지 이어진
     인쇄물·아직 남은 손가락 통째는 건드리지 않는다.
  2-3. 글자 선명: 주변 바탕보다 확실히 어두운 글자·선만 진하기를 키우고 획 가장자리를 살짝 세운다.
     옅은 양면 비침·종이 결은 건드리지 않는다.
  3. 고화질(hybrid)일 때만 1·2를 거친 페이지를 Real-ESRGAN x2plus로 2배 복원한다.
"""
from __future__ import annotations

import os
import sys
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np

RESTORE_VERSION = "7"
RESTORE_MODES = ("off", "b", "hybrid")
MODEL_NAME = "RealESRGAN_x2plus.pth"
MODEL_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
MODEL_BYTES = 67_061_725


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


def panel_boxes(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    n, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, _ in st[1:]]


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


def even_panels(img: np.ndarray, boxes, lift: float = 0.0) -> np.ndarray:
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
        tint = int(round(tint + (250 - tint) * lift)) if tint < 250 else tint     # 박스 밝기 설정
        out[y0:y1, x0:x1] += (tint - B)[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def find_gutter(img, max_frac=.13, band=24):
    """페이지 좌우 끝에 찍힌 제본부·옆 페이지 띠의 경계를 행마다 찾는다.
    반환: {side: boundary_x 배열(행별, 바깥 끝에서 안쪽으로 잰 폭)}"""
    h, w = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = 2
    s = cv2.resize(g, (w // f, h // f), interpolation=cv2.INTER_AREA)
    s = cv2.morphologyEx(s, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))  # 글자 지우기
    sh, sw = s.shape
    core = s[sh // 6:-sh // 6, sw // 4:-sw // 4]
    paper = float(np.percentile(core, 90))
    out = {}
    B = int(sw * max_frac)
    nb = sh // (band // f)
    for side in ("left", "right"):
        strip = s[:, :B] if side == "left" else s[:, ::-1][:, :B]
        bright = (strip >= paper - 14).astype(np.float32)
        bounds = np.full(nb, np.nan)
        dark_out = np.zeros(nb)
        for i in range(nb):
            r0, r1 = i * band // f, min(sh, (i + 1) * band // f)
            frac = bright[r0:r1].mean(axis=0)
            run = np.convolve(frac > .85, np.ones(10), "valid") >= 10      # 안쪽으로 10px(=20px) 이상 계속 종이
            idx = np.argmax(run) if run.any() else -1
            if idx >= 0:
                bounds[i] = idx
                dark_out[i] = paper - strip[r0:r1, :idx].mean() if idx > 0 else 0
        valid = ~np.isnan(bounds)
        if valid.mean() < .6:
            continue
        # 넓게 중앙값 → 배지·띠처럼 잠깐 안쪽으로 튀어나온 것은 무시
        b = bounds.copy(); b[~valid] = np.interp(np.flatnonzero(~valid), np.flatnonzero(valid), bounds[valid])
        k = 9
        pad = np.pad(b, k // 2, mode="edge")
        b = np.array([np.median(pad[i:i + k]) for i in range(nb)])
        # 실제로 바깥이 어두운(종이가 아닌) 띠가 있을 때만
        if np.median(b) < 3 or np.median(dark_out[valid]) < 8:
            continue
        rows = np.interp(np.arange(h), (np.arange(nb) + .5) * band, b * f)
        out[side] = np.round(rows).astype(int)
    return out, paper

def clean_gutter(img):
    found, _ = find_gutter(img)
    if not found:
        return img, {}
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    rng = np.random.default_rng(1)
    grain = cv2.GaussianBlur(rng.normal(0, 1.4, (h, w)).astype(np.float32), (0, 0), .7)[..., None]
    for side, bnd in found.items():
        bnd = np.clip(bnd + 3, 0, w // 6)                                  # 경계선(페이지 끝 선) 자체도 덮는다
        xs = np.arange(w)[None, :]
        dist = (xs - bnd[:, None]) if side == "left" else ((w - 1 - xs) - bnd[:, None])
        alpha = np.clip(1 - (dist + 4) / 8, 0, 1)                          # 바깥=1, 경계 안쪽 4px까지 부드럽게
        # 채울 색: 경계 바로 안쪽 종이색(행 방향으로 부드럽게)
        cols = []
        for y in range(0, h, 16):
            x0 = bnd[y] + 6
            seg = img[y:y + 16, x0:x0 + 30] if side == "left" else img[y:y + 16, w - x0 - 30:w - x0]
            seg = seg.reshape(-1, 3)
            light = seg[seg.sum(1) >= np.percentile(seg.sum(1), 60)] if len(seg) else seg
            cols.append(np.median(light, axis=0) if len(light) else np.array([250, 250, 250]))
        cols = np.array(cols, np.float32)
        cols = cv2.GaussianBlur(cols.reshape(-1, 1, 3), (1, 0), sigmaX=0, sigmaY=4).reshape(-1, 3) if len(cols) > 3 else cols
        fill = np.repeat(cols, 16, axis=0)[:h][:, None, :] + grain
        out = out * (1 - alpha[..., None]) + fill * alpha[..., None]
    return np.clip(out, 0, 255).astype(np.uint8), {k: int(np.median(v)) for k, v in found.items()}


# ---- 페이지 가장자리 마감 (4): 책 가운데 접힌 선 너머 옆 페이지, vFlat 흰 배경이 파먹은 홈 ----
def find_creases(img, seg=160, frac=.03, band=16):
    """책 가운데 접힌 선(가는 세로 골) 바깥으로 옆 페이지가 찍힌 띠를 찾는다.
    페이지 높이 대부분에서 바깥 3% 안쪽, 같은 자리(±8px)에 또렷한 골이 이어질 때만 인정한다.
    반환 {side: 행별 '바깥 끝 ~ 골 안쪽 끝' 폭}"""
    h, w = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lim = max(12, int(w * frac))
    X = lim + 40
    out = {}
    for side in ("left", "right"):
        strip = np.ascontiguousarray(g[:, :X] if side == "left" else g[:, ::-1][:, :X]).astype(np.float32)
        def valley(prof, lo, hi, need):
            prof = np.convolve(prof, np.ones(3) / 3, "same")
            best = None
            for x in range(max(3, lo), min(hi, lim)):
                if prof[x] > prof[max(0, x - 2):x + 3].min():
                    continue
                outer = prof[max(0, x - 14):x].max(); inner = prof[x + 1:x + 30].max()
                d = min(outer, inner) - prof[x]
                if outer - prof[x] >= need[0] and inner - prof[x] >= need[1] and (best is None or d > best[1]):
                    best = (x, d)
            return best
        centers, pos = [], []
        for y in range(0, h - seg // 2, seg):
            v = valley(np.median(strip[y:y + seg], axis=0), 0, lim, (8, 5))
            centers.append(y + min(seg, h - y) / 2)
            pos.append(v[0] if v and v[1] >= 11 else np.nan)
        pos = np.array(pos); centers = np.array(centers)
        ok = ~np.isnan(pos)
        if ok.mean() < .6:
            continue
        med = np.nanmedian(pos)
        ok &= np.abs(pos - med) <= 8
        if ok.mean() < .6:
            continue
        guide = np.interp(np.arange(h), centers[ok], pos[ok])
        # 16행마다 안내선 ±6px 안에서 골을 다시 찾아 휘어짐을 따라간다
        rows = []
        for y in range(0, h, band):
            gx = int(round(guide[min(h - 1, y + band // 2)]))
            v = valley(np.median(strip[y:y + band], axis=0), gx - 6, gx + 7, (6, 3))
            rows.append(v[0] if v else gx)
        rows = np.array(rows, np.float32)
        rows = np.array([np.median(rows[max(0, i - 2):i + 3]) for i in range(len(rows))])
        line = np.interp(np.arange(h), np.arange(len(rows)) * band + band / 2, rows)
        # 골 안쪽 끝: 골에서 안쪽으로 종이 밝기로 돌아오는 곳까지(최대 8px)
        width = np.zeros(h)
        for y in range(0, h, band):
            prof = np.median(strip[y:y + band], axis=0)
            x = int(round(line[min(h - 1, y)])); base = prof[x + 8:x + 30].max()
            k = 0
            while k < 8 and prof[min(X - 1, x + k + 1)] < base - 6:
                k += 1
            width[y:y + band] = k
        out[side] = np.round(line + cv2.blur(width.reshape(-1, 1), (1, 49)).ravel() + 2).astype(int)
    return out

def fill_creases(img, seed=5):
    found = find_creases(img)
    if not found:
        return img, {}
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    rng = np.random.default_rng(seed)
    for side, bnd in found.items():
        work = out[:, ::-1] if side == "right" else out
        src = img if side == "left" else img[:, ::-1]
        idx = np.clip(bnd[:, None] + 6 + np.arange(24)[None, :], 0, w - 1)
        seg = np.take_along_axis(src, idx[..., None], axis=1).astype(np.float32)   # 행마다 골 안쪽 24px
        lum = seg.sum(2)
        cut = np.percentile(lum, 50, axis=1, keepdims=True)
        seg = np.where((lum >= cut)[..., None], seg, np.nan)                      # 밝은 쪽 절반(글자 제외)
        cols = np.nanmedian(seg, axis=1)
        cols = cv2.GaussianBlur(cols.reshape(-1, 1, 3), (1, 0), sigmaX=0, sigmaY=1.5).reshape(-1, 3)
        fill = cols[:, None, :]
        X = int(bnd.max()) + 6
        patch = work[:, :X]
        ref = work[:, X:X + 40]
        noise = float(np.clip(np.std(ref - cv2.GaussianBlur(ref, (0, 0), 2.5)), .6, 3.0))
        grain = cv2.GaussianBlur(rng.normal(0, noise * 1.2, (h, X)).astype(np.float32), (0, 0), .8)[..., None]
        xs = np.arange(X)[None, :]
        alpha = np.clip((bnd[:, None] + 3 - xs) / 4, 0, 1)                   # 골까지 덮고 안쪽 3px 부드럽게
        work[:, :X] = patch * (1 - alpha[..., None]) + (fill + grain) * alpha[..., None]
        out = work[:, ::-1] if side == "right" else work
    return np.clip(out, 0, 255).astype(np.uint8), {k: int(np.median(v)) for k, v in found.items()}


def _flag_runs(flags, gap=4):
    runs = []; start = None; last = None
    for i, f in enumerate(flags):
        if f:
            if start is None: start = i
            last = i
        elif start is not None and i - last > gap:
            runs.append((start, last + 1)); start = None
    if start is not None: runs.append((start, last + 1))
    return runs

def find_bites(img, cap_frac=.12, white=252, gray=244):
    """vFlat이 흰 배경으로 지운 자리가 페이지 가장자리를 파먹은 홈을 찾는다.
    회색 종이 행들로 곧은 가장자리 선을 맞추고, 그 선보다 안쪽까지 흰 배경이 들어온 구간 중
    위아래가 모두 정상 가장자리인 곳만 고른다(페이지 위·아래 모서리, 밝게 날아간 종이는 제외)."""
    h, w = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.int16)
    chroma = np.abs(lab[..., 1] - 128) + np.abs(lab[..., 2] - 128)
    cap = int(w * cap_frac)
    found = []
    for side in ("left", "right"):
        strip = np.ascontiguousarray(g[:, :cap + 48] if side == "left" else g[:, ::-1][:, :cap + 48])
        notw = strip[:, :cap] < white
        r = np.where(notw.any(axis=1), notw.argmax(axis=1), cap).astype(np.float32)
        r = cv2.medianBlur(r.reshape(-1, 1), 5).ravel()
        ri = r.astype(int)
        inner = np.array([np.median(strip[y, ri[y] + 4:ri[y] + 44]) for y in range(h)])
        cstrip = chroma[:, :cap + 48] if side == "left" else chroma[:, ::-1][:, :cap + 48]
        tint = np.array([np.median(cstrip[y, ri[y] + 4:ri[y] + 44]) for y in range(h)])
        good = (r < cap) & (inner <= gray) & (inner >= 150) & (tint < 10)   # 회색 종이(무채색)가 가장자리까지 온 행
        ys = np.flatnonzero(good)
        if len(ys) < h * .25:
            continue
        rr = r[ys]
        keep = np.ones(len(ys), bool)
        for _ in range(6):
            if keep.sum() < 20:
                break
            a, b = np.polyfit(ys[keep].astype(np.float64), rr[keep].astype(np.float64), 1)
            fit = a * ys + b
            keep = np.abs(rr - fit) <= 6
        if keep.mean() < .5 or abs(a) > .2:                               # 곧은 세로 가장자리가 아니면 손대지 않는다
            continue
        line = a * np.arange(h) + b
        normal = good & (np.abs(r - line) <= 6)
        top, bottom = ys.min(), ys.max()
        bite = np.zeros(h, bool)
        bite[top:bottom + 1] = (r[top:bottom + 1] - line[top:bottom + 1] > 8)
        loose = np.zeros(h, bool)
        loose[top:bottom + 1] = (r[top:bottom + 1] - line[top:bottom + 1] > 2)
        for y0, y1 in _flag_runs(bite):
            if y1 - y0 < 6:
                continue
            if normal[max(0, y0 - 48):y0].sum() < 8 or normal[y1:y1 + 48].sum() < 8:
                continue
            # 홈 위아래로 조금이라도 흰 배경이 들어온 행까지 넓힌다
            while y0 > top and loose[y0 - 1]: y0 -= 1
            while y1 <= bottom and loose[y1]: y1 += 1
            found.append((side, y0, y1, line, r.copy()))
    return found

def mend_bites(img, seed=3, white=246):
    found = find_bites(img)
    if not found:
        return img, []
    h, w = img.shape[:2]
    out = img.copy()
    rng = np.random.default_rng(seed)
    done = []
    for side, y0, y1, line, r in found:
        work = np.ascontiguousarray(out[:, ::-1]) if side == "right" else out
        a, b = max(1, y0 - 6), min(h - 1, y1 + 6)
        x0 = max(0, int(np.floor(line[a:b].min())) - 1)
        x1 = int(min(w // 5, r[a:b].max() + 24))
        def edge_rows(rows):
            band = work[rows, x0:x1].astype(np.float32)
            med = np.median(band, axis=0)                                    # 글자 피해서 세로 중앙값
            return cv2.GaussianBlur(med.reshape(1, -1, 3), (0, 0), sigmaX=5, sigmaY=0).reshape(-1, 3)
        top = edge_rows(slice(max(0, a - 30), a - 2))
        bot = edge_rows(slice(b + 2, min(h, b + 30)))
        t = ((np.arange(a, b) - a + .5) / (b - a))[:, None, None]
        fill = top[None] * (1 - t) + bot[None] * t
        ref = work[max(0, a - 60):a, x0 + 4:x1].astype(np.float32)
        noise = float(np.clip(np.std(ref - cv2.GaussianBlur(ref, (0, 0), 2.5)) if ref.size else 1.5, .8, 3.0))
        # 종이 결: 위·아래 정상 구간의 잔무늬(고주파)를 거울처럼 뒤집어 가져온다
        n_ = b - a
        def texture(rows):
            patch = work[rows, x0:x1].astype(np.float32)
            return patch - cv2.GaussianBlur(patch, (0, 0), 4)
        up = texture(slice(max(0, a - n_), a))[::-1]
        dn = texture(slice(b, min(h, b + n_)))[::-1]
        def fit_rows(t_):
            if len(t_) >= n_:
                return t_[:n_]
            reps = int(np.ceil(n_ / max(1, len(t_))))
            return np.concatenate([t_, t_[::-1]] * reps)[:n_] if len(t_) else np.zeros((n_, x1 - x0, 3), np.float32)
        up, dn = fit_rows(up), fit_rows(dn[::-1])
        grain = np.clip(up * (1 - t) + dn * t, -25, 25)
        gg = grain @ np.array([.114, .587, .299], np.float32)
        grain[gg < -12] = 0                                                  # 옮겨 온 결에 글자 조각이 섞이지 않게
        cur = work[a:b, x0:x1].astype(np.float32)
        gcur = cur @ np.array([.114, .587, .299], np.float32)
        gfill = fill @ np.array([.114, .587, .299], np.float32)
        xs = np.arange(x0, x1)[None, :]
        inside = (xs >= line[a:b, None] - .5).astype(np.float32)             # 곧은 가장자리 안쪽만
        # 흰 정도만큼 종이색으로 되돌린다: 순백은 완전히, 홈 둘레의 밝게 번진 종이는 그만큼만
        whiten = np.clip((gcur - gfill - 2) / np.maximum(5, (252 - gfill) * .6), 0, 1)
        reach = np.clip(1 - (xs - (r[a:b, None] + 4)) / 18, 0, 1)            # 홈 끝에서 18px 안쪽까지만
        ink = gcur < gfill - 28                                              # 글자는 건드리지 않음
        alpha = whiten * reach * inside * ~ink
        alpha = np.maximum(cv2.GaussianBlur(alpha, (0, 0), .8), alpha) * inside   # 경계만 살짝 번지게
        fill = fill + grain
        work[a:b, x0:x1] = np.clip(cur * (1 - alpha[..., None]) + fill * alpha[..., None], 0, 255).astype(np.uint8)
        out = np.ascontiguousarray(work[:, ::-1]) if side == "right" else work
        done.append((side, y0, y1, int(r[y0:y1].max() - line[y0:y1].mean())))
    return out, done


# ---- 종이 평탄화 ----

def side_columns(gl, sw, sh):
    """페이지 좌우에 인쇄된 회색 세로 칸(학습 Point 칸 등): 위아래 길게, 곧은 안쪽 경계, 본문 종이보다 어둡다.
    반환: {side: x_edge (작은 그림 기준, 끝에서 경계까지 폭)}"""
    out = {}
    top, bot = int(sh * .08), int(sh * .92)
    for side in ("left", "right"):
        g = gl[top:bot, :int(sw * .32)] if side == "left" else gl[top:bot, ::-1][:, :int(sw * .32)]
        prof = np.median(g, axis=0)
        best = None
        for x in range(int(sw * .08), g.shape[1] - 6):
            inner = prof[max(0, x - 12):x - 2].mean()      # 칸 쪽
            outer = prof[x + 2:x + 12].mean()              # 본문 쪽
            if outer - inner < 6:
                continue
            # 인쇄 칸은 계단: 경계 양쪽이 각각 평평하다 (그림자는 비탈이라 칸 쪽이 계속 기운다)
            if np.ptp(prof[max(0, x - 14):x - 2]) > (outer - inner) * .5 or np.ptp(prof[x + 2:x + 14]) > (outer - inner) * .5:
                continue
            rows = (g[:, x + 3] - g[:, max(0, x - 3)]) >= 4
            if rows.mean() < .6:
                continue
            score = (outer - inner) * rows.mean()
            if best is None or score > best[0]:
                best = (score, x)
        if best is not None:
            x = best[1]
            col = g[:, :x - 2]
            if np.median(col) < np.median(g[:, x + 2:x + 40]) - 6:
                out[side] = x
    return out

def shading_flatten(img, debug=False):
    """종이 그림자·얼룩 평탄화: 종이 바탕 밝기를 종이 픽셀에서만 추정해 고르게 만든다.
    제본부·책 가운데 그림자, 조명 얼룩, 양면 비침으로 탁해진 바탕, 반쯤만 하얗게 된 여백 경계를 없앤다.
    인쇄된 회색 박스·색 띠는 그대로, 인쇄된 회색 세로 칸은 칸 고유색으로 고르게 한다."""
    h, w = img.shape[:2]
    sc = 450 / w
    small = cv2.resize(img, (450, round(h * sc)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    L = lab[..., 0]
    # 1) 글자·선 지우기: 밝은 쪽 닫힘
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k)
    bg = cv2.medianBlur(bg, 5)
    bgL = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB)
    gl = bgL[..., 0].astype(np.float32)
    chroma = np.hypot(bgL[..., 1].astype(np.float32) - 128, bgL[..., 2].astype(np.float32) - 128)
    warm = (bgL[..., 1].astype(np.int16) - 128) >= 4               # 연분홍·주황 기운: 코드 박스·줄번호 칸 등 인쇄 색
    # 2) 인쇄된 면(박스·띠·사이드 칸): 날카로운 경계로 둘러싸인 균일한 영역
    edges = cv2.Canny(bgL[..., 0], 10, 22)
    edges |= cv2.Canny((np.clip(chroma * 4, 0, 255)).astype(np.uint8), 20, 40)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    n, lab_c, st, _ = cv2.connectedComponentsWithStats((edges == 0).astype(np.uint8), 4)
    printed = np.zeros((sh, sw), bool)
    boxes = np.zeros((sh, sw), bool)      # 밝은 박스(회색 칸 안의 흰 설명 상자 등)
    info = []
    for i in range(1, n):
        x, y, ww, hh, area = st[i]
        if area < 60:
            continue
        m = lab_c == i
        rect = area / (ww * hh)
        sd = gl[m].std()
        med = np.median(gl[m]); c = np.median(chroma[m]); pink = warm[m].mean() > .6
        frac = area / (sh * sw)
        ring = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~m & (edges == 0)
        around = np.percentile(gl[ring], 75) if ring.sum() > 20 else 255
        darker = med <= around - 4                     # 주변 종이보다 어두워야 인쇄된 면
        is_print = ((area >= 250 and frac < .30 and rect >= .72 and sd <= 6.5 and darker)
                    or (c >= 18 and frac < .30 and (rect >= .7 or c >= 30)) or (pink and frac < .30 and area >= 60))
        info.append((i, x, y, ww, hh, area, round(rect, 2), round(float(sd), 1), int(med), round(float(c), 1), is_print))
        if is_print:
            printed |= m
        elif area >= 150 and frac < .08 and rect >= .65 and med >= around + 6:
            g_ = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)[y:y + hh, x:x + ww]
            ink_ = (cv2.morphologyEx(g_, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(np.int16) - g_) >= 40
            if med >= 238 and ink_[m[y:y + hh, x:x + ww]].mean() >= .02:   # 진짜 흰 설명 상자: 아주 희고 글자가 있다
                boxes |= m
    # 하얗게 뚫린 자리(손가락·얼룩을 종이색으로 메운 자국): 둘레보다 확연히 밝고, 글자가 없고, 반듯한 박스 모양이 아닌 덩어리
    gsm = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    ink_s = (cv2.morphologyEx(gsm, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(np.int16) - gsm) >= 25
    holes = np.zeros((sh, sw), bool)
    for i in range(1, n):
        x, y, ww, hh, area = st[i]
        if area < 30 or area > .06 * sh * sw:
            continue
        m = lab_c == i
        if printed[m].any() or area / (ww * hh) >= .9:
            continue
        if ink_s[m].mean() > .003:
            continue
        ring = cv2.dilate(m.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool) & ~m & (edges == 0)
        if ring.sum() < 20:
            continue
        # 연한 회색 면(사이드 칸 등) 안의 구멍만: 둘레가 밝고 무채색이어야 한다 (빨간 띠·검은 박스 옆 흰 여백 제외)
        if np.median(gl[ring]) < 185 or np.median(chroma[ring]) > 15:
            continue
        if np.median(gl[m]) >= np.median(gl[ring]) + 6:
            # 원래 해상도에서 글자가 하나라도 있으면 구멍이 아니다 (작게 줄이면 가는 글자는 사라져 보인다)
            X0, Y0 = int(x / sc), int(y / sc)
            X1, Y1 = min(w, int((x + ww) / sc) + 1), min(h, int((y + hh) / sc) + 1)
            gfull = cv2.cvtColor(img[Y0:Y1, X0:X1], cv2.COLOR_BGR2GRAY)
            mfull = cv2.resize(m[y:y + hh, x:x + ww].astype(np.uint8), (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_NEAREST).astype(bool)
            inkf = (cv2.morphologyEx(gfull, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)).astype(np.int16) - gfull) >= 22
            if inkf[mfull].mean() > .0005:
                continue
            holes |= m
    printed_or_hole = printed | holes
    # 경계선 중 인쇄면 둘레만 빼고, 나머지(급한 그림자 기울기 포함)는 종이로 본다
    near_print = cv2.dilate(printed_or_hole.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    paper = ~near_print & (chroma < 30) & ~warm             # 푸른 조명 기운(불규칙)은 종이로 본다
    # 3) 종이 밝기(B,G,R)를 종이 픽셀에서만 추정해 부드럽게 채움
    S = np.zeros((sh, sw, 3), np.float32)
    SIG = 3.5
    wgt = cv2.GaussianBlur(paper.astype(np.float32), (0, 0), SIG)
    for c_ in range(3):
        v = bg[..., c_].astype(np.float32) * paper
        S[..., c_] = cv2.GaussianBlur(v, (0, 0), SIG) / np.maximum(wgt, 1e-3)
    far = wgt < .02
    if far.any():  # 종이가 거의 없는 곳은 더 넓게
        wgt2 = cv2.GaussianBlur(paper.astype(np.float32), (0, 0), 25)
        for c_ in range(3):
            v = bg[..., c_].astype(np.float32) * paper
            S2 = cv2.GaussianBlur(v, (0, 0), 25) / np.maximum(wgt2, 1e-4)
            S[..., c_] = np.where(far, S2, S[..., c_])
    # 종이 픽셀은 그 자리의 바탕 밝기를 그대로 쓴다 (가장자리 급한 그림자까지 정확히)
    local = cv2.GaussianBlur(bg.astype(np.float32), (0, 0), 1.2)
    S = np.where(paper[..., None], local, S)
    pv = bg[paper].astype(np.float32)
    target = np.percentile(pv, 90, axis=0)
    gain = np.clip(target / np.maximum(S, 1), .9, 1.7)
    # 인쇄된 세로 칸은 하얗게 만들지 않고, 칸 안의 조명 얼룩만 칸 고유색으로 고르게 한다
    cols = side_columns(gl, sw, sh)
    col_jobs = []
    colmask = np.zeros((sh, sw), bool)
    for side, x in cols.items():
        m = np.zeros((sh, sw), bool)
        if side == "left":
            m[:, :x] = True
        else:
            m[:, sw - x:] = True
        colmask |= m
        inside = m & (chroma < 40)                           # 칸 안의 푸른 조명 얼룩도 칸 바탕으로 본다
        cbg = bg[inside].astype(np.float32)
        Lc = gl[inside]
        body = Lc <= np.percentile(Lc, 70)                     # 칸 안의 흰 박스는 기준에서 뺀다
        ctarget = np.percentile(cbg[body], 50, axis=0)
        ctarget = np.full(3, ctarget.mean(), np.float32) * .3 + ctarget * .7   # 파란 기 줄이기
        base = inside & ~cv2.dilate(boxes.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        Sc = np.zeros((sh, sw, 3), np.float32)
        wc = cv2.GaussianBlur(base.astype(np.float32), (0, 0), 4)
        for c_ in range(3):
            Sc[..., c_] = cv2.GaussianBlur(bg[..., c_].astype(np.float32) * base, (0, 0), 4) / np.maximum(wc, 1e-3)
        Sc = np.where(base[..., None], cv2.GaussianBlur(bg.astype(np.float32), (0, 0), 1.5), Sc)
        gcol = np.clip(ctarget / np.maximum(Sc, 1), .85, 1.6)
        # 칸 안의 흰 박스·칸 바깥 흰 여백은 칸 색으로 맞추지 않고 종이처럼 둔다 (추정이 없는 곳이 하얗게 날아가지 않게)
        use = m & base | (m & ~base & (wc > .3) & ~cv2.dilate(boxes.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool))
        gain = np.where(use[..., None], gcol, gain)
        col_jobs.append((use, ctarget))
    G = cv2.resize(gain, (w, h), interpolation=cv2.INTER_CUBIC)
    # 바탕만 밝히고 글자는 진하게 유지: 바탕 대비 밝기(c)가 낮은 픽셀(글자)일수록 덜 밝힌다
    #   곱하기만 하면 회색 바탕 위 가는 글자까지 같이 밝아져 흐려지고 끊겨 보인다
    f = img.astype(np.float32)
    Sfull = cv2.resize(S, (w, h), interpolation=cv2.INTER_LINEAR)
    c = np.clip(f.mean(axis=2, keepdims=True) / np.maximum(Sfull.mean(axis=2, keepdims=True), 1), 0, 1)
    wgt_ink = np.clip((c - .45) / .45, 0, 1) ** 2
    out = np.clip(f + (f * G - f) * wgt_ink, 0, 255).astype(np.uint8)
    # 회색 세로 칸은 원래 해상도에서 한 번 더: 작은 그림의 밝기 지도로는 칸 안 얼룩의 날카로운 테두리를 못 따라간다
    for use, ctarget in col_jobs:
        U = cv2.resize(use.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        xs = np.flatnonzero(U.any(axis=0))
        if not len(xs):
            continue
        x0, x1 = xs[0], xs[-1] + 1
        strip = img[:, x0:x1]
        bgf = cv2.medianBlur(cv2.morphologyEx(strip, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)), 5).astype(np.float32)
        ratio = np.clip(ctarget[None, None, :] / np.maximum(bgf, 1), .8, 1.6)
        fs = strip.astype(np.float32)
        cs = np.clip(fs.mean(axis=2, keepdims=True) / np.maximum(bgf.mean(axis=2, keepdims=True), 1), 0, 1)
        wi = np.clip((cs - .45) / .45, 0, 1) ** 2
        fixed = np.clip(fs + (fs * ratio - fs) * wi, 0, 255)
        Us = cv2.GaussianBlur(U[:, x0:x1].astype(np.float32), (0, 0), 2)[..., None]
        out[:, x0:x1] = np.clip(out[:, x0:x1] * (1 - Us) + fixed * Us, 0, 255).astype(np.uint8)
    if holes.any():
        hm = cv2.dilate(holes.astype(np.uint8), np.ones((5, 5), np.uint8))
        osmall = cv2.resize(out, (sw, sh), interpolation=cv2.INTER_AREA)
        filled = cv2.inpaint(osmall, hm, 7, cv2.INPAINT_TELEA)
        F = cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC)
        M = cv2.GaussianBlur(cv2.resize(hm.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR), (0, 0), 3)[..., None]
        M = M * wgt_ink                                              # 글자는 그대로 두고 바탕만 메운다
        out = (out * (1 - M) + F * M).astype(np.uint8)
    if debug:
        return out, dict(cols=cols, paper=paper, printed=printed, holes=holes, edges=edges, S=S, info=info, target=target)
    return out


# ---- 페이지 바깥 띠 ----
def find_outside(img, frac=.065, debug=False):
    """좌우 맨 끝에 보이는 '페이지 바깥'(책 가운데 접힘·옆 페이지 조각) 폭을 행마다 찾는다.
    경계 조건: 안팎 색이 계단처럼 달라지고(가는 선은 제외), 경계 바깥엔 글자가 하나도 없고,
    위아래로 길게 매끄럽게 이어진다. 반환: {side: widths(h,) 원본 px, 0=없음}"""
    h, w = img.shape[:2]
    sc = 450 / w
    small = cv2.resize(img, (450, round(h * sc)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    ink_all = (cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(np.int16) - gray) >= 28
    W = max(14, round(sw * frac))
    out = {}
    for side in ("left", "right"):
        s = lab[:, :W] if side == "left" else lab[:, ::-1][:, :W]
        s = cv2.GaussianBlur(s[:, ::-1].copy(), (0, 0), sigmaX=.7, sigmaY=4)   # 0열=안쪽, W-1=끝
        ink = np.ascontiguousarray((ink_all[:, :W] if side == "left" else ink_all[:, ::-1][:, :W])[:, ::-1])
        # 세로로 길고 가는 선(옆 페이지 가장자리·접힘 그림자)은 글자가 아니다
        n_i, lab_i, st_i, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
        for i in range(1, n_i):
            x, y, ww, hh, area = st_i[i]
            if hh >= 15 and area / hh <= 4.5:
                ink[lab_i == i] = False
        ink = cv2.dilate(ink.astype(np.uint8), np.ones((7, 1), np.uint8)).astype(bool)
        # 계단 크기: 안쪽 4px 평균 vs 바깥 4px 평균 (선 하나는 양쪽이 같아 0에 가깝다)
        cs = np.cumsum(np.pad(s, ((0, 0), (1, 0), (0, 0))), axis=1)
        step = np.zeros((sh, W), np.float32)
        for x in range(5, W - 3):
            a0, a1 = x - 5, x - 1
            b0, b1 = x + 1, min(W, x + 5)
            ins = (cs[:, a1] - cs[:, a0]) / (a1 - a0)
            outs = (cs[:, b1] - cs[:, b0]) / (b1 - b0)
            d = ins - outs
            step[:, x] = np.sqrt(d[:, 0] ** 2 + 2.0 * d[:, 1] ** 2 + 2.0 * d[:, 2] ** 2)
        # 경계 바깥에 글자가 있으면 그 상태는 금지
        ink_beyond = np.cumsum(ink[:, ::-1], axis=1)[:, ::-1]           # x열부터 끝까지 글자 수
        blocked = np.zeros((sh, W), bool)
        blocked[:, :-2] = ink_beyond[:, 2:] > 0
        score_map = np.where(blocked, -40, step)
        score_map[:, :5] = -40; score_map[:, W - 3:] = -40
        tau, pen = 7.0, 30.0
        NS = W + 1
        score = np.zeros(NS, np.float32); back = np.zeros((sh, NS), np.int16)
        ar = np.arange(W)
        for y in range(sh):
            prev = score
            best = np.full(NS, -1e9, np.float32); arg = np.zeros(NS, np.int16)
            for d in (-1, 0, 1):
                idx = ar + d; ok = (idx >= 0) & (idx < W)
                cand = np.full(W, -1e9, np.float32); cand[ok] = prev[idx[ok]]
                better = cand > best[:W]
                best[:W][better] = cand[better]; arg[:W][better] = idx[better]
            m = int(prev[:W].argmax())
            if prev[W] >= prev[m] - pen:
                best[W] = prev[W]; arg[W] = W
            else:
                best[W] = prev[m] - pen; arg[W] = m
            better = prev[W] - pen > best[:W]
            best[:W][better] = prev[W] - pen; arg[:W][better] = W
            score = best + np.append(score_map[y], tau); back[y] = arg
        st = int(score.argmax()); path = np.empty(sh, np.int16)
        for y in range(sh - 1, -1, -1):
            path[y] = st; st = back[y, st]
        on = path < W
        width = np.where(on, W - 1 - path, 0).astype(np.float32)
        strength = np.where(on, step[np.arange(sh), np.minimum(path, W - 1)], 0)
        n, lab_r = cv2.connectedComponents(on.astype(np.uint8)[:, None])
        keep = np.zeros(sh, bool)
        for i in range(1, n):
            m = lab_r[:, 0] == i
            if m.sum() >= .10 * sh and strength[m].mean() >= 10:
                keep |= m
        width[~keep] = 0
        full = cv2.resize(width[:, None] / sc, (1, h), interpolation=cv2.INTER_LINEAR)[:, 0]
        out[side] = np.round(full).astype(np.int32)
        if debug:
            out[side + "_dbg"] = (step, path, strength)
    return out


def fill_outside(img, found=None):
    """페이지 바깥 띠를 경계 안쪽 종이색으로 채운다. 인쇄 탭(빨간 색인 등)만 있는 구간은 건드리지 않는다."""
    h, w = img.shape[:2]
    found = find_outside(img) if found is None else found
    out = img.copy()
    total = 0
    b, g, r = (img[..., i].astype(np.int16) for i in range(3))
    sat = (np.max(img, axis=2).astype(np.int16) - np.min(img, axis=2)) >= 60     # 색이 진한 인쇄(탭·띠)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ink = (cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)).astype(np.int16) - gray) >= 35
    for side in ("left", "right"):
        wd = found.get(side)
        if wd is None or not wd.any():
            continue
        wd = wd.copy()
        on = wd > 0
        n, lab = cv2.connectedComponents(on.astype(np.uint8)[:, None])
        for i in range(1, n):
            rows = np.flatnonzero(lab[:, 0] == i)
            colored = 0
            for y in rows[::4]:
                seg = sat[y, :wd[y]] if side == "left" else sat[y, w - wd[y]:]
                colored += seg.mean() > .5
            if colored / max(1, len(rows[::4])) > .6:           # 거의 색 띠뿐 → 인쇄 탭, 건드리지 않음
                wd[rows] = 0
        if not wd.any():
            continue
        wd = np.where(wd > 0, wd + 3, 0)                      # 경계선 그림자까지
        rows = np.flatnonzero(wd)
        mask = np.zeros((h, w), np.uint8)
        for y in rows:
            if side == "left":
                mask[y, :wd[y]] = 1
            else:
                mask[y, w - wd[y]:] = 1
        # 채울 색: 같은 행 경계 안쪽 20~60px의 글자 아닌 픽셀 중앙값, 위아래로 부드럽게
        ref = np.zeros((h, 3), np.float32); have = np.zeros(h, bool)
        for y in rows:
            x0 = wd[y] + 20
            seg = slice(x0, x0 + 40) if side == "left" else slice(w - x0 - 40, w - x0)
            px = img[y, seg][~ink[y, seg]]
            if len(px) >= 8:
                ref[y] = np.median(px, axis=0); have[y] = True
        if not have.any():
            continue
        idx = np.flatnonzero(have)
        for c in range(3):
            ref[:, c] = np.interp(np.arange(h), idx, ref[idx, c])
        ref = cv2.GaussianBlur(ref[:, None, :], (1, 0), sigmaX=0, sigmaY=15)[:, 0, :] if False else cv2.GaussianBlur(ref.reshape(h, 1, 3), (1, 9), 0).reshape(h, 3)
        fillimg = np.broadcast_to(ref[:, None, :], (h, w, 3))
        noise = np.random.default_rng(0).normal(0, 1.2, (h, w, 1)).astype(np.float32)
        soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 2.5)[..., None]
        soft = np.maximum(soft, mask[..., None].astype(np.float32) * .0)
        blended = out.astype(np.float32) * (1 - soft) + (fillimg + noise) * soft
        out = np.clip(blended, 0, 255).astype(np.uint8)
        total += int(mask.sum())
    return out, total


# ---- 글자 선명 ----
def sharpen_text(img, gain=1.35, amount=.6):
    """글자만 진하고 또렷하게: 바로 주변 바탕보다 확실히 어두운 픽셀(글자·선)의 진하기를 키우고
    획 가장자리를 살짝 세운다. 옅은 양면 비침·종이 결(바탕과 차이 25 미만)은 건드리지 않는다.
    반환: (이미지, 바뀐 픽셀 수)"""
    f = img.astype(np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    bg = cv2.medianBlur(cv2.morphologyEx(img, cv2.MORPH_CLOSE, k), 5).astype(np.float32)   # 글자 지운 바로 옆 바탕
    depth = (bg - f).mean(axis=2, keepdims=True)                                       # 글자 진하기
    wk = np.clip((depth - 25) / 25, 0, 1)                                              # 25 미만(비침·결) 0, 50 이상 1
    deeper = bg - (bg - f) * gain
    out = f + (deeper - f) * wk
    blur = cv2.GaussianBlur(out, (0, 0), .9)
    wide = cv2.GaussianBlur(out, (0, 0), 2.2)
    wk2 = cv2.dilate(wk, np.ones((3, 3), np.uint8))[..., None] if wk.ndim == 3 else wk
    out = out + (out - blur) * amount * wk + (out - wide) * .35 * wk2              # 획 가장자리 세우기(가는+넓은)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out, int(np.count_nonzero(wk > 0))


# ---- 맨 끝 엣지 이물질 ----
def _edge_rim(work, rim, gap=3, tol=18.0):
    """맨 끝 몇 px의 가는 선(재단면 그림자·책 옆면 줄): 같은 행 조금 안쪽 색과 다르면서 어둡거나 색이 빠졌으면
    안쪽 결을 거울처럼 가져온다. 기준 구간에 글자·경계가 걸친 행은 건드리지 않는다."""
    edge = rim + gap                                                     # 손볼 수 있는 맨 끝 폭
    lab = cv2.cvtColor(work[:, :2 * edge], cv2.COLOR_BGR2LAB).astype(np.float32)
    ref = np.median(lab[:, edge:2 * edge], axis=1)                       # 행마다 안쪽 기준색
    steady = np.ptp(lab[:, edge:2 * edge, 0], axis=1) <= 14
    ref_c = np.hypot(ref[:, 1] - 128, ref[:, 2] - 128)
    # 선이 있는 행 찾기: 맨 끝 rim px 안에 기준과 다른(어둡거나 색 빠진) 픽셀이 있어야 한다
    px = lab[:, :rim]
    d = np.linalg.norm(px - ref[:, None], axis=2)
    c = np.hypot(px[..., 1] - 128, px[..., 2] - 128)
    darker = px[..., 0] < ref[:, None, 0] + 4
    faded = (ref_c[:, None] > 15) & (c < ref_c[:, None] * .6)            # 빨간 탭 끝의 회색·흰 테두리
    rows = steady & ((d > tol) & (darker | faded)).any(axis=1)
    if not rows.any():
        return 0
    changed = 0
    for x in range(edge):
        dx = np.linalg.norm(lab[rows, x] - ref[rows], axis=1)
        bad = np.zeros_like(rows)
        bad[rows] = dx > tol * .6
        if bad.any():
            work[bad, x] = work[bad, 2 * edge - 1 - x]                      # 기준 구간을 거울로
            changed += int(bad.sum())
    return changed

def _edge_specks(work, h, S, S2, R, max_h_frac=.08):
    """가장자리에 붙은 작은 어두운 덩어리(먼지·점), 그리고 손가락 지운 자리에 남은 갈색 찌꺼기.
    인쇄 빨강과 안쪽까지 이어진 인쇄물(띠·표·박스)은 제외."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R + 1, 2 * R + 1))
    g = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, kernel)
    b, gg, r = np.moveaxis(work.astype(np.int16), -1, 0)
    red = (r >= 150) & (r - gg >= 29) & (r - b >= 23) & (3 * (r - gg) >= 2 * (r - b))
    dark = (((bg.astype(np.int16) - g) >= 30) & ~red)[:, :S2].astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    # 아직 남아 있는 손가락(피부색 큰 덩어리): 그 둘레만 지우면 반쪽짜리 얼룩이 되므로 건드리지 않는다
    skin = ((r - b >= 25) & (r >= gg) & (gg >= b - 4) & (r >= 90) & ~red)[:, :S2]
    mask = np.zeros((h, S2), np.uint8)
    for i in range(1, n):
        x, y, ww, hh, area = map(int, st[i])
        if x > 3 or hh > h * (.25 if ww <= 4 else max_h_frac):
            continue
        if x + ww >= S - 1:
            # 넓은 덩어리는 갈색(피부·그림자) 찌꺼기일 때만: 인쇄 잉크(검정·회색·파랑)는 손대지 않는다
            if x + ww >= S2 - 1 or area > 4000:           # 손가락 통째는 엔진 몫
                continue
            sel = lab[y:y + hh, x:x + ww] == i
            pb, pg, pr = (c[y:y + hh, x:x + ww][sel].astype(np.float32) for c in (b, gg, r))
            warm = ((pr - pb >= 18) & (pr >= pg) & (pg >= pb - 4)).mean()
            if warm < .55:
                continue
        y0, y1 = max(0, y - 40), min(h, y + hh + 40)
        own = lab[y0:y1] == i
        if np.count_nonzero(skin[y0:y1] & ~own) > max(400, area):
            continue
        mask[lab == i] = 1
    if not mask.any():
        return work, 0
    m = np.zeros(work.shape[:2], np.uint8)
    m[:, :S2] = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    # 이물질 바깥쪽(맨 끝 흰 테두리 등)까지 함께 채워야 흰색이 안쪽으로 번지지 않는다
    rows = np.flatnonzero(m.any(axis=1))
    first = m[rows].argmax(axis=1)
    for y, x in zip(rows, first):
        m[y, :x] = 1
    return cv2.inpaint(work, m, 4, cv2.INPAINT_TELEA), int(np.count_nonzero(m))

def clean_edge_specks(img):
    """페이지 좌우 맨 끝 엣지의 검은 이물질(가는 선·점·찌꺼기)을 지운다. 반환: (이미지, 바뀐 픽셀 수)"""
    h, w = img.shape[:2]
    S = max(36, round(w * .035))
    S2 = max(60, round(w * .06))
    R = max(12, round(w * .016))
    rim = max(4, round(w * .003))
    out = img.copy()
    total = 0
    for side in ("left", "right"):
        width = S2 + 2 * R
        work = np.ascontiguousarray(out[:, :width] if side == "left" else out[:, ::-1][:, :width])
        total += _edge_rim(work, rim)
        work, n = _edge_specks(work, h, S, S2, R)
        total += n
        if side == "left":
            out[:, :width] = work
        else:
            out[:, -width:] = work[:, ::-1]
    return out, total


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
    if not getattr(sys, "frozen", False):
        project = Path(__file__).resolve().parents[1]
        archive = project.with_name(f"{project.name}-archive")
        archived_model = archive / "desktop-app" / "models" / MODEL_NAME
        if archived_model.is_file() and archived_model.stat().st_size == MODEL_BYTES:
            return archived_model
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


def restore(image: np.ndarray, mode: str, box_lift: float = 0.0, keep_2x: bool = True) -> tuple[np.ndarray, str]:
    """반환: (복원된 이미지, 실제 적용 방식 'b' | 'hybrid' | 'b_fallback:<이유>')"""
    if mode not in ("b", "hybrid"):
        raise ValueError(mode)
    base, _ = fill_creases(image)                                   # 접힌 선 너머 옆 페이지 띠
    base, _ = mend_bites(base)                                      # 흰 배경이 파먹은 가장자리 홈
    _, boxes = find_light_panels(base)
    boxes = boxes + panel_boxes(find_panels(base))
    base = even_panels(base, boxes, box_lift)
    base, _ = clean_gutter(base)
    base = shading_flatten(base)                                    # 그림자·얼룩 평탄화
    base, _ = fill_outside(base)                                    # 페이지 바깥(책 가운데) 띠
    base, _ = clean_edge_specks(base)                               # 맨 끝 엣지의 검은 선·점·찌꺼기
    base, _ = sharpen_text(base)                                    # 글자 진하게·또렷하게
    if mode == "hybrid":
        try:
            out = super_resolve(base)
        except (RuntimeError, ImportError, OSError) as exc:              # PyTorch 없음·모델 없음 → B로 대신
            reason = "PyTorch가 설치되지 않음" if isinstance(exc, ImportError) else str(exc)
            return base, "b_fallback:" + reason
        if not keep_2x:
            out = cv2.resize(out, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)
        return out, "hybrid"
    return base, "b"
