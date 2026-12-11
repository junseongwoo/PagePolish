from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from bleedthrough import suppress_bleedthrough
from paper_texture import nearby_paper_texture
from paper_tone import repair_paper_tone, to_lab
from restore import RESTORE_MODES, restore

cv2.setNumThreads(1)

VERSION = "2.4"
EDGE_VERSION = "1.7"
FINGER_OUTLINE_VERSION = "1"
PAPER_TONE_VERSION = "1.5"
PRACTICAL_VERSION = "2.2"
IMAGE_SUFFIXES = frozenset((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
MAX_PIXELS = 32_000_000
ANALYSIS_WIDTH = 900
ANALYSIS_HEIGHT = 1300
STATUS_LABELS = {
    "clean": "정상", "corrected": "보정 완료", "partial": "보정 · 일부 검토",
    "review": "검토 필요", "excluded": "표지 제외", "error": "오류",
}
REVIEW_LABELS = {
    "paper": "종이색 기준 부족", "guard": "보정 경계 접점", "shape": "오염 형태 불명",
    "gutter": "제본 경계 확인 필요", "outer": "본문 바깥 경계 확인 필요",
}
ANCHOR_LABELS = {"chapter":"Chapter 선", "panel":"설명 박스", "body":"본문·표"}
RESTORE_LABELS = {"off": "끔", "b": "박스·제본부 정리", "hybrid": "고화질 (Real-ESRGAN)"}
BLEED_LABELS = {
    "applied": "양면 비침 보정", "no_rear": "뒷면 후보 없음", "side": "쪽 방향 확인 필요",
    "rear_side": "뒷면 방향 불일치", "unmatched": "뒷면 글자 일치 부족", "read_error": "뒷면 읽기 실패",
}

# Widths and mask coordinates are in pixels of the decoded, EXIF-oriented image.
@dataclass(frozen=True)
class Settings:
    inset: int = 10
    gray_delta: int = 8
    color_delta: int = 8
    paper_tone: bool = False
    showthrough: bool = False
    practical: bool = False
    restore: str = "off"        # off | b | hybrid
    box_lift: int = 0           # 회색 박스 바탕을 밝히는 정도(%), 0 = 원본 박스 색 그대로
    keep_2x: bool = True        # hybrid 결과를 2배 크기로 저장

    def __post_init__(self) -> None:
        if not (0 <= self.inset <= 100 and 3 <= self.gray_delta <= 45 and 3 <= self.color_delta <= 45):
            raise ValueError("여유 폭은 0–100px, 밝기와 색차 기준은 3–45 사이여야 합니다.")
        if self.restore not in RESTORE_MODES or not 0 <= self.box_lift <= 95:
            raise ValueError("글자 복원 방식 또는 회색 박스 밝기(0–95%)가 올바르지 않습니다.")


@dataclass
class Result:
    status: str
    note: str
    side: str = ""
    width: int = 0
    height: int = 0
    left_boundary: int | None = None
    right_boundary: int | None = None
    left_limit: int | None = None
    right_limit: int | None = None
    changed: int = 0
    review_regions: int = 0
    review_reasons: dict[str, int] = field(default_factory=dict)
    minor_candidates: int = 0
    right_anchor: str = ""
    paper_bands: tuple[int, int] = (0, 0)
    shapes: dict[str, int] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    left_profile: list[tuple[int, int, int]] = field(default_factory=list)
    right_profile: list[tuple[int, int, int]] = field(default_factory=list)
    corners: list[tuple[str, int, int]] = field(default_factory=list)
    paper_changed: int = 0
    bleed_changed: int = 0
    bleed_state: str = ""
    reverse_file: str = ""
    restore_state: str = ""
    corrected: np.ndarray | None = field(default=None, repr=False)

    def record(self) -> dict:
        return {
            key: value for key, value in vars(self).items() if key != "corrected"
        }


@dataclass(frozen=True)
class InkBox:
    x0: int
    x1: int
    y0: int
    y1: int
    kind: str = "text"


@dataclass(frozen=True)
class Corner:
    top: int
    core: InkBox
    pixels: np.ndarray
    mask: np.ndarray

    @property
    def bottom(self) -> int:
        return self.top + self.mask.shape[0]


@dataclass(frozen=True)
class Fingertip:
    core: InkBox
    pixels: np.ndarray


def read_image(path: Path) -> np.ndarray:
    # Read just the header before decoding, to cap the allocation for a single page.
    with Image.open(path) as header:
        if header.width * header.height > MAX_PIXELS:
            raise ValueError("3,200만 픽셀을 초과한 이미지입니다.")
        if getattr(header, "is_animated", False):
            raise ValueError("여러 프레임을 포함한 이미지입니다.")
        if header.mode in ("RGBA", "LA") or "transparency" in header.info:
            raise ValueError("투명 배경을 포함한 이미지입니다.")
    encoded = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None or min(image.shape[:2]) < 100:
        raise ValueError("이미지를 읽을 수 없거나 크기가 너무 작습니다.")
    return image


def read_and_analyze(
    path: Path, settings: Settings, override: str = "",
    reverse_paths: tuple[Path | None, Path | None] = (None, None),
) -> tuple[np.ndarray, Result]:
    start = perf_counter()
    image = read_image(path)
    elapsed = perf_counter() - start
    result = analyze(image, settings, override)
    result.timings["decode"] = elapsed
    if settings.showthrough and result.status != "excluded" and override != "hold":
        started = perf_counter()
        finish_showthrough(image, result, reverse_paths)
        result.timings["showthrough"] = perf_counter() - started
    if settings.restore != "off" and result.status != "excluded" and override != "hold":
        started = perf_counter()
        finish_restore(image, settings, result)
        result.timings["restore"] = perf_counter() - started
    return image, result


def finish_restore(image: np.ndarray, settings: Settings, result: Result) -> None:
    """2.3 보정 결과 위에 회색 박스 고르게·제본부 띠 정리(·고화질)를 적용한다. 본문과 종이톤은 건드리지 않는다.
    hybrid + keep_2x면 결과가 원본의 2배 크기다(width/height는 원본 기준 유지)."""
    base = image if result.corrected is None else result.corrected
    output, applied = restore(base, settings.restore, settings.box_lift / 100, settings.keep_2x)
    result.restore_state = applied
    touched = output.shape != base.shape or bool(np.any(output != base))
    if not touched:
        return                                                    # 고칠 박스·띠가 없으면 2.3 결과 그대로
    same = output if output.shape == image.shape else cv2.resize(
        output, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)
    result.changed = int(np.count_nonzero(np.any(cv2.absdiff(same, image) > 2, axis=2)))
    result.corrected = output
    label = RESTORE_LABELS["hybrid" if applied == "hybrid" else "b"]
    if applied.startswith("b_fallback:"):
        label += " · 고화질 실패: " + applied.split(":", 1)[1]
    if result.status in ("clean", "review"):
        result.status = "corrected" if result.status == "clean" else "partial"
        result.note = label + " 적용." if result.status == "corrected" else result.note + " · " + label
    else:
        result.note += " · " + label


def finish_showthrough(image: np.ndarray, result: Result, reverse_paths: tuple[Path | None, Path | None]) -> None:
    if not result.side:
        result.bleed_state = "side"
        return
    side = int(result.side == "R")
    candidate = reverse_paths[side]
    if candidate is None:
        result.bleed_state = "no_rear"
        return
    result.reverse_file = candidate.name
    try:
        rear = read_image(candidate)
    except (OSError, ValueError, cv2.error):
        result.bleed_state = "read_error"
        return
    rear_folio = image_folio(rear)
    if rear_folio is None or rear_folio[0] == side:
        result.bleed_state = "rear_side"
        return

    base = image if result.corrected is None else result.corrected
    output, _ = suppress_bleedthrough(base, rear, image)
    if output is None:
        result.bleed_state = "unmatched"
        return
    left, right = result.paper_bands
    if left:
        output[:, :left] = base[:, :left]
    if right:
        output[:, -right:] = base[:, -right:]
    total = int(np.count_nonzero(np.any(image != output, axis=2)))
    if not total:
        result.bleed_state = "unmatched"
        return
    result.bleed_changed = int(np.count_nonzero(np.any(base != output, axis=2)))
    result.bleed_state = "applied"
    result.changed = total
    result.corrected = output
    if result.status == "clean":
        result.status = "corrected"
        result.note = "뒷장 비침을 보정했습니다."
    elif result.status == "review":
        result.status = "partial"


def paper_color(small: np.ndarray) -> tuple[np.ndarray, float, float]:
    h, w = small.shape[:2]
    core = small[h // 10:9 * h // 10:3, w // 8:7 * w // 8:3]
    gray = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)
    chroma = np.ptp(core, axis=2)
    bright = (gray >= 225) & (chroma <= 22)
    sample = core[bright]
    if not len(sample):
        sample = core[gray >= np.percentile(gray, 85)]
    return np.median(sample, axis=0), float(bright.mean()), float((chroma >= 35).mean())


def footer_marks(gray: np.ndarray, page_height: int, top_offset: int, relaxed: bool = False) -> list[tuple[float, int, int]]:
    h, w = page_height, gray.shape[1]
    top, bottom = round(h * .932), round(h * (.993 if relaxed else .988))
    start, end = round(w * .032), round(w * .212)
    threshold = 185 if relaxed else 170
    min_height = .0029 if relaxed else .0032
    gap = .0096 if relaxed else .0075
    marks = []
    for side in (0, 1):
        oriented = gray if side == 0 else gray[:, ::-1]
        ink = (oriented[top-top_offset:bottom-top_offset, start:end] < threshold).astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
        characters = sorted(
            (int(x), int(y), int(a), int(b))
            for x, y, a, b, area in stats[1:]
            if max(2, round(w * .0012)) <= a <= round(w * .048)
            and max(3, round(h * min_height)) <= b <= round(h * .013)
            and area >= max(6, a * b * .12)
        )
        groups: list[list[tuple[int, int, int, int]]] = []
        for char in characters:
            x, y, a, b = char
            for group in groups:
                px, py, pw, ph = group[-1]
                if -3 <= x - px - pw <= w * gap and abs(y+b-py-ph) <= max(3, .25 * max(b, ph)) and .54 < b / ph < 1.86:
                    group.append(char)
                    break
            else:
                groups.append([char])

        for group in groups:
            if len(group) > 4:
                continue
            x0 = min(x for x, _, _, _ in group)
            x1 = max(x+a for x, _, a, _ in group)
            y0 = min(y for _, y, _, _ in group)
            y1 = max(y+b for _, y, _, b in group)
            width, height = x1-x0, y1-y0
            if not (w*.0014 < width < w*.063 and .15 < width/height < 4.8):
                continue
            pad_x, pad_y = round(w*.014), round(h*.007)
            close = ink[max(0, y0-pad_y):y1+pad_y, max(0, x0-pad_x):x1+pad_x]
            isolated = int(close.sum()) - int(ink[y0:y1, x0:x1].sum())
            cx, cy = (start+(x0+x1)/2)/w, (top+(y0+y1)/2)/h
            if isolated > (17 if relaxed else 13) or not (.040 <= cx <= .164 and .941 <= cy <= (.988 if relaxed else .984)):
                continue
            # A compact, isolated numeral-like group in the expected footer band.
            group_score = 4 if len(group) > 1 or width/height > 1.15 else 0
            s = group_score - 33*abs(cx-.093) - 135*abs(cy-.964)
            marks.append((s, side, x0+start))
    return sorted(marks, reverse=True)


def locate_folio(gray: np.ndarray, page_height:int, top_offset:int) -> tuple[int, int] | None:
    marks = footer_marks(gray,page_height,top_offset)
    if not marks:
        marks = footer_marks(gray,page_height,top_offset,relaxed=True)
    if not marks:
        return None
    score, side, inset = marks[0]
    if any(other != side and other_score >= score-2.5 for other_score, other, _ in marks[1:]):
        return None
    return side, inset


def image_folio(image: np.ndarray) -> tuple[int, int] | None:
    height = image.shape[0]
    top = round(height * .928)
    footer = cv2.cvtColor(image[top:], cv2.COLOR_BGR2GRAY)
    return locate_folio(footer, height, top)


def ink_boxes(gray: np.ndarray, width: int, height: int) -> list[InkBox]:
    h, w = gray.shape
    ink = (gray < 170).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    x, y, rw, rh, area = stats.T
    # Keep plausible text and horizontal strokes. Discard long vertical borders.
    retain = (rh <= h*.055) & (rw <= w*.98) & (area >= 4) & ((rw >= 2) | (rh >= 4))
    retain[0] = False
    cleaned = np.take(retain.astype(np.uint8), labels)
    grouped = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, np.ones((1, max(5, round(w*.012))), np.uint8))
    _, _, groups, _ = cv2.connectedComponentsWithStats(grouped)
    grouped_boxes = []
    for x, y, rw, rh, area in groups[1:]:
        if rw < max(7, round(w*.014)) or rh < 2 or area < 20 or rh > h*.05:
            continue
        if rh < 5 and rw < w*.035:
            continue
        close_to_edge = min(x, w-x-rw) <= w*.018
        if close_to_edge and rw < w*.036 and rw/rh < 1.55:
            # An isolated compact blob touching the crop edge does not establish ink.
            continue
        grouped_boxes.append((int(x), int(y), int(rw), int(rh)))

    # Nearby punctuation and individual glyphs can start outside the word box.
    # A short stroke in an otherwise empty margin does not create a text line.
    leftmost = np.full(h, w, dtype=np.int32)
    rightmost = leftmost.copy()
    for x, y, rw, rh in grouped_boxes:
        rows = slice(max(0, y-5), min(h, y+rh+5))
        leftmost[rows] = np.minimum(leftmost[rows], x)
        rightmost[rows] = np.minimum(rightmost[rows], w-x-rw)
    x, y, rw, rh, area = stats.T
    short = (
        (rw >= 2) & (rw < max(12, round(w*.026))) &
        (rh >= 3) & (rh <= max(9, round(h*.019))) & (area >= 5) &
        (np.minimum(x, w-x-rw) >= max(3, round(w*.009)))
    )
    for x, y, rw, rh, _ in stats[short]:
        near = w-x-rw
        stroke_rows = slice(y, y+rh)
        reach = max(10, round(w*.038))
        left_gap = int(leftmost[stroke_rows].min())-x
        right_gap = int(rightmost[stroke_rows].min())-near
        if (x < w*.22 and 0 < left_gap <= reach) or (near < w*.22 and 0 < right_gap <= reach):
            grouped_boxes.append((int(x), int(y), int(rw), int(rh)))
    return [
        InkBox(round(x*width/w), round((x+rw)*width/w), round(y*height/h), round((y+rh)*height/h))
        for x,y,rw,rh in grouped_boxes
    ]


def printed_span(gray: np.ndarray, x: int, y: int, w: int, h: int, *, panel: bool) -> tuple[int,int]:
    """Stop a print box where its contrast against same-column paper ends."""
    page_h,page_w=gray.shape
    if min(x,page_w-x-w)>.23*page_w or y<8 or y+h+8>page_h:
        return x,x+w
    if panel:
        trim=max(2,h//9)
        pad=min(30,max(8,h//2))
        raster=gray[y+trim:y+h-trim,x:x+w]
        if not raster.size:
            return x,x+w
        observed=np.median(raster,axis=0)
        above=np.median(gray[max(0,y-pad):y-2,x:x+w],axis=0)
        below=np.median(gray[y+h+2:min(page_h,y+h+pad),x:x+w],axis=0)
        brightness=np.maximum(above,below)
        measured=brightness-observed
        minimum=.45
    else:
        observed=gray[y:y+h,x:x+w].min(axis=0)
        above=np.median(gray[max(0,y-8):y-2,x:x+w],axis=0)
        below=np.median(gray[y+h+2:min(page_h,y+h+8),x:x+w],axis=0)
        measured=np.minimum(above,below)-observed
        minimum=.54
    threshold=max(7,min(18,float(np.percentile(measured,70))*.24))
    raw=(measured>=threshold).astype(np.uint8)
    connected=cv2.morphologyEx(raw[None,:],cv2.MORPH_CLOSE,np.ones((1,7),np.uint8))[0]
    filled=np.flatnonzero(np.diff(np.r_[0,connected,0]))
    if not len(filled):
        return x,x+w
    start,end=max(zip(filled[::2],filled[1::2]),key=lambda pair:pair[1]-pair[0])
    if end-start<minimum*w or raw[start:end].mean()<(.72 if panel else .62):
        return x,x+w
    left=x+max(0,int(start)-3) if x<page_w*.23 and start>=6 and raw[:start].mean()<.46 else x
    right=x+int(end)+3 if page_w-x-w<page_w*.23 and w-end>=6 and raw[end:].mean()<.46 else x+w
    return left,right


def rule_boxes(gray: np.ndarray, width: int, height: int) -> list[InkBox]:
    """Find printed rules on faint, slightly skewed and broken table outlines."""
    h,w = gray.shape
    background = cv2.morphologyEx(gray,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    contrast = cv2.subtract(background,gray)
    evidence = (contrast >= 5) & (gray <= 247)

    def runs(horizontal: bool, minimum: int) -> np.ndarray:
        across = (3,1) if horizontal else (1,3)
        bridge = (1,19) if horizontal else (21,1)
        along = (1,minimum) if horizontal else (minimum,1)
        band = cv2.dilate(evidence.astype(np.uint8),np.ones(across,np.uint8))
        linked = cv2.morphologyEx(band,cv2.MORPH_CLOSE,np.ones(bridge,np.uint8))
        linear = cv2.morphologyEx(linked,cv2.MORPH_OPEN,np.ones(along,np.uint8))
        return cv2.connectedComponentsWithStats(linear)[2][1:]

    horizontal = []
    for box in runs(True,max(24,round(w*.056))):
        x,y,rw,rh,_ = map(int,box)
        if (rh <= max(7,round(h*.0075)) and h*.015 < y < h*.986
                and evidence[y:y+rh,x:x+rw].any(axis=0).mean() >= .72):
            left,right=printed_span(gray,x,y,rw,rh,panel=False)
            horizontal.append((left,y,right,y+rh))

    vertical = []
    seams = []
    for box in runs(False,max(28,round(h*.037))):
        x,y,rw,rh,_ = map(int,box)
        nearest = min(x,w-x-rw)
        if rw > max(9,round(w*.022)):
            continue
        support = float(evidence[y:y+rh,x:x+rw].any(axis=1).mean())
        middle = x+rw//2
        junctions = [(a,b) for a,c,b,d in horizontal
                     if b-a >= w*.10 and a-6 <= middle <= b+6 and y-7 <= (c+d)//2 <= y+rh+7]
        endpoint_count = sum(min(abs(a-middle),abs(b-middle))<=8 for a,b in junctions)
        if nearest < w*.016 and endpoint_count < 2:
            continue
        if rh > h*.77 and (endpoint_count < 2 or nearest < w*.025):
            continue
        if not ((junctions and support >= .58) or (nearest >= w*.050 and rh >= h*.046 and support >= .84)):
            continue
        if not junctions and .035*w<=nearest<=.14*w and rw<=max(5,round(.0065*w)) and rh<=.23*h:
            a=gray[y:y+rh,max(0,x-15):max(0,x-3)]
            b=gray[y:y+rh,min(w,x+rw+3):min(w,x+rw+15)]
            minimum=gray[y:y+rh,x:x+rw].min(axis=1)
            if a.size and b.size and np.median(minimum)>=166 and (a>=235).mean()>=.94 and (b>=235).mean()>=.94:
                seams.append((x,y,x+rw,y+rh))
                continue
        vertical.append((x,y,x+rw,y+rh))

    # A very faint box can have two detectable horizontal ends while its
    # vertical edge is too broken for the directional opening alone.
    soft = (contrast >= 3) & (gray <= 250)
    long = sorted((line for line in horizontal if line[2]-line[0] >= w*.20),key=lambda line:line[1])
    x_tolerance = max(5,round(w*.012))
    for i,(left,top,right,_) in enumerate(long):
        for left2,top2,right2,bot2 in long[i+1:]:
            length = top2-top
            if length > h*.40:
                break
            if length < max(25,h*.027):
                continue
            if max(abs(left2-left),abs(right2-right)) > x_tolerance:
                continue
            for a,b in ((left,left2),(right,right2)):
                if min(a,b,w-a,w-b) < w*.022:
                    continue
                x0,x1 = max(0,min(a,b)-5),min(w,max(a,b)+5)
                if any(v0 <= x1 and v1 >= x0 and y <= top+12 and z >= bot2-12
                       for v0,y,v1,z in vertical):
                    continue
                rows = np.arange(top+5,top2-4)
                expected = np.rint(a+(b-a)*(rows-top)/length).astype(np.int32)
                columns = np.clip(expected[:,None]+np.arange(-5,6),0,w-1)
                candidates = soft[rows[:,None],columns]
                if candidates.any(axis=1).mean() < .62:
                    continue
                used = columns[candidates]
                v0,v1 = np.percentile(used,(4,96),method="nearest")
                vertical.append((int(v0),top,int(v1)+1,bot2))

    return [
        InkBox(round(x*width/w),round(b*width/w),round(y*height/h),round(d*height/h),kind)
        for kind,lines in (("hline",horizontal),("vline",vertical),("seam",seams))
        for x,y,b,d in lines
    ]


def panel_boxes(gray: np.ndarray, width: int, height: int, paper: np.ndarray) -> list[InkBox]:
    """Find printed light fills even where no dark outline is visible."""
    h,w = gray.shape
    paper_y = int(round(float(paper @ np.array((.114,.587,.299)))))
    soft = cv2.GaussianBlur(gray,(5,5),0)
    flush = (soft <= paper_y-7).astype(np.uint8)
    joined = cv2.morphologyEx(flush,cv2.MORPH_CLOSE,np.ones((5,19),np.uint8))
    thick = cv2.morphologyEx(joined,cv2.MORPH_OPEN,np.ones((max(5,round(h*.0085)),1),np.uint8))
    long = cv2.morphologyEx(thick,cv2.MORPH_OPEN,np.ones((1,max(25,round(w*.071))),np.uint8))
    _,_,parts,_ = cv2.connectedComponentsWithStats(long)
    panels = []
    for p in parts[1:]:
        x,y,rw,rh,area = map(int,p)
        far = w-x-rw
        width_support = rw>=.38*w or (min(x,far)<=.21*w and rh<=.045*h and rw>=.075*w)
        height_limit = .19*h if rw>=.56*w else .13*h
        if not (
            width_support and .009*h <= rh <= height_limit and .083*h <= y
            and y+rh <= .955*h and min(x,far) >= .015*w and area >= .58*rw*rh
        ):
            continue
        inset_x,inset_y = max(1,rw//12),max(1,rh//8)
        area_gray = gray[y+inset_y:y+rh-inset_y,x+inset_x:x+rw-inset_x]
        # A shaded rectangle has real mid-tone fill, including between its
        # letters. This rejects most text rows merged by dark-pixel closing.
        fill = (area_gray>=max(156,paper_y-95)) & (area_gray<=paper_y-4)
        if fill.mean() >= (.54 if rw>=w*.38 else .68):
            left,right=printed_span(gray,x,y,rw,rh,panel=True)
            panels.append(InkBox(round(left*width/w),round(right*width/w),
                                 round(y*height/h),round((y+rh)*height/h),"panel"))
    return panels


def distance(box: InkBox, side: int, width: int) -> int:
    return box.x0 if side == 0 else width - box.x1


def locate_gutter(text: list[InkBox], rules: list[InkBox], side: int, w: int, h: int) -> int | None:
    near_text = [box for box in text
                 if .075*h <= (box.y0+box.y1)/2 <= .934*h and distance(box,side,w) <= w*.43]
    rows = {(box.y0+box.y1)*40//h for box in near_text}
    if len(rows) >= 5:
        inset = min(distance(box,side,w) for box in near_text)
        if inset <= w*.17:
            return inset

    # Let a positively identified table side establish a reference on pages
    # with little text. With an ordinary text reference, rules protect only
    # their occupied height, rather than shrinking the entire page's gutter.
    table_sides = [distance(box,side,w) for box in rules
                   if box.kind=="vline" and box.y1-box.y0 >= h*.033
                   and .075*h <= (box.y0+box.y1)/2 <= .934*h
                   and distance(box,side,w) <= w*.17]
    return min(table_sides,default=None)


def locate_right_outer(
    text: list[InkBox], rules: list[InkBox], panels: list[InkBox], w: int, h: int,
) -> tuple[int | None,str]:
    header = [
        box for box in text+rules
        if box.kind!="vline" and .027*h <= (box.y0+box.y1)/2 <= .088*h
        and box.y1-box.y0 <= .016*h and box.x1-box.x0 >= .58*w
        and box.x0 <= .27*w and .018*w <= distance(box,1,w) <= .22*w
    ]
    if header:
        top = min(box.y0 for box in header)
        return min(distance(box,1,w) for box in header if box.y0<=top+.009*h),"chapter"
    wide_panels = [distance(box,1,w) for box in panels
                   if box.x1-box.x0 >= .45*w and distance(box,1,w)<=.18*w]
    if wide_panels:
        return min(wide_panels),"panel"
    body = locate_gutter(text,rules,1,w,h)
    return body,"body" if body is not None else ""


def row_limits(
    boxes: list[InkBox], side: int, width: int, height: int, boundary: int | np.ndarray, inset: int,
) -> np.ndarray:
    limits = np.broadcast_to(boundary, (height,)).astype(np.int32, copy=True)
    widest = int(limits.max())
    for box in boxes:
        x = distance(box, side, width)
        if x < widest:
            a, b = max(0, box.y0-5), min(height, box.y1+5)
            limits[a:b] = np.minimum(limits[a:b], x)
    return np.maximum(0, limits-inset)


def edge_corners(
    context: np.ndarray, page_width: int, paper: np.ndarray, settings: Settings,
) -> list[Corner]:
    h, context_width = context.shape[:2]
    depth = min(context_width, max(32, round(page_width*.071)), 176)
    height = min(h//4, max(25, round(h*.057)), 172)
    paper_y = int(round(float(paper @ np.array((.114, .587, .299)))))
    reach = min(20, max(8, round(page_width*.009)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*reach+1, 2*reach+1))
    corners = []
    for bottom in (False, True):
        oriented = context if not bottom else context[::-1]
        gray = cv2.cvtColor(oriented[:height, :depth], cv2.COLOR_BGR2GRAY)
        strong = (paper_y-gray.astype(np.int16) >= max(24, settings.gray_delta+12)).astype(np.uint8)
        closed = cv2.morphologyEx(strong, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
        for key,box in enumerate(stats[1:],1):
            x,y,w,hh,area = map(int,box)
            if not (
                x <= max(5, round(page_width*.008)) and y <= max(9, round(h*.0085))
                and w >= 7 and hh >= 8 and x+w < depth-3 and y+hh < height-4
                and .23 <= w/hh <= 3.4 and area >= max(48, .33*w*hh)
            ):
                continue
            x1 = min(depth,x+w+reach)
            start, end = max(0,y-reach), min(height,y+hh+reach)
            core = labels[start:end,:x1] == key
            mask = cv2.dilate(core.astype(np.uint8),kernel).astype(bool)
            if bottom:
                corners.append(Corner(h-end, InkBox(x,x+w,h-y-hh,h-y), core[::-1], mask[::-1]))
            else:
                corners.append(Corner(start, InkBox(x,x+w,y,y+hh), core, mask))
    return corners


def corner_owns_mark(box: InkBox, corner: Corner, side: int, width: int) -> bool:
    if box.kind != "text":
        return False
    x0 = distance(box,side,width)
    x1 = x0 + box.x1-box.x0
    core = corner.core
    if not (
        core.x0 <= 3 and x0 >= core.x0-3 and x1 <= core.x1+3
        and box.y0 >= core.y0-3 and box.y1 <= core.y1+3
    ):
        return False
    # The darkest part of a single corner shadow can look like a second
    # ink group. Require actual overlap with its connected core, not merely
    # containment in the corner's bounding rectangle.
    rows = slice(max(0,box.y0-corner.top),box.y1-corner.top)
    covered = np.count_nonzero(corner.pixels[rows,x0:x1])
    return covered >= .72*(x1-x0)*(box.y1-box.y0)


def fingertips(context: np.ndarray, width: int, paper: np.ndarray) -> list[Fingertip]:
    # Only warm, compact masses attached to the physical cropped edge may
    # veto false text boxes. Clean color panels are left to the ink detector.
    prefix = context[:,:min(context.shape[1],round(.12*width))].astype(np.int16)
    if prefix.shape[1] < 8:
        return []
    blue,green,red = prefix.transpose(2,0,1)
    warm = (
        (red-blue>=max(23,paper[2]-paper[0]+18)) &
        (red-green>=max(8,paper[2]-paper[1]+5)) & (green-blue>=3) & (red>=80)
    )
    edge_room = max(5,round(.005*width))
    if np.count_nonzero(warm[:,:edge_room+2]) < 45:
        return []
    joined = cv2.morphologyEx(warm.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    _,labels,parts,_=cv2.connectedComponentsWithStats(joined)
    result = []
    for i,part in enumerate(parts[1:],1):
        x,y,w,h,area = map(int,part)
        if (x<=edge_room and w>=16 and h>=26 and .43 <= h/w <= 12
                and area >= max(165,.17*w*h)):
            result.append(Fingertip(InkBox(x,x+w,y,y+h),labels[y:y+h,:x+w]==i))
    return result


def fingertip_owns_mark(box: InkBox, finger: Fingertip, side: int, width: int) -> bool:
    if box.kind=="panel":
        return False
    x0 = distance(box,side,width)
    x1 = x0+box.x1-box.x0
    core = finger.core
    if not (core.x0-4 <= x0 and x1 <= core.x1+4 and core.y0-4 <= box.y0 and box.y1 <= core.y1+4):
        return False
    rows = slice(max(0,box.y0-core.y0),box.y1-core.y0)
    hit = np.count_nonzero(finger.pixels[rows,x0:x1])
    return hit >= .71*(x1-x0)*(box.y1-box.y0)


def edge_obstructions(gray: np.ndarray, paper_y: float, page_width: int) -> list[Fingertip]:
    """Trace compact dark or neutral objects attached to the physical crop."""
    height, width = gray.shape
    dark = (gray <= min(222, paper_y - 29)).astype(np.uint8)
    if np.count_nonzero(dark[:, :6]) < 36:
        return []
    joined = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((7, 5), np.uint8))
    _, labels, parts, _ = cv2.connectedComponentsWithStats(joined)
    objects = []
    for i, (x, y, w, h, area) in enumerate(parts[1:], 1):
        if not (x <= 5 and 14 <= w <= page_width * .10 and 36 <= h <= height * .32
                and h >= .8 * w and area >= .28 * w * h and x + w + 8 < width):
            continue
        piece = labels[y:y + h, :x + w] == i
        if piece[:, :6].any(axis=1).sum() < max(25, .42 * h):
            continue
        # A finger or its shadow has a continuous lighter flank at its
        # inside edge. Text joined by the closing operation seldom does.
        tip = np.where(piece, np.arange(x + w), -1).max(axis=1)
        flank = np.minimum(width - 1, tip[:, None] + np.arange(6, 16))
        sample = gray[y + np.arange(h)[:, None], flank]
        boundary_clear = np.median(sample, axis=1) >= paper_y - 15
        if boundary_clear.mean() >= .64:
            objects.append(Fingertip(InkBox(x, x + w, y, y + h), piece))
    return objects


def practical_bands(small: np.ndarray, width: int) -> tuple[int, int]:
    """Find a persistent dark-to-light layout transition on either side."""
    height, w = small.shape[:2]
    scale = min(1, 620 / w)
    tile = cv2.resize(small, (round(w * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    h, w = tile.shape[:2]
    tile = cv2.GaussianBlur(to_lab(tile)[round(.08*h):round(.91*h)], (0, 0), 2.4)
    start, stop = round(w*.185), round(w*.312)
    reach = max(3, round(w*.008))
    bands = []
    for strip in (tile, tile[:, ::-1]):
        former = strip[:, start-reach:stop-reach]
        latter = strip[:, start+reach:stop+reach]
        delta = latter - former
        gain = delta[:, :, 0]
        chroma = np.linalg.norm(delta[:, :, 1:], axis=2)
        run = ((gain >= 3.8) | ((gain >= 1.7) & (chroma >= 2.6))) & (latter[:, :, 0] >= 81)
        scores = run.mean(axis=0)
        x = int(scores.argmax())
        sectors = [rows.mean() for rows in np.array_split(run[:, x], 6)]
        # Add a small buffer for binding curvature and the anti-aliased outline.
        depth = round(width * ((start+x)/w + .011)) if scores[x] >= .48 and sum(
            fraction >= .40 for fraction in sectors
        ) >= 4 else 0
        bands.append(depth)
    return bands[0], bands[1]


def practical_red_marks(small: np.ndarray, width: int, height: int) -> list[InkBox]:
    h, w = small.shape[:2]
    b, g, r = np.moveaxis(small.astype(np.int16), -1, 0)
    red = ((r >= 100) & (r-g >= 29) & (r-b >= 23) & (3*(r-g) >= 2*(r-b))).astype(np.uint8)
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(red)
    return [
        InkBox(round(x*width/w), round((x+a)*width/w),
               round(y*height/h), round((y+b)*height/h), "red")
        for x, y, a, b, area in stats[1:]
        if area >= 7 and not (
            min(x, w-x-a) <= 1 and a <= max(1, round(w*.0022)) and b >= 8*a
        )
    ]


def practical_shadows(context: np.ndarray, page_width: int) -> tuple[list[Fingertip], np.ndarray]:
    """Find warm fingers and dark obstructions independently of nearby ink."""
    height, span = context.shape[:2]
    start, stop = round(page_width*.134), min(span, round(page_width*.184))
    reference = np.median(context[:, start:stop:2], axis=1).astype(np.float32)
    reference = cv2.GaussianBlur(reference[:, None], (1, 0), sigmaX=1, sigmaY=max(5, height*.009))[:, 0]
    gray = cv2.cvtColor(context, cv2.COLOR_BGR2GRAY)
    reference_y = reference @ np.array((.114, .587, .299))
    shadows = []
    for finger in fingertips(context, page_width, np.array((245, 245, 245))):
        x, y, right, bottom = finger.core.x0, finger.core.y0, finger.core.x1, finger.core.y1
        w, h = right-x, bottom-y
        runs = finger.pixels.sum(axis=1)
        if not (right <= page_width*.115 and height*.012 <= h <= height*.24
                and np.percentile(runs, 12) < .70*w and np.percentile(runs, 70) >= .60*w):
            continue
        pixels = context[y:bottom, :right][finger.pixels].astype(np.int16)
        b, g, r = pixels.T
        if ((r-g) < .70*(r-b)).mean() < .61:
            continue
        flank = context[y:bottom, right+6:right+24:2]
        if not flank.size:
            continue
        paper = np.median(flank.reshape(-1, 3), axis=0)
        tone = np.median(pixels, axis=0)
        if np.linalg.norm(paper-tone) < 35 or np.max(tone) > 227:
            continue
        shadows.append(Fingertip(InkBox(x, right, y, bottom, "skin"), finger.pixels))

    if np.count_nonzero(((reference_y[:, None] - gray[:, :6]) >= 40).any(axis=1)) < height*.033:
        return shadows, reference

    depth = min(span, round(page_width*.128))
    dark = ((reference_y[:, None] - gray[:, :depth]) >= 40).astype(np.uint8)
    strong = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    strong = cv2.morphologyEx(strong, cv2.MORPH_OPEN,
                              np.ones((3, max(9, round(page_width*.012))), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(strong)
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if not (x <= 4 and max(15, page_width*.014) <= w and x+w < depth-5
                and height*.035 <= h <= height*.34 and h >= w*.8 and area >= .35*w*h):
            continue
        mask = labels[y:y+h, :x+w] == i
        if mask[:, :5].any(axis=1).mean() < .38:
            continue
        if np.percentile(mask.sum(axis=1), 12) >= .56*w:
            continue
        if np.percentile(reference_y[y:y+h], 20) < 182:
            continue
        pixels = context[y:y+h, :x+w][mask].astype(np.int16)
        b, g, r = pixels.T
        print_red = (r-g >= 29) & (r-b >= 23) & (3*(r-g) >= 2*(r-b))
        if print_red.mean() >= .53:
            continue
        if any(min(y+h, item.core.y1)-max(y, item.core.y0) > .28*(item.core.y1-item.core.y0)
               and item.core.x1 <= x+w+12 for item in shadows if item.core.kind == "skin"):
            continue
        shadows.append(Fingertip(InkBox(x, x+w, y, y+h), mask))
    return shadows, reference


def skin_owns_red(box: InkBox, finger: Fingertip, edge: int, page_width: int) -> bool:
    core = finger.core
    x0 = distance(box,edge,page_width)
    x1 = x0 + box.x1-box.x0
    reach = 10
    if (x1 > core.x1+reach or x0 >= core.x1
            or box.y0 < core.y0-reach or box.y1 > core.y1+reach):
        return False
    halo = cv2.dilate(np.pad(finger.pixels.astype(np.uint8), ((reach, reach), (0, reach))),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    top, end = box.y0-core.y0+reach, box.y1-core.y0+reach
    return halo[top:end, x0:x1].mean() >= .70


def trim_skin_rule(
    box: InkBox, skins: list[Fingertip], gray: np.ndarray, edge: int, width: int,
) -> InkBox | None:
    """A printed line may extend inside the page from an apparent finger edge."""
    if box.kind != "hline":
        return box
    x0 = distance(box,edge,width)
    x1 = x0 + box.x1-box.x0
    for finger in skins:
        core = finger.core
        if not (x0 < core.x1 and max(7,core.y0+5) <= box.y0
                and box.y1 <= min(gray.shape[0]-7,core.y1-5)):
            continue
        start, end = core.x1+5, min(x1,gray.shape[1])
        if start >= end:
            return None
        y0, y1 = box.y0, box.y1
        above = np.median(gray[y0-7:y0-2, start:end], axis=0)
        below = np.median(gray[y1+2:y1+7, start:end], axis=0)
        inside = gray[y0:y1, start:end].min(axis=0)
        supported = np.flatnonzero(np.minimum(above,below)-inside >= 13)
        if len(supported) < 5:
            return None
        protected = max(start, start+int(supported[0])-3)
        return (InkBox(protected, x1, y0, y1, box.kind) if edge == 0
                else InkBox(width-x1, width-protected, y0, y1, box.kind))
    return box


def practical_edge_taper(limits: np.ndarray, width: int, feather: float) -> np.ndarray:
    allowed = np.arange(width+1)[None, :] < np.minimum(limits[:, None], width)
    distance = cv2.distanceTransform(allowed.astype(np.uint8), cv2.DIST_L2, 3)[:, :width]
    return np.clip((distance-.9)/feather, 0, 1)


def skin_color(pixels: np.ndarray) -> np.ndarray:
    b, g, r = np.moveaxis(pixels.astype(np.int16), -1, 0)
    return (r-b >= 16) & (g-b >= 4) & (r-g < .77*(r-b))


def practical_contact_area(
    source: np.ndarray, opaque: np.ndarray, protected: np.ndarray, inset: int,
) -> np.ndarray:
    """Find visible skin pixels just before a confirmed print boundary."""
    width = opaque.shape[1]
    x = np.arange(width)[None, :]
    wall = np.maximum(0, protected-max(2, inset-10))
    safe = x < wall[:, None]
    footprint = cv2.dilate(opaque.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    warm = skin_color(source)
    if not (footprint & warm & safe).any():
        return np.zeros_like(opaque)
    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    surrounding = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    dark_strokes = (cv2.subtract(surrounding, gray) >= 12) & (gray <= 223) & ~warm
    b, g, r = np.moveaxis(source.astype(np.int16), -1, 0)
    red = (r-g >= 28) & (r-b >= 23) & (3*(r-g) >= 2*(r-b)) & ~opaque
    ink = cv2.dilate((dark_strokes | red).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return footprint & safe & ~ink & cv2.dilate(warm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def contact_paper_colors(
    target: np.ndarray, colors: np.ndarray, grain: np.ndarray, remaining: np.ndarray,
    protected: np.ndarray,
) -> np.ndarray:
    """Interpolate the contact fill from paper visible around the remnant."""
    gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    paper_gray = cv2.cvtColor(colors, cv2.COLOR_BGR2GRAY)
    x = np.arange(target.shape[1])[None, :]
    clean = ~remaining & (x < np.maximum(0,protected-2)[:, None])
    clean &= (gray.astype(np.float32) >= paper_gray-27) & ~skin_color(target)
    support = cv2.GaussianBlur(clean.astype(np.float32), (0, 0), 4.0)
    local = cv2.GaussianBlur(target.astype(np.float32)*clean[:, :, None], (0, 0), 4.0)
    local /= np.maximum(support[:, :, None], .04)
    weight = np.clip((support-.08)/.32, 0, 1)[:, :, None]
    return np.clip(colors*(1-weight)+local*weight+grain, 0, 255)


def unobstructed_margin(
    source: np.ndarray, mask: np.ndarray, protected: np.ndarray, core: InkBox, reach: int,
) -> np.ndarray | None:
    """Sample only the clear strip between a shadow and the nearest print."""
    height, width = mask.shape
    columns = np.arange(width)[None, :]
    inside = np.where(mask, columns+1, 0).max(axis=1)
    start = np.maximum(inside+5, round(.61*core.x1))
    stop = np.minimum(protected-3, start+2*reach)
    paper = np.zeros((height,3), np.float32)
    usable = np.zeros(height, bool)
    for y in np.flatnonzero(stop-start >= 7):
        stripe = source[y, start[y]:stop[y]]
        shade = stripe.astype(np.float32) @ np.array((.114,.587,.299))
        neutral = (np.ptp(stripe,axis=1) <= 56) & (shade >= 150)
        if np.count_nonzero(neutral) < 7 or np.ptp(shade[neutral]) > 40:
            continue
        paper[y] = np.median(stripe[neutral],axis=0)
        usable[y] = True
    good = np.flatnonzero(usable)
    y = np.arange(height)
    if good.size < max(16, round(height*.33)):
        return None
    # Long gaps can bridge different page regions. Leave the original review
    # state when there is not a clean reference reasonably close by.
    insertion = good.searchsorted(y)
    before = good[np.maximum(0,insertion-1)]
    after = good[np.minimum(len(good)-1,insertion)]
    close = np.minimum(np.abs(y-before), np.abs(after-y)) <= 82
    if np.count_nonzero(close & mask.any(axis=1)) < .86*np.count_nonzero(mask.any(axis=1)):
        return None
    for channel in range(3):
        paper[:, channel] = np.interp(y, good, paper[good, channel])
    smooth_rows = max(14, min(34, (core.y1-core.y0)*.063))
    return cv2.GaussianBlur(paper[:, None], (1, 0), sigmaX=1, sigmaY=smooth_rows)


def repair_practical_shading(
    context: np.ndarray, output: np.ndarray, limits: np.ndarray, settings: Settings,
) -> int:
    """Use the same height of the page to correct folds and uneven edge lighting."""
    h, span = output.shape[:2]
    width = min(span, round(context.shape[1]*.46))
    if width < 12:
        return 0
    patch = output[:, :width]
    start = max(width+6, round(context.shape[1]*.40))
    stop = min(context.shape[1], start+max(12, round(context.shape[1]*.13)))
    samples = context[:, start:stop:2]
    sample_gray = cv2.cvtColor(samples, cv2.COLOR_BGR2GRAY)
    paper = np.median(samples, axis=1).astype(np.float32)
    # A paper sample is usually diffuse and similar across the small strip.
    valid = (paper[:, 2]-paper[:, 1] < 14) & (np.ptp(paper, axis=1) < 40)
    valid &= (sample_gray.max(axis=1)-sample_gray.min(axis=1) < 37) & (sample_gray.mean(axis=1) > 174)
    valid &= limits + settings.inset >= start+5
    good = np.flatnonzero(valid)
    if good.size < h*.23:
        return 0
    rows = np.arange(h)
    for channel in range(3):
        paper[:, channel] = np.interp(rows, good, paper[good, channel])
    target = cv2.GaussianBlur(paper[:, None], (1, 0), sigmaX=1, sigmaY=22)
    smoothed = cv2.GaussianBlur(patch.astype(np.float32), (0, 0), sigmaX=3.4, sigmaY=7)
    difference = target-smoothed
    delta = cv2.cvtColor(difference, cv2.COLOR_BGR2GRAY)
    delta_color = np.ptp(difference, axis=2)
    measured = cv2.dilate(valid.astype(np.uint8)[:, None], np.ones((65, 1), np.uint8)).astype(bool)
    threshold = max(13, settings.gray_delta+5)
    seed = ((delta >= threshold) | ((delta >= 5) & (delta_color >= settings.color_delta+8))) & measured
    dark = cv2.morphologyEx(seed.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((11, 5), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    accepted = np.zeros(len(stats), np.uint8)
    for i, (x, y, w, hh, area) in enumerate(stats[1:], 1):
        if x > max(9, width*.14) or hh < max(20, 1.15*w) or area < max(83, .25*w*hh):
            continue
        if w >= width*.93 and float((labels[y:y+hh, -3:] == i).any(axis=1).mean()) >= .50:
            continue
        accepted[i] = 1
    if not accepted.any():
        return 0
    core = accepted[labels]
    softened = cv2.GaussianBlur(cv2.dilate(core, np.ones((9, 13), np.uint8)).astype(np.float32),
                                (0, 0), sigmaX=5, sigmaY=10)
    columns = np.arange(width)[None, :]
    taper = practical_edge_taper(limits, width, max(10, width*.12))
    confidence = cv2.GaussianBlur(measured.astype(np.float32), (1, 0), sigmaX=1, sigmaY=14)
    alpha = softened*taper*confidence
    # Recover the illumination, giving very thin dark rims a direct blend.
    shade = patch + np.clip(difference, -23, 42)
    rim = (columns <= 13) & (delta >= 29)
    shade = np.where(rim[:, :, None], target, shade)
    patch[:] = np.rint(np.clip(patch*(1-alpha[:, :, None])+shade*alpha[:, :, None], 0, 255)).astype(np.uint8)
    return int(accepted.sum())


def repair_practical_side(
    context: np.ndarray, limits: np.ndarray, protected: np.ndarray, shadows: list[Fingertip], reference: np.ndarray,
    protect_band: bool, settings: Settings,
) -> tuple[np.ndarray, dict[str, int], dict[str, int], int, np.ndarray]:
    height = len(limits)
    span = min(context.shape[1], int(limits.max())+min(settings.inset, 10))
    original = context[:, :span]
    output = original.copy()
    used_limits = limits.copy()
    reach = max(8, min(26, round(context.shape[1]*.095)))
    shapes = {}
    if not protect_band:
        depth = min(span, max(5, round(context.shape[1]*.038)))
        gray = cv2.cvtColor(context[:, :3*depth], cv2.COLOR_BGR2GRAY)
        around = np.median(context[:, 2*depth:3*depth], axis=1).astype(np.float32)
        around_gray = around @ np.array((.114, .587, .299))
        eligible = np.arange(depth)[None, :] < limits[:, None]
        dark = (around_gray[:, None]-gray[:, :depth] >= 26) & eligible
        dark &= (gray[:, depth:2*depth].mean(axis=1) >= around_gray-14)[:, None]
        rim = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((25, 1), np.uint8))
        if rim.any():
            alpha = cv2.GaussianBlur(rim.astype(np.float32), (5, 7), .95)
            alpha = (np.maximum(rim, alpha)*eligible)[:, :, None]
            output[:, :depth] = np.rint(original[:, :depth]*(1-alpha)+around[:, None]*alpha).astype(np.uint8)
            shapes["rim"] = 1

    saved = fingers = deferred = missing_paper = textured = contacts = 0
    for shadow in shadows:
        core = shadow.core
        skin = core.kind == "skin"
        width = min(context.shape[1], core.x1+(3 if skin else 2)*reach)
        padding = (4 if skin else 2)*reach
        top, end = max(0, core.y0-padding), min(height, core.y1+padding)
        mask = np.zeros((end-top, width), bool)
        mask[core.y0-top:core.y1-top, :core.x1] = shadow.pixels
        contact = practical_contact_area(
            context[top:end, :width], mask, protected[top:end], settings.inset,
        ) if skin else np.zeros_like(mask)
        piece = context[top:end, :width]
        sample_at = core.x1+(max(7,reach//3) if skin else reach)
        adjacent = piece[:, sample_at:sample_at+reach]
        local = np.median(adjacent, axis=1).astype(np.float32)
        local_y = local @ np.array((.114, .587, .299))
        usable = (local_y >= (154 if protect_band and skin else 169))
        usable &= (np.ptp(local, axis=1) <= (65 if protect_band and skin else 47 if skin else 36))
        usable &= (local[:, 2]-local[:, 1] <= 15)
        if skin:
            safe_reference = limits[top:end] + settings.inset >= sample_at + 4
            usable &= safe_reference | ((local_y >= 243) & (np.ptp(local, axis=1) < 13))
            inner_at = core.x1+reach
            inner = np.median(piece[:, inner_at:inner_at+reach], axis=1).astype(np.float32)
            inner_y = inner @ np.array((.114, .587, .299))
            same_margin = limits[top:end]+settings.inset >= inner_at+reach
            inner_ok = same_margin & (inner_y >= 170) & (inner[:, 2]-inner[:, 1] <= 14)
            inner_ok &= (np.ptp(inner, axis=1) <= (65 if protect_band else 47))
            use_inner = inner_ok & (~usable | ((inner_y-local_y >= 5) & (inner_y-local_y <= 37)))
            local[use_inner] = inner[use_inner]
            usable |= use_inner
        good = np.flatnonzero(usable)
        if len(good) < max(13, len(local)*(.26 if skin else .55)):
            missing_paper += 1
            continue
        for channel in range(3):
            local[~usable, channel] = np.interp(np.flatnonzero(~usable), good, local[good, channel])
        smooth_rows = max(17, (core.y1-core.y0)*.11) if skin else 7
        colors = cv2.GaussianBlur(local[:, None], (1, 0), sigmaX=1, sigmaY=smooth_rows)
        distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
        darkness = cv2.cvtColor(colors, cv2.COLOR_BGR2GRAY) - cv2.cvtColor(piece, cv2.COLOR_BGR2GRAY)
        nearby = distance <= reach*.75
        if skin:
            reach_y = min(4*reach, max(2*reach, (core.y1-core.y0)//2))
            sweep = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*reach+1, 2*reach_y+1))
            nearby = cv2.dilate(mask.astype(np.uint8), sweep).astype(bool)
        writable = np.arange(width)[None, :] < limits[top:end, None]
        core_blocked = np.count_nonzero(mask & ~writable)
        max_blocked_core = .12*mask.sum()
        mask |= (darkness >= (23 if skin else 37)) & nearby
        blocked = np.count_nonzero(mask & ~writable)
        meets_guard = blocked > mask.sum()*.04
        if meets_guard and ((skin and blocked > mask.sum()*.45) or
                            (not skin and (blocked > mask.sum()*.16 or core_blocked > max_blocked_core))):
            deferred += 1
            continue
        if meets_guard and not skin:
            same_margin = unobstructed_margin(piece, mask, protected[top:end], core, reach)
            if same_margin is None:
                deferred += 1
                continue
            colors = same_margin
        donor_width = width
        width = min(width, span)
        distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
        donor_margin = np.arange(donor_width)[None, :] < limits[top:end, None]+settings.inset
        donor_margin &= (distance > min(8, reach*.5))
        replacing = mask & writable
        grain, coverage = nearby_paper_texture(piece, colors, donor_margin, replacing)
        if coverage >= .80 and np.any(grain):
            textured += 1
        distance = distance[:, :width]
        alpha = np.clip(1 - distance / reach, 0, 1)
        feather = 9 if skin else max(13, reach*.75)
        fade = practical_edge_taper(limits[top:end], width, feather) if blocked else writable[:, :width]
        alpha = (alpha*alpha*(3-2*alpha) * fade)[:, :, None]
        target = output[top:end, :width]
        recovered = np.clip(colors+grain[:, :width], 0, 255)
        target[:] = np.rint(target*(1-alpha)+recovered*alpha).astype(np.uint8)
        if skin:
            fingers += 1
            darkness = cv2.cvtColor(colors, cv2.COLOR_BGR2GRAY) - cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
            remaining = skin_color(target) & (darkness >= 11)
            matching = remaining & contact[:, :width]
            if matching.any():
                _, labels, boxes, _ = cv2.connectedComponentsWithStats(matching.astype(np.uint8))
                localized = (boxes[:, cv2.CC_STAT_AREA] >= 6)
                localized[0] = False
                matching = localized[labels]
                if matching.any():
                    local_fill = contact_paper_colors(
                        target, colors, grain[:, :width], remaining, protected[top:end],
                    )
                    radius = cv2.distanceTransform((~matching).astype(np.uint8), cv2.DIST_L2, 3)
                    halo = np.clip((3.5-radius)/2.5, 0, 1)
                    blend = halo * contact[:, :width] * (darkness >= 5)
                    active = blend > 0
                    alpha = blend[active, None]
                    target[active] = np.rint(target[active]*(1-alpha)+local_fill[active]*alpha).astype(np.uint8)
                    rows, cols = np.nonzero(active)
                    np.maximum.at(used_limits, top+rows, cols+1)
                    contacts += 1
            if meets_guard and np.count_nonzero(remaining & ~matching & mask[:, :width]) >= 18:
                deferred += 1
        else:
            saved += 1
            deferred += int(meets_guard)
    if fingers:
        shapes["finger"] = fingers
    if saved:
        shapes["edge_shadow"] = saved
    if textured:
        shapes["paper_texture"] = textured
    if contacts:
        shapes["edge_contact"] = contacts
    if not protect_band:
        shaded = repair_practical_shading(context, output, limits, settings)
        if shaded:
            shapes["binding_shade"] = shaded
    review = {"guard": deferred} if deferred else {}
    if missing_paper:
        review["paper"] = missing_paper
    if not protect_band and not review and span >= 30:
        width = min(span, 35)
        near_edge = cv2.cvtColor(output[:, :width], cv2.COLOR_BGR2GRAY)
        reference_y = reference @ np.array((.114, .587, .299))
        visible = ((reference_y[:, None] - near_edge) >= 40)
        visible &= np.arange(width)[None, :] < limits[:, None]
        substantial = (visible.sum(axis=1) >= min(18, width*.64)) & visible[:, :6].any(axis=1)
        if cv2.erode(substantial.astype(np.uint8)[:, None], np.ones((40, 1), np.uint8)).any():
            review["shape"] = 1
    changed = int(np.count_nonzero(np.any(output != original, axis=2)))
    return output, review, shapes, changed, used_limits


def obscured_rule(box: InkBox, side: int, page_width: int, gray: np.ndarray, paper_y: float,
                  objects: list[Fingertip]) -> bool:
    left = distance(box, side, page_width)
    right = left + box.x1 - box.x0
    for obj in objects:
        core = obj.core
        if not (core.y0 + 5 <= box.y0 and box.y1 <= core.y1 - 5 and right <= core.x1 + 9):
            continue
        observed = gray[box.y0:box.y1, left:right] < paper_y - 8
        if not observed.any():
            continue
        pad = 6
        footprint = cv2.dilate(np.pad(obj.pixels.astype(np.uint8), ((0, 0), (0, 2 * pad))),
                               np.ones((5, 2 * pad + 1), np.uint8))
        overlap = footprint[box.y0 - core.y0:box.y1 - core.y0, left:right].astype(bool)
        # Preserve a genuine rule continuing inward from the object.
        outside = observed & ~overlap
        if (outside.any(axis=0).sum() <= 6 and np.count_nonzero(outside) <= .12 * observed.sum()):
            return True
    return False


def limit_profile(limits: np.ndarray) -> list[tuple[int,int,int]]:
    changes = np.flatnonzero(limits[1:] != limits[:-1])+1
    ends = np.r_[changes,len(limits)]
    starts = np.r_[0,changes]
    return [(int(a),int(b),int(limits[a])) for a,b in zip(starts,ends)]


def reference_rows(
    context: np.ndarray, gray: np.ndarray, boundaries: np.ndarray, paper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = gray.shape
    x = np.arange(width, dtype=np.float32)[None,:]
    stop = boundaries[::2,None]
    paper_y = float(paper @ np.array((.114,.587,.299)))
    sample_color = context[::2,::2]
    sample_gray = gray[::2,::2]
    x = x[:,::2]
    neutral = (
        (sample_gray >= max(189,paper_y-14)) &
        (np.ptp(sample_color,axis=2) <= max(22,np.ptp(paper)+12))
    )
    # Reading paper farther inward does not widen the pixels we may write.
    primary = neutral & (x >= stop*.70) & (x < stop*.96) & (stop >= 12)
    nearby = neutral & (x >= stop*.72) & (x < stop+56) & (stop >= 8)
    ys, colors = [], []
    for start in range(0,height,40):
        lo,hi = max(0,start-12),min(height,start+52)
        rows = np.s_[(lo+1)//2:(hi+1)//2,:]
        usual = primary[rows]
        extended = nearby[rows]
        n1,n2 = np.count_nonzero(usual),np.count_nonzero(extended)
        if max(n1,n2) < 25:
            continue
        if n1 >= 25 and (n2 < 25 or np.median(sample_gray[rows][usual])+2 >= np.median(sample_gray[rows][extended])):
            selected = sample_color[rows][usual]
        else:
            selected = sample_color[rows][extended]
        ys.append((lo+hi)//2)
        colors.append(np.median(selected,axis=0))
    if not ys:
        return np.zeros((height,3),np.uint8),np.zeros(height,bool)
    rows = np.arange(height)
    ys = np.asarray(ys)
    colors = np.asarray(colors)
    blended = np.stack([np.interp(rows,ys,colors[:,c]) for c in range(3)],axis=1)
    closest = np.searchsorted(ys,rows)
    left = np.maximum(0,closest-1)
    right = np.minimum(len(ys)-1,closest)
    near = np.minimum(abs(rows-ys[left]),abs(rows-ys[right])) <= 78
    similar = np.max(abs(colors[left]-colors[right]),axis=1) <= 18
    return np.rint(blended).astype(np.uint8), near & similar


def seam_mask(
    dy: np.ndarray, dc: np.ndarray, enabled: np.ndarray, detected: list[InkBox],
    right: bool, page_width: int, settings: Settings,
) -> tuple[np.ndarray,int]:
    height,span=dy.shape
    marked=np.zeros_like(enabled)
    count=0
    weak=(dy>=settings.gray_delta)|(dc>=settings.color_delta)
    for box in detected:
        x0=distance(box,int(right),page_width)
        x1=x0+box.x1-box.x0
        if x0>=span:
            continue
        area=np.s_[max(0,box.y0-5):min(height,box.y1+5),max(0,x0-2):min(span,x1+2)]
        candidate=weak[area] & enabled[area]
        if np.count_nonzero(candidate)>=30:
            marked[area] |= candidate
            count+=1

    def trace_vertical(condition: np.ndarray, x_cap: int, max_width: int, margin: int) -> int:
        linked=cv2.morphologyEx(condition.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,1),np.uint8))
        linked=cv2.morphologyEx(linked,cv2.MORPH_OPEN,np.ones((25,1),np.uint8))
        _,labels,boxes,_=cv2.connectedComponentsWithStats(linked)
        traces=0
        for i,(x,y,w,h,area) in enumerate(boxes[1:],1):
            if x>x_cap or h<29 or area<29:
                continue
            runs=labels[y:y+h,x:x+w]==i
            if w>max_width and np.percentile(runs.sum(axis=1),90)>max_width:
                continue
            if (runs & condition[y:y+h,x:x+w]).any(axis=1).mean()<.62:
                continue
            d=min(labels.shape[1],x+w+margin)
            c=max(0,x-margin)
            core=labels[y:y+h,c:d]==i
            spread=cv2.dilate(core.astype(np.uint8),np.ones((1,2*margin+1),np.uint8)) if margin else core
            marked[y:y+h,c:d] |= spread.astype(bool) & enabled[y:y+h,c:d]
            traces+=1
        return traces

    # A vertical rim can belong to a component containing a wide shadow
    # or the horizontal bottom edge. Find the narrow run on its own.
    depth=min(13,span)
    narrow=((dy[:,:depth]>=max(24,settings.gray_delta+12)) |
            ((dc[:,:depth]>=max(16,settings.color_delta+6)) & (dy[:,:depth]>=10)))
    count+=trace_vertical(narrow & enabled[:,:depth],4,10,0)
    # A fold may start a few pixels in from a white outer fringe. Detect
    # the steep drop across the fold before applying low-frequency shading.
    depth=min(32,span)
    if depth>=8:
        fold=np.zeros((height,depth),dtype=bool)
        fold[:,5:]=((dy[:,5:depth]-dy[:,2:depth-3]>=10) & (dy[:,5:depth]>=15))
        count+=trace_vertical(fold & enabled[:,:depth],28,8,3)
    return marked,count


def residual_rim(
    patch: np.ndarray, output: np.ndarray, target_y: np.ndarray, enabled: np.ndarray, settings: Settings,
) -> tuple[np.ndarray, int]:
    depth = min(38, patch.shape[1])
    changed = np.any(output[:, :depth] != patch[:, :depth], axis=2)
    if not changed.any():
        return np.zeros_like(enabled), 0
    near_repair = cv2.dilate(changed.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    gray = cv2.cvtColor(output[:, :depth], cv2.COLOR_BGR2GRAY)
    visible = (target_y - gray >= max(18, settings.gray_delta + 8)) & enabled[:, :depth]
    linked = cv2.morphologyEx(visible.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 3), np.uint8))
    _, labels, parts, _ = cv2.connectedComponentsWithStats(linked)
    rim = np.zeros_like(enabled)
    count = 0
    for i, (x, y, w, h, area) in enumerate(parts[1:], 1):
        if not (x <= min(33, depth - 4) and h >= 28 and h >= 3 * w and area >= 38):
            continue
        region = np.s_[y:y+h, x:x+w]
        core = (labels[region] == i) & visible[region]
        rows = core.any(axis=1)
        if rows.mean() < .75 or np.percentile(core.sum(axis=1), 90) > 10:
            continue
        if (core & near_repair[region]).any(axis=1).sum() < .58 * rows.sum():
            continue
        rim[region] |= core
        count += 1
    return rim, count


def repair_finger_outline(
    context: np.ndarray, original: np.ndarray, output: np.ndarray, target: np.ndarray,
    enabled: np.ndarray, boundaries: np.ndarray, fingers: list[Fingertip],
    component_labels: np.ndarray, accepted: np.ndarray,
) -> int:
    """Clear the faint contour of an already repaired hand on uniform paper."""
    height, span = output.shape[:2]
    repaired = 0
    for finger in fingers:
        core = finger.core
        if core.x1 > span or core.y1-core.y0 < 40:
            continue
        original_core = original[core.y0:core.y1, :core.x1]
        corrected_core = output[core.y0:core.y1, :core.x1]
        if np.mean(skin_color(original_core)[finger.pixels]) < .58:
            continue
        gained = cv2.cvtColor(corrected_core, cv2.COLOR_BGR2GRAY).astype(np.int16)
        gained -= cv2.cvtColor(original_core, cv2.COLOR_BGR2GRAY)
        if np.mean(gained[finger.pixels] >= 9) < .45:
            continue

        reach_x = min(22, max(10, round(core.x1*.26)))
        reach_y = min(38, max(16, round((core.y1-core.y0)*.09)))
        width = min(span, core.x1+reach_x)
        top, bottom = max(0,core.y0-reach_y), min(height,core.y1+reach_y)
        start, stop = core.x1+8, min(context.shape[1],core.x1+38)
        if stop-start < 10:
            continue
        samples = context[top:bottom,start:stop]
        color = target[top:bottom].astype(np.int16)
        similar = np.max(np.abs(samples-color),axis=2) <= 3
        inside_paper = np.arange(start,stop)[None,:] < boundaries[top:bottom,None]
        clear = similar & inside_paper
        valid = (clear.sum(axis=1) >= max(8, round((stop-start)*.68)))
        valid &= np.min(color[:,0],axis=1) >= 237
        if not valid.any():
            continue

        mask = np.zeros((bottom-top,width), np.uint8)
        mask[core.y0-top:core.y1-top,:core.x1] = finger.pixels
        # The primary shape can contain a long pale shadow beyond the pixels
        # classified as warm skin. Follow it only when it shares the hand core.
        labels = component_labels[core.y0:core.y1,:core.x1][finger.pixels]
        counts = np.bincount(labels,minlength=len(accepted))
        related = (counts >= max(20, round(finger.pixels.sum()*.12))) & accepted.astype(bool)
        mask |= related[component_labels[top:bottom,:width]]
        halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*reach_x+1,2*reach_y+1))
        zone = cv2.dilate(mask,halo).astype(bool)
        piece = output[top:bottom,:width]
        # Choose an actual nearby paper pixel in each eligible row.
        difference = np.abs(samples-color).sum(axis=2)
        nearest = np.argmin(np.where(clear,difference,800),axis=1)
        paper = samples[np.arange(bottom-top),nearest][:,None]
        drop = paper.astype(np.int16)-piece
        flat_white = (paper.min(axis=2) >= 250)
        stain = (drop.max(axis=2) >= np.where(flat_white,1,4)) & (drop.min(axis=2) >= -2)
        matching = zone & stain & enabled[top:bottom,:width] & valid[:,None]
        if np.count_nonzero(matching) >= 24:
            piece[matching] = np.broadcast_to(paper,piece.shape)[matching]
            repaired += 1
    return repaired


def repair_side(
    context: np.ndarray, regular: np.ndarray, boundaries: np.ndarray, limits: np.ndarray,
    paper: np.ndarray, settings: Settings, corners: list[Corner], seams: list[InkBox],
    right: bool, page_width: int, fingers: list[Fingertip],
) -> tuple[np.ndarray, dict[str,int], dict[str,int], int, list[tuple[int,int]], int]:
    span = int(boundaries.max())
    patch = context[:,:span]
    xx = np.arange(span)[None,:]
    inside = xx < regular[:,None]
    writable = xx < limits[:,None]
    context_gray = cv2.cvtColor(context,cv2.COLOR_BGR2GRAY)
    y = context_gray[:,:span]
    target,ref_ok = reference_rows(context,context_gray,boundaries,paper)
    if not ref_ok.any():
        review = {"paper":1} if span >= 23 and ((y < 222) & writable).any() else {}
        return patch,review,{},0,[],0

    target = target[:,None]
    target_y = cv2.cvtColor(target,cv2.COLOR_BGR2GRAY).astype(np.int16)
    dy = target_y-y
    chroma = cv2.cvtColor(patch,cv2.COLOR_BGR2Lab)[:,:,1:].astype(np.int16)
    target_chroma = cv2.cvtColor(target,cv2.COLOR_BGR2Lab)[:,:,1:].astype(np.int16)
    delta = chroma-target_chroma
    dc = np.sqrt(np.square(delta,dtype=np.int32).sum(axis=2,dtype=np.int32))
    corner_zone = np.zeros_like(inside)
    corner_fill = np.zeros_like(inside)
    corner_ranges = []
    for corner in corners:
        width = min(span,corner.mask.shape[1])
        area = np.s_[corner.top:corner.bottom,:width]
        mask = corner.mask[:,:width]
        correction = mask & ((dy[area] >= max(4,settings.gray_delta-3)) | (dc[area] >= settings.color_delta))
        corner_zone[area] |= mask
        corner_fill[area] |= correction
        modified = correction & writable[area] & ref_ok[corner.top:corner.bottom,None]
        modified_rows = np.flatnonzero(modified.any(axis=1))
        if len(modified_rows):
            corner_ranges.append((corner.top+int(modified_rows[0]),corner.top+int(modified_rows[-1])+1))
    enabled = writable & ref_ok[:,None] & ((xx < np.maximum(0,regular-settings.inset)[:,None]) | corner_zone)
    seam_fill,seam_count = seam_mask(dy,dc,enabled,seams,right,page_width,settings)

    # Classify the complete component against actual ink, before applying the
    # adjustable safety inset or filling any thin traces found inside it.
    core = (dy >= settings.gray_delta) | (dc >= settings.color_delta)
    seed = core & inside & ref_ok[:,None] & ~corner_zone
    joined = cv2.morphologyEx(seed.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,3),np.uint8))
    joined &= inside & ~corner_zone
    _,labels,stats,_ = cv2.connectedComponentsWithStats(joined)
    fill_ids,tone_ids = [],[]
    deferred = []
    review = {"paper":1} if np.count_nonzero((y < 222) & writable & ~ref_ok[:,None]) >= 35 else {}
    shapes = {"line":0,"covering":0,"shade":0,"corner":len(corner_ranges),"seam":seam_count}
    for key,(x0,y0,bw,bh,area) in enumerate(stats[1:],1):
        if area < 28 or bh < 6:
            continue
        box = np.s_[y0:y0+bh,x0:x0+bw]
        mask = labels[box] == key
        if not (mask & enabled[box]).any():
            continue
        guard = (xx[:,x0:x0+bw] >= regular[y0:y0+bh,None]-2) & mask
        against_ink = np.count_nonzero(guard) >= max(6,int(area*.09))
        solid = float(np.median(dy[box][mask]))
        tint = float(np.median(dc[box][mask]))
        close = x0 <= max(9,min(22,span//5))
        line = close and bw <= 23 and bh >= 25 and bh >= 2*bw
        if not line and close and bh >= 50 and bh >= 2*bw and bw <= 55:
            per_row = mask.sum(axis=1)
            rows = per_row > 0
            line = rows.mean() >= .85 and float(np.percentile(per_row[rows],80)) <= 23
        if not line and x0 <= 32 and bw <= 7 and bh >= max(32,5*bw):
            line = mask.any(axis=1).mean() >= .84
        opaque = close and area >= 75 and bh >= 23 and (solid >= 85 or tint >= 19)
        smooth = area >= 42 and min(bw,bh) >= 7 and (close or solid < 40)
        # Printed ink can meet a candidate. Only a strongly edge-connected
        # opaque stain may be partially filled at an actual ink stop.
        if against_ink and not (opaque and x0 <= 5 and area >= 250 and bh >= 35):
            deferred.append(("guard",key))
            continue
        if line or opaque:
            fill_ids.append(key)
            shapes["line" if line else "covering"] += 1
            if against_ink:
                deferred.append(("guard",key))
        elif smooth and solid >= settings.gray_delta*.65 and tint < 20:
            tone_ids.append(key)
            shapes["shade"] += 1
        elif area >= 70:
            deferred.append(("shape",key))

    def weight(region: np.ndarray) -> np.ndarray:
        expanded = cv2.dilate(region,np.ones((5,5),np.uint8))
        alpha = np.maximum(region,cv2.GaussianBlur(expanded.astype(np.float32),(7,7),1.45))
        alpha *= enabled
        return alpha[:,:,None]

    accepted = np.zeros(len(stats),np.uint8)
    output = patch
    if tone_ids:
        accepted[tone_ids] = 1
        source = patch.astype(np.float32)
        background = cv2.GaussianBlur(patch,(0,0),3).astype(np.float32)
        # A photo shadow should fade continuously as it reaches a protected
        # row or inner edge. The physical page edge itself stays fully eligible.
        fade_width=max(12,min(26,round(span*.17)))
        distance_to_stop=cv2.distanceTransform(enabled.astype(np.uint8),cv2.DIST_L2,3)
        taper=np.clip((distance_to_stop-.9)/fade_width,0,1)
        difference = target.astype(np.float32)-background
        strength=weight(accepted[labels])*taper[:,:,None]
        output = np.rint(np.clip(source + strength*difference,0,255)).astype(np.uint8)
        accepted[tone_ids] = 0
    if fill_ids or corner_ranges or seam_count:
        accepted[fill_ids] = 1
        region = accepted[labels]
        region |= corner_fill | seam_fill
        alpha = weight(region)
        output = np.rint(output*(1-alpha)+target*alpha).astype(np.uint8)
    if output is not patch:
        rim, rim_count = residual_rim(patch, output, target_y, enabled, settings)
        if rim_count:
            alpha = weight(rim)
            output = np.rint(output * (1 - alpha) + target * alpha).astype(np.uint8)
            shapes["rim"] = rim_count
        accepted[tone_ids] = 1
        outlines = repair_finger_outline(
            context,patch,output,target,enabled,regular,fingers,labels,accepted,
        )
        if outlines:
            shapes["finger_outline"] = outlines
    minor = 0
    for reason,key in deferred:
        x0,y0,bw,bh,area_pixels = map(int,stats[key])
        area = np.s_[y0:y0+bh,x0:x0+bw]
        component = labels[area]==key
        mask = component & enabled[area]
        if reason=="guard" and x0<=8 and area_pixels>=250 and np.median(dc[area][component])>=19:
            # A sizeable edge-attached object may leave a visible piece on
            # the protected side of the inset. Keep that case actionable.
            mask |= component & inside[area] & ref_ok[y0:y0+bh,None]
        if output is patch:
            visible = (dy[area]>=24) | (dc[area]>=16)
        else:
            piece = output[area]
            brightness = target_y[y0:y0+bh]-cv2.cvtColor(piece,cv2.COLOR_BGR2GRAY)
            coloring = cv2.cvtColor(piece,cv2.COLOR_BGR2Lab)[:,:,1:].astype(np.int16)-target_chroma[y0:y0+bh]
            visible = (brightness>=24) | (np.square(coloring,dtype=np.int32).sum(axis=2)>=16**2)
        if np.count_nonzero(mask & visible) >= 85:
            review[reason] = review.get(reason,0)+1
        else:
            minor += 1
    changed = int(np.count_nonzero(np.any(output != patch,axis=2))) if output is not patch else 0
    return output,review,{k:v for k,v in shapes.items() if v},changed,corner_ranges,minor

def finish_paper_tone(image: np.ndarray, settings: Settings, result: Result) -> Result:
    if not settings.paper_tone:
        return result
    started = perf_counter()
    output, tone_changed, total_delta = repair_paper_tone(
        image, result.corrected, neutral_gray=settings.practical, side_bands=result.paper_bands,
    )
    result.timings["paper_tone"] = perf_counter() - started
    if tone_changed:
        result.paper_changed = tone_changed
        result.changed += total_delta
        result.corrected = output if result.changed else None
        if not result.changed:
            if result.status == "partial":
                result.status = "review"
            elif result.status == "corrected":
                result.status = "clean"
                result.note = "보정할 오염 기준을 충족한 영역이 없습니다."
        elif result.status in ("clean", "corrected"):
            result.note = ("여백 오염과 종이톤을 보정했습니다." if result.status == "corrected"
                           else "종이톤을 보정했습니다.")
            result.status = "corrected"
        elif result.status == "review":
            result.status = "partial"
    return result


def analyze(image: np.ndarray, settings: Settings, override: str = "") -> Result:
    h, w = image.shape[:2]
    if override == "cover":
        return Result("excluded", "사용자가 표지로 지정했습니다.", width=w, height=h)
    if override == "hold":
        return Result("review", "사용자가 보류로 지정했습니다.", width=w, height=h)
    begin = perf_counter()
    scale = min(1, ANALYSIS_WIDTH/w, ANALYSIS_HEIGHT/h)
    small = cv2.resize(image, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
    paper, bright, color = paper_color(small)
    if bright < .35 and color > .45:
        return Result("excluded", "컬러 표지·간지 후보입니다.", width=w, height=h,
                      timings={"geometry": perf_counter()-begin})
    if bright < .48 and not settings.practical:
        return Result("review", "안정적인 밝은 종이 배경을 찾지 못했습니다.", width=w, height=h,
                      timings={"geometry": perf_counter()-begin})

    # Footer is detected from native pixels without grayscaling the full page.
    folio = image_folio(image)
    if folio is None and not settings.practical:
        review = Result("review", "왼쪽·오른쪽 쪽번호 위치가 불분명합니다.", width=w, height=h,
                        timings={"geometry": perf_counter()-begin})
        return finish_paper_tone(image, settings, review)
    side = ("L", "R")[folio[0]] if folio is not None else ""
    small_gray = cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    fingers = (fingertips(image,w,paper),fingertips(image[:,::-1],w,paper))
    text = ink_boxes(small_gray,w,h)
    rules = rule_boxes(small_gray,w,h)
    seams = [box for box in rules if box.kind=="seam"]
    rules = [box for box in rules if box.kind!="seam"]
    if any(fingers):
        def on_finger(box: InkBox) -> bool:
            return any(fingertip_owns_mark(box,finger,edge,w)
                       for edge,parts in enumerate(fingers) for finger in parts)
        text = [box for box in text if not on_finger(box)]
        rules = [box for box in rules if not on_finger(box)]
    paper_y = float(paper @ np.array((.114, .587, .299)))
    for edge in (0, 1):
        candidates = [box for box in rules if box.kind == "hline"
                      and distance(box, edge, w) <= max(5, round(w * .009))
                      and box.x1 - box.x0 <= w * .10]
        if not candidates:
            continue
        scan_width = max(38, round(w * .12))
        context = image[:, :scan_width] if edge == 0 else image[:, -scan_width:][:, ::-1]
        gray = cv2.cvtColor(context, cv2.COLOR_BGR2GRAY)
        objects = fingers[edge] + edge_obstructions(gray, paper_y, w)
        rejected = {box for box in candidates if obscured_rule(box, edge, w, gray, paper_y, objects)}
        if rejected:
            rules = [box for box in rules if box not in rejected]
    panels = panel_boxes(small_gray,w,h,paper)
    marks = text+rules+panels
    anchor = ""
    bands = (0, 0)
    if settings.practical:
        bands = practical_bands(small,w)
        marks += practical_red_marks(small,w,h)
        if not (text or rules):
            review = Result("review", "인쇄 영역 경계를 찾지 못했습니다.", side, w, h, paper_bands=bands,
                            timings={"geometry": perf_counter()-begin})
            return finish_paper_tone(image, settings, review)
        boundaries = (round(w*.168), round(w*.168))
    else:
        outside, folio_inset = folio
        gutter = locate_gutter(text,rules,1-outside,w,h)
        if outside == 0:
            boundaries = folio_inset,gutter
        else:
            outer,anchor = locate_right_outer(text,rules,panels,w,h)
            boundaries = gutter,outer
    if folio is not None and (settings.practical or side == "R"):
        outside, folio_inset = folio
        x = folio_inset if outside == 0 else w-folio_inset-1
        # Protect a slender page number that did not join a text component.
        marks.append(InkBox(x,x+1,round(h*.937),round(h*.987),"folio"))
    geometry_time = perf_counter()-begin
    begin = perf_counter()
    result = Result("clean", "보정할 오염 기준을 충족한 영역이 없습니다.", side, w, h,
                    *boundaries, *(max(0,b-settings.inset) if b is not None else None for b in boundaries))
    result.right_anchor = anchor
    result.paper_bands = bands
    for edge,boundary in enumerate(boundaries):
        edge_name = "left" if edge == 0 else "right"
        if boundary is None:
            reason = "outer" if side=="R" and edge==1 else "gutter"
            result.review_reasons[edge_name+":"+reason] = 1
            continue
        context_width = min(w//3,max(boundary,round(w*.072))+settings.inset+56)
        context = image[:,:context_width] if edge == 0 else image[:,-context_width:][:,::-1]
        shadows = []
        if settings.practical:
            shadows, reference = practical_shadows(context,w)
        corners = [] if settings.practical else edge_corners(context,w,paper,settings)
        if not corners and boundary <= settings.inset+4:
            continue
        marks_to_protect = [box for box in marks
                            if not any(corner_owns_mark(box,corner,edge,w) for corner in corners)]
        if shadows:
            gray = cv2.cvtColor(context,cv2.COLOR_BGR2GRAY)
            skins = [shadow for shadow in shadows if shadow.core.kind == "skin"]
            marks_to_protect = [
                box for box in marks_to_protect
                if not (box.kind == "text" and
                        any(fingertip_owns_mark(box,shadow,edge,w) for shadow in shadows))
                and not (box.kind in ("hline","vline") and
                         obscured_rule(box,edge,w,gray,paper_y,shadows))
                and not (box.kind == "red" and any(skin_owns_red(box,skin,edge,w) for skin in skins))
            ]
            if skins:
                marks_to_protect = [
                    trimmed for box in marks_to_protect
                    if (trimmed := trim_skin_rule(box,skins,gray,edge,w)) is not None
                ]

        row_ceiling = np.full(h,boundary,dtype=np.int32)
        # Only at a verified corner, use the local blank space rather than
        # the gutter limit set by text much farther down the page.
        for corner in corners:
            widened = min(context_width-16,
                          corner.mask.shape[1]+settings.inset+4)
            span = slice(max(0,corner.top-5),min(h,corner.bottom+5))
            row_ceiling[span] = np.maximum(row_ceiling[span],widened)
        regular = row_limits(marks_to_protect,edge,w,h,boundary,0)
        protected = row_limits(marks_to_protect,edge,w,h,row_ceiling,0) if corners else regular
        limits = np.maximum(0,protected-settings.inset)
        if bands[edge]:
            allowed = np.zeros(h, dtype=bool)
            for shadow in shadows:
                padding = 104 if shadow.core.kind == "skin" else 52
                allowed[max(0,shadow.core.y0-padding):min(h,shadow.core.y1+padding)] = True
            limits[~allowed] = 0
        if int(limits.max()) >= 5:
            if settings.practical:
                after,review,shapes,changed,limits = repair_practical_side(
                    context,limits,protected,shadows,reference,bool(bands[edge]),settings,
                )
                used_corners,minor = [],0
            else:
                after,review,shapes,changed,used_corners,minor = repair_side(
                    context,regular,protected,limits,paper,settings,corners,seams,edge==1,w,fingers[edge],
                )
        else:
            review,shapes,changed,used_corners,minor = {},{},0,[],0
        profile = limit_profile(limits)
        if edge == 0:
            result.left_profile = profile
        else:
            result.right_profile = profile
        result.minor_candidates += minor
        for reason,count in review.items():
            result.review_reasons[edge_name+":"+reason] = count
        result.corners.extend((edge_name,a,b) for a,b in used_corners)
        if changed:
            if result.corrected is None:
                result.corrected = image.copy()
            span = after.shape[1]
            region = np.s_[:,:span] if edge == 0 else np.s_[:,-span:]
            result.corrected[region] = after if edge == 0 else after[:,::-1]
            result.changed += changed
            for shape,count in shapes.items():
                result.shapes[shape] = result.shapes.get(shape,0)+count
    result.review_regions = sum(result.review_reasons.values())
    if result.review_regions:
        result.status = "partial" if result.changed else "review"
        details = []
        for key,count in result.review_reasons.items():
            edge,reason = key.split(":")
            label = "왼쪽" if edge=="left" else "오른쪽"
            details.append(f"{label} {REVIEW_LABELS[reason]} {count}곳")
        result.note = "검토 · "+", ".join(details)
    elif result.changed:
        result.status = "corrected"
        result.note = "여백 오염 영역만 보정했습니다."
    result.timings.update(geometry=geometry_time, repair=perf_counter()-begin)
    return finish_paper_tone(image, settings, result)
