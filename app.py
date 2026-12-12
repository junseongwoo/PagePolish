from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageTk

import batch
from engine import ANCHOR_LABELS, BLEED_LABELS, RESTORE_LABELS, STATUS_LABELS, VERSION, Settings, read_and_analyze, read_image
import cv2
from restore import device_name


INK = "#14312c"
DARK = "#153f36"
TEAL = "#08705c"
PALE = "#e8f0e9"
BACKGROUND = "#f1f5ef"
PAPER = "#ffffff"
MUTED = "#4e6861"
LINE = "#d4e0d6"
FONT = "Malgun Gothic"
FILTERS = {
    "전체": None, "검토 필요": {"review", "partial"}, "보정됨": {"corrected", "partial"},
    "표지 제외": {"excluded"}, "정상": {"clean"}, "오류": {"error"}, "대기": {"waiting"},
}
RESTORE_CHOICES = {label: key for key, label in RESTORE_LABELS.items()}
VIEWS = ("전체 페이지", "왼쪽 엣지 확대", "오른쪽 엣지 확대")


def document_path() -> Path:
    bundled = Path(getattr(sys,"_MEIPASS",Path(__file__).resolve().parent)) / "desktop-algorithm.html"
    if bundled.is_file():
        return bundled
    project = Path(__file__).resolve().parents[1]
    local_document = project / "edge-analysis" / bundled.name
    if local_document.is_file():
        return local_document
    return project.with_name(f"{project.name}-archive") / "edge-analysis" / bundled.name


def place_window(root: tk.Tk) -> None:
    left, top, right, bottom = 0, 0, root.winfo_screenwidth(), root.winfo_screenheight()
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        area = wintypes.RECT()
        if ctypes.windll.user32.SystemParametersInfoW(48,0,ctypes.byref(area),0):
            left,top,right,bottom = area.left,area.top,area.right,area.bottom
    region_width,region_height=right-left,bottom-top
    width=min(1260,region_width-36)
    height=min(860,region_height-64)
    root.minsize(min(980,width),min(690,height))
    x=left+(region_width-width)//2
    y=top+(region_height-height-34)//2
    root.geometry(f"{width}x{height}{x:+d}{y:+d}")


def launch_path(path: Path) -> None:
    try:
        os.startfile(str(path))
    except OSError as exc:
        messagebox.showerror("열 수 없습니다",str(exc))


def draw_guides(photo: Image.Image, record: dict) -> None:
    draw = ImageDraw.Draw(photo)
    w,h = photo.size
    for edge, tint in (("left", "#15866e"), ("right", "#327ab4")):
        detected = record.get(edge + "_boundary")
        allowed = record.get(edge + "_limit")
        if detected is None or allowed is None:
            continue
        position = detected if edge=="left" else w-detected-1
        applied = allowed if edge=="left" else w-allowed-1
        for y in range(0,h,16):
            draw.line((position,y,position,y+7),fill="#617b75",width=2)
        profile = record.get(edge+"_profile")
        if not profile:
            draw.line((applied,0,applied,h),fill=tint,width=3)
            continue
        points = []
        for start,end,depth in profile:
            x = depth if edge=="left" else w-depth-1
            points.extend(((x,start),(x,end)))
        draw.line(points,fill=tint,width=3)


class _Cache:
    """최근에 읽은 페이지를 기억해 ←/→로 오갈 때 디스크 읽기·PNG 해독·미리보기 계산을 다시 하지 않는다.
    파일의 수정 시각·크기를 키에 넣으므로 다시 보정해 파일이 바뀌면 자동으로 새로 읽는다."""
    def __init__(self, limit):
        self.limit = limit
        self.items = {}
        self.lock = threading.Lock()

    def get(self, key, make):
        with self.lock:
            if key in self.items:
                value = self.items.pop(key)
                self.items[key] = value                      # 최근 사용으로 갱신
                return value
        value = make()                                       # 잠금 밖에서 계산 (미리 읽기와 동시에 돌 수 있게)
        with self.lock:
            self.items[key] = value
            while len(self.items) > self.limit:
                self.items.pop(next(iter(self.items)))
        return value


_IMAGES = _Cache(24)         # 원본·보정본 해독 결과 (페이지 12장 앞뒤 분량)
_ESTIMATES = _Cache(6)       # 아직 저장 결과가 없는 페이지의 미리보기 계산 결과


def _stamp(path: Path):
    st = path.stat()
    return str(path), st.st_mtime_ns, st.st_size


def cached_image(path: Path) -> np.ndarray:
    return _IMAGES.get(("img",) + _stamp(path), lambda: read_image(path))


def page_arrays(job, settings, override, previous, directory, rears=None):
    """(원본, 보정본, 기록) — 저장된 결과가 있으면 파일에서, 없으면 미리보기 계산으로."""
    if previous is not None:
        original = cached_image(job.source)
        changed = previous.get("changed",0)
        fixed = cached_image(directory/"pages"/previous["file"]) if changed else original
        return original, fixed, previous
    prev_rear, next_rear = rears or (None, None)
    reverse_paths = (prev_rear.source if prev_rear else None, next_rear.source if next_rear else None)
    key = ("est",) + _stamp(job.source) + (repr(settings), override,
           tuple(_stamp(p) if p else None for p in reverse_paths))
    def make():
        original, estimate = read_and_analyze(job.source, settings, override, reverse_paths)
        fixed = estimate.corrected if estimate.corrected is not None else original
        return original, fixed, estimate.record()
    return _ESTIMATES.get(key, make)


def preview_render(job, settings, override, previous, directory, view, overlays, size, rears=None):
    original, fixed, result = page_arrays(job, settings, override, previous, directory, rears)
    h,w = original.shape[:2]
    full = (original, fixed)                     # 자세히 보기 창용 원본 해상도 (고화질이면 보정본은 2배)
    if fixed.shape[:2] != (h,w):
        # 고화질(2배) 결과는 비교·확대 화면에서 원본 크기로 맞춘다
        fixed = cv2.resize(fixed,(w,h),interpolation=cv2.INTER_AREA)
    focus = (0,0,w,h)
    if view != VIEWS[0]:
        left = view == VIEWS[1]
        dx, dy = round(w*.24), round(h*.31)
        x0 = 0 if left else w-dx
        center = h//2
        if fixed is not original:
            subset = np.s_[:,x0:x0+dx]
            change_y = np.any(original[subset]!=fixed[subset],axis=2).sum(axis=1)
            if change_y.any():
                csum = np.r_[0, np.cumsum(change_y)]
                length = min(h,dy)
                center = int(np.argmax(csum[length:]-csum[:-length])) + length//2
        edge_name = "left" if left else "right"
        corners = [(start,end) for side,start,end in result.get("corners",[]) if side==edge_name]
        if corners:
            start,end = max(corners,key=lambda c:c[1]-c[0])
            center = (start+end)//2
        top = min(h-dy,max(0,center-dy//2))
        focus = (x0,top,x0+dx,top+dy)
    frames = []
    x0,y0,x1,y1 = focus
    for arr in (original,fixed):
        if overlays:
            photo = Image.fromarray(np.ascontiguousarray(arr[:,:,::-1]))
            draw_guides(photo,result)
            photo = photo.crop(focus)
            photo.thumbnail(size, Image.Resampling.LANCZOS)
        else:
            # 안내선이 없으면 필요한 부분만 잘라 OpenCV로 줄인다 (전체 페이지를 PIL로 옮기지 않아 훨씬 빠름)
            crop = arr[y0:y1,x0:x1]
            scale = min(1.0, size[0]/crop.shape[1], size[1]/crop.shape[0])
            if scale < 1:
                crop = cv2.resize(crop,(max(1,round(crop.shape[1]*scale)),max(1,round(crop.shape[0]*scale))),
                                  interpolation=cv2.INTER_AREA)
            photo = Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
        frames.append(photo)
    return frames,result,previous is not None,full


class ZoomWindow:
    """원본과 보정 결과를 같은 위치·배율로 맞춰 보는 창.
    화면에 보이는 부분만 원본 해상도 배열에서 잘라 그때그때 다시 그리므로 확대해도 깨지지 않는다.
    (고화질 2배 결과는 자기 해상도 그대로 쓰므로 실제로 늘어난 픽셀을 볼 수 있다.)"""
    MIN, MAX = .05, 16.0

    def __init__(self, master, on_close=None, on_step=None):
        self.on_close = on_close
        self.on_step = on_step           # ←/→: 목록의 이전/다음 페이지 (delta -1/+1)
        self.win = tk.Toplevel(master)
        self.win.title("자세히 보기 — ←/→: 이전/다음 페이지 · 휠: 위아래 이동 · Shift+휠: 좌우 · Ctrl+휠: 확대/축소 · 드래그: 이동 · 0: 화면 맞춤 · 1: 100%")
        self.win.geometry("1400x900")
        self.win.configure(bg=PAPER)
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        bar = ttk.Frame(self.win, padding=(10, 8))
        bar.pack(fill="x")
        self.title = tk.StringVar()
        ttk.Label(bar, textvariable=self.title, font=(FONT, 10, "bold")).pack(side="left")
        self.zoom_text = tk.StringVar()
        for text, cmd in (("화면 맞춤 (0)", self.fit), ("100% (1)", lambda: self.set_zoom(1.0)),
                          ("200% (2)", lambda: self.set_zoom(2.0)), ("400% (4)", lambda: self.set_zoom(4.0))):
            ttk.Button(bar, text=text, command=cmd).pack(side="right", padx=(6, 0))
        self.smooth = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="부드럽게 확대", variable=self.smooth, command=self.redraw).pack(side="right", padx=(12, 0))
        ttk.Label(bar, textvariable=self.zoom_text, style="Muted.TLabel").pack(side="right", padx=(12, 0))
        body = ttk.Frame(self.win, padding=(10, 0, 10, 10))
        body.pack(fill="both", expand=True)
        body.columnconfigure((0, 1), weight=1, uniform="z")
        body.rowconfigure(1, weight=1)
        self.labels = []
        self.canvases = []
        for i, label in enumerate(("원본", "보정 결과")):
            var = tk.StringVar(value=label)
            self.labels.append(var)
            ttk.Label(body, textvariable=var, font=(FONT, 9, "bold"), style="Muted.TLabel").grid(row=0, column=i, sticky="w", padx=4, pady=(0, 4))
            c = tk.Canvas(body, bg="#d9d6d0", highlightthickness=0, cursor="fleur")
            c.grid(row=1, column=i, sticky="nsew", padx=4)
            c.bind("<Configure>", lambda _e: self.resized())
            c.bind("<ButtonPress-1>", self.drag_start)
            c.bind("<B1-Motion>", self.drag_move)
            c.bind("<MouseWheel>", self.wheel)                     # Windows / macOS
            c.bind("<Button-4>", lambda e: self.wheel(e, 120))     # Linux
            c.bind("<Button-5>", lambda e: self.wheel(e, -120))
            self.canvases.append(c)
        for key, cmd in (("0", self.fit), ("1", lambda: self.set_zoom(1.0)), ("2", lambda: self.set_zoom(2.0)),
                         ("4", lambda: self.set_zoom(4.0)), ("<Home>", self.top),
                         ("<Next>", lambda: self.pan(0, .85)), ("<Prior>", lambda: self.pan(0, -.85)),
                         ("<Down>", lambda: self.pan(0, .15)), ("<Up>", lambda: self.pan(0, -.15)),
                         ("<Shift-Right>", lambda: self.pan(.15, 0)), ("<Shift-Left>", lambda: self.pan(-.15, 0))):
            self.win.bind(key, lambda _e, f=cmd: f())
        # ←/→는 페이지 넘기기 (좌우 이동은 Shift+←/→, Shift+휠, 드래그)
        self.win.bind("<Left>", lambda _e: self.step(-1))
        self.win.bind("<Right>", lambda _e: self.step(1))
        self.images = [None, None]       # BGR 배열
        self.photos = [None, None]
        self.zoom = 1.0                  # 원본 픽셀 1개가 화면 몇 픽셀인지
        self.cx = self.cy = 0.0          # 화면 가운데가 가리키는 원본 좌표
        self.pending = None
        self.drag = None
        self.first = True
        self.fitted = False              # 화면 맞춤 상태면 창 크기가 바뀔 때 다시 맞춘다
        self.name = None

    def step(self, delta):
        if self.on_step:
            self.on_step(delta)
        return "break"

    def loading(self, name):
        """←/→로 고른 페이지를 읽는 동안 제목에 표시한다. 그림은 미리보기가 끝나면 바뀐다."""
        self.title.set(f"{name}  (불러오는 중…)")

    def resized(self):
        if self.fitted:
            self.fit()
        else:
            self.schedule()

    def lift(self):
        self.win.deiconify()
        self.win.lift()
        self.win.focus_force()

    def close(self):
        self.win.destroy()
        if self.on_close:
            self.on_close()

    def set_images(self, original, fixed, name=""):
        self.name = name
        self.images = [original, fixed]  # BGR 그대로 보관, 그릴 부분만 RGB로 바꾼다 (페이지 넘길 때 전체 복사 없음)
        h, w = original.shape[:2]
        fh, fw = fixed.shape[:2]
        self.title.set(name)
        self.labels[0].set(f"원본  {w}×{h}")
        extra = "  (고화질 2배)" if fw != w else ""
        self.labels[1].set(f"보정 결과  {fw}×{fh}{extra}")
        if self.first or self.fitted:
            # 처음 열면 페이지 전체가 보이게 화면 맞춤. 맞춤 상태로 페이지를 넘기면 새 페이지도 맞춘다
            # (창이 아직 그려지기 전이면 크기가 정해질 때 <Configure>에서 다시 맞춘다)
            self.first = False
            self.win.update_idletasks()
            self.fit()
        else:
            # 확대해 둔 상태면 다른 페이지로 바꿔도 배율·위치를 유지해 같은 자리를 비교할 수 있게 한다
            self.schedule()

    def view_size(self):
        c = self.canvases[0]
        return max(50, c.winfo_width()), max(50, c.winfo_height())

    def fit(self):
        if self.images[0] is None:
            return
        h, w = self.images[0].shape[:2]
        vw, vh = self.view_size()
        self.zoom = min(vw / w, vh / h)
        self.cx, self.cy = w / 2, h / 2
        self.fitted = True
        self.schedule()

    def set_zoom(self, zoom, anchor=None):
        if self.images[0] is None:
            return
        zoom = min(self.MAX, max(self.MIN, zoom))
        self.fitted = False
        if anchor is not None:                                   # 커서 아래 지점을 고정한 채 확대
            ax, ay = anchor
            vw, vh = self.view_size()
            px = self.cx + (ax - vw / 2) / self.zoom
            py = self.cy + (ay - vh / 2) / self.zoom
            self.cx = px - (ax - vw / 2) / zoom
            self.cy = py - (ay - vh / 2) / zoom
        self.zoom = zoom
        self.schedule()

    def top(self):
        if self.images[0] is None:
            return
        w = self.images[0].shape[1]
        vw, vh = self.view_size()
        self.cx = w / 2 if w * self.zoom <= vw else vw / 2 / self.zoom
        self.cy = vh / 2 / self.zoom
        self.schedule()

    def pan(self, fx, fy):
        vw, vh = self.view_size()
        self.cx += fx * vw / self.zoom
        self.cy += fy * vh / self.zoom
        self.schedule()

    def wheel(self, event, delta=None):
        step = (delta if delta is not None else event.delta)
        ctrl = bool(event.state & 0x0004)
        shift = bool(event.state & 0x0001)
        if ctrl:                                                  # Ctrl+휠: 커서 기준 확대/축소
            factor = 1.25 if step > 0 else 1 / 1.25
            self.set_zoom(self.zoom * factor, (event.x, event.y))
        elif shift:                                               # Shift+휠: 좌우 이동
            self.pan(-.12 if step > 0 else .12, 0)
        else:                                                     # 휠: 위아래 이동 (페이지 읽듯이)
            self.pan(0, -.12 if step > 0 else .12)

    def drag_start(self, event):
        self.drag = (event.x, event.y, self.cx, self.cy)

    def drag_move(self, event):
        if not self.drag:
            return
        x, y, cx, cy = self.drag
        self.cx = cx - (event.x - x) / self.zoom
        self.cy = cy - (event.y - y) / self.zoom
        self.schedule()

    def schedule(self):
        if self.pending is None:
            self.pending = self.win.after(15, self.redraw)

    def render(self, image, scale, vw, vh):
        """원본 좌표계의 현재 시야를, 이 이미지(scale배 해상도) 자체 픽셀에서 잘라 화면 크기로 만든다."""
        H, W = image.shape[:2]
        z = self.zoom / scale                                    # 이 이미지 픽셀 1개 → 화면 픽셀
        x0 = self.cx * scale - vw / 2 / z
        y0 = self.cy * scale - vh / 2 / z
        sx0, sy0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
        sx1, sy1 = min(W, int(np.ceil(x0 + vw / z)) + 1), min(H, int(np.ceil(y0 + vh / z)) + 1)
        if sx1 <= sx0 or sy1 <= sy0:
            return None, 0, 0
        crop = image[sy0:sy1, sx0:sx1]
        dw = max(1, round((sx1 - sx0) * z))
        dh = max(1, round((sy1 - sy0) * z))
        if z < 1:
            method = cv2.INTER_AREA
        else:
            method = cv2.INTER_LANCZOS4 if self.smooth.get() else cv2.INTER_NEAREST
        out = cv2.cvtColor(cv2.resize(crop, (dw, dh), interpolation=method), cv2.COLOR_BGR2RGB)
        return out, round((sx0 - x0) * z), round((sy0 - y0) * z)

    def redraw(self):
        self.pending = None
        if self.images[0] is None:
            return
        h, w = self.images[0].shape[:2]
        # 시야가 이미지 밖으로 너무 나가지 않게
        vw, vh = self.view_size()
        hx, hy = vw / 2 / self.zoom, vh / 2 / self.zoom           # 화면 반쪽이 원본 몇 픽셀인지
        self.cx = w / 2 if 2 * hx >= w else min(max(self.cx, hx), w - hx)
        self.cy = h / 2 if 2 * hy >= h else min(max(self.cy, hy), h - hy)
        for i, (canvas, image) in enumerate(zip(self.canvases, self.images)):
            scale = image.shape[1] / w
            out, ox, oy = self.render(image, scale, vw, vh)
            canvas.delete("all")
            if out is None:
                continue
            self.photos[i] = ImageTk.PhotoImage(Image.fromarray(out))
            canvas.create_image(ox, oy, image=self.photos[i], anchor="nw")
        self.zoom_text.set(f"원본 기준 {self.zoom * 100:.0f}%")


class ScanEdge:
    def __init__(self, root: tk.Tk, initial_source: Path | None, initial_output: Path | None):
        self.root = root
        self.root.title(f"Scan Edge {VERSION} — 책 가장자리 보정")
        self.root.configure(bg=BACKGROUND)
        place_window(root)
        self.root.protocol("WM_DELETE_WINDOW",self.close)
        self.install_style()

        self.events: queue.Queue = queue.Queue()
        self.preview_pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix="edge-preview")
        self.prefetch_pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix="edge-prefetch")
        self.prefetch_futures = []
        self.step_direction = 1
        self.preview_token = 0
        self.preview_future = None
        self.preview_timer = None
        self.resize_timer = None
        self.rebuild_timer = None
        self.jobs = []
        self.by_name = {}
        self.records = {}
        self.overrides = {}
        self.rows = {}
        self.names_by_iid = {}
        self.directory = None
        self.stop_signal = None
        self.busy = ""
        self.closing = False
        self.manual_output = initial_output is not None
        self.selected = None
        self.stats = tk.StringVar(value="지원 형식  JPG · PNG · WEBP · BMP")
        self.activity = tk.StringVar(value="원본 이미지 폴더를 선택하세요.")
        self.page_info = tk.StringVar(value="목록에서 한 장을 선택하면 보정 결과를 비교할 수 있습니다.")
        self.selection_name = tk.StringVar(value="페이지 미리보기")
        self.queue_info = tk.StringVar(value="등록된 이미지 없음")
        self.source = tk.StringVar(value=str(initial_source or ""))
        self.output = tk.StringVar(value=str(initial_output or ""))
        self.inset = tk.StringVar(value="10")
        self.gray = tk.StringVar(value="8")
        self.color = tk.StringVar(value="8")
        self.paper_tone = tk.BooleanVar(value=False)
        self.showthrough = tk.BooleanVar(value=False)
        self.practical = tk.BooleanVar(value=False)
        self.restore = tk.StringVar(value=RESTORE_LABELS["off"])
        self.box_lift = tk.StringVar(value="0")
        self.keep_2x = tk.BooleanVar(value=True)
        self.workers = tk.StringVar(value=str(batch.default_workers()))
        self.search = tk.StringVar()
        self.filter = tk.StringVar(value="전체")
        self.view = tk.StringVar(value=VIEWS[0])
        self.overlays = tk.BooleanVar(value=False)
        self.full_arrays = None
        self.zoom_window = None
        self.build()
        self.search.trace_add("write",lambda *_:self.defer_rebuild())
        self.filter.trace_add("write",lambda *_:self.defer_rebuild())
        self.view.trace_add("write",lambda *_:self.request_preview())
        for var in (self.inset,self.gray,self.color,self.paper_tone,self.showthrough,self.practical,
                    self.restore,self.box_lift,self.keep_2x):
            var.trace_add("write",lambda *_:self.settings_changed())
        self.root.after(70,self.pump)
        if initial_source:
            self.root.after(160,self.load_catalog)

    def install_style(self):
        style=ttk.Style(self.root)
        style.theme_use("clam")
        self.root.option_add("*Font",(FONT,10))
        style.configure(".",font=(FONT,10),foreground=INK,background=BACKGROUND)
        style.configure("TLabel",background=BACKGROUND,foreground=INK)
        style.configure("Muted.TLabel",foreground=MUTED)
        style.configure("TButton",background=PAPER,foreground=INK,borderwidth=1,padding=(10,6))
        style.map("TButton",background=[("active",PALE),("disabled",BACKGROUND)])
        style.configure("Accent.TButton",background=TEAL,foreground=PAPER,padding=(16,7),borderwidth=0,font=(FONT,10,"bold"))
        style.map("Accent.TButton",background=[("active","#095c4d"),("disabled","#9eb8ae")],foreground=[("disabled",PAPER)])
        style.configure("Header.TButton",background="#25554a",foreground=PAPER,borderwidth=0,padding=(12,8))
        style.map("Header.TButton",background=[("active","#30685c")])
        style.configure("TEntry",fieldbackground=PAPER,bordercolor=LINE,insertcolor=INK,padding=5)
        style.configure("TSpinbox",fieldbackground=PAPER,bordercolor=LINE,insertcolor=INK,padding=3)
        style.configure("TCombobox",fieldbackground=PAPER,bordercolor=LINE,arrowsize=14,padding=4)
        style.map("TCombobox",fieldbackground=[("readonly",PAPER)])
        style.configure("Treeview",rowheight=28,font=(FONT,9),background=PAPER,fieldbackground=PAPER,
                        bordercolor=LINE,borderwidth=1)
        style.configure("Treeview.Heading",background=PALE,foreground=INK,font=(FONT,9,"bold"),padding=5)
        style.map("Treeview",background=[("selected","#cbe5d8")],foreground=[("selected",INK)])
        style.configure("Horizontal.TProgressbar",troughcolor="#dce8df",background=TEAL,
                        lightcolor=TEAL,darkcolor=TEAL,bordercolor="#dce8df",thickness=8)
        style.configure("TPanedwindow",background=BACKGROUND,sashthickness=8)

    def build(self):
        header = tk.Frame(self.root,bg=DARK)
        header.pack(fill="x")
        brand = tk.Frame(header,bg=DARK)
        brand.pack(side="left",padx=20,pady=(13,14))
        tk.Label(brand,text=f"Scan Edge {VERSION}",font=(FONT,21,"bold"),bg=DARK,fg=PAPER).pack(anchor="w")
        tk.Label(brand,text="책 스캔의 좌우 여백 보정",font=(FONT,9),bg=DARK,fg="#d5e8e1").pack(anchor="w")
        algorithm_document = document_path()
        if algorithm_document.is_file():
            ttk.Button(header,text="알고리즘 HTML",style="Header.TButton",command=lambda:launch_path(algorithm_document)).pack(side="right",padx=20)

        main = ttk.Frame(self.root,padding=(18,12,18,10))
        main.pack(fill="both",expand=True)
        paths = ttk.Frame(main)
        paths.pack(fill="x")
        paths.columnconfigure(1,weight=1)
        self.controls = []
        for row,(label,var,handler) in enumerate((("원본 폴더",self.source,self.choose_source),
                                                  ("저장 위치",self.output,self.choose_output))):
            ttk.Label(paths,text=label,width=9).grid(row=row,column=0,sticky="w",pady=3)
            field=ttk.Entry(paths,textvariable=var)
            field.grid(row=row,column=1,sticky="ew",padx=(3,8),pady=3)
            field.bind("<Return>",lambda _event:self.load_catalog())
            select=ttk.Button(paths,text="찾아보기",command=handler)
            select.grid(row=row,column=2,pady=3)
            self.controls.extend((field,select))
        scan_button=ttk.Button(paths,text="폴더 읽기",command=self.load_catalog)
        scan_button.grid(row=0,column=3,padx=(6,0))
        self.controls.append(scan_button)
        self.open_btn=ttk.Button(paths,text="결과 폴더",command=self.open_result,state="disabled")
        self.open_btn.grid(row=1,column=3,padx=(6,0))

        settings_bar=ttk.Frame(main)
        settings_bar.pack(fill="x",pady=(8,9))
        settings=ttk.Frame(settings_bar)
        settings.pack(side="left")
        for label,var,bounds in (
            ("안전 여유(px)",self.inset,(0,100)),("밝기 차이",self.gray,(3,45)),
            ("Lab 색차",self.color,(3,45)),("병렬 작업",self.workers,(1,batch.MAX_WORKERS)),
        ):
            ttk.Label(settings,text=label).pack(side="left",padx=(0,3))
            spin=ttk.Spinbox(settings,from_=bounds[0],to=bounds[1],textvariable=var,width=4)
            spin.pack(side="left",padx=(0,12))
            self.controls.append(spin)
        tone_check=ttk.Checkbutton(settings,text="종이톤 보정",variable=self.paper_tone)
        tone_check.pack(side="left",padx=(2,0))
        self.controls.append(tone_check)
        bleed_check=ttk.Checkbutton(settings,text="양면 비침 보정",variable=self.showthrough)
        bleed_check.pack(side="left",padx=(8,0))
        self.controls.append(bleed_check)
        practical_check=ttk.Checkbutton(settings,text="실기 책",variable=self.practical,
                                        command=self.select_practical)
        practical_check.pack(side="left",padx=(8,0))
        self.controls.append(practical_check)
        restore_bar=ttk.Frame(main)
        restore_bar.pack(fill="x",pady=(0,9))
        ttk.Label(restore_bar,text="추가 정리").pack(side="left",padx=(0,4))
        restore_box=ttk.Combobox(restore_bar,width=24,values=tuple(RESTORE_CHOICES),
                                 textvariable=self.restore,state="readonly")
        restore_box.pack(side="left",padx=(0,12))
        self.controls.append(restore_box)
        ttk.Label(restore_bar,text="회색 박스 밝기(%)").pack(side="left",padx=(0,3))
        lift_spin=ttk.Spinbox(restore_bar,from_=0,to=95,increment=5,textvariable=self.box_lift,width=4)
        lift_spin.pack(side="left",padx=(0,12))
        self.controls.append(lift_spin)
        keep_check=ttk.Checkbutton(restore_bar,text="고화질은 2배 크기로 저장",variable=self.keep_2x)
        keep_check.pack(side="left")
        self.controls.append(keep_check)
        ttk.Label(restore_bar,text=f"연산 장치: {device_name()}",style="Muted.TLabel").pack(side="right")
        self.start_btn=ttk.Button(settings_bar,text="일괄 보정 / 이어 실행",style="Accent.TButton",command=self.run_batch)
        self.start_btn.pack(side="right")
        self.controls.append(self.start_btn)
        self.stop_btn=ttk.Button(settings_bar,text="중단",state="disabled",command=self.stop)
        self.stop_btn.pack(side="right",padx=(4,7))

        self.progress=ttk.Progressbar(main,style="Horizontal.TProgressbar",maximum=1)
        self.progress.pack(fill="x",pady=(0,6))
        statbar=ttk.Frame(main)
        statbar.pack(fill="x",pady=(0,8))
        ttk.Label(statbar,textvariable=self.activity,font=(FONT,9,"bold")).pack(side="left")
        ttk.Label(statbar,textvariable=self.stats,style="Muted.TLabel",font=(FONT,9)).pack(side="right")

        split=ttk.Panedwindow(main,orient="horizontal")
        split.pack(fill="both",expand=True)
        sidebar=ttk.Frame(split,padding=(0,0,1,0),width=390)
        compare=ttk.Frame(split,padding=(5,0,0,0),width=650)
        split.add(sidebar,weight=1)
        split.add(compare,weight=3)
        controls=ttk.Frame(sidebar)
        controls.pack(fill="x",pady=(0,5))
        ttk.Label(controls,text="페이지 목록",font=(FONT,12,"bold")).pack(side="left")
        ttk.Label(controls,textvariable=self.queue_info,font=(FONT,8),style="Muted.TLabel").pack(side="right")
        filters=ttk.Frame(sidebar)
        filters.pack(fill="x",pady=(0,5))
        ttk.Label(filters,text="검색").pack(side="left",padx=(0,6))
        ttk.Entry(filters,textvariable=self.search,width=15).pack(side="left",fill="x",expand=True,padx=(0,6))
        chooser=ttk.Combobox(filters,width=10,values=tuple(FILTERS),textvariable=self.filter,state="readonly")
        chooser.pack(side="right")

        list_box=ttk.Frame(sidebar)
        list_box.pack(fill="both",expand=True)
        self.tree=ttk.Treeview(list_box,columns=("status","side"),show="tree headings",selectmode="browse")
        self.tree.heading("#0",text="파일")
        self.tree.heading("status",text="상태")
        self.tree.heading("side",text="책 위치")
        self.tree.column("#0",minwidth=124,width=196,stretch=True)
        self.tree.column("status",minwidth=91,width=98,stretch=False,anchor="center")
        self.tree.column("side",minwidth=55,width=58,stretch=False,anchor="center")
        for name,color in (("review","#894c21"),("partial","#894c21"),("excluded","#627169"),("error","#a03838")):
            self.tree.tag_configure(name,foreground=color)
        scroll=ttk.Scrollbar(list_box,orient="vertical",command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left",fill="both",expand=True)
        scroll.pack(side="right",fill="y")
        self.tree.bind("<<TreeviewSelect>>",self.select_page)
        actions=ttk.Frame(sidebar)
        actions.pack(fill="x",pady=(7,0))
        self.mark_buttons=[]
        for text,action in (("표지로 제외","cover"),("선택 장 보류","hold"),("자동 판정","")):
            button=ttk.Button(actions,text=text,command=lambda flag=action:self.mark(flag))
            button.pack(side="left",padx=(0,5))
            self.mark_buttons.append(button)
            button.configure(state="disabled")

        row=ttk.Frame(compare)
        row.pack(fill="x",pady=(0,5))
        ttk.Label(row,textvariable=self.selection_name,font=(FONT,11,"bold"),width=31).pack(side="left")
        ttk.Combobox(row,textvariable=self.view,values=VIEWS,state="readonly",width=15).pack(side="right")
        ttk.Checkbutton(row,text="경계선",variable=self.overlays,command=self.request_preview).pack(side="right",padx=(0,7))
        ttk.Button(row,text="자세히 보기",command=self.open_zoom).pack(side="right",padx=(0,7))
        previews=ttk.Frame(compare)
        previews.pack(fill="both",expand=True)
        previews.columnconfigure((0,1),weight=1,uniform="pages")
        previews.rowconfigure(1,weight=1)
        self.canvases=[]
        for i,label in enumerate(("원본","보정 결과")):
            ttk.Label(previews,text=label,font=(FONT,9,"bold"),style="Muted.TLabel").grid(row=0,column=i,sticky="w",padx=5,pady=(1,5))
            canvas=tk.Canvas(previews,bg=PAPER,highlightbackground=LINE,highlightthickness=1,width=245,height=300)
            canvas.grid(row=1,column=i,sticky="nsew",padx=4)
            self.canvases.append(canvas)
            canvas.bind("<Configure>",self.resize_preview)
            canvas.bind("<Double-Button-1>",lambda _e:self.open_zoom())
        info_bar=ttk.Frame(compare)
        info_bar.pack(fill="x",pady=(6,0))
        ttk.Label(info_bar,textvariable=self.page_info,style="Muted.TLabel",font=(FONT,8),
                  wraplength=660,justify="left").pack(side="left",anchor="w",fill="x",expand=True)
        ttk.Button(info_bar,text="미리보기 갱신",command=self.request_preview).pack(side="right",padx=(6,0))
        self.clear_preview("미리볼 페이지를 선택하세요")

    def paths(self):
        raw=self.source.get().strip()
        if not raw:
            raise ValueError("원본 폴더를 선택해 주세요.")
        source=Path(raw).expanduser().resolve()
        target=self.output.get().strip()
        output=(Path(target).expanduser() if target else source.parent/"Scan Edge 결과").resolve()
        self.output.set(str(output))
        return source,output

    def values(self):
        return Settings(int(self.inset.get()),int(self.gray.get()),int(self.color.get()),
                        paper_tone=self.paper_tone.get(), showthrough=self.showthrough.get(),
                        practical=self.practical.get(), restore=RESTORE_CHOICES.get(self.restore.get(),"off"),
                        box_lift=int(self.box_lift.get()), keep_2x=self.keep_2x.get())

    def select_practical(self):
        if self.practical.get():
            self.paper_tone.set(True)

    def choose_source(self):
        d=filedialog.askdirectory(parent=self.root,title="원본 이미지 폴더 선택")
        if d:
            self.source.set(d)
            if not self.manual_output:
                self.output.set(str(Path(d).parent/"Scan Edge 결과"))
            self.load_catalog()

    def choose_output(self):
        d=filedialog.askdirectory(parent=self.root,title="결과를 저장할 위치 선택")
        if d:
            self.output.set(d)
            self.manual_output=True
            if self.source.get().strip():
                self.load_catalog()

    def load_catalog(self):
        if self.busy:
            return
        try:
            source,output=self.paths()
            settings=self.values()
        except (ValueError,OSError) as exc:
            messagebox.showwarning("폴더 확인",str(exc),parent=self.root)
            return
        self.set_busy("scan")
        self.activity.set("원본 폴더와 이전 작업 기록을 읽는 중…")
        self.preview_token+=1

        def work():
            try:
                jobs,ignored=batch.scan(source,output)
                directory=batch.job_dir(source,output,settings)
                overrides=batch.read_overrides(source,output)
                prior=batch.history(directory,jobs,overrides,settings)
                self.events.put(("catalog",dict(jobs=jobs,ignored=ignored,directory=directory,prior=prior,overrides=overrides)))
            except Exception as exc:
                self.events.put(("fail",{"message":str(exc)}))
        threading.Thread(target=work,daemon=True,name="edge-catalog").start()

    def run_batch(self):
        if self.busy:
            return
        try:
            source,output=self.paths()
            settings=self.values()
            workers=int(self.workers.get())
            if not 1<=workers<=batch.MAX_WORKERS:
                raise ValueError(f"병렬 작업 수는 1–{batch.MAX_WORKERS} 사이여야 합니다.")
        except (ValueError,OSError) as exc:
            messagebox.showwarning("설정 확인",str(exc),parent=self.root)
            return
        self.stop_signal=threading.Event()
        self.set_busy("run")
        self.activity.set("처리할 페이지를 준비하는 중…")
        self.progress.configure(value=0)
        self.preview_token+=1
        if self.preview_future:
            self.preview_future.cancel()

        def work():
            try:
                summary=batch.run(source,output,settings,workers,self.stop_signal,
                                  lambda key,payload:self.events.put((key,payload)))
                self.events.put(("finished",summary))
            except Exception as exc:
                self.events.put(("fail",{"message":str(exc)}))
        threading.Thread(target=work,daemon=False,name="edge-batch").start()

    def set_busy(self, mode):
        self.busy=mode
        for control in self.controls:
            control.configure(state="disabled" if mode else "normal")
        self.stop_btn.configure(state="normal" if mode=="run" else "disabled")
        self.update_mark_buttons()

    def stop(self):
        if self.stop_signal:
            self.stop_signal.set()
            self.stop_btn.configure(state="disabled")
            self.activity.set("실행 중인 페이지를 저장하고 중단하는 중…")

    def close(self):
        if self.busy=="run":
            self.closing=True
            self.stop()
            return
        self.preview_pool.shutdown(wait=False,cancel_futures=True)
        self.prefetch_pool.shutdown(wait=False,cancel_futures=True)
        self.root.destroy()

    def open_result(self):
        if self.directory and self.directory.is_dir():
            pages=self.directory/"pages"
            launch_path(pages if pages.is_dir() else self.directory)

    def apply_catalog(self,payload):
        self.jobs=payload["jobs"]
        self.by_name={job.name:job for job in self.jobs}
        self.directory=payload["directory"]
        self.records=payload["prior"]
        if "overrides" in payload:
            self.overrides=payload["overrides"]
        self.open_btn.configure(state="normal" if self.directory.is_dir() else "disabled")
        self.progress.configure(maximum=max(1,len(self.jobs)),value=len(self.records))
        self.render_rows()
        self.update_stats()
        if self.jobs and not self.selected:
            job=self.jobs[0]
            if job.name in self.rows:
                self.tree.selection_set(self.rows[job.name])

    def pump(self):
        processed=0
        while processed<160:
            try:
                kind, data=self.events.get_nowait()
            except queue.Empty:
                break
            processed+=1
            if kind=="catalog":
                self.set_busy("")
                self.apply_catalog(data)
                self.activity.set(f"이미지 {len(self.jobs):,}장 · 이어서 건너뛸 장 {len(self.records):,}장 · 제외 파일 {data['ignored']:,}개")
            elif kind=="ready":
                self.apply_catalog(data)
                self.activity.set(f"{len(self.jobs):,}장 준비 · 이전 완료 {data['resumed']:,}장")
            elif kind=="page":
                job=data["job"]
                self.records[job.name]=data["result"]
                self.progress.configure(value=data["done"])
                rate=data["processed"]/max(.01,data["elapsed"])
                remain=(data["total"]-data["done"])/max(.01,rate)
                if not self.stop_signal.is_set():
                    self.activity.set(f"{data['done']:,} / {data['total']:,}장   ·   {rate:.1f}장/초   ·   남은 약 {round(remain):,}초")
                if self.filter.get()=="전체" and job.name in self.rows:
                    self.tree.item(self.rows[job.name],values=self.row_values(job.name),tags=(self.status(job.name),))
                elif self.filter.get()!="전체":
                    self.defer_rebuild()
            elif kind=="finished":
                self.set_busy("")
                self.open_btn.configure(state="normal")
                self.render_rows()
                self.update_stats()
                label="중단됨" if data["stopped"] else "작업 완료"
                self.activity.set(f"{label} · {data['done']:,} / {data['total']:,}장 · 이번 {data['processed']:,}장 · {data['elapsed']:.1f}초")
                if self.closing:
                    self.close()
                    return
                self.request_preview()
            elif kind=="fail":
                self.set_busy("")
                self.activity.set("작업을 계속할 수 없습니다.")
                if self.closing:
                    self.close()
                    return
                messagebox.showerror("작업 오류",data["message"],parent=self.root)
            elif kind=="preview" and data["id"]==self.preview_token:
                if "message" in data:
                    self.clear_preview("미리보기를 읽을 수 없습니다")
                    self.page_info.set(data["message"])
                else:
                    self.show_preview(*data["result"])
        if processed and self.busy=="run":
            self.update_stats()
        waiting = self.preview_future is not None and not self.preview_future.done()
        self.root.after(30 if processed>=160 else (15 if waiting or not self.events.empty() else 80),self.pump)

    def update_stats(self):
        counts=batch.counters(self.records)
        self.stats.set(
            f"보정 {counts.get('corrected',0)+counts.get('partial',0):,}  ·  "
            f"정상 {counts.get('clean',0):,}  ·  "
            f"검토 {counts.get('review',0)+counts.get('partial',0):,}  ·  "
            f"표지 {counts.get('excluded',0):,}  ·  오류 {counts.get('error',0):,}"
        )

    def status(self,name):
        if name in self.records:
            return self.records[name]["status"]
        return {"cover":"excluded","hold":"review"}.get(self.overrides.get(name),"waiting")

    def row_values(self,name):
        result=self.records.get(name,{})
        override=self.overrides.get(name)
        status=STATUS_LABELS.get(self.status(name),"대기")
        if override and not result:
            status="표지 지정" if override=="cover" else "보류 지정"
        side={"L":"왼쪽","R":"오른쪽"}.get(result.get("side"),"—")
        return status,side

    def defer_rebuild(self):
        if self.rebuild_timer is None:
            self.rebuild_timer=self.root.after(180,self.render_rows)

    def render_rows(self):
        self.rebuild_timer=None
        filter_by=FILTERS[self.filter.get()]
        term=self.search.get().strip().casefold()
        remembered=self.selected
        for row in self.tree.get_children():
            self.tree.delete(row)
        self.rows={}
        self.names_by_iid={}
        for i,job in enumerate(self.jobs):
            if term and term not in job.name.casefold():
                continue
            if filter_by is not None and self.status(job.name) not in filter_by:
                continue
            iid=str(i)
            self.rows[job.name]=iid
            self.names_by_iid[iid]=job.name
            self.tree.insert("","end",iid=iid,text=job.name,values=self.row_values(job.name),tags=(self.status(job.name),))
        self.queue_info.set(f"{len(self.rows):,} / {len(self.jobs):,}장")
        if remembered in self.rows:
            self.tree.selection_set(self.rows[remembered])
        elif remembered not in self.by_name:
            self.selected=None
            self.selection_name.set("페이지 미리보기")
            self.clear_preview("미리볼 페이지를 선택하세요")
            self.update_mark_buttons()

    def select_page(self,_event=None):
        rows=self.tree.selection()
        if rows:
            name=self.names_by_iid.get(rows[0])
            if name and name!=self.selected:
                self.selected=name
                self.selection_name.set(Path(name).name)
                self.clear_preview("미리보기 준비 중")
                self.request_preview()
        self.update_mark_buttons()

    def update_mark_buttons(self):
        for widget in self.mark_buttons:
            widget.configure(state="normal" if self.selected and not self.busy else "disabled")

    def mark(self,mode):
        if self.busy or not self.selected:
            return
        try:
            source,output=self.paths()
            overrides=self.overrides.copy()
            if mode:
                overrides[self.selected]=mode
            else:
                overrides.pop(self.selected,None)
            batch.write_overrides(source,output,overrides)
        except (ValueError,OSError) as exc:
            messagebox.showerror("페이지 설정을 저장할 수 없습니다",str(exc),parent=self.root)
            return
        self.overrides=overrides
        self.records.pop(self.selected,None)
        if self.showthrough.get():
            for neighbor in self.by_name[self.selected].neighbors:
                if neighbor is not None:
                    self.records.pop(neighbor.name, None)
        self.activity.set("선택 장의 분류를 저장했습니다. 다음 일괄 보정에 적용됩니다.")
        self.render_rows()
        self.update_stats()
        self.progress.configure(value=len(self.records))
        self.request_preview()

    def settings_changed(self):
        if self.busy or not self.jobs:
            return
        try:
            source,output=self.paths()
            new_directory=batch.job_dir(source,output,self.values())
        except (ValueError,OSError):
            return
        if new_directory!=self.directory:
            self.directory=new_directory
            self.records={}
            self.progress.configure(value=0)
            self.activity.set("설정이 바뀌었습니다. 일괄 실행 시 같은 설정의 작업 기록을 확인합니다.")
            self.render_rows()
            self.update_stats()
            self.open_btn.configure(state="normal" if self.directory.is_dir() else "disabled")
            self.request_preview()

    def resize_preview(self,_event):
        if self.resize_timer:
            self.root.after_cancel(self.resize_timer)
        self.resize_timer=self.root.after(240,self.request_preview)

    def request_preview(self):
        if self.preview_timer:
            self.root.after_cancel(self.preview_timer)
        self.preview_token+=1
        if self.preview_future:
            self.preview_future.cancel()
        if self.selected and self.selected in self.by_name:
            self.page_info.set("미리보기를 읽는 중…")
        # 자세히 보기에서 ←/→로 넘길 때는 기다리지 않는다 (연타는 토큰으로 마지막 것만 보여 준다)
        self.preview_timer=self.root.after(15 if self.zoom_window is not None else 100,self.schedule_preview)

    def schedule_preview(self):
        self.preview_timer=None
        if not self.selected or self.selected not in self.by_name:
            return
        if self.busy=="run" and self.selected not in self.records:
            self.clear_preview("처리가 끝난 뒤 미리볼 수 있습니다")
            self.page_info.set("처리 중인 페이지의 미리보기는 배치와 동시에 계산하지 않습니다.")
            return
        try:
            settings=self.values()
        except ValueError as exc:
            self.page_info.set(str(exc))
            return
        job=self.by_name[self.selected]
        previous=self.records.get(job.name)
        if previous and previous["status"]=="error":
            self.clear_preview("입력 또는 저장 오류")
            self.page_info.set(previous["note"])
            return
        if self.preview_future:
            self.preview_future.cancel()
        self.preview_token+=1
        token=self.preview_token
        size=(min(max(150,c.winfo_width()-13) for c in self.canvases),
              min(max(170,c.winfo_height()-13) for c in self.canvases))
        args=(job,settings,self.overrides.get(job.name,""),previous,self.directory,
              self.view.get(),self.overlays.get(),size,batch.reverse_inputs(job, settings, self.overrides))
        self.page_info.set("미리보기를 읽는 중…")
        def work():
            try:
                output=preview_render(*args)
                self.events.put(("preview",dict(id=token,result=output)))
            except Exception as exc:
                self.events.put(("preview",dict(id=token,message=str(exc))))
        self.preview_future=self.preview_pool.submit(work)

    def open_zoom(self):
        if not self.full_arrays:
            self.page_info.set("먼저 목록에서 페이지를 선택해 미리보기를 띄워 주세요.")
            return
        if self.zoom_window is None:
            self.zoom_window=ZoomWindow(self.root,on_close=self.zoom_closed,on_step=self.step_page)
        self.zoom_window.set_images(*self.full_arrays,self.selected or "")
        self.zoom_window.lift()

    def zoom_closed(self):
        self.zoom_window=None

    def step_page(self,delta):
        """자세히 보기 창의 ←/→: 목록(현재 필터·검색 기준)의 이전/다음 페이지를 고른다.
        선택이 바뀌면 평소처럼 미리보기를 계산하고, 끝나면 자세히 보기 창도 새 페이지로 바뀐다."""
        rows=self.tree.get_children()
        if not rows:
            return
        current=self.rows.get(self.selected)
        index=rows.index(current) if current in rows else (-1 if delta>0 else len(rows))
        target=index+delta
        if not 0<=target<len(rows):
            return
        self.step_direction=1 if delta>0 else -1
        self.tree.selection_set(rows[target])
        self.tree.see(rows[target])
        name=self.names_by_iid.get(rows[target])
        if self.zoom_window is not None and name:
            self.zoom_window.loading(Path(name).name)

    def clear_preview(self,notice):
        for canvas in self.canvases:
            canvas.delete("all")
            canvas.create_text(max(canvas.winfo_width(),220)//2,max(canvas.winfo_height(),165)//2,
                               text=notice,font=(FONT,9),fill=MUTED,width=185)

    def prefetch_neighbors(self):
        """보고 있는 페이지의 다음 2장·이전 1장을 미리 읽어 둔다 (넘기는 방향 우선).
        저장 결과가 있는 페이지는 파일 해독만, 없는 페이지는 바로 다음 장만 미리보기 계산까지."""
        for future in self.prefetch_futures:
            future.cancel()
        self.prefetch_futures=[]
        if self.busy=="run" or not self.selected:
            return
        rows=self.tree.get_children()
        current=self.rows.get(self.selected)
        if current not in rows:
            return
        try:
            settings=self.values()
        except ValueError:
            return
        index=rows.index(current)
        d=self.step_direction
        for rank,target in enumerate((index+d,index+2*d,index-d)):
            if not 0<=target<len(rows):
                continue
            name=self.names_by_iid.get(rows[target])
            job=self.by_name.get(name)
            if job is None:
                continue
            previous=self.records.get(name)
            if previous is not None and previous.get("status")=="error":
                continue
            if previous is None and rank>0:
                continue                                   # 미리보기 계산은 무거우니 바로 다음 장만
            args=(job,settings,self.overrides.get(name,""),previous,self.directory,
                  batch.reverse_inputs(job,settings,self.overrides))
            def warm(args=args):
                try:
                    page_arrays(*args)
                except Exception:
                    pass                                   # 미리 읽기 실패는 무시 (실제로 볼 때 다시 시도)
            self.prefetch_futures.append(self.prefetch_pool.submit(warm))

    def show_preview(self,frames,result,saved,full=None):
        self.root.after(1,self.prefetch_neighbors)
        self.full_arrays=full
        if self.zoom_window is not None and full is not None:
            self.zoom_window.set_images(*full,self.selected or "")
        self.images=[ImageTk.PhotoImage(image) for image in frames]
        for canvas,photo in zip(self.canvases,self.images):
            canvas.delete("all")
            canvas.create_image(canvas.winfo_width()//2,canvas.winfo_height()//2,image=photo)
        left=result.get("left_limit")
        right=result.get("right_limit")
        widths = [f"{value}px" if value is not None else "보류" for value in (left,right)]
        dims=f" · 기준 왼쪽 {widths[0]} / 오른쪽 {widths[1]}" if left is not None or right is not None else ""
        if self.practical.get() and (left is not None or right is not None):
            widths = []
            for key in ("left_profile","right_profile"):
                depths = [depth for _,_,depth in result.get(key,[])]
                widths.append(f"{min(depths)}–{max(depths)}px" if depths else "보류")
            dims = f" · 허용 폭 왼쪽 {widths[0]} / 오른쪽 {widths[1]}"
            bands = [label for label,depth in zip(("왼쪽","오른쪽"),result.get("paper_bands",[])) if depth]
            if bands:
                dims += f" · {'·'.join(bands)} 색 띠 보호"
        anchor=ANCHOR_LABELS.get(result.get("right_anchor",""))
        if anchor:
            dims+=f" · 오른쪽 {anchor}"
        for key,label,baseline in (("left","왼쪽",left),("right","오른쪽",right)):
            profile=result.get(key+"_profile",[])
            widest=max((depth for _,_,depth in profile),default=0)
            if baseline is not None and widest>baseline:
                dims+=f" · {label} 모서리 최대 {widest}px"
        result_status=STATUS_LABELS.get(result["status"],"")
        side={"L":"왼쪽 페이지","R":"오른쪽 페이지"}.get(result.get("side"),"")
        saved_label="저장 결과" if saved else "미리보기"
        minor=result.get("minor_candidates",0)
        minor_label=f" · 미세 후보 {minor}곳 기록" if minor else ""
        paper_changed=result.get("paper_changed",0)
        tone_label=f" · 종이톤 {paper_changed:,}px" if paper_changed else ""
        bleed_count=result.get("bleed_changed",0)
        bleed_state=BLEED_LABELS.get(result.get("bleed_state"), "")
        bleed_label=f" · {bleed_state}" if bleed_state else ""
        if bleed_count:
            bleed_label+=f" {bleed_count:,}px"
        restore_state=result.get("restore_state","")
        restore_label=""
        if restore_state:
            seconds=result.get("timings",{}).get("restore")
            if seconds:
                restore_label=f" · 추가 정리 {seconds:.1f}초"
        self.page_info.set(f"{saved_label} · {result_status} {side}{dims}{tone_label}{bleed_label}{restore_label} · {result.get('note','')}{minor_label}")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path)
    parser.add_argument("--output",type=Path)
    options=parser.parse_args()
    root=tk.Tk()
    ScanEdge(root,options.source,options.output)
    root.mainloop()


if __name__=="__main__":
    main()
