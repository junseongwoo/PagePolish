from __future__ import annotations

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import threading
from time import perf_counter
from typing import Callable
from uuid import uuid4

import cv2

from bleedthrough import SHOWTHROUGH_VERSION
from engine import (ANCHOR_LABELS, BLEED_LABELS, EDGE_VERSION, FINGER_OUTLINE_VERSION, IMAGE_SUFFIXES, PAPER_TONE_VERSION,
                    PRACTICAL_VERSION, STATUS_LABELS, Result, Settings, read_and_analyze)
from restore import RESTORE_VERSION

MAX_WORKERS = 8
TERMINAL = {"clean", "corrected", "partial", "review", "excluded"}


@dataclass(frozen=True)
class Job:
    relative: Path
    source: Path
    stat_size: int
    stat_mtime: int
    corrected: Path
    neighbors: tuple[Job | None, Job | None] = (None, None)

    @property
    def name(self) -> str:
        return self.relative.as_posix()


def stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:10]


def project_dir(source: Path, output: Path) -> Path:
    canonical = os.path.normcase(str(source.resolve()))
    name = source.resolve().name[:36] or "scan"
    return output / f"{name} - {stable_hash(canonical)}"


def job_dir(source: Path, output: Path, settings: Settings) -> Path:
    options = asdict(settings)
    tone_enabled = options.pop("paper_tone")
    bleed_enabled = options.pop("showthrough")
    practical = options.pop("practical")
    restore_mode = options.pop("restore")
    box_lift = options.pop("box_lift")
    keep_2x = options.pop("keep_2x")
    version = [EDGE_VERSION, PAPER_TONE_VERSION] if tone_enabled else EDGE_VERSION
    identity = [version, options]
    if bleed_enabled:
        identity.append(SHOWTHROUGH_VERSION)
    label = " · 종이톤" if tone_enabled else ""
    if bleed_enabled:
        label += " · 양면비침"
    if practical:
        identity.append(PRACTICAL_VERSION)
        label = " · 실기" + label
    else:
        identity.append(FINGER_OUTLINE_VERSION)
    if restore_mode != "off":
        identity.append([RESTORE_VERSION, restore_mode, box_lift, keep_2x if restore_mode == "hybrid" else None])
        label += " · 고화질" if restore_mode == "hybrid" else " · 박스제본"
        if restore_mode == "hybrid" and keep_2x:
            label += "2x"
    key = json.dumps(identity, sort_keys=True)
    return project_dir(source,output) / f"여유-{settings.inset}px{label} - {stable_hash(key)}"


def read_overrides(source: Path, output: Path) -> dict[str, str]:
    path = project_dir(source,output) / "페이지 지정.json"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as f:
        saved = json.load(f)
    return {key:value for key,value in saved.items() if value in ("cover", "hold")}


def write_overrides(source: Path, output: Path, data: dict[str, str]) -> None:
    path = project_dir(source,output) / "페이지 지정.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as target:
        target.write_text(json.dumps(data,ensure_ascii=False,indent=2), encoding="utf-8")


def natural_order(value: str) -> list:
    return [int(bit) if bit.isdigit() else bit.casefold() for bit in re.split(r"([0-9]+)",value)]


def equal_or_nested(child: Path, parent: Path) -> bool:
    return child == parent or child.is_relative_to(parent)


def numbered_neighbors(jobs: list[Job]) -> list[Job]:
    by_number: dict[tuple[Path, str, int], Job | None] = {}
    keys = {}
    for job in jobs:
        match = re.fullmatch(r"(.*?)([0-9]+)(?: \([0-9]+\))?", job.relative.stem)
        if match is None:
            continue
        key = job.relative.parent, match[1].casefold(), int(match[2])
        keys[job.name] = key
        by_number[key] = job if key not in by_number else None
    for i, job in enumerate(jobs):
        key = keys.get(job.name)
        if key is None or by_number[key] is None:
            continue
        parent, prefix, number = key
        jobs[i] = replace(job, neighbors=(by_number.get((parent, prefix, number - 1)),
                                          by_number.get((parent, prefix, number + 1))))
    return jobs


def reverse_inputs(job: Job, settings: Settings, overrides: dict[str, str]) -> tuple[Job | None, Job | None] | None:
    if not settings.showthrough:
        return None
    before, after = job.neighbors
    return (before if before is not None and before.name not in overrides else None,
            after if after is not None and after.name not in overrides else None)


def reverse_signature(rears: tuple[Job | None, Job | None] | None) -> list | None:
    if rears is None:
        return None
    return [[item.name, item.stat_size, item.stat_mtime] if item is not None else None for item in rears]


def scan(source: Path, output: Path) -> tuple[list[Job], int]:
    source, output = source.resolve(), output.resolve()
    if not source.is_dir():
        raise ValueError("원본 폴더를 찾을 수 없습니다.")
    if source == output:
        raise ValueError("결과 폴더를 원본 폴더와 다르게 지정해 주세요.")
    entries = []
    ignored = 0
    for folder, directories, files in os.walk(source, followlinks=False):
        p = Path(folder)
        directories[:] = [
            name for name in directories
            if not (p/name).is_symlink()
            and not (p/name).is_junction()
            and (not output.is_relative_to(source) or not equal_or_nested(p/name,output))
        ]
        for name in files:
            path = p/name
            if path.suffix.lower() not in IMAGE_SUFFIXES or path.is_symlink():
                ignored += 1
                continue
            st = path.stat()
            entries.append((path.relative_to(source), path, st.st_size, st.st_mtime_ns))
    entries.sort(key=lambda e: (natural_order(e[0].as_posix()), e[0].as_posix()))
    taken = {relative.as_posix().casefold() for relative,_,_,_ in entries}
    jobs = []
    for r, path, size, mtime in entries:
        target = r.with_suffix(".png")
        if r.suffix.lower() == ".png":
            target = r
        else:
            if target.as_posix().casefold() in taken:
                marker = stable_hash(r.as_posix())
                target = r.with_name(f"{r.stem} - 보정-{marker}.png")
                serial = 2
                while target.as_posix().casefold() in taken:
                    target = r.with_name(f"{r.stem} - 보정-{marker}-{serial}.png")
                    serial += 1
            taken.add(target.as_posix().casefold())
        jobs.append(Job(r,path,size,mtime,target))
    return numbered_neighbors(jobs), ignored


@contextmanager
def atomic_path(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{uuid4().hex}.tmp")
    try:
        yield temp
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def exclusive_run(directory: Path):
    directory.mkdir(parents=True,exist_ok=True)
    marker = directory / "작업 잠금"
    with marker.open("a+b") as handle:
        # The OS releases this lock even after an unexpected process exit.
        if os.name == "nt":
            import msvcrt
            handle.seek(0,os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as exc:
                raise RuntimeError("이 결과 폴더에서 이미 작업이 실행 중입니다.") from exc
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError("이 결과 폴더에서 이미 작업이 실행 중입니다.") from exc
        yield


def connect(directory: Path) -> sqlite3.Connection:
    db = sqlite3.connect(directory / "checkpoint.sqlite3")
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("""CREATE TABLE IF NOT EXISTS pages(
        name TEXT PRIMARY KEY,
        mtime INTEGER NOT NULL,
        bytes INTEGER NOT NULL,
        override TEXT NOT NULL,
        payload TEXT NOT NULL
    )""")
    return db


def current_record(row: sqlite3.Row | None, job: Job, override: str, directory: Path,
                   rears: tuple[Job | None, Job | None] | None = None) -> dict | None:
    if row is None or (row["mtime"],row["bytes"],row["override"]) != (job.stat_mtime,job.stat_size,override):
        return None
    info = json.loads(row["payload"])
    if info["status"] not in TERMINAL:
        return None
    if info.get("reverse_signature") != reverse_signature(rears):
        return None
    expected=(job.corrected if info.get("changed") else job.relative).as_posix()
    if info["file"] != expected:
        return None
    target = directory/"pages"/expected
    try:
        if target.stat().st_size != info["out_bytes"]:
            return None
    except OSError:
        return None
    return info


def history(directory: Path, jobs: list[Job], overrides: dict[str, str], settings: Settings = Settings()) -> dict[str,dict]:
    checkpoint = directory/"checkpoint.sqlite3"
    if not checkpoint.is_file():
        return {}
    db = sqlite3.connect(checkpoint.as_uri()+"?mode=ro",uri=True)
    db.row_factory = sqlite3.Row
    try:
        stored = {row["name"]:row for row in db.execute("SELECT * FROM pages")}
        return {
            job.name:info for job in jobs
            if (info:=current_record(stored.get(job.name),job,overrides.get(job.name,""),directory,
                                    reverse_inputs(job, settings, overrides))) is not None
        }
    finally:
        db.close()


def write_page(job: Job, settings: Settings, override: str, folder: Path,
               rears: tuple[Job | None, Job | None] | None = None) -> dict:
    started = perf_counter()
    try:
        if override in ("cover","hold"):
            result = Result("excluded" if override=="cover" else "review",
                            "사용자가 표지로 지정했습니다." if override=="cover" else "사용자가 보류로 지정했습니다.")
        else:
            previous, following = rears or (None, None)
            paths = (previous.source if previous else None, following.source if following else None)
            _, result = read_and_analyze(job.source, settings, reverse_paths=paths)
        before_write = perf_counter()
        edited = result.corrected is not None
        filename = job.corrected if edited else job.relative
        path = folder/"pages"/filename
        with atomic_path(path) as tmp:
            if edited:
                ok, data = cv2.imencode(".png",result.corrected,[cv2.IMWRITE_PNG_COMPRESSION,1])
                if not ok:
                    raise RuntimeError("보정본 PNG를 저장할 수 없습니다.")
                with tmp.open("wb") as f:
                    data.tofile(f)
            else:
                shutil.copyfile(job.source,tmp)
            stat = job.source.stat()
            if (stat.st_size,stat.st_mtime_ns) != (job.stat_size,job.stat_mtime):
                raise RuntimeError("처리 중에 원본이 변경됐습니다. 다시 실행해 주세요.")
            for rear in rears or ():
                if rear is None:
                    continue
                stat = rear.source.stat()
                if (stat.st_size, stat.st_mtime_ns) != (rear.stat_size, rear.stat_mtime):
                    raise RuntimeError("처리 중에 인접 페이지가 변경됐습니다. 다시 실행해 주세요.")
        result.timings["write"] = perf_counter()-before_write
        info = result.record()
        if rears is not None:
            info["reverse_signature"] = reverse_signature(rears)
        info.update(file=filename.as_posix(),out_bytes=path.stat().st_size,
                    elapsed=perf_counter()-started)
        return info
    except Exception as exc:
        return {"status":"error","note":str(exc),"file":"","out_bytes":0,"elapsed":perf_counter()-started}


def counters(info: dict[str, dict]) -> dict:
    return dict(Counter(result["status"] for result in info.values()))


def stage_totals(info: dict[str, dict]) -> dict:
    totals = Counter()
    for result in info.values():
        totals.update(result.get("timings",{}))
    return dict(totals)


def save_csv(directory: Path, jobs: list[Job], records: dict[str,dict]) -> None:
    with atomic_path(directory/"페이지 처리 내역.csv") as tmp:
        with tmp.open("w",encoding="utf-8-sig",newline="") as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow(["파일","상태","좌우 페이지","왼쪽 검출(px)","오른쪽 검출(px)",
                                 "왼쪽 보정 한계(px)","오른쪽 보정 한계(px)","변경 픽셀","결과 파일","비고","처리(초)",
                                 "오른쪽 기준","미세 후보 수","종이톤 변경(px)",
                                 "양면 비침 상태","뒷면 파일","양면 비침 변경(px)"])
            for job in jobs:
                info = records.get(job.name,{})
                csv_writer.writerow([
                    job.name, STATUS_LABELS.get(info.get("status"),"대기"),
                    {"L":"왼쪽","R":"오른쪽"}.get(info.get("side"),""),
                    info.get("left_boundary"),info.get("right_boundary"),
                    info.get("left_limit"),info.get("right_limit"),
                    info.get("changed"),info.get("file"),info.get("note",""),
                    round(info.get("elapsed",0),3) if info else "",
                    ANCHOR_LABELS.get(info.get("right_anchor"),""),info.get("minor_candidates",""),
                    info.get("paper_changed",0) if info else "",
                    BLEED_LABELS.get(info.get("bleed_state"), ""), info.get("reverse_file", ""),
                    info.get("bleed_changed", "") if info.get("bleed_state") else "",
                ])


def default_workers() -> int:
    count = min(4,max(1,(os.cpu_count() or 2)//2))
    if os.name == "nt":
        import ctypes
        class Memory(ctypes.Structure):
            _fields_ = [("length",ctypes.c_ulong),("load",ctypes.c_ulong)]+[
                (key,ctypes.c_ulonglong) for key in ("total","available","page","free_page","virtual","free_virtual","extended")
            ]
        memory = Memory()
        memory.length = ctypes.sizeof(Memory)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            count = min(count,max(1,memory.available//(700*1024*1024)))
    return int(count)


def run(
    source: Path, output: Path, settings: Settings, workers: int, stop: threading.Event,
    emit: Callable[[str, dict], None],
) -> dict:
    jobs, ignored = scan(source,output)
    if not jobs:
        raise ValueError("폴더에 지원하는 이미지가 없습니다.")
    workers = max(1,min(MAX_WORKERS,int(workers),len(jobs)))
    directory = job_dir(source,output,settings)
    overrides = read_overrides(source,output)
    started = perf_counter()
    with exclusive_run(directory):
        db = connect(directory)
        try:
            stored = {row["name"]:row for row in db.execute("SELECT * FROM pages")}
            done, todo = {}, []
            for job in jobs:
                old = stored.get(job.name)
                override = overrides.get(job.name,"")
                info = current_record(old,job,override,directory,reverse_inputs(job, settings, overrides))
                if info is None:
                    todo.append((job,override,old))
                else:
                    done[job.name] = info
            resumed = len(done)
            emit("ready",{"jobs":jobs,"prior":done.copy(),"directory":directory,"ignored":ignored,
                          "resumed":resumed,"workers":workers,"overrides":overrides})
            pending = iter(todo)
            inflight: dict[Future, tuple[Job,str,sqlite3.Row|None]] = {}
            processed = 0
            old_paths = []
            with ThreadPoolExecutor(max_workers=workers,thread_name_prefix="edge-page") as pool:
                def submit():
                    while not stop.is_set() and len(inflight) < workers*2:
                        task = next(pending,None)
                        if task is None:
                            break
                        job, override, _ = task
                        rears = reverse_inputs(job, settings, overrides)
                        inflight[pool.submit(write_page, job, settings, override, directory, rears)] = task

                submit()
                while inflight:
                    if stop.is_set():
                        for future in list(inflight):
                            if future.cancel():
                                del inflight[future]
                        if not inflight:
                            break
                    completed,_ = wait(inflight,return_when=FIRST_COMPLETED)
                    for future in completed:
                        job,override,old = inflight.pop(future)
                        info = future.result()
                        if info["status"] in TERMINAL and old:
                            old_file = json.loads(old["payload"]).get("file")
                            if old_file and old_file != info["file"] and old_file in (job.relative.as_posix(),job.corrected.as_posix()):
                                old_paths.append(directory/"pages"/old_file)
                        db.execute("INSERT OR REPLACE INTO pages VALUES(?,?,?,?,?)",
                                   (job.name,job.stat_mtime,job.stat_size,override,json.dumps(info,ensure_ascii=False)))
                        done[job.name] = info
                        processed += 1
                        # Commit each page so cancellation or a crash is cheap to resume.
                        db.commit()
                        for obsolete in old_paths:
                            try:
                                obsolete.unlink(missing_ok=True)
                            except OSError:
                                pass
                        old_paths.clear()
                        emit("page",{"job":job,"result":info,"processed":processed,"done":len(done),
                                     "total":len(jobs),"elapsed":perf_counter()-started})
                    submit()
            save_csv(directory,jobs,done)
            completed_this_run = {job.name:done[job.name] for job,_,_ in todo if job.name in done}
            return {"directory":directory,"done":len(done),"total":len(jobs),"resumed":resumed,
                    "processed":processed,"ignored":ignored,"stages":stage_totals(completed_this_run),
                    "counts":counters(done),"elapsed":perf_counter()-started,
                    "stopped":stop.is_set() and len(done)<len(jobs),"workers":workers}
        finally:
            db.close()
