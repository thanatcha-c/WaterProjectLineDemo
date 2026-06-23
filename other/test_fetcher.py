"""
image_fetcher.py — Selects .jpg frames from simulated_stream/ by scheduled time.

Used in simulation mode only. The real camera writes files continuously and
does not need time-based selection — the pipeline will simply read the most
recent files at the time the scheduler fires.

Supports both JPG and PNG formats.

Public API
----------
get_frames_for(target_time, window_minutes)
    Returns all frames whose filename timestamp falls within
    [target_time - window, target_time + window], sorted oldest first.
    Empty list → no frames found, scheduler skips the tick.

get_capture_at(frames)
    Returns the earliest filename timestamp from the batch.
    This is stored as capture_at in the DB — it represents the start
    of the observation window, not the scheduler's firing time.

stream_status()
    Summary of files in the stream directory — useful for debugging.

Filename timestamp formats supported (in priority order):
    YYYYMMDD_HHMMSS.jpg  e.g. 20240120_130045.jpg → 2024-01-20 13:00:45
    YYYYMMDD_HHMM.jpg    e.g. 20240120_1300.jpg   → 2024-01-20 13:00
    t000.jpg, t001.jpg   → falls back to file modification time (mtime)

Note: simulated image filenames must use a date matching SCHEDULER_SIM_START
so that get_frames_for(target_time) finds them correctly.
"""

import re
import logging
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from config import settings

logger = logging.getLogger(__name__)

DEFAULT_WINDOW_MINUTES = 10


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_frames_for(
    target_time: datetime,
    window_minutes: int = DEFAULT_WINDOW_MINUTES,
) -> list[tuple[np.ndarray, datetime]]:
    """
    Return all frames whose filename timestamp falls within
    [target_time - window_minutes, target_time + window_minutes].
    Frames are sorted oldest first so the estimator receives them chronologically.
    """
    stream_path = Path(settings.stream_dir)
    if not stream_path.exists():
        logger.error("[FETCHER] Stream directory not found: %s", stream_path)
        return []

    window = timedelta(minutes=window_minutes)
    low, high = target_time - window, target_time + window

    candidates: list[tuple[Path, datetime]] = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.PNG"):
        for path in stream_path.glob(ext):
            ts = _parse_timestamp(path)
            if low <= ts <= high:
                candidates.append((path, ts))

    if not candidates:
        logger.warning("[FETCHER] No frames within ±%d min of %s",
                       window_minutes, target_time.strftime("%Y-%m-%d %H:%M"))
        return []

    candidates.sort(key=lambda x: x[1])   # oldest first

    frames: list[tuple[np.ndarray, datetime]] = []
    for path, ts in candidates:
        img = cv2.imread(str(path))
        if img is None:
            logger.warning("[FETCHER] Skipping unreadable file: %s", path.name)
            continue
        frames.append((img, ts))

    logger.info("[FETCHER] target=%s  window=±%dmin  matched=%d  loaded=%d",
                target_time.strftime("%H:%M"), window_minutes,
                len(candidates), len(frames))
    return frames


def get_capture_at(frames: list[tuple[np.ndarray, datetime]]) -> datetime | None:
    """
    Return the capture_at timestamp to store in the DB for this batch.
    Convention: earliest filename timestamp (frames are already sorted oldest first).
    Returns None if frames is empty.
    """
    return frames[0][1] if frames else None


def stream_status() -> dict:
    """Return a summary of what's in the stream directory."""
    stream_path = Path(settings.stream_dir)
    if not stream_path.exists():
        return {"error": f"Directory not found: {stream_path}"}
    all_files  = sorted(
        [p for ext in ("*.jpg", "*.jpeg", "*.png") for p in stream_path.glob(ext)],
        key=lambda p: _sort_key(p.name),
    )
    timestamps = [_parse_timestamp(p) for p in all_files]
    return {
        "total_files": len(all_files),
        "earliest":    timestamps[0].isoformat() if timestamps else None,
        "latest":      timestamps[-1].isoformat() if timestamps else None,
        "files":       [f.name for f in all_files],
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _parse_timestamp(path: Path) -> datetime:
    """
    Extract a datetime from the filename.

    Supported formats (priority order):
      YYYYMMDD_HHMMSS  e.g. 20240120_130045
      YYYYMMDD_HHMM    e.g. 20240120_1300
      fallback         → file modification time (mtime)
    """
    name = path.stem

    m = re.match(r"(\d{8})_(\d{6})$", name)
    if m:
        try:
            return datetime.strptime(f"{m.group(1)}{m.group(2)}", "%Y%m%d%H%M%S")
        except ValueError:
            pass

    m = re.match(r"(\d{8})_(\d{4})$", name)
    if m:
        try:
            return datetime.strptime(f"{m.group(1)}{m.group(2)}", "%Y%m%d%H%M")
        except ValueError:
            pass

    return datetime.fromtimestamp(path.stat().st_mtime)


def _sort_key(filename: str) -> tuple:
    """Natural sort so t2.jpg < t10.jpg (not lexicographic order)."""
    parts = re.split(r"(\d+)", filename)
    return tuple(int(p) if p.isdigit() else p.lower() for p in parts)