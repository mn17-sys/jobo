import re
import shutil
import subprocess
import sys

import numpy as np


def run(cmd, **kw):
    """Run a command, raising with its stderr if it fails."""
    res = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if res.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(map(str, cmd))}\n{res.stderr[-2000:]}")
    return res.stdout


def need(binary):
    if not shutil.which(binary):
        sys.exit(f"error: `{binary}` not found on PATH (install it first)")


def is_url(s: str) -> bool:
    return bool(re.match(r"^https?://", s))


def slugify(text: str, maxlen: int = 50) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return s[:maxlen] or "clip"


def fmt_ts(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def rolling(x: np.ndarray, win: int, fn) -> np.ndarray:
    """Centered rolling statistic (median/percentile etc.) with edge padding."""
    if len(x) == 0:
        return x
    win = max(1, min(win, len(x)))
    pad = win // 2
    xp = np.pad(x, (pad, win - 1 - pad), mode="edge")
    view = np.lib.stride_tricks.sliding_window_view(xp, win)
    return fn(view, axis=1)


def smooth(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1 or len(x) == 0:
        return x
    k = np.ones(win) / win
    return np.convolve(x, k, mode="same")


def robust_z(x: np.ndarray, baseline_win: int) -> np.ndarray:
    """How unusual each second is vs. its local neighbourhood (rolling median / MAD)."""
    if len(x) == 0:
        return x
    med = rolling(x, baseline_win, np.median)
    # Never let the baseline sink below the stream's overall typical level: otherwise
    # normal talking right after a muted section / BRB screen / dead chat looks like a spike.
    med = np.maximum(med, np.median(x))
    mad = rolling(np.abs(x - med), baseline_win, np.median)
    scale = 1.4826 * mad
    floor = max(np.median(scale), 1e-6)  # avoid divide-by-zero in quiet stretches
    z = (x - med) / np.maximum(scale, floor)
    return np.clip(z, 0, 10)
