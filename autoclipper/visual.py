"""Cheap look at the gameplay in a candidate clip: is anything moving?

Downloads the clip window at the lowest quality (160p, ~0.3 MB for 20 s), samples 2 frames
a second from the part of the screen that becomes the gameplay panel, and measures how much
the picture changes. Menus, dashboards, "be right back" screens and just-chatting talk barely
move; fights, building and driving move a lot. (Battle bus / lobby screens can still move:
this only catches truly still footage.)"""
import subprocess
from pathlib import Path

import numpy as np

# A step (0.5 s) with average change under STEP grey levels (0-255) is a frozen screen.
# Measured on rated Fortnite clips: fights, wins and building never freeze (0%), talking
# over gameplay 3-14%, a clip that sat on the Twitch dashboard for half its length 46%.
# Battle bus / drop-in footage moves (median change 12-21), so this can't catch those.
STEP = 3.0
FREE = 0.15  # this share of frozen steps is normal (a pause, a menu flick)


def measure(src, start, end, offset=0.0):
    """{'motion': median change, 'still': share of near-frozen steps} for [start, end] of
    `src` (a local file or a downloaded section that begins at VOD time `offset`)."""
    w, h = 284, 160
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{max(0.0, start - offset):.2f}",
                          "-i", str(src), "-t", f"{end - start:.2f}",
                          "-vf", f"fps=2,scale={w}:{h},format=gray", "-f", "rawvideo", "-"],
                         capture_output=True).stdout
    n = len(out) // (w * h)
    if n < 3:
        return None
    fr = np.frombuffer(out[: n * w * h], np.uint8).reshape(n, h, w).astype(np.float32)
    # the vertical layout keeps the middle ~47% of the width as the gameplay panel
    g = fr[:, :, int(w * 0.265):int(w * 0.735)]
    d = np.abs(np.diff(g, axis=0)).mean(axis=(1, 2))
    return {"motion": round(float(np.median(d)), 1), "still": round(float(np.mean(d < STEP)), 2)}


def check(url, local, info, start, end, work: Path, k=0):
    """measure() on a VOD window, downloading only that window at the lowest quality."""
    if local is not None:
        return measure(local, start, end)
    from . import hls
    fmt = hls.pick_format(info or {}, audio_only=False, max_height=160)
    if not fmt:
        return None
    ts = work / f"look_{k}.ts"
    try:
        off = hls.download_range(fmt["url"], ts, start, end)
        return measure(ts, start, end, off)
    finally:
        ts.unlink(missing_ok=True)


def penalty(look) -> float:
    """Fraction of the score to take off: 0 when the picture keeps moving, up to 0.4 when
    the screen is frozen for most of the clip. Mild on purpose: a really funny moment on a
    still screen can still win."""
    if not look:
        return 0.0
    return round(0.4 * float(np.clip((look["still"] - FREE) / 0.45, 0, 1)), 3)
