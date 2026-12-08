"""Fetching media with yt-dlp. Works for Twitch, YouTube, Kick and most other sites."""
import json
import sys
from pathlib import Path

from .util import run

YTDLP = [sys.executable, "-m", "yt_dlp", "--no-warnings", "--no-progress"]


def probe(url: str, metadata_only: bool = False) -> dict:
    extra = ["--ignore-no-formats-error"] if metadata_only else []
    out = run(YTDLP + ["-J", "--no-playlist", *extra, url])
    return json.loads(out)


def download_audio(url: str, workdir: Path, start=None, end=None, info=None):
    """Audio-only download: enough for detection, and far smaller than the video.
    Returns (path, vod_time_the_file_starts_at)."""
    from . import hls
    fmt = hls.pick_format(info or {}, audio_only=True)
    if fmt:  # HLS source (Twitch): fetch only the needed segments ourselves
        out = workdir / "audio.ts"
        offset = hls.download_range(fmt["url"], out, start, end)
        return out, offset
    target = workdir / "audio.%(ext)s"
    extra = []
    if start is not None or end is not None:
        extra = ["--download-sections", f"*{start or 0}-{end if end is not None else 'inf'}"]
    run(YTDLP + ["--no-playlist", "-f", "bestaudio/audio_only/worst",
                 "--concurrent-fragments", "8", *extra, "-o", str(target), url])
    files = [p for p in workdir.glob("audio.*") if p.suffix != ".part"]
    if not files:
        raise RuntimeError("audio download produced no file")
    return files[0], float(start or 0)


def download_full(url: str, workdir: Path, max_height: int) -> Path:
    target = workdir / "video.%(ext)s"
    run(YTDLP + ["--no-playlist", "-f", f"bv*[height<={max_height}]+ba/b[height<={max_height}]/b",
                 "--merge-output-format", "mp4", "-o", str(target), url])
    return next(p for p in workdir.glob("video.*") if p.suffix != ".part")


def download_section(url: str, start: float, end: float, out: Path, max_height: int, info=None):
    """Download only [start, end] of the VOD, so you never pull a 6-hour stream for one clip.
    Returns (path, vod_time_the_file_starts_at)."""
    from . import hls
    fmt = hls.pick_format(info or {}, audio_only=False, max_height=max_height)
    if fmt:
        ts = out.with_suffix(".ts")
        offset = hls.download_range(fmt["url"], ts, start, end)
        return ts, offset
    run(YTDLP + ["--no-playlist",
                 "-f", f"bv*[height<={max_height}]+ba/b[height<={max_height}]/b",
                 "--download-sections", f"*{start:.2f}-{end:.2f}",
                 "--force-keyframes-at-cuts",
                 "--merge-output-format", "mp4",
                 "-o", str(out), url])
    if not out.exists():
        # yt-dlp may append its own extension
        cand = list(out.parent.glob(out.stem + ".*"))
        if not cand:
            raise RuntimeError(f"section download failed for {start}-{end}")
        return cand[0], start
    return out, start
