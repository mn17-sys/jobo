"""Download just a time range of an HLS (m3u8) VOD, e.g. Twitch, by fetching only the
segments that cover it. Pure Python (honours HTTPS_PROXY), parallel, no ffmpeg networking."""
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin

UA = {"User-Agent": "Mozilla/5.0"}


def _get(url: str, tries: int = 4) -> bytes:
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return r.read()
        except Exception as e:
            if "403" in str(e) and "proxy" in str(e).lower():
                from urllib.parse import urlparse
                raise RuntimeError(f"network blocked: allow host {urlparse(url).hostname} "
                                   "in this environment's network settings") from None
            if i == tries - 1 or getattr(e, "code", 0) in (403, 404):  # trying again won't help
                raise
            time.sleep(1.5 * (i + 1))


def _segment(url: str) -> bytes:
    """One segment. Twitch renames parts it muted (12.ts -> 12-muted.ts) and refuses the old name."""
    try:
        return _get(url)
    except urllib.error.HTTPError as e:
        if e.code not in (403, 404):
            raise
        other = url.replace("-muted.", ".") if "-muted." in url else re.sub(r"\.(ts|mp4)(?=$|\?)", r"-muted.\1", url)
        return _get(other, 2)


def _playlist(m3u8_url: str):
    """(segments, init_url) for a media playlist. segments = [(start_sec, dur, url)];
    init_url is the fMP4 init segment (#EXT-X-MAP) or None for plain MPEG-TS."""
    lines = _get(m3u8_url).decode("utf-8", "replace").splitlines()
    out, t, dur, init = [], 0.0, None, None
    for ln in lines:
        ln = ln.strip()
        if ln.startswith("#EXT-X-MAP:") and init is None:
            m = re.search(r'URI="([^"]+)"', ln)
            if m:
                init = urljoin(m3u8_url, m[1])
        elif ln.startswith("#EXTINF:"):
            dur = float(ln[8:].split(",")[0])
        elif ln and not ln.startswith("#") and dur is not None:
            out.append((t, dur, urljoin(m3u8_url, ln)))
            t += dur
            dur = None
    return out, init


def segments(m3u8_url: str):
    """[(start_sec, dur, url)] for a media playlist."""
    return _playlist(m3u8_url)[0]


def download_range(m3u8_url: str, out: Path, start=None, end=None, workers=16):
    """Write the segments covering [start, end] to `out` (MPEG-TS, or fMP4 with its init segment). Returns the VOD time
    at which the written file begins (segment-aligned, <= start)."""
    segs, init = _playlist(m3u8_url)
    if not segs:
        raise RuntimeError("empty playlist")
    lo = start or 0.0
    hi = end if end is not None else float("inf")
    pick = [s for s in segs if s[0] + s[1] > lo and s[0] < hi]
    if not pick:
        raise RuntimeError(f"no segments in range {lo}-{hi}")
    with ThreadPoolExecutor(workers) as ex, open(out, "wb") as f:
        if init:  # fMP4 playlist: segments are unreadable without the init segment
            f.write(_get(init))
        for data in ex.map(lambda s: _segment(s[2]), pick):  # map keeps order
            f.write(data)
    return pick[0][0]


def pick_format(info: dict, audio_only: bool, max_height: int = 1080):
    fmts = [f for f in info.get("formats") or [] if str(f.get("protocol", "")).startswith("m3u8")]
    if not fmts:
        return None
    if audio_only:
        aud = [f for f in fmts if f.get("vcodec") == "none" or "audio" in f.get("format_id", "").lower()]
        if aud:
            return aud[-1]
        return min(fmts, key=lambda f: f.get("height") or 9999)  # smallest video as fallback
    vids = [f for f in fmts if (f.get("height") or 0) and f["height"] <= max_height]
    return max(vids or fmts, key=lambda f: ((f.get("height") or 0), f.get("tbr") or 0))
