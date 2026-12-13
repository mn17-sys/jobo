"""Kick support: VOD lookup by "kick:streamer [category] date" and chat replay.

Uses the same public web endpoints the kick.com player uses (and yt-dlp's Kick extractor):
  kick.com/api/v2/channels/<slug>                     channel id
  web.kick.com/api/v1/channels/<id>/videos            past broadcasts (start time, category, status)
  kick.com/api/v2/channels/<id>/messages?start_time=  chat history, ~5 s per call, max 25 msgs
Kick sits behind Cloudflare, so requests go through curl_cffi with a browser fingerprint
(pip install "yt-dlp[default,curl-cffi]"). Sub-only VODs are skipped: they need a subscribed
account. Video download itself is plain yt-dlp (download.py)."""
import datetime as dt
import re
from concurrent.futures import ThreadPoolExecutor

_VOD_RE = re.compile(r"kick\.com/([\w-]+)/videos/([\da-f]{8}-(?:[\da-f]{4}-){3}[\da-f]{12})", re.I)
_EMOTE = re.compile(r"\[emote:\d+:([^\]]+)\]")
WINDOW = 5      # seconds of chat the history endpoint returns per call
PAGE_CAP = 25   # max messages per call; a full page means there may be more in the window


def is_kick(text: str) -> bool:
    return "kick.com/" in text or text.lower().startswith("kick:")


def is_vod_url(url: str) -> bool:
    return bool(_VOD_RE.search(url or ""))


def slug_of(text: str) -> str:
    """'kick:TrainwrecksTV', 'kick.com/trainwreckstv', 'https://kick.com/x/videos/..' -> slug."""
    t = text.strip()
    if t.lower().startswith("kick:"):
        return t[5:].strip("/@ ").lower()
    m = re.search(r"kick\.com/([\w-]+)", t, re.I)
    return m.group(1).lower() if m else t.lstrip("@").lower()


def _session():
    try:
        from curl_cffi import requests
    except ImportError as e:
        raise RuntimeError('Kick needs curl_cffi: pip install "yt-dlp[default,curl-cffi]"') from e
    return requests.Session(impersonate="chrome")


def _get(sess, url, **params):
    r = sess.get(url, params=params or None, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"Kick API {r.status_code} for {url}")
    return r.json()


def channel_id(sess, slug: str) -> int:
    return int(_get(sess, f"https://kick.com/api/v2/channels/{slug}")["id"])


def _parse_time(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def videos(slug: str, sess=None) -> list[dict]:
    """The channel's past broadcasts, newest first, each with url/start/duration/category/status."""
    sess = sess or _session()
    cid = channel_id(sess, slug)
    data = _get(sess, f"https://web.kick.com/api/v1/channels/{cid}/videos").get("data") or []
    out = []
    for v in data:
        if not v.get("id") or not v.get("start_time"):
            continue
        out.append({
            "id": v["id"], "channel_id": cid, "slug": slug,
            "url": f"https://kick.com/{slug}/videos/{v['id']}",
            "title": v.get("title") or "",
            "start": _parse_time(v["start_time"]),
            "duration": int(v.get("duration") or 0),
            "category": (v.get("category") or {}).get("name") or "",
            "status": v.get("status") or "",       # public / subscriber_only
            "is_live": bool(v.get("is_live")),
        })
    out.sort(key=lambda v: v["start"], reverse=True)
    return out


def video_info(url: str, sess=None) -> dict:
    m = _VOD_RE.search(url)
    if not m:
        raise ValueError(f"not a Kick VOD URL: {url}")
    slug, vid = m.group(1).lower(), m.group(2).lower()
    for v in videos(slug, sess):
        if v["id"].lower() == vid:
            return v
    raise LookupError(f"Kick VOD {vid} not in {slug}'s video list (deleted or too old?)")


def find_vods(slug: str, date: dt.date, tz, log=print) -> list[dict]:
    """Public broadcasts that started on `date` in time zone `tz`."""
    found = []
    for v in videos(slug):
        if v["start"].astimezone(tz).date() != date:
            continue
        if v["status"] != "public":
            log(f"  Kick VOD {v['id']} is {v['status'] or 'not public'}; skipping (needs a subscription)")
            continue
        found.append(v)
    return found


def _clean(content: str) -> str:
    return _EMOTE.sub(lambda m: m.group(1), content or "").strip()


def fetch_chat(url: str, start=None, end=None, progress=None, workers: int = 8) -> list[dict]:
    """Chat replay as [{'t': seconds_into_vod, 'msg': text}], emotes turned into their names
    (e.g. 'trainwreckstvNodders'). Fetches 5 s windows in parallel; ~1 min per hour of VOD."""
    sess = _session()
    v = video_info(url, sess)
    a = max(0, int(start or 0))
    b = int(end if end is not None else v["duration"])
    base = v["start"]
    api = f"https://kick.com/api/v2/channels/{v['channel_id']}/messages"

    def window(off):
        got, t, stop = {}, base + dt.timedelta(seconds=off), base + dt.timedelta(seconds=off + WINDOW)
        for _ in range(40):  # a busy 5 s can take a few pages
            data = _get(sess, api, start_time=t.strftime("%Y-%m-%dT%H:%M:%S.000Z"))
            msgs = (data.get("data") or {}).get("messages") or []
            for m in msgs:
                ts = _parse_time(m["created_at"])
                if m.get("type") == "message" and ts < stop:
                    got[m["id"]] = ((ts - base).total_seconds(), _clean(m.get("content")))
            if len(msgs) < PAGE_CAP:
                break
            last = _parse_time(msgs[-1]["created_at"])
            # same-second pages can't be paged further by time; move on a second
            t = last if last > t else t + dt.timedelta(seconds=1)
            if t >= stop:
                break
        return got

    offsets = list(range(a, b, WINDOW))
    seen = {}
    with ThreadPoolExecutor(workers) as ex:
        for i, got in enumerate(ex.map(window, offsets)):
            seen.update(got)
            if progress and i and i % 720 == 0:
                s = offsets[i]
                progress(f"  chat at {s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}, {len(seen):,} messages")
    return sorted(({"t": t, "msg": msg} for t, msg in seen.values() if msg), key=lambda m: m["t"])
