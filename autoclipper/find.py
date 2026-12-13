"""Resolve "streamer [category] date" (e.g. "jasontheween fortnite 12/7/26") to a Twitch VOD
and the time ranges spent in that category (from the VOD's chapters)."""
import datetime as dt
import difflib
import re
from zoneinfo import ZoneInfo

from .kick import is_kick, slug_of as kick_slug
from .util import fmt_ts

# Streams are dated by when they started in US Eastern time (a stream starting 8pm ET on
# 12/7 is "12/7" even though it is already 12/8 in UTC).
TZ = ZoneInfo("America/New_York")

ALIASES = {
    "gta": "grand theft auto", "gta5": "grand theft auto", "gtav": "grand theft auto",
    "gta 5": "grand theft auto", "gta v": "grand theft auto", "gta rp": "grand theft auto",
    "jc": "just chatting", "chatting": "just chatting", "just chat": "just chatting",
    "val": "valorant", "cod": "call of duty", "warzone": "call of duty",
    "lol": "league of legends", "league": "league of legends",
    "cs": "counter-strike", "cs2": "counter-strike", "csgo": "counter-strike",
    "mc": "minecraft", "rl": "rocket league", "apex": "apex legends", "ow": "overwatch",
    "ow2": "overwatch", "r6": "rainbow six", "siege": "rainbow six", "fn": "fortnite",
    "2k": "nba 2k", "nba": "nba 2k", "irl": "irl", "events": "special events",
}

_DATE = re.compile(r"^(\d{1,2})[/\-.](\d{1,2})(?:[/\-.](\d{2,4}))?$")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", s.lower()).strip()


def parse_date(tok: str) -> dt.date | None:
    today = dt.datetime.now(TZ).date()
    t = tok.lower()
    if t == "today":
        return today
    if t == "yesterday":
        return today - dt.timedelta(days=1)
    m = _DATE.match(t)
    if not m:
        return None
    mo, d, y = int(m[1]), int(m[2]), m[3]
    year = today.year if y is None else (int(y) + 2000 if len(y) == 2 else int(y))
    try:
        return dt.date(year, mo, d)
    except ValueError:
        return None


def _split_count(toks):
    """Strip a trailing clip count: [..., '12/7/26', '5'] -> ([..., '12/7/26'], 5)."""
    if len(toks) >= 3 and toks[-1].isdigit() and parse_date(toks[-2]) is not None:
        return toks[:-1], int(toks[-1])
    return toks, None


def looks_like_query(text: str) -> bool:
    toks, _ = _split_count(text.split())
    return len(toks) >= 2 and parse_date(toks[-1]) is not None


def parse_query(text: str):
    """'jasontheween just chatting 12/7/26 5' -> ('jasontheween', 'just chatting', date(2026,12,7), 5)"""
    toks, count = _split_count(text.split())
    date = parse_date(toks[-1])
    if date is None or len(toks) < 2:
        raise ValueError('expected "streamer [category] date", e.g. "jasontheween fortnite 12/7/26"')
    streamer = toks[0].lstrip("@").lower()
    if is_kick(streamer):
        streamer = kick_slug(streamer)
    elif "twitch.tv/" in streamer:
        streamer = streamer.rstrip("/").split("/")[-1]
    category = " ".join(toks[1:-1]).strip() or None
    return streamer, category, date, count


def category_matches(wanted: str, chapter_title: str) -> bool:
    w, c = _norm(wanted), _norm(chapter_title)
    w = ALIASES.get(w, w)
    if not w or not c:
        return False
    if w in c or c in w:
        return True
    if w.replace(" ", "") in c.replace(" ", ""):
        return True
    return difflib.SequenceMatcher(None, w, c).ratio() >= 0.75


def find_vods(streamer: str, date: dt.date, log=print, max_scan=25):
    """All of the streamer's past broadcasts that started on `date` (US Eastern)."""
    import subprocess
    import sys

    from .download import probe

    listing = f"https://www.twitch.tv/{streamer}/videos?filter=archives&sort=time"
    res = subprocess.run([sys.executable, "-m", "yt_dlp", "--no-warnings", "--flat-playlist",
                          "-I", f"1:{max_scan}", "--print", "id", listing],
                         capture_output=True, text=True)
    ids = [x.strip().lstrip("v") for x in res.stdout.split() if x.strip()]
    if not ids:
        raise LookupError(f"no past broadcasts found for '{streamer}' (check the spelling, "
                          "or the streamer may not keep VODs)")
    found = []
    for vid in ids:  # newest first; stop once we're clearly past the date
        info = probe(f"https://www.twitch.tv/videos/{vid}", metadata_only=True)
        ts = info.get("timestamp")
        if not ts:
            continue
        started = dt.datetime.fromtimestamp(ts, dt.timezone.utc).astimezone(TZ)
        if started.date() == date:
            found.append(info)
        elif started.date() < date - dt.timedelta(days=1):
            break
    return found


def resolve(text: str, log=print):
    """Returns (vod_url, ranges, label, clip_count). ranges = [(start, end), ...] in VOD
    seconds, or [(None, None)] for the whole stream. clip_count is None if not given."""
    streamer, category, date, count = parse_query(text)
    log(f"looking for {streamer}'s stream on {date:%m/%d/%y}"
        + (" on Kick" if is_kick(text.split()[0]) else "")
        + (f", category '{category}'" if category else " (whole stream)"))
    if is_kick(text.split()[0]):
        return _resolve_kick(streamer, category, date, count, log)
    vods = find_vods(streamer, date, log)
    if not vods:
        raise LookupError(f"no {streamer} VOD from {date:%m/%d/%y} (it may be deleted, "
                          "sub-only, or dated differently; try the day before/after)")

    picks = []
    for info in vods:
        chapters = info.get("chapters") or []
        url = info.get("webpage_url") or f"https://www.twitch.tv/videos/{info['id']}"
        if not category:
            picks.append((info, url, [(None, None)]))
            continue
        if not chapters:
            log(f"  VOD {info['id']} has no category changes recorded; using the whole stream")
            picks.append((info, url, [(None, None)]))
            continue
        rngs = [(int(c["start_time"]), int(c["end_time"])) for c in chapters
                if category_matches(category, c.get("title", ""))]
        if rngs:
            picks.append((info, url, rngs))
        else:
            cats = sorted({c.get("title", "?") for c in chapters})
            log(f"  VOD {info['id']}: no '{category}' section (categories: {', '.join(cats)})")
    if not picks:
        raise LookupError(f"{streamer} didn't play '{category}' on {date:%m/%d/%y}")
    if len(picks) > 1:
        log(f"  {len(picks)} matching streams that day; using the longest match")
    info, url, rngs = max(picks, key=lambda p: sum((b or info_dur(p[0])) - (a or 0) for a, b in p[2]))
    for a, b in rngs:
        if a is not None:
            log(f"  {category}: {fmt_ts(a)} - {fmt_ts(b)}")
    label = f"{streamer}_{_norm(category).replace(' ', '-') if category else 'full'}_{date:%m-%d-%y}"
    return url, rngs, label, count


def _resolve_kick(slug, category, date, count, log):
    """Kick VODs carry one category for the whole broadcast (no chapters), so a category
    picks between that day's broadcasts rather than cutting time ranges inside one."""
    from . import kick
    vods = kick.find_vods(slug, date, TZ, log)
    if not vods:
        raise LookupError(f"no public Kick VOD from {slug} on {date:%m/%d/%y} (sub-only VODs "
                          "need a subscription; try the day before/after)")
    if category:
        match = [v for v in vods if category_matches(category, v["category"])]
        if not match:
            cats = sorted({v["category"] or "?" for v in vods})
            raise LookupError(f"{slug} didn't stream '{category}' on Kick on {date:%m/%d/%y} "
                              f"(categories: {', '.join(cats)})")
        vods = match
    if len(vods) > 1:
        log(f"  {len(vods)} matching streams that day; using the longest")
    v = max(vods, key=lambda v: v["duration"])
    log(f"  {v['title']} [{v['category']}] {fmt_ts(v['duration'])}")
    label = f"{slug}_{_norm(category).replace(' ', '-') if category else 'full'}_{date:%m-%d-%y}"
    return v["url"], [(None, None)], label, count


def info_dur(info):
    return int(info.get("duration") or 0)
