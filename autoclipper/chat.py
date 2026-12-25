"""Chat signal: message-rate spikes and reaction emotes. The best hype detector there is."""
import re
from collections import Counter
from functools import lru_cache

import numpy as np

FUNNY = ["lul", "lol", "lmao", "lmfao", "kekw", "omegalul", "icant", "xd", "haha",
         "pepelaugh", "lulw", "kek", "dead", "\U0001f480", "\U0001f602", "\U0001f923", "aware"]
HYPE = ["pog", "pogchamp", "poggers", "pogu", "w", "letsgo", "lets go", "hype", "clip",
        "clip it", "clipit", "omg", "holy", "insane", "goat", "sheesh", "\U0001f525", "monkas",
        "ez", "gg", "wtf", "no way", "noway"]

_word = re.compile(r"[\w']+|[^\w\s]", re.UNICODE)

# "W", "WWWW", "W W W", "W STREAMER", "massive W", "W clip", "Ws in chat", "dub"...
_W_TOKEN = re.compile(r"^(w+|ws|dub|dubs)$", re.IGNORECASE)
_W_FILLER = {"massive", "huge", "big", "giant", "streamer", "clip", "chat", "in", "the",
             "that", "a", "his", "her", "moment", "play", "omg", "holy", "absolute", "insane"}


# Twitch notices that land in the VOD chat replay: subs, resubs, gift bombs, bits. Chat
# going "W W W" / "thank you" after 50 gifted subs is a reaction to money, not to a play.
_GIFT_BULK = re.compile(r"\bis gifting (\d+) Tier \d Subs?\b", re.I)
_GIFT_ONE = re.compile(r"\bgifted a Tier \d sub to\b", re.I)
_SUB = re.compile(r"\bsubscribed (?:at Tier \d|with Prime)\b", re.I)
_CHEER = re.compile(r"(?<![\w])(?:cheer|bitboss|corgo|doodlecheer|kappa|muxy|party|seemsgood|"
                    r"showlove|pride|kreygasm|swiftrage|notlikethis|failfish|vohiyo|pjsalt|"
                    r"mrdestructoid|trihard)(\d+)(?![\w])", re.I)
_TIP = re.compile(r"\b(?:just )?(?:tipped|donated) \$?\d", re.I)


def support_weight(text: str) -> float:
    """How much money-related activity a chat line is: a gift bomb of N subs = N, a single
    gifted sub/sub/resub = 1, bits = bits/100, a tip/donation alert = 2. 0 for normal chat."""
    m = _GIFT_BULK.search(text)
    if m:
        return float(m.group(1))
    if _GIFT_ONE.search(text):
        return 0.0  # the "is gifting N" line already counted it
    if _SUB.search(text):
        return 1.0
    if _TIP.search(text):
        return 2.0
    bits = sum(int(b) for b in _CHEER.findall(text))
    return bits / 100.0 if bits else 0.0


_GIFTER = re.compile(r"^@?(\w+) is gifting (\d+) ", re.I)
_THANKS = re.compile(r"\b(gift(ed|ing|s)?|thanks? (you )?for the|ty for the|subs?)\b", re.I)


def gift_reactions(msgs, window=25):
    """Indexes of chat lines that are reactions to a gift bomb rather than to the stream:
    in the ~25-60 s after "X is gifting N subs", lines naming the number ("W 50", "WW 10"),
    the gifter ("W SILKY", "silk"), or gifts/subs ("thanks for the gift sub")."""
    out = set()
    order = sorted(range(len(msgs)), key=lambda k: msgs[k]["t"])
    ctx = []  # (until, number, gifter prefix)
    for k in order:
        m = msgs[k]
        g = _GIFTER.search(m["msg"])
        if g:
            n = int(g.group(2))
            ctx.append((m["t"] + window + min(35, n), g.group(2), g.group(1).lower()[:4]))
            continue
        ctx = [c for c in ctx if c[0] >= m["t"]]
        if not ctx or is_notice(m["msg"]):
            continue
        low = m["msg"].lower()
        toks = re.findall(r"[a-z0-9]+", low)
        for _, num, who in ctx:
            if num in toks or any(t.startswith(who) for t in toks if len(who) >= 3) \
                    or _THANKS.search(low):
                out.add(k)
                break
    return out


def is_notice(text: str) -> bool:
    """A Twitch sub/gift notice line (not something a viewer typed in reaction)."""
    return bool(_GIFT_BULK.search(text) or _GIFT_ONE.search(text) or _SUB.search(text))


def is_w_spam(text: str) -> bool:
    """True for short messages that are basically just a W."""
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if not toks or len(toks) > 5:
        return False
    w = sum(bool(_W_TOKEN.match(t)) for t in toks)
    return w > 0 and all(_W_TOKEN.match(t) or t in _W_FILLER for t in toks)


def _hits(vocab):
    """vocab -> fn(lowercase text) -> how many of its entries the text contains. Entries of up
    to 3 characters must stand alone; longer ones match anywhere ("LMAOOOO", "KEKWWW")."""
    short = {v for v in vocab if len(v) <= 3}
    long = [v for v in vocab if len(v) > 3]

    def count(t):
        return len(short.intersection(_word.findall(t))) + sum(v in t for v in long)
    return count


def fetch_chat(url: str, max_messages: int | None = None, start=None, end=None,
               progress=None) -> list[dict]:
    """Return [{'t': seconds_into_vod, 'msg': text}] via chat-downloader (Twitch VODs, YouTube replays)."""
    from chat_downloader import ChatDownloader

    msgs = []
    kw = {}
    if start is not None:
        kw["start_time"] = start
    if end is not None:
        kw["end_time"] = end
    chat = ChatDownloader().get_chat(url, message_types=["text_message"], **kw)
    for i, m in enumerate(chat):
        t = m.get("time_in_seconds")
        if t is None or t < 0:
            continue
        msgs.append({"t": float(t), "msg": m.get("message", "") or ""})
        if progress and i % 20000 == 0 and i:
            progress(f"  {i:,} messages, at {int(t) // 3600}:{int(t) % 3600 // 60:02d}:{int(t) % 60:02d}")
        if max_messages and i >= max_messages:
            break
    return msgs


RANK_WEIGHTS = [1.0, 0.75, 0.55, 0.45]


def _target_matcher(targets):
    """targets: emote names, most important first -> fn(msg) -> weighted hit score."""
    pats = [(re.compile(r"(?<![\w])" + re.escape(e) + r"(?![\w])",
                        0 if any(c.isupper() for c in e[1:]) and not e.isupper() else re.I),
             RANK_WEIGHTS[min(i, len(RANK_WEIGHTS) - 1)]) for i, e in enumerate(targets)]

    def score(msg):
        return sum(w for p, w in pats if p.search(msg))
    return score


def chat_series(msgs: list[dict], n_seconds: int, targets=None):
    """Per-second arrays: total rate, funny-emote rate, hype-emote rate, W-spam rate,
    (if targets given) the streamer's own clip-farming emotes, weighted by rank, and
    support: subs/gifts/bits per second (see support_weight). Sub and gift notices are not
    counted as chat messages (a 50-sub gift bomb adds 50 notice lines in one second), and
    neither are viewers reacting to the gift ("W 50", "W SILKY")."""
    rate = np.zeros(n_seconds)
    wspam = np.zeros(n_seconds)
    target = np.zeros(n_seconds)
    tscore = _target_matcher(targets) if targets else None
    funny = np.zeros(n_seconds)
    hype = np.zeros(n_seconds)
    support = np.zeros(n_seconds)
    about_gift = gift_reactions(msgs)
    n_funny, n_hype = _hits(FUNNY), _hits(HYPE)

    @lru_cache(maxsize=100_000)  # chat repeats itself: "KEKW" is read once, not 20,000 times
    def read(msg):
        """(support, None for a notice or this line's funny, hype, W and target hits)"""
        sup = support_weight(msg)
        if is_notice(msg):
            return sup, None
        low = msg.lower()
        return sup, (min(n_funny(low), 2), min(n_hype(low), 2), is_w_spam(msg), tscore(msg) if tscore else 0)

    for k, m in enumerate(msgs):
        s = int(m["t"])
        if 0 <= s < n_seconds:
            sup, hits = read(m["msg"])
            support[s] += sup
            if hits is None or k in about_gift:
                continue
            rate[s] += 1
            funny[s] += hits[0]
            hype[s] += hits[1]
            wspam[s] += hits[2]
            target[s] += hits[3]
    return rate, funny, hype, wspam, target, support


def top_messages(msgs: list[dict], start: float, end: float, k: int = 15) -> list[str]:
    window = [m["msg"].strip() for m in msgs if start <= m["t"] <= end and m["msg"].strip()]
    common = Counter(w.lower() for w in window).most_common(k)
    return [f"{w} (x{c})" if c > 1 else w for w, c in common]


def load_chat_file(path) -> list[dict]:
    """Accepts our own [{t, msg}] JSON, or a TwitchDownloaderCLI `chatdownload` JSON."""
    import json
    from pathlib import Path
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "comments" in data:  # TwitchDownloader format
        out = []
        for c in data["comments"]:
            msg = c.get("message") or {}
            body = msg.get("body")
            if body is None:
                body = "".join(f.get("text", "") for f in msg.get("fragments") or [])
            out.append({"t": float(c.get("content_offset_seconds", 0)), "msg": body or ""})
        return out
    return [{"t": float(m["t"]), "msg": m.get("msg", "")} for m in data]


def top_target(msgs, start, end, targets):
    """Which of the streamer's emotes chat used most in [start, end]."""
    if not targets:
        return None
    counts = Counter()
    pats = {e: re.compile(r"(?<![\w])" + re.escape(e) + r"(?![\w])", re.I) for e in targets}
    for m in msgs:
        if start <= m["t"] <= end:
            for e, p in pats.items():
                if p.search(m["msg"]):
                    counts[e] += 1
    return counts.most_common(1)[0][0] if counts else None
