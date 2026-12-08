"""Chat signal: message-rate spikes and reaction emotes. The best hype detector there is."""
import re
from collections import Counter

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


def is_w_spam(text: str) -> bool:
    """True for short messages that are basically just a W."""
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if not toks or len(toks) > 5:
        return False
    w = sum(bool(_W_TOKEN.match(t)) for t in toks)
    return w > 0 and all(_W_TOKEN.match(t) or t in _W_FILLER for t in toks)


def _hits(text: str, vocab) -> int:
    t = text.lower()
    toks = set(_word.findall(t))
    n = 0
    for v in vocab:
        if " " in v:
            n += v in t
        else:
            n += v in toks or (len(v) > 3 and v in t)
    # "LMAOOOO", "KEKWWW": stretched words count too
    return n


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
    and (if targets given) the streamer's own clip-farming emotes, weighted by rank."""
    rate = np.zeros(n_seconds)
    wspam = np.zeros(n_seconds)
    target = np.zeros(n_seconds)
    tscore = _target_matcher(targets) if targets else None
    funny = np.zeros(n_seconds)
    hype = np.zeros(n_seconds)
    for m in msgs:
        s = int(m["t"])
        if 0 <= s < n_seconds:
            rate[s] += 1
            funny[s] += min(_hits(m["msg"], FUNNY), 2)
            hype[s] += min(_hits(m["msg"], HYPE), 2)
            wspam[s] += is_w_spam(m["msg"])
            if tscore:
                target[s] += tscore(m["msg"])
    return rate, funny, hype, wspam, target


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
