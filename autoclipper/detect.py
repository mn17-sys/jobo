"""Combine signals into a per-second excitement score, then pick the best moments."""
from dataclasses import dataclass, field, asdict

import numpy as np

from .util import robust_z, smooth


@dataclass
class Moment:
    peak: float
    start: float
    end: float
    score: float
    kind: str  # "W" | "funny" | "hype" | "loud" (or the AI category)
    signals: dict = field(default_factory=dict)
    title: str = ""
    reason: str = ""
    ai_score: float | None = None
    transcript: str = ""
    speakers: list = field(default_factory=list)  # per caption word: who said it
    cam: list | None = None  # facecam box used for this clip (fractions x, y, w, h)

    def to_dict(self):
        return asdict(self)


def build_score(loud_db, chat=None, *, chat_delay=6, w_audio=1.0, w_chat=1.6, w_wspam=1.5,
                w_target=2.5, baseline=180):
    """
    loud_db : per-second dB array
    chat    : optional (rate, funny, hype, wspam, target) per-second arrays; `target` is the
              streamer's own top clip-farming emotes and is the strongest signal
    w_wspam : extra weight for chat spamming "W" (0 disables)
    chat_delay : chat reacts a few seconds after the moment, so shift it earlier.
    """
    n = len(loud_db)
    a = robust_z(loud_db, baseline)
    parts = {"audio": a}
    total = w_audio * smooth(a, 3)

    if chat is not None:
        rate, funny, hype, wspam, target = (np.roll(x[:n], -chat_delay) for x in chat)
        for x in (rate, funny, hype, wspam, target):
            x[-chat_delay:] = 0
        # sum chat over a short window: a reaction is a burst, not a single second
        rate_w, funny_w, hype_w, w_w, t_w = (smooth(x, 5) * 5
                                             for x in (rate, funny, hype, wspam, target))
        c = robust_z(rate_w, baseline) + 0.7 * robust_z(funny_w + hype_w, baseline)
        # W spam: both "how many Ws vs normal" and "what share of chat is Ws right now"
        # (the share keeps small chats working, where 6 Ws in 5s is already a W moment).
        w_share = np.where(rate_w >= 3, w_w / np.maximum(rate_w, 1), 0)
        w_sig = robust_z(w_w, baseline) + 4 * w_share
        parts.update(chat=c, funny=funny_w, hype=hype_w, wspam=w_w, w_share=w_share)
        total = total + w_chat * smooth(c, 3) + w_wspam * smooth(w_sig, 3)
        if target.any():
            t_sig = robust_z(t_w, baseline)
            parts["target"] = t_w
            total = total + w_target * smooth(t_sig, 3)

    return smooth(total, 5), parts


def pick_moments(score, parts, *, top_k=10, min_gap=90, pre=12, post=5,
                 min_len=15, max_len=20, threshold=None, only_w=False,
                 min_w_share=0.3) -> list[Moment]:
    """Best `top_k` non-overlapping moments. threshold=None means no cutoff: you always get
    top_k clips if the analyzed footage is long enough. If spacing clips `min_gap` apart
    can't fit top_k, the gap shrinks (never below one clip length)."""
    gap = min_gap
    while True:
        got = _pick(score, parts, top_k, gap, pre, post, min_len, max_len, threshold,
                    only_w, min_w_share)
        if len(got) >= top_k or gap <= max_len:
            return got
        gap = max(max_len, gap // 2)


def _pick(score, parts, top_k, min_gap, pre, post, min_len, max_len, threshold,
          only_w, min_w_share) -> list[Moment]:
    n = len(score)
    order = np.argsort(score)[::-1]
    taken: list[int] = []
    moments = []
    for i in order:
        if len(moments) >= top_k or not np.isfinite(score[i]):
            break
        if threshold is not None and score[i] < threshold:
            break
        if any(abs(i - j) < min_gap for j in taken):
            continue
        is_w = "w_share" in parts and parts["w_share"][i] >= min_w_share and parts["wspam"][i] >= 3
        if only_w and not is_w:
            continue
        taken.append(int(i))

        # The punchline / peak is near the end; setup comes before it.
        start = max(0, i - pre)
        end = min(n, i + post)
        # Extend the tail while excitement stays high (long laugh, extended hype).
        while end < n and end - start < max_len and score[end] > 0.6 * score[i]:
            end += 1
        if end - start < min_len:
            start = max(0, end - min_len)

        sig = {k: float(v[i]) for k, v in parts.items()}
        if is_w:
            kind = "W"
        elif "funny" in parts and parts["funny"][i] + parts["hype"][i] > 0:
            kind = "funny" if parts["funny"][i] >= parts["hype"][i] else "hype"
        else:
            kind = "loud"
        moments.append(Moment(peak=float(i), start=float(start), end=float(end),
                              score=float(score[i]), kind=kind, signals=sig))
    return moments
