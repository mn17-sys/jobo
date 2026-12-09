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
    source: str = "score"  # "score" (all signals) or "chat spike" (message-rate burst)
    look: dict | None = None  # visual check of the gameplay (see visual.py)
    notes: list = field(default_factory=list)  # plain-words reasons the score was adjusted

    def to_dict(self):
        return asdict(self)


def support_factor(support, window=25, free=2.0, half=12.0):
    """Per-second multiplier for chat signals: ~1 normally, near 0 after a gift bomb / big
    donation (chat spamming W or "thank you" then is about money, not a play).
    The window is ~25 s, longer after a big bomb (50 subs -> ~60 s of thank-yous).
    `free`: this much support is ignored (a resub every few minutes is normal).
    `half`: this much more support halves the chat signals (10 gifted subs -> 0.6, 50 -> 0.2).
    Mild on purpose: the chat lines reacting to the gift are already dropped (chat.py)."""
    n = len(support)
    if n == 0:
        return np.ones(0)
    out = np.ones(n)
    for t in np.flatnonzero(support):
        amt = float(support[t])
        if amt <= free:
            continue
        lo, hi = max(0, t - 3), min(n, t + window + int(min(35, amt)))
        out[lo:hi] = np.minimum(out[lo:hi], 1.0 / (1.0 + (amt - free) / half))
    # many small ones close together add up (a "gift train")
    c = np.concatenate([[0.0], np.cumsum(support)])
    idx = np.arange(n)
    recent = c[np.clip(idx + 4, 0, n)] - c[np.clip(idx - window, 0, n)]
    return np.minimum(out, 1.0 / (1.0 + np.maximum(0.0, recent - free) / half))


def build_score(loud_db, chat=None, *, chat_delay=6, w_audio=1.0, w_chat=1.6, w_wspam=1.5,
                w_target=2.5, baseline=180, discount_support=True):
    """
    loud_db : per-second dB array
    chat    : optional (rate, funny, hype, wspam, target[, support]) per-second arrays;
              `target` is the streamer's own top clip-farming emotes and is the strongest
              signal; `support` (subs/gifts/bits) discounts the chat signals right after it
    w_wspam : extra weight for chat spamming "W" (0 disables)
    chat_delay : chat reacts a few seconds after the moment, so shift it earlier.
    """
    n = len(loud_db)
    a = robust_z(loud_db, baseline)
    parts = {"audio": a, "loud": np.asarray(loud_db, float)}
    total = w_audio * smooth(a, 3)

    if chat is not None:
        support = chat[5] if len(chat) > 5 else np.zeros(n)
        rate, funny, hype, wspam, target, support = (np.roll(np.asarray(x[:n], float), -chat_delay)
                                                     for x in (*chat[:5], support))
        for x in (rate, funny, hype, wspam, target, support):
            x[-chat_delay:] = 0
        sf = support_factor(support) if discount_support else np.ones(n)
        parts["support"] = support
        parts["support_factor"] = sf
        # sum chat over a short window: a reaction is a burst, not a single second
        rate_w, funny_w, hype_w, w_w, t_w = (smooth(x, 5) * 5
                                             for x in (rate, funny, hype, wspam, target))
        c = robust_z(rate_w, baseline) + 0.7 * robust_z(funny_w + hype_w, baseline)
        # W spam: both "how many Ws vs normal" and "what share of chat is Ws right now"
        # (the share keeps small chats working, where 6 Ws in 5s is already a W moment).
        w_share = np.where(rate_w >= 3, w_w / np.maximum(rate_w, 1), 0)
        w_sig = robust_z(w_w, baseline) + 4 * w_share
        c = c * sf
        w_sig = w_sig * sf
        parts.update(chat=c, funny=funny_w, hype=hype_w, wspam=w_w, w_share=w_share,
                     # raw message-rate spikes on their own: chat suddenly flooding is
                     # usually a hype moment even when it isn't the streamer's emotes
                     spike=smooth(robust_z(rate_w, baseline) * sf, 3),
                     rate_x=rate_w / max(float(np.median(rate_w[rate_w > 0])) if (rate_w > 0).any() else 1.0, 1e-9))
        total = total + w_chat * smooth(c, 3) + w_wspam * smooth(w_sig, 3)
        if target.any():
            t_sig = robust_z(t_w, baseline) * sf
            parts["target"] = t_w
            total = total + w_target * smooth(t_sig, 3)

    return smooth(total, 5), parts


def clip_edges(i, score, parts, pre=10, post=6, min_len=15, max_len=20):
    """Clip window around peak second `i` (the chat+audio peak).

    - The payoff is the loudest second near the peak (chat reacts a few seconds late, the
      streamer reacts on the spot), so the clip is timed around what's said/heard, not
      around chat.
    - `pre` s of setup before the payoff (so it lands ~10 s in: hook up front, climax at
      10-12 s), `post` s after it at least, so the reaction can breathe.
    - Keeps going while the reaction lasts (streamer still loud or the score still high),
      up to `max_len`. Too short -> run longer into the reaction rather than start earlier.
    - Both cuts snap to the quietest second nearby, so nobody is cut off mid-word."""
    n = len(score)
    a = parts.get("audio")
    loud = parts.get("loud")
    if a is None or loud is None or len(a) != n:  # no audio (chat-only): the old way
        start, end = max(0, i - pre - 2), min(n, i + post)
        while end < n and end - start < max_len and score[end] > 0.6 * score[i]:
            end += 1
        return (max(0, end - min_len) if end - start < min_len else start), end
    sa = smooth(a, 3)
    lo, hi = max(0, i - 6), min(n, i + 3)
    p = lo + int(np.argmax(sa[lo:hi]))
    start = max(0, p - pre)
    end = min(n, p + post)
    while end < n and end - start < max_len and (sa[end] > 1.0 or score[end] > 0.6 * score[i]):
        end += 1
    if end - start < min_len:
        end = min(n, start + min_len)
    if end - start < min_len:
        start = max(0, end - min_len)

    def quiet(t, lo_lim, hi_lim):
        cand = [x for x in (t - 1, t, t + 1) if lo_lim <= x <= hi_lim and 0 <= x < n]
        return min(cand, key=lambda x: (loud[x], abs(x - t))) if cand else t
    # start: never after the payoff's setup; end: stays within min/max length
    start = quiet(start, max(0, end - max_len), max(0, p - 3))
    end = quiet(end, start + min_len, start + max_len)
    return start, min(end, n)


def pick_moments(score, parts, *, top_k=10, min_gap=90, pre=10, post=6,
                 min_len=15, max_len=20, threshold=None, only_w=False,
                 min_w_share=0.3, spike_share=0.4) -> list[Moment]:
    """Best `top_k` non-overlapping moments. threshold=None means no cutoff: you always get
    top_k clips if the analyzed footage is long enough. If spacing clips `min_gap` apart
    can't fit top_k, the gap shrinks (never below one clip length).
    spike_share: fraction of the picks reserved for the biggest chat message-rate spikes
    (hype moments), so emote-heavy funny moments can't crowd them all out."""
    n_spike = 0
    if "spike" in parts and not only_w and top_k >= 2 and spike_share > 0:
        n_spike = max(1, round(top_k * spike_share))
    got = _pick_gap(score, parts, top_k - n_spike, min_gap, pre, post, min_len, max_len,
                    threshold, only_w, min_w_share)
    if n_spike:
        sp = np.where(np.isfinite(score), parts["spike"], -np.inf).astype(float)
        for m in got:  # not on top of a moment we already have
            sp[max(0, int(m.peak) - min_gap):int(m.peak) + min_gap] = -np.inf
        extra = _pick_gap(sp, parts, n_spike, min_gap, pre, post, min_len, max_len,
                          None, False, min_w_share)
        for m in extra:
            m.score = float(score[int(m.peak)])
            m.source = "chat spike"
            if m.kind != "W":
                m.kind = "hype"
        got += extra
    got.sort(key=lambda m: m.score, reverse=True)
    return got


def _pick_gap(score, parts, top_k, min_gap, pre, post, min_len, max_len, threshold, only_w,
              min_w_share):
    if top_k <= 0:
        return []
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

        start, end = clip_edges(int(i), score, parts, pre, post, min_len, max_len)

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


def select(moments, top_k, spike_share=0.4):
    """Best `top_k` of a candidate pool after re-scoring, the same way pick_moments picks:
    most slots by score, and `spike_share` of them for the biggest chat message-rate spikes
    (so hype moments can't be crowded out). A visual penalty lowers both rankings."""
    has_spike = any("spike" in m.signals for m in moments)
    n_spike = max(1, round(top_k * spike_share)) if has_spike and top_k >= 2 and spike_share > 0 else 0
    by_score = sorted(moments, key=lambda m: m.score, reverse=True)
    got = by_score[:top_k - n_spike]
    left = [m for m in moments if m not in got]
    left.sort(key=lambda m: m.signals.get("spike", 0) * m.signals.get("look_factor", 1), reverse=True)
    for m in left[:n_spike]:
        if m.source != "chat spike":
            m.source = "chat spike"
            if m.kind not in ("W",):
                m.kind = "hype"
        got.append(m)
    return sorted(got, key=lambda m: m.score, reverse=True)
