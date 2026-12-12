"""Heuristic pre-score for clip candidates: a transparent 0-100 rubric, not a prediction.

The rubric is the brief's starting hypothesis (hook 20, emotion 15, humor 15, story 15,
shareability 15, visual 10, relevance 10), filled from signals we can measure cheaply.
Mason's own rules from the project notes become flags/penalties: story over fights (needs
words), gift-sub chat spikes are false positives, frozen/menu screens rank lower, dead air
kills retention, already-clipped moments get flagged. Claude's read of the evidence and
Mason's ratings are stored next to this score, never instead of it, so we can measure how
well it predicts approval (see calibration())."""
import math
import re

KNOWN_NAMES = {"jason", "lacy", "silky", "adapt", "marlon", "rage", "clix", "jynxzi", "emiru",
               "ron", "stable", "kai", "drake", "speed", "mrbeast", "ninja", "post malone",
               "caseoh", "ohnepixel", "caedrel"}
LAUGH = re.compile(r"\b(ha(ha)+|lmao+|lol|i'?m (dead|crying)|bro what|you'?re (so )?funny)\b", re.I)
SURPRISE = re.compile(r"\b(what|no way|oh my god|omg|wait|holy|yo+|are you serious|deadass)\b", re.I)
CONFLICT = re.compile(r"\b(shut up|you'?re (trash|bad)|why would you|stop|get out|i hate|f\*?u?ck you)\b", re.I)
STORY = re.compile(r"\b(so (then|basically)|you know what|the other day|story|told me|i said|he said|she said)\b", re.I)
WEIGHTS = {"hook": 20, "emotion": 15, "humor": 15, "story": 15, "share": 15, "visual": 10,
           "relevance": 10}


def _clip01(x):
    return max(0.0, min(1.0, float(x)))


def text_features(words, start, end, payoff=None):
    """words: [(s, e, text)] in VOD time. Measures what the transcript says about a window."""
    dur = max(1e-6, end - start)
    inside = [w for w in words if w[1] > start and w[0] < end]
    text = " ".join(w[2] for w in inside)
    speech = sum(min(e, end) - max(s, start) for s, e, _ in inside)
    first3 = [w for w in inside if w[0] < start + 3.0]
    gaps, last = [], start
    for s, e, _ in inside:
        gaps.append(s - last)
        last = max(last, e)
    gaps.append(end - last)
    low = text.lower()
    return {
        "n_words": len(inside),
        "speech_share": round(_clip01(speech / dur), 2),
        "words_first3s": len(first3),
        "longest_gap_s": round(max(gaps) if gaps else dur, 1),
        "laugh": len(LAUGH.findall(text)),
        "surprise": len(SURPRISE.findall(text)),
        "conflict": len(CONFLICT.findall(text)),
        "story": len(STORY.findall(text)),
        "names": sorted({n for n in KNOWN_NAMES if re.search(rf"\b{re.escape(n)}\b", low)}),
        "question": text.count("?"),
        "exclaim": text.count("!"),
        "text": text,
    }


def category(tf, sig):
    if tf["conflict"]:
        return "conflict"
    if tf["laugh"] >= 2 or sig.get("funny", 0) > sig.get("hype", 0) > 0:
        return "humor"
    if tf["surprise"] >= 2:
        return "surprise"
    if tf["story"] or (tf["n_words"] >= 35 and tf["speech_share"] > 0.6):
        return "story"
    return "hype" if sig.get("spike", 0) > 2 or sig.get("wspam", 0) > 3 else "reaction"


def score(sig, tf, *, look=None, priority=2, already_clipped=None, payoff_at=None,
          learned_bonus=0.0):
    """Returns (total 0-100, breakdown {part: points}, flags [str], confidence 0-1)."""
    flags = []
    # loudest reaction around the payoff (jobo's per-peak "audio" is read at the chat peak,
    # seconds after the reaction, so it is often ~0)
    audio_z = max(sig.get("react_z", 0.0), sig.get("audio", 0.0))
    chat_z = sig.get("chat", 0.0)
    spike = sig.get("spike", 0.0)
    sf = sig.get("support_factor", 1.0)

    hook = 0.5 * _clip01(tf["words_first3s"] / 6) + 0.5 * _clip01(1 - (payoff_at or 10) / 20)
    emotion = _clip01(audio_z / 6) * 0.7 + _clip01((tf["exclaim"] + tf["surprise"]) / 4) * 0.3
    humor = _clip01(tf["laugh"] / 3) * 0.6 + _clip01(sig.get("funny", 0) / 15) * 0.4
    story = _clip01(tf["speech_share"] / 0.7) * 0.6 + _clip01((tf["story"] + len(tf["names"])) / 2) * 0.4
    share = _clip01(max(chat_z, spike) / 15) * 0.7 + _clip01(sig.get("w_share", 0) * 2) * 0.3
    # gameplay first: on-screen motion counts, a frozen screen does not
    visual = 0.5 if look is None else (0.5 * _clip01(look.get("motion", 0) / 30)
                                       + 0.5 * _clip01(1 - look.get("still", 0) / 0.5))
    relevance = {1: 1.0, 2: 0.75, 3: 0.5}.get(priority, 0.3)
    parts = {"hook": hook, "emotion": emotion, "humor": humor, "story": story, "share": share,
             "visual": visual, "relevance": relevance}
    breakdown = {k: round(WEIGHTS[k] * v, 1) for k, v in parts.items()}
    total = sum(breakdown.values())

    # Mason's rules as penalties / review flags
    if sf < 0.6:
        flags.append("chat spike follows gifted subs/bits (likely not about the stream)")
        total *= 0.75
    if tf["n_words"] < 8:
        flags.append("almost no talking: story-over-fights rule says skip plain action")
        total *= 0.7
    if tf["longest_gap_s"] > 6:
        flags.append(f"dead air: {tf['longest_gap_s']:.0f} s with no speech")
        total *= 0.85
    if look and look.get("still", 0) > 0.45:
        flags.append("screen mostly frozen (menu/dashboard/lobby?)")
    if already_clipped:
        flags.append(f"already clipped by viewers ({already_clipped}): TikTok may flag as repost")
        total *= 0.8
    if not tf["names"] and tf["n_words"] >= 8:
        flags.append("no known name said: hook text must name the streamer")
    total = max(0.0, min(100.0, total + 10 * learned_bonus))

    # confidence: how many independent signals agree, and whether we have words at all
    agree = sum([audio_z > 2.5, max(chat_z, spike) > 2.5, tf["laugh"] + tf["surprise"] > 0,
                 tf["speech_share"] > 0.4])
    conf = round(0.2 + 0.18 * agree - (0.15 if tf["n_words"] == 0 else 0), 2)
    return round(total, 1), breakdown, flags, max(0.05, min(0.95, conf))


def calibration(rows):
    """rows: [(prescore, my_score)] pairs from reviewed candidates/ratings.csv.
    Spearman rank correlation: does a higher pre-score mean Mason rates it higher?"""
    rows = [(a, b) for a, b in rows if a is not None and b is not None]
    n = len(rows)
    if n < 4:
        return {"n": n, "spearman": None, "note": "need 4+ rated candidates"}

    def ranks(xs):
        order = sorted(range(n), key=lambda i: xs[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    ra, rb = ranks([a for a, _ in rows]), ranks([b for _, b in rows])
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = math.sqrt(sum((x - ma) ** 2 for x in ra))
    vb = math.sqrt(sum((y - mb) ** 2 for y in rb))
    rho = cov / (va * vb) if va and vb else 0.0
    return {"n": n, "spearman": round(rho, 2)}
