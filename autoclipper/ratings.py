"""Your clip ratings: record them, and learn from them which kinds of moments you rate
higher, so jobo ranks its picks the way you would.

ratings.csv (in the repo root, so it's saved with the code) has one row per rated clip.
Learning is deliberately simple and cautious: per kind of moment (W spam, LOL-type
emotes, chat-spike hype...), how far your average rating is from your overall average,
shrunk toward zero when there are only a few ratings. Per streamer when there are enough,
otherwise across all streamers."""
import csv
import datetime as dt
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RATINGS = ROOT / "ratings.csv"
FIELDS = ["date_reviewed", "streamer", "stream_date", "vod", "clip_file", "start", "jobo_kind",
          "jobo_score", "my_score", "gameplay", "what_happened", "note",
          "source", "motion", "still"]
SHRINK = 4  # ratings needed before a group's average counts half
FUNNY = {"lol", "lmao", "lmfao", "kekw", "lul", "lulw", "omegalul", "icant", "funny", "xd",
         "kek", "pepelaugh", "dead"}


def group(kind: str, source: str = "") -> str:
    """Collapse jobo's labels into a few groups: 'W', 'funny', 'hype', 'emote'."""
    k = (kind or "").strip().lower()
    if source == "chat spike" or k == "hype":
        return "hype"
    if k and set(k) <= {"w"}:
        return "W"
    if k in FUNNY:
        return "funny"
    return "emote" if k and k != "loud" else "other"


def _score(v):
    """'7.5-8' -> 7.75, '8' -> 8.0, '' -> None."""
    try:
        parts = [float(x) for x in str(v).replace("–", "-").split("-") if x.strip()]
        return sum(parts) / len(parts) if parts else None
    except ValueError:
        return None


def load(path=RATINGS):
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if _score(r.get("my_score")) is not None]


def learn(rows, streamer: str | None = None):
    """{group: bonus in rating points}, e.g. {'funny': +0.9, 'W': -0.8}."""
    if not rows:
        return {}
    def bonuses(rs):
        scores = [_score(r["my_score"]) for r in rs]
        mean = sum(scores) / len(scores)
        by = {}
        for r, s in zip(rs, scores):
            by.setdefault(group(r.get("jobo_kind", ""), r.get("source", "")), []).append(s)
        return {g: round((sum(v) / len(v) - mean) * len(v) / (len(v) + SHRINK), 2)
                for g, v in by.items()}
    out = bonuses(rows)
    mine = [r for r in rows if streamer and r.get("streamer", "").lower() == streamer.lower()]
    if len(mine) >= 5:  # enough for this streamer: blend in their own pattern
        for g, b in bonuses(mine).items():
            out[g] = round((out.get(g, 0) + b) / 2, 2)
    return out


def describe(bonus, n) -> str:
    if not bonus:
        return "no ratings yet"
    names = {"W": "W-spam moments", "funny": "LOL-type moments", "hype": "chat-spike moments",
             "emote": "other emote moments", "other": "audio-only moments"}
    parts = [f"{names.get(g, g)} {b:+.1f}" for g, b in sorted(bonus.items(), key=lambda x: -x[1])]
    return f"from your {n} ratings: " + ", ".join(parts) + " (points vs your average)"


def _sec(ts):
    try:
        v = 0
        for x in str(ts).split(":"):
            v = v * 60 + int(x)
        return v
    except ValueError:
        return None


def apply(moments, bonus, rows=(), vod="", per_point=0.06, cap=0.3):
    """Nudge each candidate's score by what you've rated that kind of moment
    (1 rating point = 6% of the score, at most +-30%). A moment you already rated on this
    same VOD (start within 20 s) uses your actual rating instead, at full strength."""
    vod = str(vod).lstrip("v")
    scores = [_score(r["my_score"]) for r in rows]
    mean = sum(scores) / len(scores) if scores else 0
    seen = [(_sec(r.get("start")), _score(r["my_score"])) for r in rows
            if vod and str(r.get("vod", "")).lstrip("v") == vod]
    for m in moments:
        mine = [s for t, s in seen if t is not None and abs(t - m.start) <= 20]
        if mine:
            b = mine[-1] - mean
            f = max(-0.5, min(0.5, 0.08 * b))
            m.notes.append(f"you rated this moment {mine[-1]:g}/10 before -> score {f:+.0%}")
        else:
            b = bonus.get(group(m.kind, m.source), 0.0)
            f = max(-cap, min(cap, per_point * b))
            if abs(f) >= 0.03:
                m.notes.append(f"your ratings: this kind of moment {b:+.1f} pts -> score {f:+.0%}")
        m.score *= 1 + f
        m.signals["ratings_factor"] = 1 + f


def write_features(out_dir: Path, streamer, stream_date, vod, moments):
    """clips.csv next to the clips: what jobo knew about each one (used when you rate)."""
    rows = []
    for i, m in enumerate(moments, 1):
        look = m.look or {}
        rows.append({"n": i, "clip_file": getattr(m, "file", ""), "streamer": streamer,
                     "stream_date": stream_date, "vod": str(vod).lstrip("v"), "start": _ts(m.start),
                     "end": _ts(m.end), "jobo_kind": m.kind, "jobo_score": round(m.score, 1),
                     "source": m.source, "motion": look.get("motion", ""),
                     "still": look.get("still", ""),
                     "chat_x": round(m.signals.get("rate_x", 0), 1),
                     "gift_discount": round(1 - m.signals.get("support_factor", 1), 2)})
    if not rows:
        return None
    path = Path(out_dir) / "clips.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def _ts(sec):
    sec = int(max(0, sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def rate(folder, scores=None, notes=None, path=RATINGS, ask=input, say=print):
    """Add your ratings for the clips in `folder` to ratings.csv. scores: list of numbers
    (or strings like '7.5-8') in clip order; asked one by one if not given."""
    folder = Path(folder)
    feats = folder / "clips.csv"
    if not feats.exists():
        raise FileNotFoundError(f"{feats} not found (run jobo on a stream first; it writes "
                                "clips.csv next to the clips)")
    with open(feats, newline="", encoding="utf-8") as f:
        clips = list(csv.DictReader(f))
    if scores is not None and len(scores) != len(clips):
        raise ValueError(f"{len(clips)} clips in {folder}, but {len(scores)} scores given")
    new = []
    for k, c in enumerate(clips):
        if scores is None:
            s = ask(f"clip {c['n']} ({c['clip_file'] or c['start']}, {c['jobo_kind']}): "
                    "your score 1-10 (Enter to skip): ").strip()
            if not s:
                continue
            note = ask("  note (optional): ").strip()
        else:
            s, note = str(scores[k]), (notes[k] if notes and k < len(notes) else "")
        if _score(s) is None:
            say(f"  skipping clip {c['n']}: '{s}' isn't a score")
            continue
        new.append({"date_reviewed": dt.date.today().isoformat(), "streamer": c["streamer"],
                    "stream_date": c["stream_date"], "vod": c["vod"],
                    "clip_file": c["clip_file"], "start": c["start"],
                    "jobo_kind": c["jobo_kind"], "jobo_score": c["jobo_score"],
                    "my_score": s, "gameplay": "", "what_happened": "", "note": note,
                    "source": c["source"], "motion": c["motion"], "still": c["still"]})
    if not new:
        say("nothing to save")
        return 0
    path = Path(path)
    exists = path.exists() and path.stat().st_size > 0
    if exists:  # keep the file's own columns, adding any new ones at the end
        with open(path, newline="", encoding="utf-8") as f:
            have = next(csv.reader(f), [])
        fields = have + [x for x in FIELDS if x not in have]
        if fields != have:
            rows = load_all(path)
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
    else:
        fields = FIELDS
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerows(new)
    rows = load(path)
    say(f"saved {len(new)} ratings to {path}")
    say(describe(learn(rows), len(rows)))
    return len(new)


def load_all(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(argv):
    import argparse
    p = argparse.ArgumentParser(prog="autoclipper rate",
                                description="Rate the clips in a folder (1-10) so jobo learns "
                                            "what you like.")
    p.add_argument("folder", help="the clips folder, e.g. clips/jasontheween_12-6-26")
    p.add_argument("scores", nargs="*", help="scores in clip order, e.g. 8 4 7.5 8 7 "
                                             "(asks one by one if left out)")
    p.add_argument("--notes", help='notes in clip order, separated by "|"')
    p.add_argument("--file", default=str(RATINGS), help="ratings file (default: ratings.csv)")
    a = p.parse_args(argv)
    notes = a.notes.split("|") if a.notes else None
    try:
        rate(a.folder, a.scores or None, notes, a.file)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"error: {e}")
