"""Evidence packets: what Claude (or Mason) needs to judge a candidate without watching
the stream. A few frames + the transcript with context + the signals + the rules.

Two ways to get Claude's read:
  1. In a Claude Code session (how this operation already runs, no extra cost): the
     session reads packet.md and the frames and writes its verdict with
     `python -m autoclipper intel verdict <id> verdict.json`.
  2. Claude API (`intel analyze --api`): needs ANTHROPIC_API_KEY or `ant auth login`, and
     costs money per call, so it is off unless asked for.
Model output is validated against SCHEMA and only ever stored as data."""
import json
from pathlib import Path

from ..util import fmt_ts, run
from . import db as dbm

RULES = """Mason's clip rules (from the project notes; they outrank generic viral advice):
- Story over fights: the clip needs a one-line, title-able bit with a known name. A plain
  fight or play with nothing said or at stake performs like filler: reject it.
- The first 3 seconds decide it. Start on the first real line or play, never on dead air.
- End ~1.5-2 s after the payoff; viewers leave right after it. ~12-17 s total is typical.
- Prefer stacked multi-person reactions. Talk-only rants on death/lobby screens are mid.
- Chat spikes right after gifted subs/bits are false positives.
- Avoid moments that are already viral or widely clipped (TikTok flags reposts).
- Campaign rules: no logos/gambling overlays, no negativity/rage bait, English only,
  no AI-generated content in the clip itself."""

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["what_happened", "why_interesting", "works_without_context", "hook",
                 "title", "suggested_start", "suggested_end", "category", "viral_potential",
                 "confidence", "concerns", "decision", "reason"],
    "properties": {
        "what_happened": {"type": "string"},
        "why_interesting": {"type": "string"},
        "works_without_context": {"type": "boolean"},
        "hook": {"type": "string", "description": "2-second on-screen hook text, names the streamer, no emoji"},
        "title": {"type": "string", "description": "one-line story title"},
        "suggested_start": {"type": "number", "description": "VOD seconds"},
        "suggested_end": {"type": "number", "description": "VOD seconds"},
        "category": {"type": "string", "enum": ["humor", "surprise", "emotion", "conflict",
                                                 "story", "hype", "skill", "other"]},
        "viral_potential": {"type": "integer", "minimum": 0, "maximum": 10},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "concerns": {"type": "array", "items": {"type": "string"}},
        "decision": {"type": "string", "enum": ["review", "reject"]},
        "reason": {"type": "string"},
    },
}


def validate(v: dict) -> dict:
    """Small strict validator (no extra dependency). Raises ValueError on bad output."""
    if not isinstance(v, dict):
        raise ValueError("verdict must be an object")
    props = SCHEMA["properties"]
    missing = [k for k in SCHEMA["required"] if k not in v]
    extra = [k for k in v if k not in props]
    if missing or extra:
        raise ValueError(f"missing {missing} / unexpected {extra}")
    types = {"string": str, "boolean": bool, "number": (int, float), "integer": int,
             "array": list}
    for k, spec in props.items():
        val = v[k]
        if not isinstance(val, types[spec["type"]]) or (spec["type"] in ("number", "integer")
                                                         and isinstance(val, bool)):
            raise ValueError(f"{k}: expected {spec['type']}")
        if "enum" in spec and val not in spec["enum"]:
            raise ValueError(f"{k}: {val!r} not in {spec['enum']}")
        if "minimum" in spec and not spec["minimum"] <= val <= spec["maximum"]:
            raise ValueError(f"{k}: out of range")
    if v["suggested_end"] <= v["suggested_start"]:
        raise ValueError("suggested_end must be after suggested_start")
    return v


def frames(cand, out_dir: Path, info=None, height=480):
    """Stills at setup, payoff and reaction (VOD time), from the HLS stream at 480p."""
    from .. import download, hls
    out_dir.mkdir(parents=True, exist_ok=True)
    url = cand["source_url"].split("?")[0]
    info = info or download.probe(url)
    fmt = hls.pick_format(info, audio_only=False, max_height=height)
    if not fmt:
        return []
    pay = cand["payoff"] if cand["payoff"] and cand["payoff"] > 0 else (cand["start"] + cand["end"]) / 2
    times = [cand["start"] + 1.0, pay, min(cand["end"] - 0.5, pay + 2.5)]
    ts = out_dir / "window.ts"
    off = hls.download_range(fmt["url"], ts, cand["start"], cand["end"])
    paths = []
    for k, t in enumerate(times):
        p = out_dir / f"f{k}_{int(t)}.jpg"
        run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(0.0, t - off):.2f}", "-i", str(ts),
             "-frames:v", "1", "-q:v", "4", str(p)])
        paths.append(str(p))
    ts.unlink(missing_ok=True)
    return paths


def build(con, cand_id, root: Path, with_frames=True, info=None):
    c = con.execute("SELECT * FROM clip_candidates WHERE id=?", (cand_id,)).fetchone()
    d = root / f"cand_{cand_id}"
    d.mkdir(parents=True, exist_ok=True)
    fr = json.loads(c["frames"])
    if with_frames and not fr:
        try:
            fr = frames(c, d, info)
        except Exception as e:
            fr = []
            print(f"  frames failed for {cand_id}: {e}")
    sig = json.loads(c["signals"])
    packet = {
        "candidate_id": c["id"], "creator": c["creator"], "platform": c["platform"],
        "vod_id": c["vod_id"], "watch_link": c["source_url"],
        "window": [c["start"], c["end"]], "payoff": c["payoff"],
        "window_hms": [fmt_ts(c["start"]), fmt_ts(c["end"])],
        "transcript": c["transcript"], "heuristic_prescore": c["prescore"],
        "heuristic_confidence": c["confidence"], "category_guess": c["category"],
        "flags": json.loads(c["flags"]), "campaign": c["campaign"],
        "signals": {k: sig[k] for k in ("audio", "chat", "spike", "w_share", "support_factor",
                                         "speech_share", "words_first3s", "longest_gap_s",
                                         "names", "look", "detector") if k in sig},
        "frames": fr,
    }
    (d / "packet.json").write_text(json.dumps(packet, indent=1))
    (d / "packet.md").write_text(prompt(packet))
    con.execute("UPDATE clip_candidates SET frames=?, evidence_path=?, updated_at=? WHERE id=?",
                (json.dumps(fr), str(d), dbm.now(), cand_id))
    con.commit()
    return d


def prompt(packet):
    return f"""# Clip candidate {packet['candidate_id']}: {packet['creator']} ({packet['window_hms'][0]}-{packet['window_hms'][1]})

Judge whether this moment from a Twitch VOD is worth a 12-17 s vertical clip.
You see the transcript of the window (with a few seconds of context), detection signals
and {len(packet['frames'])} frames (setup, payoff, reaction). Signals are clues, not proof:
a loud moment can be boring and a quiet line can be the best clip of the night.

{RULES}

Campaign: {packet['campaign'] or 'none listed'}
Watch: {packet['watch_link']}
Heuristic flags: {'; '.join(packet['flags']) or 'none'}
Signals: {json.dumps(packet['signals'])}

Transcript (VOD seconds {packet['window'][0]:.0f}-{packet['window'][1]:.0f}, payoff ~{packet['payoff']}):
\"\"\"{packet['transcript'] or '(no speech found)'}\"\"\"

Frames: {', '.join(packet['frames']) or 'none'}

Answer with JSON only, matching this schema:
{json.dumps(SCHEMA['properties'], indent=1)}
"""


def save_verdict(con, cand_id, verdict: dict, scorer="claude"):
    v = validate(verdict)
    con.execute("""UPDATE clip_candidates SET hook=?, title=?, reason=?, updated_at=?
                   WHERE id=?""", (v["hook"], v["title"], v["reason"], dbm.now(), cand_id))
    con.execute("""INSERT INTO candidate_scores(candidate_id, scorer, total, breakdown,
                   confidence, created_at) VALUES (?,?,?,?,?,?)""",
                (cand_id, scorer, v["viral_potential"] * 10, json.dumps(v), v["confidence"],
                 dbm.now()))
    if v["decision"] == "reject":
        con.execute("UPDATE clip_candidates SET status='rejected' WHERE id=? AND status IN "
                    "('detected','analyzing','awaiting_review')", (cand_id,))
        con.execute("""INSERT INTO review_actions(candidate_id, action, reason, reviewer,
                       created_at) VALUES (?,?,?,?,?)""",
                    (cand_id, "reject", v["reason"], scorer, dbm.now()))
    con.commit()
    return v


def analyze_api(con, cand_id, model="claude-opus-5-5", max_usd=None):
    """One Claude API call per candidate: packet text + frames in, validated JSON out.
    Costs money: only runs when explicitly asked for (`intel analyze --api`)."""
    import base64

    import anthropic
    c = con.execute("SELECT evidence_path FROM clip_candidates WHERE id=?", (cand_id,)).fetchone()
    d = Path(c["evidence_path"])
    packet = json.loads((d / "packet.json").read_text())
    content = []
    for f in packet["frames"]:
        content.append({"type": "image", "source": {
            "type": "base64", "media_type": "image/jpeg",
            "data": base64.standard_b64encode(Path(f).read_bytes()).decode()}})
    content.append({"type": "text", "text": (d / "packet.md").read_text()})
    client = anthropic.Anthropic()
    try:
        resp = client.messages.create(
            model=model, max_tokens=4000,
            output_config={"effort": "medium",
                           "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": content}])
    except anthropic.APIError as e:
        con.execute("INSERT INTO model_runs(candidate_id, model, ok, error, created_at) "
                    "VALUES (?,?,?,?,?)", (cand_id, model, 0, str(e)[:300], dbm.now()))
        con.commit()
        raise
    u = resp.usage
    cost = (u.input_tokens * 4 + u.output_tokens * 20) / 1e6  # Opus 5.5 list price, USD
    ok = resp.stop_reason == "end_turn"
    text = next((b.text for b in resp.content if b.type == "text"), "")
    con.execute("""INSERT INTO model_runs(candidate_id, model, input_tokens, output_tokens,
                   cost_usd, ok, error, created_at) VALUES (?,?,?,?,?,?,?,?)""",
                (cand_id, model, u.input_tokens, u.output_tokens, cost, int(ok),
                 None if ok else resp.stop_reason, dbm.now()))
    con.commit()
    if not ok:
        raise RuntimeError(f"model stopped: {resp.stop_reason}")
    return save_verdict(con, cand_id, json.loads(text), scorer=f"claude:{model}"), cost
