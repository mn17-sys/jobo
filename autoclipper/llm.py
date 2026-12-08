"""Optional: have Claude judge each candidate, tighten its timing and write a title."""
import json

SYSTEM = """You review candidate highlight clips from a livestream VOD for short-form \
(TikTok / Reels / Shorts) clipping. For each candidate you get the transcript of the window \
(timestamps are seconds relative to the window start) and the most common chat messages.
Judge how well it would work as a standalone short: is there a clear setup and payoff, \
is it genuinely funny or hype, does it make sense without context?
Pick the tightest start/end inside the window that keeps the setup and the full reaction."""

SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "number", "description": "0-10 viral potential"},
        "category": {"type": "string", "enum": ["funny", "hype", "wholesome", "rage", "skill", "other", "not_a_clip"]},
        "title": {"type": "string", "description": "short hooky caption, under 70 chars, no hashtags"},
        "reason": {"type": "string"},
        "start_offset": {"type": "number", "description": "seconds from window start"},
        "end_offset": {"type": "number", "description": "seconds from window start"},
    },
    "required": ["score", "category", "title", "reason", "start_offset", "end_offset"],
    "additionalProperties": False,
}


class Judge:
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low"):
        import anthropic
        self.client = anthropic.Anthropic()  # uses ANTHROPIC_API_KEY or `ant auth login`
        self.model = model
        self.effort = effort

    def review(self, window_start, window_end, segments, chat_lines, streamer=""):
        lines = [f"[{s - window_start:5.1f}-{e - window_start:5.1f}] {t}" for s, e, t in segments]
        prompt = (
            f"Streamer: {streamer or 'unknown'}\n"
            f"Window length: {window_end - window_start:.0f}s\n\n"
            f"<transcript>\n{chr(10).join(lines) or '(no speech detected)'}\n</transcript>\n\n"
            f"<chat>\n{chr(10).join(chat_lines) or '(no chat available)'}\n</chat>"
        )
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=4000,
            system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": self.effort,
                           "format": {"type": "json_schema", "schema": SCHEMA}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            return None
        text = next(b.text for b in resp.content if b.type == "text")
        out = json.loads(text)
        length = window_end - window_start
        s = min(max(0.0, out["start_offset"]), length - 5)
        e = max(min(length, out["end_offset"]), s + 5)
        out["start"], out["end"] = window_start + s, window_start + e
        return out
