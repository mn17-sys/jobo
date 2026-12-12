"""Unit tests for the stream-intelligence layer (no network)."""
import json

import numpy as np
import pytest

from autoclipper.intel import db as dbm
from autoclipper.intel import evidence, live, scoring, views


@pytest.fixture
def con(tmp_path):
    c = dbm.connect(tmp_path / "t.db")
    dbm.upsert_creator(c, "Jason", 1, "Jason campaign", accounts=[
        {"platform": "twitch", "login": "JasonTheWeen", "capture_basis": "campaign"}])
    return c


def cand(**kw):
    base = {"creator": "Jason", "platform": "twitch", "vod_id": "1", "start": 100.0,
            "end": 118.0, "prescore": 50, "transcript": "bro what"}
    return {**base, **kw}


def test_migrations_idempotent(tmp_path):
    p = tmp_path / "x.db"
    dbm.connect(p).close()
    c = dbm.connect(p)
    assert c.execute("PRAGMA user_version").fetchone()[0] == len(dbm.MIGRATIONS)


def test_watchlist_lowercases_login(con):
    rows = dbm.watchlist(con, "twitch")
    assert [r["login"] for r in rows] == ["jasontheween"]


def test_overlapping_candidates_merge(con):
    a, new_a = dbm.upsert_candidate(con, cand())
    b, new_b = dbm.upsert_candidate(con, cand(start=104.0, end=121.0, prescore=70))
    c, new_c = dbm.upsert_candidate(con, cand(start=300.0, end=318.0))
    assert new_a and not new_b and new_c and a == b != c
    assert con.execute("SELECT prescore FROM clip_candidates WHERE id=?", (a,)).fetchone()[0] == 70
    # a different VOD at the same time is a different candidate
    d, new_d = dbm.upsert_candidate(con, cand(vod_id="2"))
    assert new_d and d != a


def test_rescan_keeps_review_status(con):
    a, _ = dbm.upsert_candidate(con, cand())
    dbm.review(con, a, "reject", 3, "no story")
    dbm.upsert_candidate(con, cand(prescore=90))
    assert con.execute("SELECT status FROM clip_candidates WHERE id=?", (a,)).fetchone()[0] == "rejected"


def test_bad_status_rejected(con):
    a, _ = dbm.upsert_candidate(con, cand())
    with pytest.raises(ValueError):
        dbm.set_status(con, a, "posted")


def test_job_resume_row(con, tmp_path):
    j = dbm.get_or_create_job(con, "vod_scan", "u", tmp_path)
    dbm.update_job(con, j["id"], stage="audio")
    assert dbm.get_or_create_job(con, "vod_scan", "u")["stage"] == "audio"


def words(text, t0=100.0, step=0.4):
    return [(t0 + k * step, t0 + k * step + 0.3, w) for k, w in enumerate(text.split())]


def test_text_features():
    tf = scoring.text_features(words("yo jason no way bro what did he just do haha"), 100, 118)
    assert tf["n_words"] == 11 and "jason" in tf["names"] and tf["words_first3s"] >= 6
    assert tf["longest_gap_s"] > 10  # talking stops after ~4.5 s


def test_score_rules():
    talk = scoring.text_features(words("jason no way bro what did he just do haha " * 4), 100, 116)
    sig = {"audio": 5, "chat": 4, "spike": 4, "support_factor": 1.0}
    good, br, flags, conf = scoring.score(sig, talk, priority=1, payoff_at=8)
    gifted, _, gflags, _ = scoring.score({**sig, "support_factor": 0.3}, talk, priority=1, payoff_at=8)
    silent, _, sflags, _ = scoring.score(sig, scoring.text_features([], 100, 116), priority=1)
    assert good > gifted and good > silent
    assert any("gifted" in f for f in gflags) and any("talking" in f for f in sflags)
    assert set(br) == set(scoring.WEIGHTS) and 0 < conf < 1 and 0 <= good <= 100


def test_calibration():
    assert scoring.calibration([(1, 1), (2, 2)])["spearman"] is None
    assert scoring.calibration([(10, 2), (20, 4), (30, 6), (40, 8)])["spearman"] == 1.0
    assert scoring.calibration([(10, 8), (20, 6), (30, 4), (40, 2)])["spearman"] == -1.0


def test_live_buffer_evicts_and_windows():
    b = live.LiveBuffer(buffer_s=10)
    for k in range(10):
        b.add(k, 1000.0 + 2 * k, 2.0, bytes([k]))
    assert not b.add(3, 0, 2, b"x")  # old sequence ignored
    lo, hi = b.span()
    assert hi - lo <= 10
    data, w0 = b.window(1012.5, 1015.0)
    assert data == bytes([6, 7]) and w0 == 1012.0


def test_parse_playlist_program_date_time():
    text = """#EXTM3U
#EXT-X-MEDIA-SEQUENCE:500
#EXT-X-PROGRAM-DATE-TIME:2026-12-12T04:00:00.000Z
#EXTINF:2.000,live
seg500.ts
#EXTINF:2.000,live
seg501.ts
"""
    segs, init = live.parse_media_playlist(text, "https://h/p/index.m3u8")
    assert [s[0] for s in segs] == [500, 501] and init is None
    assert segs[1][1] - segs[0][1] == 2.0 and segs[0][3] == "https://h/p/seg500.ts"


def test_detector_fires_once_per_spike():
    d = live.Detector(history_s=240, pct=97, cooldown_s=30, warmup_s=60)
    rng = np.random.default_rng(0)
    quiet = -30 + rng.normal(0, 1, 120)
    assert d.push(0, quiet) == []
    loud = np.r_[np.full(5, -5.0), -30 + rng.normal(0, 1, 20)]
    fired = d.push(120, loud)
    assert len(fired) == 1 and 120 <= fired[0][0] <= 126


GOOD = {"what_happened": "x", "why_interesting": "y", "works_without_context": True,
        "hook": "Jason did THIS", "title": "t", "suggested_start": 10, "suggested_end": 25,
        "category": "humor", "viral_potential": 7, "confidence": 0.6, "concerns": [],
        "decision": "review", "reason": "r"}


def test_verdict_validation_and_save(con):
    assert evidence.validate(dict(GOOD))
    for bad in ({**GOOD, "viral_potential": 11}, {**GOOD, "category": "epic"},
                {**GOOD, "suggested_end": 5}, {**GOOD, "extra": 1},
                {k: v for k, v in GOOD.items() if k != "hook"}, {**GOOD, "confidence": True}):
        with pytest.raises(ValueError):
            evidence.validate(bad)
    a, _ = dbm.upsert_candidate(con, cand())
    evidence.save_verdict(con, a, {**GOOD, "decision": "reject"})
    row = con.execute("SELECT status, hook FROM clip_candidates WHERE id=?", (a,)).fetchone()
    assert row["status"] == "rejected" and row["hook"] == "Jason did THIS"


def test_views_render(con, tmp_path):
    a, _ = dbm.upsert_candidate(con, cand(status="awaiting_review", flags=["dead air"]))
    assert "dead air" in views.review_page(con, tmp_path / "r.html").read_text()
    assert "Jason" in views.dashboard(con, tmp_path / "d.html").read_text()
    assert "Daily clip ops report" in views.report(con, tmp_path / "r.md").read_text()


def test_live_refuses_without_capture_basis(con):
    dbm.upsert_creator(con, "Other", 3, accounts=[{"platform": "twitch", "login": "other"}])
    with pytest.raises(PermissionError):
        live.watch("other", con=con)
