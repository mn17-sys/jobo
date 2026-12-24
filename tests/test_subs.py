"""python -m pytest tests/test_subs.py (no models or network needed)"""
import numpy as np
import pytest

from autoclipper import subs


def w(s, e, t, p=0.9):
    return s, e, t, p


def test_vote_marks_disagreement_and_keeps_dropped_words():
    a = [w(0, .3, "who"), w(.3, .6, "can"), w(.6, .9, "get"), w(.9, 1.3, "close.", .4)]
    b = [w(0, .3, "who"), w(.3, .6, "can"), w(.6, .9, "get"), w(.9, 1.3, "kills.", .8), w(3, 3.2, "uh", .2)]
    words, dropped = subs.vote(a, b)
    assert [x["t"] for x in words] == ["who", "can", "get", "kills."]
    assert [x["ok"] for x in words] == [True, True, True, False] and words[-1]["alt"] == "close."
    assert [d[2] for d in dropped] == ["uh"]


def test_three_models_vote():
    a, b = [w(0, .3, "nine", .9), w(1, 1.2, "um", .8)], [w(0, .3, "ninth", .5)]
    words, dropped = subs.vote(a, [w(.1, .4, "ninth.", .8)], b)
    assert [(x["t"], x["ok"], x["sure"], x["alt"]) for x in words] == [("ninth.", True, False, "nine")]
    assert words[0]["s"] == 0 and [d[2] for d in dropped] == ["um"]


def test_respell():
    ws = [dict(t="Dante's"), dict(t="Closey,"), dict(t="dance")]
    assert [x["t"] for x in subs.respell(ws, ["Dantes", "Closey=Cloakzy"])] == ["Dantes", "Cloakzy,", "dance"]


def test_chunks_are_even_and_break_at_punctuation():
    ph = [dict(s=i * .3, e=i * .3 + .25, t=t) for i, t in enumerate("no one else has killed a team, at all".split())]
    got = [" ".join(x["t"] for x in c) for c in subs.chunk(ph)]
    assert got == ["no one", "else has killed", "a team,", "at all"], got


def test_who_uses_mouth_to_pick_the_streamer():
    """Two voices; the mouth moves only while the one that talks LESS is speaking."""
    x = np.zeros(int(8 * subs.SR), np.float32)
    units = [(0, 1.5), (2, 3.5), (4, 5.5), (6, 7.5)]
    for k, (s, e) in enumerate(units):
        x[int(s * subs.SR):int(e * subs.SR)] = 1 if k == 1 else -1
    embed = lambda z: np.array([1, 0.0]) if z.mean() > 0 else np.array([0.0, 1])  # noqa: E731
    t = np.arange(0, 8, 1 / 15)
    d = np.where((t >= 2) & (t <= 3.5), 0.02, 0.0002)
    got = subs.who(x, units, (t, d, "face"), embed)
    assert [g[0] for g in got] == ["B", "W", "B", "B"]


def test_file_round_trip(tmp_path):
    p = tmp_path / "a.subs.txt"
    subs.write([[0.5, 1.0, "B", "hi", "~words? [hi|high]"], [1.0, 2.0, "W", "hello # one", "speaker? 60%"], [2.0, 3.0, "-", "junk", ""]], p)
    assert subs.parse(p) == [(0.5, 1.0, "B", "hi"), (1.0, 2.0, "W", "hello # one")]
    assert [x[0] for x in p.read_text().splitlines()[2:]] == ["~", "?", " "]
    p.write_text("1.0 0.5 | W | backwards\n")
    with pytest.raises(SystemExit):
        subs.parse(p)


def test_long_lines_shrink_to_fit():
    pytest.importorskip("PIL")
    text, shrunk = subs.ass([(0, 1, "W", "grandmaster adc challenger player")])
    assert shrunk and "\\fs76" not in text
    assert "SH*T" in subs.ass([(0, 1, "W", "oh shit")])[0]


def test_hook_newline_typo_and_banned_name(tmp_path):
    setup = tmp_path / "s.json"
    setup.write_text('{"_never": {"pge ?4": "write PGE"}}')
    assert subs.clean_hook(r"PGE saw this\nand did THIS", setup) == r"PGE saw this\Nand did THIS"
    assert subs.clean_hook(r"One\NTwo", setup) == r"One\NTwo"
    with pytest.raises(SystemExit, match="write PGE"):
        subs.clean_hook(r"PGE4 did\NTHIS", setup)
