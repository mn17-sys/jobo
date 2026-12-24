import json
import subprocess
import urllib.error

import numpy as np
import pytest

from autoclipper import cut, hls, stt


def test_split_covers_everything_and_cuts_at_quiet():
    x = np.random.default_rng(0).normal(0, 0.1, 60 * stt.SR).astype(np.float32)
    x[20 * stt.SR:int(20.5 * stt.SR)] = 0
    c = stt.split(x)
    assert c[0] == 0 and c[-1] == len(x) and c == sorted(c)
    assert 20 <= c[1] / stt.SR <= 20.5
    assert max(b - a for a, b in zip(c, c[1:])) <= 28.1 * stt.SR


def test_split_short_and_empty():
    assert stt.split(np.zeros(100, np.float32)) == [0, 100]


def test_lines_break_on_sentences_pauses_and_length():
    ws = [(0, .2, "I"), (.3, .5, "won."), (.6, .8, "It"), (.9, 1, "cost"), (1.1, 1.3, "3."), (1.4, 1.5, "5"),
          (5, 5.2, "bro")]
    assert stt.lines(ws) == [(0, "I won."), (.6, "It cost 3. 5"), (5, "bro")]
    assert len(stt.lines([(i, i + .9, "a") for i in range(30)])) == 3


def test_seconds():
    assert cut.seconds("1:02:03.5") == 3723.5 and cut.seconds("75") == 75


def test_unknown_layout():
    with pytest.raises(SystemExit):
        cut.layout_filter("wide")


def test_muted_segment_is_found_under_its_other_name(monkeypatch):
    seen = []

    def get(url, tries=4):
        seen.append(url)
        if "-muted" not in url:
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)
        return b"ok"
    monkeypatch.setattr(hls, "_get", get)
    assert hls._segment("https://x/12.ts") == b"ok" and seen[-1] == "https://x/12-muted.ts"


@pytest.fixture
def vod(tmp_path):
    """30 s of .ts segments with uneven lengths; brightness rises every second, a beep at 20 s."""
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=640x360:r=30:d=30,"
                    "geq=lum='16+floor(T)*7':cb=128:cr=128", "-f", "lavfi", "-i",
                    "aevalsrc='if(between(t,20,20.1),sin(2*PI*1000*t),0)':d=30:s=48000", "-g", "30",
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-f", "hls", "-hls_time", "4",
                    "-hls_list_size", "0", str(tmp_path / "v.m3u8")], check=True)
    return (tmp_path / "v.m3u8").as_uri()


@pytest.mark.parametrize("layout", ["crop", "zoom:.5:.5:.6", "cam:0,0,.3,.3:.5", "blur"])
def test_clip_joins_exact_ranges(vod, tmp_path, layout):
    out = tmp_path / "o.mp4"
    cut.main(["clip", vod, str(out), layout, "9-11", "19-21"])
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height:format=duration", "-of",
                        "csv=p=0", str(out)], capture_output=True, text=True).stdout.split()
    assert p[0] == "1080,1920" and abs(float(p[-1]) - 4) < 0.08
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-vf", "crop=8:8,scale=1:1,format=gray", "-f",
                          "rawvideo", "-"], capture_output=True).stdout
    lum = [raw[int(t * 30)] for t in (.5, 1.5, 2.5, 3.5)]       # stream seconds 9, 10, 19, 20
    assert all(abs(v - (s * 7) * 255 / 219) < 4 for v, s in zip(lum, (9, 10, 19, 20)))
    a = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-ac", "1", "-ar", "16000", "-f",
                                      "s16le", "-"], capture_output=True).stdout, np.int16)
    assert abs(np.argmax(np.abs(a) > 5000) / 16000 - 3) < 0.05   # the beep at 20 s lands at 3 s


def test_range_past_the_end_is_refused(vod, tmp_path):
    with pytest.raises(SystemExit, match="past the end"):
        cut.clip(vod, tmp_path / "o.mp4", "crop", [(25, 60)])


def test_a_video_file_can_be_the_source(vod, tmp_path):
    raw, out = tmp_path / "raw.mp4", tmp_path / "tall.mp4"
    cut.main(["clip", vod, str(raw), "raw", "9-12"])
    cut.main(["clip", str(raw), str(out), "blur", "all"])
    assert abs(cut._length(out) - 3) < 0.08
    with pytest.raises(SystemExit, match="all"):
        cut.main(["clip", vod, str(out), "raw", "all"])


def test_transcribe_continues_a_live_stream(tmp_path, monkeypatch):
    import wave
    from autoclipper import stt
    wav, out = tmp_path / "a.wav", tmp_path / "t.txt"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(stt.SR)
        w.writeframes(b"\0\0" * stt.SR * 30)
    out.write_text("0:00:05 kept line\n0:00:21 replaced line\n")
    did = []

    class Pool:
        def __init__(self, n): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass

        def imap_unordered(self, f, jobs):
            for j in jobs:
                did.append(j[1])
                j[3].write_text(json.dumps([[25.0, 25.3, "new"]]))
                yield
    monkeypatch.setattr(stt, "model", lambda log: None)
    monkeypatch.setattr(stt.mp, "get_context", lambda k: type("C", (), {"Pool": Pool}))
    stt.transcribe(wav, out, start=20)
    assert did == [20] and out.read_text() == "0:00:05 kept line\n0:00:25 new\n"
