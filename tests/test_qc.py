import subprocess

import pytest

from autoclipper import qc


def make(p, video="testsrc2=s=1080x1920:r=10:d=12", audio="sine=f=300:d=12,volume=0dB", *extra):
    a = ["-f", "lavfi", "-i", audio] if audio else []
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", video, *a, "-c:v", "libx264", "-preset", "ultrafast",
                    *extra, str(p)], check=True)
    return p


@pytest.mark.parametrize("kw, status, word", [
    ({}, "PASS", ""),
    (dict(video="testsrc2=s=1920x1080:r=10:d=12"), "FAIL", "1920x1080"),
    (dict(audio=None), "FAIL", "no sound"),
    (dict(audio="sine=f=300:d=12,volume=0:enable='lt(t,3)'"), "FAIL", "silent 0.0-3.0"),
    (dict(audio="sine=f=300:d=12,volume=-25dB"), "WARN", "quiet"),
    (dict(video="color=black:s=1080x1920:r=10:d=1[a];testsrc2=s=1080x1920:r=10:d=11[b];[a][b]concat"), "FAIL", "black 0.0-1.0"),
    (dict(video="testsrc2=s=1080x1920:r=10:d=12,trim=0:6,tpad=stop_mode=clone:stop_duration=6"), "WARN", "frozen"),
    (dict(video="testsrc2=s=1080x1920:r=10:d=5", audio="sine=f=300:d=5"), "WARN", "5s long"),
])
def test_finds_the_problem(tmp_path, kw, status, word):
    got = qc.check(make(tmp_path / "a.mp4", **kw))
    assert got[0] == status and word in "; ".join(got[3]), got


def test_broken_file(tmp_path):
    p = make(tmp_path / "a.mp4")
    p.write_bytes(p.read_bytes()[:5000])
    assert qc.check(p)[0] == "FAIL"
    assert qc.main([str(tmp_path)]) == 1


def test_louder_copy(tmp_path):
    make(tmp_path / "a.mp4", audio="sine=f=300:d=12,volume=-25dB")
    qc.main([str(tmp_path), "--fix-loudness"])
    assert "quiet" not in "; ".join(qc.check(tmp_path / "normalized" / "a_loud.mp4")[3])


def test_slurs_are_found_and_lookalikes_are_not():
    words = [(1.0, 1.2, "Bigger"), (2.0, 2.3, "retired,"), (3.2, 3.5, "Retard."), (4, 4.2, "spicy"), (5, 5.2, "chinks")]
    got = qc.slurs(words)
    assert len(got) == 2 and "3.2s" in got[0] and "5.0s" in got[1]
