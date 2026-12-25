"""Faults that real sessions found only by looking at the finished clips (made-up media, no models or network)."""
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from autoclipper import checks, render, transcribe

cv2 = pytest.importorskip("cv2")


def make(path, *args):
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", *args, "-c:v", "libx264", "-preset", "ultrafast",
                    str(path)], check=True)
    return path


# ---------- frozen opening ----------

SOUND = ["-f", "lavfi", "-i", "sine=d=2", "-shortest"]


@pytest.mark.parametrize("video, sound, says", [
    ("testsrc2=s=270x480:r=10:d=2", SOUND, []),
    ("testsrc2=s=270x480:r=10:d=1,tpad=start_mode=clone:start_duration=1", SOUND, ["frozen frame for 1.0 s"]),
    ("testsrc2=s=270x480:r=10:d=2", ["-f", "lavfi", "-i", "anullsrc=d=2", "-shortest"], ["first second is silent"]),
])
def test_opening_check(tmp_path, video, sound, says):
    got = checks.check_clip(make(tmp_path / "a.mp4", video, *sound), facecam=False)["warnings"]
    assert len(got) == len(says) and all(s in g for s, g in zip(says, got)), got


def test_a_clip_that_starts_between_keyframes_is_not_frozen(tmp_path):
    """A piece of a Twitch stream (.ts) with a keyframe every 4 s once opened frozen."""
    src = make(tmp_path / "src.ts", "testsrc2=s=320x180:r=10:d=9", "-f", "lavfi", "-i", "sine=d=9", "-g", "40",
               "-keyint_min", "40", "-sc_threshold", "0")
    out = render.render(src, tmp_path / "a.mp4", 7.4, 8.9, layout="blur")
    assert checks.opening_check(out)[0] == 0


# ---------- facecam ----------

def face(w, h):
    """A drawn face that the detector accepts."""
    im = np.full((h, w, 3), (60, 50, 45), np.uint8)
    c = w // 2

    def oval(x, y, a, b, colour):
        cv2.ellipse(im, (int(x), int(y * h)), (int(a * w), int(b * h)), 0, 0, 360, colour, -1)
    oval(c, .5, .36, .44, (150, 180, 225))
    oval(c, .13, .38, .13, (25, 30, 40))
    for s in (-.15, .15):
        oval(c + s * w, .38, .1, .018, (30, 35, 50))
        oval(c + s * w, .44, .085, .035, (70, 80, 110))
        oval(c + s * w, .44, .03, .025, (15, 15, 20))
        oval(c + s * w / 3, .62, .017, .011, (80, 100, 140))
    oval(c, .74, .13, .025, (60, 60, 150))
    return cv2.GaussianBlur(im, (0, 0), w / 90)


def test_missing_facecam_is_flagged(tmp_path):
    for name, top in (("cam", face(150, 180)), ("game", np.full((180, 150, 3), 90, np.uint8))):
        im = np.full((960, 540, 3), 70, np.uint8)
        im[70:250, 195:345] = top
        cv2.imwrite(str(tmp_path / f"{name}.png"), im)
        subprocess.run(["ffmpeg", "-v", "error", "-loop", "1", "-r", "4", "-t", "1", "-i", str(tmp_path / f"{name}.png"),
                        "-pix_fmt", "yuv420p", "-preset", "ultrafast", str(tmp_path / f"{name}.mp4")], check=True)
    assert checks.facecam_check(tmp_path / "cam.mp4", 1) == 1
    assert "no face found in the facecam panel" in checks.check_clip(tmp_path / "game.mp4")["warnings"][0]


def test_the_streamers_cam_is_the_biggest_one_and_never_mid_screen():
    from autoclipper import cli, facecam
    frames = []
    for k in range(3):
        im = np.random.default_rng(k).integers(60, 90, (540, 960, 3), np.uint8)
        for x, y, w, h in ((0, 380, 280, 160), (780, 0, 180, 100)):  # streamer bottom left, friend top right
            im[y:y + h, x:x + w] = 200
            fh = h - 12
            im[y + 6:y + h - 6, x + 6:x + w - 6] = (90, 70, 60)
            fw = int(fh * .83)
            im[y + 6:y + 6 + fh, x + (w - fw) // 2:x + (w - fw) // 2 + fw] = face(fw, fh)
        frames.append(im)
    x, y, w, h = facecam.detect(frames)
    assert facecam.same_cam((0, .7, .29, .3), (x, y, w, h)) and cli._at_edge((x, y, w, h)), (x, y, w, h)
    assert w == pytest.approx(.29, abs=.03) and h == pytest.approx(.3, abs=.04)
    assert facecam.detect(frames, "right")[0] > .75
    assert not cli._at_edge((.4, .3, .2, .2))  # a character in the game


# ---------- words ----------

def test_every_listen_gives_the_same_words(monkeypatch):
    """Whisper's random retries once gave three transcripts of one clip."""
    asked = []

    class Model:
        def __init__(self, *a, **k):
            pass

        def transcribe(self, x, **k):
            asked.append(k)
            return [], None
    from autoclipper import stt, subs
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=Model))
    monkeypatch.setattr(transcribe, "_model", lambda size: Model())
    monkeypatch.setattr(stt, "recognizer", lambda n: 1 / 0)
    transcribe._run(None, "large-v3", 0)
    subs.hear(None, None, log=lambda m: None)
    assert len(asked) == 3
    assert all(k["temperature"] == 0 and k["condition_on_previous_text"] is False for k in asked)


def test_real_words_survive(tmp_path, monkeypatch):
    for w in "class assassin pass Dickens cockpit peacock cocktail title spicy snigger Scunthorpe don't".split():
        assert render.censor(w) == w
    assert [render.censor(w) for w in ("shit!", "motherfucker", "dumbass")] == ["sh*t!", "motherf*cker", "dumba**"]
    # said twice on purpose: the filter for repeats once deleted it
    said = [(k * .4, k * .4 + .3, w) for k, w in enumerate("don't move don't move shit don't move".split())]
    monkeypatch.setattr(transcribe, "_read", lambda *a: None)
    monkeypatch.setattr(transcribe, "_run", lambda *a: ([], said))
    monkeypatch.setattr(transcribe, "_speech_regions", lambda *a: [(0, 2.8)])
    words = transcribe.transcribe_window(None, 0, 3)[1]
    ass = render.write_captions(render.caption_lines(words, 0, 3), tmp_path / "a.ass", True).read_text()
    text = " ".join(x.rsplit(",,", 1)[1] for x in ass.splitlines() if x.startswith("Dialogue"))
    assert text == "DON'T MOVE DON'T MOVE SH*T DON'T MOVE"
