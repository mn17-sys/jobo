---
description: Cut captioned vertical clips from a Twitch stream (free, no --ai)
argument-hint: <streamer> [game] <date> [count]
allowed-tools: Bash(python -m autoclipper:*), Bash(py -m autoclipper:*), Bash(python -m autoclipper.subs:*), Bash(py -m autoclipper.subs:*)
---

Cut clips with jobo (autoclipper) for: `$ARGUMENTS`

The input is `streamer [game] date [count]`, for example `jasontheween fortnite 12/7/26 5`.

1. If no clip count is at the end (the last word is the date), add ` 5`.
2. Build the output folder as `clips/<streamer>_<date>`, with `/` in the date replaced by `-`
   (e.g. `clips/jasontheween_12-7-26`).
3. Run this ONE command from the repo root, **in the background**:
   `python -m autoclipper "<input with count>" -o "<folder>"`
   (if `python` isn't found, use `py`). Captions are off by default; add `--captions` only
   when asked (it uses Whisper large-v3; never `--whisper base`). One jobo run at a time.
4. Never add `--ai` (it costs money). Don't edit any code, don't install anything, and don't
   start the app or any other long-running command.
5. Don't poll; wait for the background command's finish notice, then reply in 2–3 lines: how many clips were
   made and the folder they're in, plus any "⚠" warnings from the clip checks (wrong facecam,
   frozen or silent opening). The folder also has review.html and post.txt.
6. If it fails, show the error message and stop. Don't retry or try fixes on your own.
7. Wrong caption word: edit it in that clip's `CLIP.subs.txt`, then run
   `python -m autoclipper.subs burn CLIP.mp4` once. It writes a new file. Touch no other clip.
