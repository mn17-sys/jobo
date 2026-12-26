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
   (if `python` isn't found, use `py`). Don't add `--captions`: step 5 captions the
   clean clips. One jobo run at a time.
4. Never add `--ai` (it costs money). Don't edit any code, don't install anything, and don't
   start the app or any other long-running command.
5. Don't poll; wait for the background command's finish notice. Then make EVERY clip ready to post,
   without being asked. For each clip: `python -m autoclipper.subs draft CLIP.mp4` (add `--cam x,y,w,h`
   if the streamer isn't in the top 800 px), fix the lines marked "?" in `CLIP.subs.txt`, then
   `python -m autoclipper.subs burn CLIP.mp4 --hook "Line one\NLine two"`. The hook is a curiosity
   gap that names the streamer, no emoji. Write a short description (max 5 hashtags) and a YouTube
   title for each.
   Reply briefly: the finished files with their description and title, plus any "⚠" warnings from the
   clip checks (wrong facecam, frozen or silent opening). The folder also has review.html and post.txt.
6. If it fails, show the error message and stop. Don't retry or try fixes on your own.
7. Wrong caption word later: edit it in that clip's `CLIP.subs.txt`, then run
   `python -m autoclipper.subs burn CLIP.mp4` once. It writes a new file. Touch no other clip.
