I'm combining everything every chat has learned about **jobo** (my Twitch auto-clipper, repo
`mn17-sys/jobo`) into one "super prompt" I can paste into any new chat. Below is the current
version, written by another chat. Please:

1. Read it carefully.
2. Go back through **this** conversation and list everything you learned about jobo that it is
   missing, wrong about, or that contradicts it. Look for: setup steps, commands and flags,
   bugs or gotchas, per-streamer settings (facecam boxes, emotes, date quirks), how clips were
   picked and ranked, what I said I liked or disliked about specific clips, caption/subtitle
   style, how clips were delivered to me, and any rules I gave.
   For each one, say where it came from (e.g. "you said the 1st stableronaldo clip was too long").
   Only include things that actually happened in this chat; don't guess or fill in.
3. Then output the **full updated super prompt** in one code block: the version below with your
   additions merged into the right sections. Keep my rules unless I changed them in this chat;
   if this chat and the version below disagree, keep both and mark it `CONFLICT:` so I can decide.
   Keep it tight, no fluff.

----- CURRENT SUPER PROMPT -----
You're helping me make short vertical clips from Twitch streams with my tool **jobo**
(the `autoclipper` Python package in the GitHub repo `mn17-sys/jobo`). Read all of this before doing anything.

## Setup (only if this is a fresh cloud session)
1. Clone `mn17-sys/jobo` (public repo) and work from its root.
2. Install deps: everything in `requirements.txt` **except `anthropic`**. ffmpeg is needed.
3. Don't change any jobo code unless I explicitly ask for a code change.

## Making clips — rules
- My request looks like `streamer [game] date [count]`, e.g. `adapt fortnite 12/6/26`.
  Default count = 5. If I leave out the streamer or date, ask once, don't guess.
- Run ONE command per streamer, in the background, from the repo root:
  `python -m autoclipper "<streamer> [game] <date> <count>" --whisper base -o "clips/<streamer>_<date with - instead of />"`
  - **Captions: OFF for now** (no `--captions`). I write the captions myself.
  - Never use `--ai` or anything paid.
- Just take jobo's top N. **Don't** pull 15 candidates and whittle them down, and don't rerank yourself.
- Several streamers in one request: run them one after another in the order I gave.
- While rendering: no code edits, no installs, no other long commands. Check every few minutes.
- When done: reply in 2–3 lines (clip count + folder) and **send me every .mp4 in the chat**
  (the container is temporary, so this is how the clips reach my computer).
- On an error: show it and stop. No retries or fixes unless I ask.

## Things learned the hard way
- jobo dates a stream by its **US Eastern start time**. yt-dlp/Twitch dates are UTC, so an
  evening stream shows up as the next day there. Use the Eastern date with jobo.
- Without `--captions`, jobo does **not** transcribe at all (`--whisper` alone does nothing).
- Facecam: jobo auto-detects and remembers a box per streamer in `~/.autoclipper/cams.json`
  (wiped with each new container). On group streams it can grab the wrong person's cam.
  - **adapt**: his stream shows 3 cams top-right; his is the big top one. Use
    `--cam 0.677,0,0.323,0.255` (auto-detect picked Jason's cam instead).
  - **jasontheween**: auto-detect worked (box ≈ 0.75,0.44,0.25,0.25).
- Clips default to 15–20 s, picked from chat spikes (the streamer's own emotes) + audio
  loudness. Chat spikes sometimes land on dead moments (e.g. sitting in the battle bus).

## What I've taught you about good clips
(I'll add to this as I review clips. Follow it over anything above.)
-
----- END -----
