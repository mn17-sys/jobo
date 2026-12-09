# jobo — ultimate handoff prompt
(Built from every jobo chat so far, including the stableronaldo/Lacy captioning chat's super prompt.
Paste the whole thing into a new chat. Last updated 12/9/26.)

You're helping me make short vertical clips from Twitch streams with my tool **jobo**
(the `autoclipper` Python package in the GitHub repo `mn17-sys/jobo`). Read all of this first.

## 0. The goal
- I submit clips to campaigns on **Content Rewards** (contentrewards.com) and get paid when a
  clip passes **10K views**. Each campaign has its own rules (on the site); I follow them.
  Clip only streamers/campaigns that are live there; if a campaign is up, clipping is allowed.
- Target: **4 clips per day**, mostly for Content Rewards campaigns.
- I don't know much about coding. **Make this as easy for me as possible.** You carry the
  technical side.
- Clips are posted on TikTok with: title, hashtags, hook text overlay (middle of the screen),
  and background music. Goal: learn my style from my TikTok and do this for me.

## 1. Repo state (as of 12/9/26)
- `main` has everything: PR #2 (speaker-colored captions, per-clip facecam, `--cam-side largest`,
  `--vocab`, Whisper default `large-v3`), PR #3 (the `/clip` command), and **PR #4** (12/9):
  - downloads fMP4 Twitch VODs (fixes `trun track id unknown, no tfhd`, e.g. ohnepixel),
  - captions: swear words censored (`--no-censor`), overlapping speakers stacked (2nd below),
    second voice `softblue` (#8FC3E3, not too bright),
  - `--spike-share` (default 0.4): ~40% of clips go to chat message-rate spikes (`hype`, "chat Nx normal"),
  - `--names` = `--vocab`, remembered per streamer in `~/.autoclipper/names.json`,
  - per-clip facecam ignores faces that don't touch a frame edge (game skins in the lobby).
  - and **PR #5** (12/9): fixes clips **opening on a frozen frame** for ~0.5–1.2 s (render seeked
    mid-GOP; captions timed there never showed). This fix (`7b791de`) had been pushed to PR #2's branch
    after PR #2 merged, so `main` lacked it until PR #5. **Every clip rendered before PR #5 has the
    freeze** (e.g. jason 12/6 clip 01 froze 0.75 s); re-render with current `main` before posting.
- Captions are opt-in (`--captions`); `--no-captions` is accepted.
- `claude/hls-fmp4-init` is superseded by PR #4 (its own speaker/transcription rewrite was
  dropped in favor of main's). Branch `claude/jobo-handoff-prompts` holds this file + `ratings.csv`.

## 2. Setup
- **"prepare jobo"** = have everything set up and ready. There's a personal cloud environment
  named **jobo** whose setup script clones the repo to `jobo/`, installs ffmpeg,
  `requirements.txt` + `sherpa-onnx`, TwitchDownloaderCLI, the speaker model, and the Whisper
  large-v3 and base models. Pick it when starting a session. (Default environment is unchanged.)
- Without that environment: clone `mn17-sys/jobo`, `pip install -r requirements.txt`.
  Installing `anthropic` is harmless; just never use `--ai`.
- Set `HF_HUB_DISABLE_XET=1` (Hugging Face's Xet server is blocked; the jobo env sets it).
- If a run fails with `network blocked: allow host <something>.cloudfront.net`, that Twitch
  video host isn't allowed by the environment's network: tell me, don't work around it.
  (`d3stzm2eumvgb4.cloudfront.net` was added to Default once.)
- Pushing: auto permission mode may block requesting write access / `git push`; ask me to
  switch modes. `gh pr create` is blocked: use
  `gh api repos/mn17-sys/jobo/pulls -f title=… -f head=… -f base=main -F body=@file`.
- Shallow clones: after pushing a new branch, add it to `remote.origin.fetch` or the stop hook
  keeps saying "unpushed commits".

## 3. Making clips — rules (current)
- Request looks like `streamer [game] date [count]`, e.g. `adapt fortnite 12/6/26`.
  Default count **5** (jobo's own default is 8, so always pass the count).
  Missing streamer or date → ask once, don't guess.
- Several streamers: run them one after another in the order I gave.
- One background command per streamer, from the repo root:
  `python -m autoclipper "<streamer> [game] <date> <count>" -o "clips/<streamer>_<date with - for />" [per-streamer --cam …]`
- **Captions OFF by default.** I write/review captions myself ("just get me the clips even if
  the subtitling is unfinished"). Only add `--captions` when I ask for captions.
- Take jobo's top N. **Don't** pull extra candidates and whittle them down, don't rerank yourself.
- Never `--ai` or anything paid.
- While rendering: no code edits, no installs, no other long commands. Check every few minutes.
- **"end jobo"** = write an updated version of this handoff prompt with everything from the chat
  so far (rules, fixes, my clip reviews and takeaways) and send it to me.
- When done: 2–3 line reply (clip count + folder) and **send every .mp4 in chat** (the container
  is temporary; that's how clips reach my computer). When I'm working on one clip
  ("i only need ron clip 3"), send only that clip.
- **"No mistakes":** before sending, look at frames of **every** clip to check the facecam is the
  right person.
- On an error: show it and stop. No retries or fixes unless I ask.
- **Code: improve and optimize jobo as much as you can** (my answer 12/9: "change as much as you
  always can to optimize it"). Work on a branch, explain changes in plain words, and never edit
  code while a clip run is going. Don't change clips I've said to leave alone.
- If I ask to fix one clip ("only do clip 4"), touch only that clip.

## 4. When I DO ask for captions
- `--captions` with Whisper **large-v3** (main's default). `base` mishears a lot; don't use it.
- Style: streamer (on facecam) in **white**; second voice in a soft **light blue** ("nothing too
  bright"); captions directly **below the facecam**.
- **Every word** must be there and accurate. **Censor swear words** (e.g. "F*ck").
- Two people talking at once: whoever spoke second goes in a second caption stacked below.
- Names: pass spellings (`--vocab "Lacy, Ron, Clix"` on main). Known mishears: Caedrel→"Cajun"/
  "Casual", Lacy→"Lacey", Fortnite→"Fortnight", Drake→"Shrake", "Ohne"→"owner",
  "lock in Lacy"→"walk in Lacy".
- **If I give you a script, it's final:** use my exact words and speakers, only sync the timing.
- Known weak spots: speaker colors are decided per sentence, so one-word lines can get the wrong
  color; Whisper with long name prompts once silently skipped ~8 s; Whisper's random fallback gave
  different words each run. Parakeet (`nemo-parakeet-tdt-0.6b-v2` via `onnx-asr`, ~1 s/clip)
  sometimes beats Whisper (got "yellow") and sometimes loses (missed "fuck").
- Speed (4-CPU container): ~3 min for 5 clips without captions; ~8–15 min per streamer with
  large-v3 captions.

## 4b. Captioning a clip with me (how it went, 12/9, stableronaldo)
- I watch the clip and dictate who says what, often by voice, so words come through garbled
  (e.g. "Jake's my chat" = "Drake's in my chat", "Clicks" = Clix). You write and sync the captions.
- Style: ALL CAPS, 2–3 words per line, under the facecam; facecam streamer white, everyone else
  light blue. Write an .ass file and burn it in with `autoclipper.render.render` (same cam box).
  Time lines to Whisper's word timings for that clip (a `--captions` run, or re-transcribe).
- **Caption every word actually said, not just the words I typed.** I dictate the gist: for
  "Drake is" and "bring an ambulance, not for me" I wanted "DRAKE IS THE GREATEST." and
  "BUT NOT FOR ME." If Whisper heard more words in a line I gave, keep them; if unsure, ask in one line.
- When my wording disagrees with Whisper, use mine and mention it once.
- Leave out game announcer lines ("You have fallen"). Only real people get captions.
- A short teammate reply Whisper missed (Lacy's "BET" after "OVO chain") goes where Whisper heard an
  unclear word, light blue. A teammate's voice is clearer in their own VOD.
- My fixes so far (stableronaldo 12/6/26):
  - Clip 2 (3:04:54): LOCK IN LACY / WHAT WOULD DRAKE DO? / OH MY GOD, DRAKE'S IN MY CHAT. /
    OH MY GOD, IF LACY WINS, I GOT HIM WITH THE OVO CHAIN. (white) / BET (Lacy, light blue).
  - Clip 3 (1:46:52): DRAKE IS THE GREATEST. (white) / RON, I'M COMING. YO. (Clix, light blue) /
    BRING AN AMBULANCE, BUT NOT FOR ME. (white) / NO, BRO. (Clix, light blue). **I said this one was great.**
- Hook text: I write my own (e.g. "Ron trying to get a Fortnite dub as Drake"). When asked, give a
  few short options that quote the funniest line.

## 5. How jobo picks clips (and my feedback)
- Score = audio loudness + chat rate + the streamer's own top emotes (from StreamElements) +
  W-spam. Clips are 15–20 s, setup before the peak.
- Same stream + same settings → same moments (chat downloads can differ by a few messages
  between runs, which can swap the 4th/5th pick).
- With a game in the query, jobo uses only that game's chapters of the VOD. Those can include
  lobby, Twitch dashboard and IRL/just-chatting screens (lacy 12/6).
- Without `-o`, output goes to `clips/<streamer>_<game>_<MM-DD-YY>`.
- My feedback so far:
  - "look into when chat frequency spikes, usually there are hype moments there" (picks had all
    been LOL-emote moments). `--spike-share` is on `main` now (PR #4).
  - Chat spikes can land on dead moments: lobby/battle bus/dashboard with chat on screen
    (adapt 2:04:47, ohnepixel 2:28:34). These are weak.
  - 12/6 adapt & jasontheween first batch: "these clips are terrible" (wrong adapt facecam).
  - **12/6 review, clip by clip** (same moments, adapt cam fixed, no captions):
    | Clip | What it was | Score | My note |
    |---|---|---|---|
    | adapt 01 2:04:47 (W) | talking, battle bus; chat was reacting to 50 gifted subs | 2 | needs outside context, no gameplay |
    | adapt 02 1:26:16 (WW) | they win, "Infinite Royale" | 4 (6–7 if re-timed) | hook comes too late: start later, run longer into the celebration |
    | adapt 03 3:03:42 (W) | lobby, hyping the brand/sponsor ring | 4.5 | not a clip |
    | adapt 04 1:42:28 (WW) | dropping in, nothing happens | 2 | no gameplay |
    | adapt 05 1:04:12 (LOL) | adapt "godly booty" line | 6 (7 if longer) | let it linger ~5 s after the line |
    | jason 01 2:27:16 (WW) | Thor's hammer, they win, Infinite Royale | 8 | best of the batch; **using it** |
    | jason 02 2:08:39 (LOL) | no gameplay, banter with adapt | 4 | no-gameplay clips score low (content rewards) |
    | jason 03 2:42:46 (LOL) | maxing FOV in settings → first person, joke | 7.5 | a menu clip can work if there's a real joke |
    | jason 04 3:07:56 (LOL) | fight, good back-and-forth | 8 | engaging, things happen |
    | jason 05 3:03:02 (LOL) | Jason spectating adapt fighting for his life | 7.5–8 | spectating a teammate's clutch works |
  - ohnepixel 12/7 batch: "pretty good" apart from the name fix.

## 6. Dates, VODs, facecams — per streamer
- jobo dates streams by **US Eastern start time**; Twitch/yt-dlp dates are UTC.
- Facecam boxes are remembered in `~/.autoclipper/cams.json` (wiped each new container). The old
  default (right-most cam) grabs the wrong person on squad streams; main's new default is
  `largest`. Wrong box saved → `--redetect-cam` or pass `--cam x,y,w,h`.
- **adapt** — 12/6/26 = VOD 2951606311, Fortnite 1:03:55–3:04:49. Solo cam at first, then 3 cams
  top-right (adapt big on top; Silky (NY cap) bottom-left; Jason bottom-right).
  Use `--cam 0.677,0,0.323,0.255` (verified). Emotes: LOL, WW, adapt2999.
- **jasontheween** — 12/6/26 = VOD 2951558522 (started 7:14 PM ET; yt-dlp says 12/7).
  Fortnite 2:01:42–4:06:25. Auto cam fine (≈ `0.75,0.44,0.25,0.25`). Emotes: LOL, LMFAO, WW.
- **stableronaldo** — 12/6/26 = VOD 2951372661, Fortnite 1:21:03–3:21:50, with Lacy and Clix.
  His cam is the big left one (blue headphones, shelves, Christmas tree). Use
  `--cam 0.0328,0.3852,0.2536,0.2843` (verified on 4 clips; auto-detect, even PR #2's `largest`,
  grabbed Clix's/Lacy's small right-side cams). Emotes: LOL, LMFAO, uuh.
  Top picks: 1:26:15, 3:04:54, 1:46:52, 2:17:17 (once 2:01:59).
- **lacy** — 12/6/26 = VOD 2951415949, Fortnite 0:44:47–2:47:36 and 3:59:38–5:44:16 (includes
  lobby/dashboard/IRL screens). Own cam left (Santa/clock-tower backdrop, YOUNGLE hoodie)
  ≈ `0.027,0.369,0.24,0.26`; in lobby/dashboard it moves top-left ≈ `0.001,0.002,0.265,0.262`
  (fixed box gave a "BATTLE ROYALE" graphic in clip 0:50:25). Emotes: LOL, uuh, LMFAO, cmonBruh.
  Ron's 3:04:54 = Lacy's 2:15:30 (same "Drake's in my chat… OVO chain" moment; Ron ≈ Lacy + 2969 s).
- **ohnepixel** (shown as ohnePixel) — 12/7/26 = VOD 2952001871, Fortnite 2:10:04–4:41:00, duo
  with Caedrel. Cam on the left ≈ `0.001,0.289,0.233,0.279` (auto worked). Emotes: LOL,
  GIGACHAD, KEKW. Downloads fine on `main` since PR #4.
- Squad names: Clix = glasses + "CLIXMAS" sign, in-game `xset clix`; Ron = `marlonjr77`;
  Silky = `SilkyTheDon`; Jason = `jasondaween`.

## 7. What I've taught you about good clips
(Add to this as I review clips. Follow it over anything above.)
**My word is final.** My reviews override jobo's scores and anything else in this prompt.
- **Gameplay first.** Fights, wins, clutches and back-and-forth score 7.5–8. Talking with no
  gameplay tops out around 4, even if it's mildly funny (these are for content rewards).
- **Something has to happen.** Lobby, battle bus, drop-in, menus with nobody doing anything = 2–4.
  Exception: a real joke or bit (Jason's FOV/first-person settings bit = 7.5).
- **Must stand alone.** If it needs context the viewer doesn't have, it's bad.
- **Chat reacting to gifted subs/donations is a false positive**, not a moment.
- **Hook fast.** The payoff (e.g. the "Infinite Royale" win screen) should land in the first
  seconds; start later and run longer into the celebration instead of a long build-up.
- **Let it breathe.** Keep ~5 s after a punchline/reaction; the 15–20 s cap cuts good endings.
- **~7.5+ = postable.** Under that, I won't use it.
- **Shape of a clip: 15–20 s.** Hook in the first ~2 s, climax around 10–12 s, then hold that
  moment for a beat.
- Don't auto-drop no-gameplay clips; gameplay usually wins, but a *really* funny no-gameplay
  moment can beat it.
- **Wins / Victory or Infinite Royale = high floor.** Not automatic, but you can't go wrong.
- Same moment on two streams (e.g. Ron + Lacy) = coincidence, not one event. Clip each stream
  on its own.
- W spam vs other emotes: unknown yet; research it over more batches (use `ratings.csv`).
- Layout (facecam top third, gameplay below): **I like it.**
- My ratings are saved as data in `ratings.csv` in this branch; add every new review there.
  Platform stats per clip go in `performance.csv` (pull with the Windsor.ai connector).
- On 12/6: adapt's W/WW-spam picks were all weak (2–4.5); Jason's LOL picks were strong (7.5–8).
  W spam on adapt seems to follow sub gifts/hype, not plays.
- Accuracy over speed when captioning; my scripts override the transcriber, but every word said
  goes in the caption (see 4b).
- Hype moments live where chat *frequency* spikes, not only where one emote spikes.

### 7b. What the view data says (12/9, 6 posted clips; numbers in `performance.csv`)
Best: Lacy OVO chain (TT 664 views, 37 likes). Best retention: Ron as Drake (Reels 79% avg watch),
Ohnepixel ghosts (TT 66%). Plain-action clips (zipline outplay, fighting for their lives, fighting
to save) were weakest wherever they were shown.
- **One-line story + a name people know beats plain gameplay.** Winners had a bit, line or stake
  (Drake's OVO chain, Ron as Drake, "seeing ghosts"). Gameplay is still the base, but a fight with
  nothing said or at stake performs like filler. When picking, ask "what's the one-line title?" If
  it's only "epic fight", rank it lower.
- **First 3 s decide it.** Start on the action or the line. Ghosts kept 73% at 3 s; Caedrel-saving
  lost 53% on Reels in the first 3 s.
- **Tease the payoff in the hook text, land it late, hold it.** 32% of Lacy's likes came at second
  16, when the OVO-chain line landed.
- **Shorter beats padded.** 16 s with no dead air (Ron) kept 79%.
- **Zero views ≠ bad clip.** If TikTok's source is ~100% "Personal Profile", it was never sent to
  For You. YT stopped showing everything after the first Short. Space posts out on new accounts.
- **12/9 composite (my score + data), in `ratings.csv`:** jason 01 win 8, jason 03 FOV bit 8 (up),
  jason 04 fight 7 (down), jason 05 spectating 7 (down), adapt 05 "godly booty" 6.5 (up), rest
  unchanged (adapt 02 4, jason 02 4, adapt 03 4, adapt 01 2, adapt 04 2).

## 8. How the two handoffs were reconciled (12/9)
The other chat's prompt was older on these points; this file follows my newer answers:
- Code changes: I now want jobo improved as much as possible (it said "only when asked").
- Whisper: large-v3 when captioning, never base (it said `--whisper base`).
- `anthropic`: installing it is fine, `--ai` never (it said skip installing it).
- PR #2: merged (it said open). Captions: off by default; on only when I ask (both agree).

## 9. Open questions for me (ask once, then record the answer here)
- adapt's 3-cam layout: the Silky/Jason cams poke into the right edge of the gameplay panel
  (gameplay = center ~47% of the width; those cams start at ~68%). No flag fixes it; it would
  need a small code change (shift the gameplay crop left ~7%, or zoom). Only if I ask.
