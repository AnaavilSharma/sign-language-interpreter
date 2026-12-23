# Demo (3 minutes)

## Before the audience arrives
1. `uv run --env-file .env uvicorn server.app:app --port 8000` (or `docker compose up -d`).
2. `ollama serve` is running and `ollama pull qwen2.5:1.5b` has been done once.
3. Open http://localhost:8000/#/kiosk in Chrome, allow the camera, press Full screen.
4. Good light from the front, plain background, signer framed from the waist up.
5. Sign "hello" once to warm up, then press Clear.

## Script
| Time | Who | What | What the audience sees |
|---|---|---|---|
| 0:00 | Presenter | "A deaf visitor at a help desk. No interpreter. A laptop and a webcam." | Kiosk screen |
| 0:20 | Signer | Signs GOOD MORNING, pause, HOW ARE YOU | Signs appear, then "Good morning. How are you?" is spoken |
| 0:50 | Presenter | Points out the top-3 bars and that video never leaves the browser | |
| 1:10 | Hearing person | Presses Talk: "Good morning Ravi, how are you?" | Skeleton signs GOOD MORNING, spells R-A-V-I, signs HOW ARE YOU |
| 1:40 | Signer | Signs THANK YOU | "Thank you." is spoken |
| 2:00 | Presenter | Clicks a wrong sign to show the correction list | Correction is stored for the admin page |
| 2:20 | Presenter | Results: `docs/EVALUATION.md` main table and robustness table | |
| 2:45 | Presenter | Limits: 83 ISL signs so far, split by clip, not signer-independent; not universal | |

## If something fails
- No camera: show the typed-reply path (type in "or type a reply") and the evaluation tables.
- No Ollama: signs are still shown and spoken as glosses (the app falls back by design).
- No Piper voice: the browser's own voice speaks instead.
- Fallback video: not recorded yet. Record the screen during a rehearsal (QuickTime > New
  Screen Recording) and keep it on the desktop.

## Vocabulary that works today (ISL, INCLUDE Greetings, Pronouns, Days and Time, Places, People)
afternoon, alright, evening, friday, good afternoon, good evening, good morning, good night, he,
hello, hour, how are you, i, it, minute, monday, month, morning, night, pleased, saturday,
second, she, sunday, thank you, they, thursday, time, today, tomorrow, tuesday, we, wednesday,
week, year, yesterday, you, you (plural); bank, city, court, ground, hospital, house, india,
library, location, market, office, park, restaurant, school, store or shop, street or road,
temple, train station, university; adult, baby, boy, brother, child, crowd, daughter, family,
father, friend, girl, grandfather, grandmother, husband, king, man, mother, neighbour, parent,
player, president, queen, sister, son, wife, woman.

Weakest: minute, second, school, son, girl, parent, man, husband and player were missed or wrong
in live tests; avoid them in the demo. Keep the Hindi line off screen: it is often wrong.
