# Sign Language Interpreter

A multilingual, extensible sign language interpretation platform that runs on a laptop CPU.
Indian Sign Language (ISL) first, American Sign Language (ASL) second. It is not universal:
it recognises the signs it was trained on, for the languages it has heads for.

**Status: all 8 phases built; models limited by data.** Working end to end: landmarks,
isolated ISL recognition (38 INCLUDE signs, 97.8% test top-1, 96.8% seated close to the
camera, split by clip, not signer-independent), vocabulary check, LLM sentences, speech in and out, reverse channel,
web app with kiosk, recorder and admin, evaluation suite, Docker Compose. Waiting on data: ASL
(Kaggle rate limit), more INCLUDE categories, fingerspelling, natural continuous
signing. See [CHECKLIST.md](CHECKLIST.md) for every requirement and its status, and
[docs/DEMO.md](docs/DEMO.md) for the 3-minute demo.

## Quick start (Docker)
```bash
cp .env.example .env
```
```bash
docker compose up -d --build
```
Then open http://localhost:8000. Models come from `./artifacts` (train or copy them first).

## Setup
Needs macOS or Linux, Python 3.12 via [uv](https://docs.astral.sh/uv/), and a webcam.

```bash
scripts/setup.sh
```

## Check the pipeline without data
Generates synthetic landmark clips (not sign language), trains, exports and quantises:

```bash
scripts/smoke.sh
```

## Record the ISL demo vocabulary, train, run live
```bash
uv run python -m data.record_cli --signer S01
```
Repeat for every signer (at least 6), then:
```bash
uv run python -m data.splits --manifest cache/landmarks/isl_team/manifest.csv --out data/splits/isl_team.json
```
```bash
scripts/train.sh configs/experiment/isl_isolated.yaml
```
```bash
scripts/demo.sh --lang isl
```
In the demo: `t` switch language, `l` landmarks, `d` FPS and latency, `c` clear, `q` quit.

## ASL pre-training, then ISL
Import ASL (steps in [docs/DATASETS.md](docs/DATASETS.md)), then:
```bash
scripts/train.sh configs/experiment/asl_isolated.yaml
```
```bash
scripts/compare_pretraining.sh
```

## Add a sign video from the internet
```bash
uv run python -m data.import_url --url https://example.org/hello.mp4 --gloss hello --language isl --signer web01 --licence "CC BY 4.0" --source example.org
```
Landmarks only; the video is deleted. Use only videos whose licence allows training.

For a long video (news, lecture), `data.import_long_video` extracts it once and cuts training
clips from a labels CSV or subtitles, or lists detected sign segments for you to label.
See [docs/DATASETS.md](docs/DATASETS.md).

## Tests and lint
```bash
uv run pytest -q && uv run ruff check . && uv run black --check . && uv run mypy
```

## Privacy
Video is processed on this machine. Only landmark coordinates are saved, and only after the
signer agrees on the consent prompt.

## Honest limits (now)
- No accuracy numbers on real data yet; the 100% on synthetic data is meaningless.
- Isolated signs only; continuous signing, sentences, speech and the reverse channel come later.
- MediaPipe needs reasonable light and both shoulders in view; the demo tells you when not.

Docs: [architecture](docs/ARCHITECTURE.md), [datasets](docs/DATASETS.md), [models](docs/MODELS.md), [decisions](docs/DECISIONS.md).

## Licence
The code is under the [MIT licence](LICENSE). Datasets and models are not part of this
repository and keep their own licences (INCLUDE: CC BY 4.0; Kaggle asl-signs: competition rules;
WLASL: C-UDA; see docs/DATASETS.md).

## Voice (Phase 4)
```bash
ollama pull qwen2.5:1.5b          # sentence building (Apache 2.0), Ollama must be running
scripts/get_voices.sh             # Piper English voice (public-domain data); HINDI=1 adds Hindi (non-commercial)
uv sync --extra speech            # faster-whisper + microphone
uv run python -m inference.voice_check   # signs -> sentence -> speech -> transcription, with timings
```
In the live demo the sentence is built and spoken when the signer pauses; press `v` to talk.

## Reverse channel (Phase 5)
```bash
uv run python -m inference.reverse --text "Good morning Ravi, how are you?"   # opens a window
uv run python -m inference.reverse --listen 4                                  # speak instead
```
In the live demo, press `v` and speak: the reply plays as signs in the top-right corner.

## Web app (Phase 6)

```bash
cp .env.example .env          # then set SIGNBRIDGE_SECRET
(cd web && npm ci && npm run build)
uv run --env-file .env uvicorn server.app:app --port 8000
```

Open http://localhost:8000. Pages: Interpreter (two-way conversation), Kiosk (`#/kiosk`, large
text, full screen), Recorder (`#/recorder`, login + consent, landmarks only), Admin (`#/admin`,
corrections and deletion on request), About. Create accounts on the server only:

```bash
uv run python -m server.users add alice --role admin
```

The browser extracts landmarks itself and sends only those to the local server (D28); camera
video is never uploaded. For frontend work, run `npm run dev` in `web/` (proxies to port 8000).

## Evaluation (Phase 7)

```bash
uv run python -m models.evaluate_suite --config configs/eval/include_suite.yaml
```

Trains the main model, three baselines and five ablations on the same split, adds robustness
tests, and writes [docs/EVALUATION.md](docs/EVALUATION.md) plus `reports/<suite>/results.json`.
Current numbers are on 38 ISL signs with a by-clip split; read the confidence intervals. They are
for single networks; the deployed model averages four
(`configs/experiment/include_ensemble.yaml`, D33, D34).
