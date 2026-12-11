# SignBridge

A multilingual, extensible sign language interpretation platform that runs on a laptop CPU.
Indian Sign Language (ISL) first, American Sign Language (ASL) second. It is not universal:
it recognises the signs it was trained on, for the languages it has heads for.

**Status: Phase 1 of 8.** The landmark pipeline, isolated-sign classifier, ONNX int8 export
and a live desktop webcam demo work end to end, but **no model has been trained on real sign
data yet**. See [CHECKLIST.md](CHECKLIST.md) for every requirement and its status.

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
scripts/demo.sh artifacts/isl_isolated
```
In the demo: `l` landmarks, `d` FPS and latency, `c` clear, `q` quit.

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
