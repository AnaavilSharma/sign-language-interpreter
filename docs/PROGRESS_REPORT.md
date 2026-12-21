# Sign Language Interpreter: progress report and completion plan

Date: 20 December 2026. Detailed requirement-by-requirement status: [CHECKLIST.md](../CHECKLIST.md).

## In one paragraph
The core recognition pipeline (Phases 1-2 of 8) is built, tested (33 automated tests) and runs
on a CPU: landmarks, preprocessing, a Transformer classifier, int8 ONNX export (1.6 ms per
window) and a live desktop webcam demo with a language switch. **No model has been trained on
real sign language yet.** The ASL training data is downloading now (500 of 20,000 clips
before the network failed twice; restarted and running). ISL data has not been recorded. Phases
3-8 (fingerspelling, continuous signing, sentences and speech, reverse channel, web app,
evaluation, polish) are not started.

## What is done

| Area | What exists | Evidence |
|---|---|---|
| Landmark extraction | MediaPipe Holistic, 543 points/frame, cached with a manifest | `data/extract.py` |
| Preprocessing | Shoulder normalisation, left-hand mirroring, missing-hand flags, velocity, acceleration, distances | `data/preprocess.py`, tests |
| Augmentation | Rotation, scale, shear, time warp, speed, frame drop, jitter, mirroring, hand/face masking | `data/augment.py`, tests |
| Model | Transformer encoder (4 layers, d 192, rotary, 1.28 M params), heads from config | `models/model.py`, tests |
| Training | AdamW, cosine + warm-up, label smoothing, balanced sampling, early stopping, run logs; ASL pre-train then ISL fine-tune | `models/train.py`, tests |
| Export | ONNX fp32 + int8, accuracy-drop check (<= 1 point), latency | `models/export.py`; 1.6 ms/window int8 on M3 |
| Live demo | Webcam, top 3 with confidence, sign segmentation, guidance messages, FPS overlay, language switch, survives camera loss | `inference/` |
| Data tools | Consented landmark-only recorder; INCLUDE download; Kaggle ASL and WLASL importers; single web video and long-video importers; signer-independent split tool | `data/` |
| Kaggle access | Account joined, API token working; resumable 50-sign downloader that retries through network drops | `data/download_kaggle_asl_subset.py` |
| Quality | 33 tests, ruff, black, mypy all pass; CI workflow written | `tests/`, `.github/workflows/ci.yml` |
| Documents | Architecture, datasets, models, 18 recorded decisions, checklist, README; proposal, literature survey, brief description | `docs/`, `docs/submission/` |

## What is not done

| Area | State | Blocked on |
|---|---|---|
| Real trained models | None yet | ASL download finishing; ISL recordings |
| ISL data | 0 recordings | Team: at least 6 signers x 40 signs x 20 takes |
| INCLUDE | Not downloaded; no signer IDs | Signer annotation from the authors |
| Live demo on a camera | Never run with a real person | You running `scripts/demo.sh` once |
| Phase 3 fingerspelling | Not started | - |
| Phase 4 continuous signing, sentence building (LLM), speech in/out | Not started | Ollama, Piper, faster-whisper setup |
| Phase 5 reverse channel (text/speech to signs) | Not started | Reference clips per gloss |
| Phase 6 web app, backend, database, auth, kiosk, admin, feedback | Not started | - |
| Phase 7 baselines, ablations, robustness, generated report | Not started | Trained models |
| Phase 8 Docker, accessibility audit, demo script, fallback video | Not started | - |
| CI on GitHub | Not run | Repository has no GitHub remote |

## Completion plan

Weeks are counted from Monday 21 December 2026. Put your submission deadlines next to them and
tell me if anything must move earlier.

### Track A: data (team, starts now, runs in parallel with everything)
1. **ISL recordings (team).** Each signer runs `uv run python -m data.record_cli --signer S01` (about
   1.5-2 hours per person for 40 signs x 20 takes). At least 6 signers, varied light,
   backgrounds, distances, glasses, at least one left-handed. Target: done by end of week 2.
2. **Fluent-signer check** of a sample of recordings (team, week 2-3).
3. **Reference clips** of each of the 40 signs plus the alphabet for the reverse channel (team,
   week 3), saved to `assets/reference/isl/`.
4. **INCLUDE signer IDs:** email the INCLUDE authors (team, this week); download a few
   categories once answered.

### Track B: models and system (me, with your go-ahead at each phase)

| Week | Work | Done when |
|---|---|---|
| 1 | Finish ASL download; signer split; train and export the 50-sign ASL model; first real accuracy | ASL test top-1 on unseen signers reported |
| 1 | Phase 3: CTC head, character tokeniser, greedy decoding, CER; ASL fingerspelling subset downloader | Fingerspelling CER reported on ASL |
| 2 | Phase 7 (early part): baselines B1 BiGRU, B2 1D-CNN+GRU, B3 plain Transformer on ASL | Baseline table vs proposed model |
| 2-3 | ISL training as soon as recordings land: ISL-only vs ASL-pre-trained (hypothesis H1) | ISL accuracy + transfer result |
| 3 | Phase 4: synthetic continuous sequences, CTC over glosses, WER; Ollama sentence builder with strict JSON schema; Piper TTS; faster-whisper | Live sign -> sentence -> speech |
| 4 | Phase 5: text -> glosses -> stitched reference clips, fingerspelling fallback | Reply shown as signs |
| 4-5 | Phase 6: FastAPI backend (WebSocket landmarks, REST, SQLite, auth); React app (interpreter, conversation, kiosk, recorder, admin, about); browser MediaPipe + onnxruntime-web in a Web Worker | Web app runs end to end |
| 6 | Phase 7: full metrics, ablations, robustness tests, error analysis, auto-generated report and results slide | `reports/` generated |
| 6-7 | Phase 8: speed on a 4-core laptop, accessibility audit, Docker Compose, DEMO.md, fallback demo video | One-command start, rehearsed demo |

### Decisions needed from you
- Submission deadlines (to re-order the plan).
- Team names, roll numbers and guide for the proposal's title block.
- Whether the demo laptop will be your Mac or a Windows/Linux machine (affects Phase 8 testing).
- Whether to put the repository on GitHub (enables CI and sharing with the team).

## Risks
- **ISL data is the critical path.** Without recordings there is no ISL accuracy number.
- **Network drops** stopped the ASL download twice; it now retries and resumes, and the Mac is
  kept awake while it runs.
- **Kaggle licence** must be read and recorded before publishing results.
- **Literature survey citations** were compiled from memory: check each against the paper.
