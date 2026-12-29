# Requirements checklist

Status: **Done** (runs and is tested), **Partial** (some of it runs; the rest is named),
**Waiting on data** (code runs, needs real recordings or downloads), **Not started** (phase given).
Updated at the end of Phase 2, 2026-12-11.

## 2. Hard constraints
| Requirement | Status | Where / note |
|---|---|---|
| CPU-only inference | Done | `inference/pipeline.py` (onnxruntime CPU) |
| <50 ms model latency per window | Done (M3) | 5.0 ms int8 (four-network ensemble, D33), `docs/MODELS.md`; target-laptop check pending |
| 25-30 FPS end to end | Partial | FPS shown in demo overlay (`d`); not measured on target laptop |
| <300 ms end of sign to text | Not met (traded for accuracy) | 12 still frames = 480 ms + model ms; 6 frames met the target but split most INCLUDE signs (D30) |
| Training <2 h on Colab | Partial | smoke run 18 s on M3 CPU; real-data timing pending |
| ISL first, ASL second | Done (code) | ASL configs, importers and head; no trained model yet |
| 3rd language = config + head only | Done | add `configs/lang/<x>.yaml` + an experiment config; demo picks it up (`inference/languages.py`, `tests/test_phase2.py`) |
| Never described as universal | Done | `README.md` |
| Free/open-source, licences recorded | Partial | `docs/DATASETS.md`; Kaggle licence must be read from the competition page (needs login) |
| Offline after setup | Done (Phase 1 scope) | only `scripts/setup.sh` and the download script use the network |
| Video stays on device | Done | demo and recorder save landmarks only |

## 3. Functional requirements
| # | Requirement | Status | Where / note |
|---|---|---|---|
| 1 | Isolated ISL recognition, live, top 3 + confidence | Done (83 signs) | desktop demo and web app; INCLUDE Greetings, Pronouns, Days and Time, Places, People: 96.5% test top-1 by clip, 96.1% seated close (D33-D36) |
| 1 | Isolated ASL | Waiting on data | `configs/experiment/asl_isolated.yaml`, `data/import_kaggle_asl.py` |
| 2 | Continuous signing, CTC, auto boundaries | Partial | CTC head + stitched-sequence training + WER (`models/train_ctc.py`, D25); not yet in the live demo; no real continuous data |
| 3 | Gloss to English/Hindi sentence | Partial | English done and checked (`inference/sentence.py`, D23); Hindi turned off as unreliable (D37), opt-in with `--hindi` in the desktop demo |
| 4 | Offline speech output | Done (English) | Piper voice, system-voice fallback (`inference/tts.py`, D24); Hindi voice opt-in |
| 5 | Reverse channel (speech/text to signs) | Done (83 ISL signs) | `inference/reverse.py`, skeleton player, letter cards for fingerspelling (D26); no real alphabet clips |
| 6 | Fingerspelling heads | Done (code), not trained | ASL importer + CER trainer, ISL letter route (D27); Kaggle rate limit, no ISL alphabet data |
| 7 | Language selection | Done | desktop `t` key and web selector; auto-detect stretch not started |
| 8 | Conversation view, export | Done | web Interpreter is two-way; Download transcript saves a text file in the browser |
| 9 | Kiosk mode | Done | `#/kiosk`: large text, no navigation, full-screen button |
| 10 | Data recorder (countdown, reference, consent, landmarks only) | Done | CLI `data/record_cli.py` and web `#/recorder` (login, consent, countdown, landmarks only); no reference video yet |
| 11 | Feedback loop | Done (collection) | click a wrong sign to correct it; stored in SQLite, shown in admin; not yet fed back into training |
| 12 | Admin page | Done | `#/admin`: common mistakes, recordings by signer, delete on request |

## 4. Non-functional
| Requirement | Status | Where / note |
|---|---|---|
| Accuracy targets (90% demo ISL, 85% INCLUDE, 80% ASL) | Waiting on data | export reports signer-independent top-1 in `card.json` |
| Robustness: left-handed signers | Done | `data/preprocess.py` canonicalise, `tests/test_preprocess.py` |
| Robustness: lighting, distance, occlusion guidance | Partial | on-screen guidance; landmark-level robustness tests (noise, distance, lost hands, frame rate) in `docs/EVALUATION.md`; no real lighting test set |
| WCAG 2.1 AA, keyboard, screen reader | Partial | labels, live regions, `lang=hi`, focus ring, keyboard path checked, contrast fixed; no screen-reader test with a real user, no formal audit |
| No crash on camera disconnect | Done (not hardware-tested) | reconnect loop in `inference/live_demo.py` |
| No crash on model load failure | Done (not hardware-tested) | landmarks-only mode with banner |
| No crash on LLM timeout | Done | fallback to glosses on timeout/error (`tests/test_sentence.py`) |
| Structured logs, per-stage latency, FPS overlay | Partial | demo logs + overlay; model ms per sign over WebSocket; Docker health check on `/api/languages` |

## 5. Architecture
| # | Requirement | Status | Where / note |
|---|---|---|---|
| 1 | Capture: browser getUserMedia / OpenCV fallback | Partial | OpenCV done; browser Phase 6 |
| 2 | Landmarks: hands, upper pose, face subset | Done | `data/extract.py`, `data/layout.py` (DECISIONS D2-D4) |
| 3 | Centre/scale, mirror, mask, velocity, acceleration, distances | Done | `data/preprocess.py`, tests |
| 4 | Transformer encoder (4 layers, 192, rotary) | Done | `models/model.py` |
| 4 | CNN+GRU baseline benchmark | Done | B1 BiGRU, B2 CNN+GRU, B3 plain Transformer in `docs/EVALUATION.md` |
| 5 | Per-language isolated / CTC / fingerspelling heads by config | Done (code) | classification + CTC heads; fingerspelling trainers (D27) not trained: no data |
| 6 | Motion-energy boundaries, thresholds, hysteresis, repeat suppression | Done | `inference/segmentation.py`, tests |
| 7 | LLM gloss to sentence | Done | Ollama qwen2.5:1.5b, schema + faithfulness check (D23) |
| 8 | faster-whisper, Piper | Done | `inference/stt.py`, `inference/tts.py`; `python -m inference.voice_check` |
| 9 | Text to gloss to clips | Done | `inference/text_to_gloss.py`, `inference/reverse.py` (D26) |
| 10 | ONNX export, int8, onnxruntime (backend) | Done | `models/export.py` |
| 10 | onnxruntime-web in browser | Not done (deviation, D28) | browser runs MediaPipe; the model runs on the local server |

## 6. Data
| Requirement | Status | Where / note |
|---|---|---|
| INCLUDE | In progress | `scripts/get_include.sh` downloading; clip split from authors' test list (D19), not signer-independent |
| Team recordings: 30-50 signs, 6+ people, 20+ takes | Waiting on data | 40-sign list `configs/lang/isl.yaml`, `data/record_cli.py` |
| Kaggle ASL, WLASL | Waiting on data | `data/import_kaggle_asl.py`, `data/import_wlasl.py` |
| ASL fingerspelling | Waiting on data | `data/import_kaggle_fingerspell.py --download N` (Kaggle 429 on 20 Dec) |
| Videos from the internet (user request) | Done | `data/import_url.py`, `tests/test_import_url.py` (D16) |
| Long-form videos for training (user request) | Done (tool); no video imported yet | `data/import_long_video.py`, `tests/test_long_video.py` (D18) |
| Synthetic continuous sequences | Partial | synthetic stream used in `tests/test_integration.py`; real-clip stitching Phase 4 |
| Download scripts / manual steps | Done; one command `scripts/run_all.sh` | INCLUDE script; Kaggle and WLASL manual steps in importer docstrings |
| Landmark cache + manifest with signer, language, gloss, source, licence | Done | `data/manifest.py`, `data/extract.py` |
| Fixed signer-independent split in repo | Partial | `data/splits.py`; only `data/splits/synthetic.json` exists so far |
| Augmentation (all listed kinds) | Done | `data/augment.py` |

## 7. Training
| Requirement | Status | Where / note |
|---|---|---|
| AdamW, cosine + warm-up, label smoothing, early stopping on val signers | Done | `models/train.py` |
| Mixed precision on Colab | Done (untested on GPU) | autocast + GradScaler when CUDA |
| Weighted sampling | Done | `models/train.py` |
| Run tracking: config, seed, metrics, git commit | Done | `runs/<run>/` |
| Best checkpoint per head, ONNX, int8, <=1 pt drop check | Done | `models/export.py` exits 1 on >1 pt drop |
| ASL pre-train then ISL fine-tune, compared | Waiting on data | `init_from` + `freeze_encoder_epochs` in `models/train.py`, `scripts/compare_pretraining.sh` |

## 8. Evaluation
| Requirement | Status | Where / note |
|---|---|---|
| Signer-independent test only | Partial | `data/splits.py` enforces it where signer IDs exist; INCLUDE has none, so its split is by clip and labelled so everywhere (D19) |
| Top-1, top-5 | Done | `models/train.py`, `models/export.py` |
| Macro F1, per-class P/R, confusion, WER, CER, latency/FPS report | Partial | macro-F1, CIs, confusions, 1-thread latency in `models/evaluate_suite.py`; WER in `train_ctc`, CER in `train_fingerspell`; no per-class P/R table or live FPS report |
| Ablations, robustness, error analysis, generated report | Done (83 ISL signs) | `python -m models.evaluate_suite --config configs/eval/include_suite.yaml` -> `docs/EVALUATION.md`; rerun when more INCLUDE categories land |

## 9-11. Backend, frontend, security
| Requirement | Status | Where / note |
|---|---|---|
| FastAPI, WebSocket, REST, DB, migrations | Done (SQLite, no migrations tool) | `server/app.py`, `tests/test_server.py` |
| React app and pages | Done | `web/`: interpreter, kiosk, recorder, admin, about |
| Landmarks-only processing and storage | Done (Phase 1 scope) | demo, recorder |
| Consent screen + deletion on request | Done | web recorder consent + admin deletion (tested) |
| Auth, secrets, .env.example, LLM sanitising | Done | scrypt + 30 min tokens; `.env.example`; LLM output schema + faithfulness check (D23); request size limits |
| Pinned dependencies | Done | `uv.lock` |
| Dependency scanning | Done | CI: pip-audit on uv.lock pins, npm audit (high) |

## 12. Testing and quality
| Requirement | Status | Where / note |
|---|---|---|
| Unit tests: preprocessing, augmentation, shapes, smoothing, importers, fine-tuning | Done | `tests/` (29 tests) |
| Unit tests: CTC decoding, API | Done | `tests/test_ctc.py`, `tests/test_server.py` |
| Integration test: landmark stream through full pipeline | Done | `tests/test_integration.py` (synthetic stream) |
| Frontend tests, e2e fake camera | Not done | TypeScript strict build in CI and a manual browser check only |
| ruff, black, mypy | Done | `pyproject.toml`, all pass |
| ESLint, Prettier | Not done | `tsc` strict with unused-code checks instead |
| GitHub Actions | Done | python, web build + npm audit, Docker build jobs |

## 13-16. Layout, demo, deliverables
| Requirement | Status | Where / note |
|---|---|---|
| Repo layout | Done (own names) | `server/` = backend, `web/` = frontend, evaluation in `models/evaluate_suite.py`, NLP in `inference/` |
| Demo mode with warm-up | Done | `OnnxClassifier.warm_up`, called by the live demo |
| DEMO.md 3-minute script, fallback video, results slide | Partial | `docs/DEMO.md` script + failure plan; results are `docs/EVALUATION.md` tables; fallback video needs a recorded rehearsal |
| Docker Compose one-command start | Done (built in CI, not run on this Mac) | `Dockerfile`, `docker-compose.yml` with Ollama; CI job builds the image |
| README, ARCHITECTURE, DATASETS, MODELS, DECISIONS | Done | updated for all phases; DECISIONS D1-D29 |
| Model cards | Partial | `card.json` generated per export |
