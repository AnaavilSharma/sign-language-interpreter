# Decisions

Each entry: what we chose, why, and what it costs. Newest last.

## D1. Name: Sign Language Interpreter
The working name was SignBridge; renamed on 21 Dec 2026 to match the repository. Internal identifiers (SIGNBRIDGE_* settings, the `signbridge` package and database file) keep the old name so existing setups keep working.

## D2. MediaPipe Tasks `HolisticLandmarker`, not the legacy Holistic solution
MediaPipe 1.3 (the current release, installed by `uv sync`) no longer ships `mp.solutions`.
The Tasks API offers a `HolisticLandmarker` with the same outputs, so we use it.
The model file is downloaded by `scripts/setup.sh` and pinned by SHA-256.

## D3. Raw storage in the 543-point Kaggle layout
Raw landmarks are stored as `(T, 543, 3)` float32 with NaN for missing points, in the
same order as the Google Kaggle ASL datasets (face 468, left hand 21, pose 33, right hand 21).
Phase 2 can read the Kaggle ASL parquet files with no re-extraction. Costs about 6.5 KB
per frame before compression; acceptable for a cache.

## D4. Model input is 73 points, x and y only
Both hands (42), 9 upper-body pose points and 22 face points (lips, eyebrows, eyes).
We drop z: MediaPipe's z for hands and face is relative and noisy across cameras. The
ablation in Phase 7 (hands / +pose / +face) will tell us whether the face points earn their place.

## D5. Missing points: presence flags, not invented values
The spec says "mask missing hands rather than zero-filling them". The model input has
fixed width, so a missing point must hold some number. We store 0 *and* give the model
three per-frame presence flags (left hand, right hand, face); velocities and accelerations
that touch a missing frame are 0, and frames with no hands are dropped from isolated clips
and masked out of attention. So the model is always told when data is missing.

## D6. Dominant-hand canonicalisation by motion
Per clip (or live segment) the hand that moves more (measure changed in D34) is the dominant hand; if that is
the left slot, the clip is mirrored and left/right parts swapped. This handles left-handed
signers with no user setting. Risk: two-handed symmetric signs can flip; the 10% mirror
augmentation teaches the model to cope. A manual handedness setting is planned for the UI.

## D7. Preprocessing in NumPy, shared by training and Python inference
The same functions (`data/preprocess.py`) feed training and the live pipeline, so there is
no train/serve skew in Python. The browser (Phase 6) needs the same maths in TypeScript or
inside the ONNX graph; we will decide then, with a parity test against these functions.

## D8. Fixed-length windows of 64 frames
Isolated clips are trimmed to hand-present frames, uniformly subsampled if longer than 64,
and padded with an attention mask. A fixed length keeps the ONNX graph static.
Window length is one of the Phase 7 ablations.

## D9. Rotary position encoding, hand-written attention
`nn.TransformerEncoderLayer` cannot do rotary encoding, so attention is written out
(about 30 lines). Masking adds -1e4, not -inf, so a fully padded row cannot produce NaN.

## D10. Vocabulary comes from the training data
A head's classes are the sorted glosses in the training split, saved as `labels.json` next to
the model. The language config lists the demo vocabulary to record, not the class order.

## D11. Synthetic data for tests and smoke runs only
`data/synthetic.py` generates fake landmark clips so the whole pipeline can be built and
tested before real data exists. Its accuracy numbers mean nothing and must never be reported
as results. Every synthetic artefact is named `synthetic_*`.

## D12. Signer-independent splits are refused when they are impossible
`data/splits.py` raises if a manifest has fewer than 3 distinct signers, rather than
silently falling back to a random split. INCLUDE's file layout does not carry signer IDs
(to check, see DATASETS.md); until it does, INCLUDE results cannot be called signer-independent.

## D13. Python desktop demo first, browser app in Phase 6
Phase 1's live demo is the OpenCV desktop fallback from the architecture section, so the
model can be shown live before the React app exists.

## D14. Phase 1 recorder is a command-line tool
Data collection has to start long before Phase 6, so `data/record_cli.py` records
landmark-only takes with consent, a countdown and an optional reference clip. The in-app
recorder in Phase 6 replaces it and keeps the same manifest format.

## D15. One exported model per language (encoder copied), not one shared runtime encoder
ASL pre-trains the encoder; each ISL head is then fine-tuned with its own copy of it
(`init_from`, optional `freeze_encoder_epochs`). Fine-tuning changes the encoder, so the ASL
head would degrade if both shared one at runtime. Each language therefore exports its own
ONNX file (about 1.5 MB int8) and the demo loads all of them. Joint multi-task training,
which would let one encoder serve every language, is left as a later option.

## D16. Videos from the internet: landmarks only, signer and licence required
`data/import_url.py` adds a sign video from a URL or a local file. The video is deleted after
landmark extraction. The command refuses to run without a signer ID (needed for
signer-independent splits) and a licence (recorded in the manifest). It only downloads direct
video links; for pages such as YouTube it prints the yt-dlp command instead, so whoever runs it
decides, per video, that its licence allows this use. One web video is one sample from one
signer, so web videos top up a gloss; they do not replace recordings from several signers.

## D17. Kaggle ASL imported as-is
The Kaggle parquet files are already in our 543-point layout (D3), so the importer only
reshapes them; the participant ID becomes the signer ID (21 signers, so the split works).

## D18. Long-form videos need labels; the importer never guesses them
`data/import_long_video.py` extracts a long video's landmarks once (cached by content hash,
video not kept) and cuts samples from a labels CSV (isolated signs) or subtitles (sentences,
for Phase 4). With neither, it only proposes motion-detected segments with blank glosses for a
person to fill in. Inventing labels (for example from speech or captions aligned word by word)
would put wrong examples into training without anyone noticing.

## D19. ISL data comes from public videos (INCLUDE); team recordings are optional
The team cannot record signers, so ISL training uses INCLUDE (CC BY 4.0), fetched one category
at a time (`scripts/get_include.sh`); only landmarks are kept, videos are deleted after
extraction. INCLUDE publishes no signer IDs, so its split is the authors' test list plus a
random validation share, by clip (`clip_split`). Such results are marked
`signer_independent: false` and must not be reported as unseen-signer accuracy. YouTube-style
lesson videos are not used unless their licence allows it and labels exist (D18).

## D20. Vocabulary check before speech, no LLM in the loop yet
Each accepted sign's top-3 candidates are rescored with a bigram prior from example phrases in
the language config, uncertain signs are dropped, and labels map to spoken words
(`inference/vocab_check.py`, well under 1 ms per sign). The prior only chooses between the
model's own candidates; it cannot add a sign. The LLM sentence builder (Phase 4) comes after it.

## D21. Overfitting is watched, not just guarded
Early stopping on validation accuracy, dropout, weight decay, label smoothing, augmentation and
class balancing were already in place. Training now also logs train accuracy (on augmented
clips) and `overfit_gap` in summary.json. `scripts/run_all.sh` picks between ISL-from-scratch
and ASL-pretrained by validation accuracy only; the test set is used once, for the report.

## D22. Offline speech: system voice now, Piper later
`speak()` uses macOS `say` or `espeak-ng` in a background process, so speech never blocks the
video loop. shortcut: no Hindi voice; Piper (English + Hindi) replaces it in Phase 4.

## D23. Sentences: small local LLM, checked, never trusted
`inference/sentence.py` sends the checked glosses to Ollama `qwen2.5:1.5b` (Apache 2.0) with four
worked examples and a JSON schema. The reply is rejected (plain glosses are used instead) when it
contains a content word not traceable to a sign, covers under 80% of the signs, is not valid JSON,
or takes over 2 s. Measured: 0.3-0.9 s per sentence on the M3; on our test sequences it rewrote
"you name what" to "What is your name?" and the check caught the model inventing "The doctor"
for "tomorrow come again". The 0.5B model was faster but wrote poor English; the 14B model wrote
better English but took 3.6 s. Hindi output from the 1.5B model is often wrong even when it is
valid Devanagari, so Hindi is display-only and opt-in (`--hindi`) until a better model is tested.

## D24. Speech: Piper as a separate program, faster-whisper for listening
Piper 1.9 is GPL-3.0, so it is run as its own process through `uvx` and never imported into this
MIT code (`inference/tts.py`); about 0.45 s per sentence. English voice: en_US-ljspeech-medium
(LJSpeech, public domain). The Hindi Piper voices are CC BY-NC-SA or IIT Madras licensed
(non-commercial only), so `scripts/get_voices.sh` fetches one only with HINDI=1. Listening uses
faster-whisper `base` (MIT, about 0.34 s for a sentence on CPU int8); it is an optional extra
(`uv sync --extra speech`), pinned to PyAV < 16 because faster-whisper 1.2.1 uses an argument
PyAV 19 removed. `python -m inference.voice_check` runs signs -> check -> sentence -> speech ->
transcription as a loop-back test.

## D25. Continuous signing from stitched clips first
No continuous ISL corpus with gloss labels is available to us, so `models/train_ctc.py` trains
a CTC head on 2-5 isolated clips joined by short interpolated transitions, starting from the
isolated ISL encoder (same label set). The whole stitched sequence is augmented, not each clip,
so scale and rotation do not jump at sign boundaries. Its WER is labelled "stitched" and is an
upper bound: real sentences have co-articulation and grammar it never sees. Real continuous
data (long videos with subtitles, D18) replaces it when available.

## D26. Reverse channel shows landmark skeletons, not video
No one can record reference videos, so each sign is shown from the INCLUDE clip the ISL model
recognises most confidently (landmarks only, CC BY 4.0, source recorded in index.json), drawn
as an animated skeleton and joined with 5-frame transitions (`inference/sign_player.py`). The
library rebuilds itself when the model is newer than it. Text -> signs: a deterministic matcher
picks the items (longest known phrase, small words dropped, other words fingerspelled); the LLM
may only reorder them. On "Good morning Ravi, thank you" the unrestricted LLM had added "hello"
and dropped the name, which is why. Fingerspelling shows letter cards: there is no ISL alphabet
landmark data yet; per-letter clips in assets/reference/<lang>/letters/ are used when present.

## D27. Fingerspelling: two routes, both waiting on data
ASL: Kaggle "asl-fingerspelling" phrases (wide-format parquet, ~1,000 phrases per file) are
imported to our 543-point layout (`data/import_kaggle_fingerspell.py`, no pandas) and trained
with CTC over characters, metric CER (`models/train_fingerspell.py`). The importer downloads
only N files; Kaggle was rate-limiting this account (HTTP 429) on 20 Dec, and the competition's
rules must be accepted separately. ISL: no alphabet dataset is available to us; the route is
isolated letter clips -> letter classifier (models/train.py) -> spelled words by stitching
letters (models/train_ctc.py, configs/experiment/isl_fingerspell.yaml). Neither has been
trained, so there is no CER yet; the reverse channel shows letter cards meanwhile (D26).

## D28. Web app: landmarks in the browser, the model on the local server
The browser runs MediaPipe Holistic (tasks-vision 1.5, WASM, CPU, served from our own server so
it works offline) and sends only the 73 points the model uses (146 numbers a frame) over a
WebSocket to the FastAPI server on the same machine, which runs the same ONNX model, segmenter
and vocabulary check as the desktop demo. Video never leaves the browser.
Deviation from the spec: the model does not run in the browser with onnxruntime-web. One code
path for segmenting, the vocabulary check, the LLM and speech is easier to keep correct than a
second TypeScript copy, and the server is local anyway. onnxruntime-web stays possible later
(the ONNX file is the same) if the app must work with no server at all.
Auth: scrypt-hashed passwords, HMAC-signed tokens that expire after 30 minutes, standard library
only; accounts are created on the server with `python -m server.users add`, never through the
web. The recorder requires login and ticked consent, stores the consent statement, and saves
landmarks only. Admins can delete a signer's recordings on request (files, manifest rows, and
consent marked withdrawn). SQLite only; Postgres not needed at this scale.

## D29. Evaluation suite: same budget for every variant, intervals on every number
`models/evaluate_suite.py` trains every baseline (B1 BiGRU, B2 1D-CNN + BiGRU, B3 Transformer with
learned absolute positions) and ablation (no augmentation, no face, no pose, no canonical hands,
smaller model) with the base config's split, seed, epochs and early stopping, so only the
variant changes. Baselines are encoder types in the model config (`encoder.kind`), so they use
the same heads, features and trainer. Each test accuracy carries a Wilson 95% interval.
On the first INCLUDE run (9 signs, 27 test clips, split by clip) most intervals overlap, so
the report draws no ranking from them. Robustness tests perturb landmarks, not video: noise,
half frame rate, hands lost in 20% of frames, a signer further away, a left-handed signer
(mirrored, then canonicalised as in the app). Real lighting and camera tests need recorded data.
One seed per variant for now; several seeds are a config change once training data is larger.

## D30. Live segmenting: 480 ms of stillness, and a steady 25 FPS
Streaming the INCLUDE test clips through the live path showed the real loss was in the
segmenter, not the model: with a 6-frame (240 ms) end-of-sign rule it cut 18 of 27 clips into
2-4 pieces, because INCLUDE signers hold for 6-8 frames inside signs and hand tracking flickers.
Only 7 of 27 came out as exactly one correct sign, against 26 of 27 for whole clips.
Tuned on train and val clips only, `end_frames` is now 12 (480 ms at 25 FPS); on the test clips
the live path gives exactly one correct sign for 22 of 27 at 25 FPS and 20 of 27 at 12.5 FPS.
The cost is latency: a word appears about half a second after the hands stop, above the
300 ms target. The browser now sends timestamps and the server resamples every stream to
25 FPS (`inference/pipeline.py: Resampler`), since the segmenter and the velocity features
count frames; the page shows the tracking frame rate and warns below 10 FPS.

## D31. Train for a seated laptop user; correct the camera's aspect ratio in the browser
Every INCLUDE signer stands with the whole body in view, filmed 16:9. A laptop user sits close,
hips hidden, hands dropping out of frame at rest, often on a 4:3 picture. On the test clips
those conditions cut whole-clip accuracy from 26/27 to 14/27 (sitting close), 22/27 (hips
hidden) and 24/27 (4:3). Two fixes:
- The browser asks for 1280x720 and rescales y by (16/9) / (camera aspect), so a hand has the
  same shape in numbers as in the training videos.
- Training augmentation hides the hips (p 0.5) and cuts the frame off 1.2-3.5 shoulder widths
  below the shoulders (p 0.5), dropping any hand whose wrist falls out of frame.
Retrained model: 24/27 standing (was 26/27; inside the interval), 23/27 sitting close (was
14/27); through the live path 23/27 and 21/27 (was 22/27 and 13/27). Deployed it, because a
laptop user is the real case. The evaluation suite now also tests hips hidden and sitting close.

## D32. 38 ISL signs; adding signs never moves an old clip between splits
INCLUDE Pronouns and Days and Time joined Greetings: 38 signs, 479/84/93 train/val/test clips.
`data/splits.py` now keeps an existing by-clip split and only splits the new signs. Before, adding
a category reshuffled everything, so clips the old model trained on could land in the new test set.
Test top-1 95.7% (89/93). On the original 27 Greetings test clips the new model gets 27 whole and
24 as exactly one correct sign through the live path; the 9-sign model gets 24 and 21 with the
same script. All 93 clips through the live path: 84 exactly right. Deployed. This is still by clip,
not signer-independent. The BiGRU, CNN-GRU and plain Transformer baselines score 96.8-97.8%, inside the
interval, so the test set still does not rank the encoders.

## D33. Deploy four averaged networks, trained on trimmed clips
Chosen by 5-fold cross-validation on the 563 train and val clips; the test clips played no part.
Live = exactly one correct sign through the segmenter, at confidence 0.5.

| Setup | Whole clips | Live | Live, a wrong word shown |
|---|---|---|---|
| One Transformer (D32) | 94.0% | 88.1% | 6.0% |
| Same, training clips trimmed 0-20% at each end | 95.2% | 88.8% | 4.6% |
| Two Transformers + BiGRU + CNN-GRU averaged, trimmed | 97.5% | 91.3% | 3.0% |

Trimming imitates the live segmenter, which cuts signs early or late. On the 93 test clips (int8,
same script): whole 92 (was 90), live 88 (was 84), a wrong word 0 (was 2), sitting close 90 (was
86). The whole-clip intervals overlap; the cross-validation is the stronger evidence. Cost: 6.3 MB
and 5.0 ms per window instead of 1.5 MB and 1.9 ms, far under the 50 ms target.

A lower confidence threshold (0.35) raised live cross-validation to 93.4%, but on 300 ASL clips of
signs the model does not know it produced a word for 115, against 39 at 0.5 (old model: 76). A
help desk is worse off with invented words than with a repeat, so the threshold stays 0.5.
Still by clip, not signer-independent. docs/EVALUATION.md compares single networks trained before
the trimming was added. (Rebuilt in D34.)

## D34. Pick the dominant hand by spread, not path length
The dominant hand was the one with the longer frame-to-frame wrist path. Tracking jitter adds to
that path every frame, so a resting hand could win and the whole clip was mirrored wrongly: heavy
noise flipped 205 of 563 train+val clips. The score is now the hand centre's summed distance from
its median position. Heavy point noise then flips 0 clips, whole-hand jitter 8 (was 219).

Cross-validation, 563 train+val clips, four-network ensemble:

| Models / rule | Clean | Live | Wrong word | Point noise | Whole-hand jitter |
|---|---|---|---|---|---|
| D33 models, old rule | 97.5% | 91.3% | 3.0% | 80.3% | 73.5% |
| **D33 models, new rule (deployed)** | 97.5% | 90.9% | 3.2% | 95.0% | 89.5% |
| Retrained, new rule | 97.5% | 90.2% | 3.2% | 94.5% | 89.7% |

Retraining gained nothing, so the deployed weights stay. On the 93 test clips: clean 91 (was 92;
"second" is lost, and the live path already rejected it), live 88 (same), wrong word 0 (same),
point noise 88.8 (was 74.2, mean of 5 draws). `evaluate_suite` applied noise after the hand was
chosen and so hid this; it now disturbs first, as in the app. docs/EVALUATION.md was rebuilt with
trimming and the new rule. There one Transformer scores 92/93, above the ensemble's 91: with one
seed and 93 clips that is noise, and cross-validation favours the ensemble (97.5% against
94-96%). Its training minutes come from runs sharing the CPU.

## D35. 57 ISL signs with INCLUDE Places; spare takes are not a sign
INCLUDE keeps spare takes in `<sign>/Extra/`; the importer read the folder as a sign named "extra"
(19 clips). `gloss_from_path` now uses the sign's own folder and the manifest was corrected.
Split 770/135/150, every old clip where it was. Same four-network recipe as D33.

| int8 model, test clips | Whole | Live | Wrong word | Sitting close | Heavy noise |
|---|---|---|---|---|---|
| 38 earlier signs, old model | 91/93 | 88/93 | 0 | 90/93 | 89.0 |
| 38 earlier signs, new model | 92/93 | 87/93 | 1 | 91/93 | 88.8 |
| 19 Places signs, new model | 56/57 | 53/57 | 0 | 55/57 | 54.8 |

On the old signs' validation clips live went from 79 to 81 of 84. Of 300 ASL clips of unknown
signs, 17 now produce a word (was 47). `typed:` in configs/lang maps everyday words (shop,
street, you all) to labels with other names for the reverse channel.

## D36. 83 ISL signs with INCLUDE People
Split 1140/200/228, every old clip where it was. Same four-network recipe (D33).

| int8 model, test clips | Whole | Live | Wrong word | Sitting close | Heavy noise |
|---|---|---|---|---|---|
| 57 earlier signs, old model | 148/150 | 140/150 | 1 | 146/150 | 143.6 |
| 57 earlier signs, new model | 146/150 | 141/150 | 1 | 146/150 | 143.8 |
| 26 People signs, new model | 74/78 | 71/78 | 2 | 73/78 | 70.8 |

On the old signs' validation clips whole went 133 -> 135 and live 130 -> 131 of 135, so over both
sets the old signs are unchanged (281 of 285 whole). Unknown ASL signs that produce a word: 11 of
300 (was 17). The app path gives 220/228 whole; `card.json` says 219, from float16 rounding in the
training loader. A single CNN-GRU gets 222/228 on test (97.4%, 94.4-98.8); the ensemble stays
because the recipe was chosen by cross-validation, not by test score.

## D37. Hindi sentences are off
The 1.5B model wrote fluent but wrong Hindi ("My mother is in the hospital" became "in her church"),
and no check catches that, so the web app and server no longer ask for or return Hindi. The desktop
demo keeps `--hindi` as an opt-in for trying a better model. On 20 sign sequences the English-only
prompt was accepted 10 times (11 with Hindi) and took 0.18 s on average (was 0.56 s).
