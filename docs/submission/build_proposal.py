"""Builds docs/submission/project_proposal.docx (then: soffice --headless --convert-to pdf).

Run from the repository root: uv run --with python-docx python docs/submission/build_proposal.py OUT
Results tables are read from reports/include/results.json (python -m models.evaluate_suite).
"""

import json
import os
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt, RGBColor

OUT = sys.argv[1]
FIG = "docs/submission/pipeline.png"
d = Document()
st = d.styles["Normal"]
st.font.name = "Calibri"
st.font.size = Pt(11)


def h(text, level=1):
    d.add_heading(text, level=level)


def p(text, bold_lead=None):
    para = d.add_paragraph()
    if bold_lead:
        para.add_run(bold_lead).bold = True
    para.add_run(text)
    return para


def bullets(items, style="List Bullet"):
    for it in items:
        if isinstance(it, tuple):
            para = d.add_paragraph(style=style)
            para.add_run(it[0]).bold = True
            para.add_run(it[1])
        else:
            d.add_paragraph(it, style=style)


def table(rows, widths=None):
    t = d.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Light Grid Accent 1"
    for i, r in enumerate(rows):
        t.rows[i]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))  # no row across pages
        for j, v in enumerate(r):
            cell = t.cell(i, j)
            cell.text = str(v)
            for run in cell.paragraphs[0].runs:
                run.font.size = Pt(9.5)
                run.bold = i == 0
    d.add_paragraph()


title = d.add_heading(
    "Sign Language Interpreter: a real-time, two-way, multilingual system "
    "that runs on a laptop CPU",
    0,
)
para = d.add_paragraph(
    "Project proposal and description  |  Indian Sign Language (ISL) first, "
    "American Sign Language (ASL) second"
)
para.alignment = WD_ALIGN_PARAGRAPH.CENTER
# Names stay out of the public repository: pass a file with one "Name, Reg. no." per line as
# the second argument (docs/submission/team.txt is git-ignored).
# Lines "Guide: NAME" and "Course: CODE" in that file set the guide and course.
lines = open(sys.argv[2]).read().splitlines() if len(sys.argv) > 2 else []


def field(key, default):
    return next((ln.split(":", 1)[1].strip() for ln in lines if ln.startswith(key)), default)


guide, course = field("Guide:", "[name]"), field("Course:", "[course code]")
team = [ln.split(",") for ln in lines if ln.strip() and ":" not in ln]
if team:
    table([["Team member", "Registration number"]] + [[n.strip(), r.strip()] for n, r in team])
else:
    p("[Team members, roll numbers]")
p(f"Guide: {guide}   |   Course: {course}   |   December 2026")
note = p(
    "Status markers in this document: (done) = implemented and tested; (in progress); "
    "(planned). All eight build phases are implemented; results are limited by data (Section 10)."
)
note.runs[0].font.color.rgb = RGBColor(0x59, 0x59, 0x59)

h("1. Problem statement")
p(
    "The 2011 Census counted about 5 million people in India with a hearing disability [23], while "
    "the national directory of the ISL Research and Training Centre lists only a few hundred ISL "
    "interpreters [24]. At a hospital reception or a campus help desk, a deaf person and a hearing "
    "staff member usually cannot talk to each other without an interpreter. Existing sign "
    "language recognition research mostly (a) uses video models that need a GPU, (b) works in one "
    "direction only (sign to text), (c) targets ASL or German Sign Language, where data is "
    "plentiful, and (d) reports accuracy on signers who were also seen in training, which "
    "overstates real-world accuracy."
)
p(
    "We will build a system that lets a deaf signer and a hearing person hold a short "
    "conversation using only an ordinary laptop: the signer's signs become text and speech, and "
    "the hearing person's speech or typing becomes signs on screen. It must run in real time on "
    "a CPU, keep video on the device, and be honest about what it can recognise. We describe it "
    "as a multilingual, extensible platform, not a universal sign language translator."
)

h("2. Objectives")
bullets(
    [
        "Recognise isolated ISL signs from a live webcam with at least 90% top-1 accuracy on a "
        "help-desk vocabulary drawn from INCLUDE, and measure it on signers not seen in training "
        "using consented recordings (Section 5).",
        "Reach at least 85% top-1 on INCLUDE (split by clip, as it has no signer IDs) and at least "
        "80% on an ASL isolated-sign set split by signer.",
        "Recognise continuous signing as a gloss sequence (word error rate reported) and "
        "fingerspelled names (character error rate reported).",
        "Turn recognised glosses into grammatical English and Hindi sentences without inventing "
        "signs, and speak them offline.",
        "Reverse channel: speech or text to a sequence of sign clips, with fingerspelling for "
        "unknown words.",
        "Run at 25-30 FPS on a 4-core laptop CPU, with under 50 ms model latency and under 300 ms "
        "from the end of a sign to text on screen.",
    ]
)

h("3. Literature survey (summary)")
p(
    "The full survey (22 papers, with method, finding, limitation and relevance for each) is in "
    "the accompanying Excel sheet. The main threads are:"
)
bullets(
    [
        (
            "Benchmarks and metrics. ",
            "RWTH-PHOENIX-Weather 2014/2014T [1, 3] established continuous "
            "recognition with word error rate and sign-to-text translation. WLASL [7], INCLUDE [8] and "
            "AUTSL [9] are the main isolated-sign benchmarks for ASL, ISL and Turkish SL; AUTSL showed "
            "the value of strict signer-independent splits.",
        ),
        (
            "Video vs pose. ",
            "Video models (I3D, multi-cue networks [5]) are most accurate but need a "
            "GPU. Pose/skeleton models are far cheaper; SAM-SLR [10] showed the skeleton stream is "
            "strong on its own, and SPOTER [11] showed a small pose Transformer can approach heavier "
            "models.",
        ),
        (
            "Transfer across sign languages. ",
            "OpenHands [12] and SignBERT [13] show that pose-based "
            "pre-training transfers across languages and helps most when data is scarce, which is "
            "exactly the ISL situation.",
        ),
        (
            "Sequence modelling. ",
            "CTC [2] lets continuous and fingerspelling models train without "
            "frame-level labels; Sign Language Transformers [4] combine a Transformer encoder with CTC. "
            "Fingerspelling in the wild [16] defines the character error rate task.",
        ),
        (
            "Two-stage translation. ",
            "Gloss-to-text translation can match end-to-end video "
            "translation [19], which supports recognising glosses first and then building sentences "
            "with a language model.",
        ),
        (
            "Real-time tools. ",
            "MediaPipe [20] gives real-time hand, pose and face landmarks on CPU and "
            "in the browser; the Google Kaggle ASL competition [15] released ~94k landmark clips in "
            "exactly this format; pose-motion sign activity detection [18] supports motion-based "
            "segmentation; int8 quantisation [22] gives CPU speed-ups at small accuracy cost.",
        ),
    ]
)
p(
    "No prior work we found combines: ISL-first recognition evaluated "
    "signer-independently, ASL-to-ISL transfer on landmarks, CPU-only real-time inference, a two-way "
    "conversation loop, and landmark-only privacy, in one extensible system.",
    "Research gap. ",
)

h("4. Research hypotheses")
table(
    [
        ["#", "Hypothesis", "How it is tested"],
        [
            "H1",
            "Pre-training the shared encoder on ASL landmarks improves signer-independent ISL "
            "accuracy, most when ISL data is small (e.g. at least +3 points top-1 with 5 training "
            "signers).",
            "ISL-only vs ASL-pre-trained, same data/split/seed; repeat at 25/50/100% of ISL "
            "training signers.",
        ],
        [
            "H2",
            "Mirroring left-handed signing into a canonical dominant hand, plus explicit "
            "missing-hand flags, removes most of the accuracy gap for left-handed and partly occluded "
            "signers.",
            "Accuracy on left-handed / occluded test signers with and without "
            "canonicalisation and flags.",
        ],
        [
            "H3",
            "Adding face and upper-body points to hand landmarks improves accuracy for signs "
            "that share hand shapes.",
            "Ablation: hands only vs hands+pose vs hands+pose+face.",
        ],
        [
            "H4",
            "int8 quantisation keeps accuracy within 1 point of fp32 while cutting CPU "
            "latency and model size.",
            "fp32 vs int8 ONNX accuracy, latency and size on the test set.",
        ],
    ]
)

h("5. Datasets")
table(
    [
        ["Dataset", "Language", "Size", "Use", "Licence", "Status"],
        [
            "INCLUDE (Zenodo 4010759)",
            "ISL",
            "263 signs, 4,287 videos, 56.8 GB",
            "Main ISL train/test",
            "CC BY 4.0",
            "Greetings, Pronouns, Days and Time (38 signs, 656 clips) trained; Places "
            "ready to train; People downloading; no signer IDs (split by clip)",
        ],
        [
            "Google Kaggle asl-signs",
            "ASL",
            "250 signs, 21 signers, ~94k landmark clips (56 GB)",
            "ASL training and pre-training",
            "Competition rules",
            "50-sign subset partly downloaded (about 2,500 of ~20,000 clips; rate-limited by Kaggle)",
        ],
        [
            "Consented recordings (in-app recorder)",
            "ISL",
            "any vocabulary, landmarks only",
            "Signer-independent ISL test; personalisation",
            "Consent recorded per signer",
            "Recorder done (web and desktop); recordings optional",
        ],
        [
            "WLASL",
            "ASL",
            "up to 2,000 glosses",
            "Extra ASL vocabulary",
            "C-UDA (research)",
            "Importer done",
        ],
        [
            "Kaggle ASL fingerspelling",
            "ASL",
            "phrases of letters/digits",
            "Fingerspelling head",
            "Competition rules",
            "Importer and trainer done; data access pending",
        ],
        [
            "ISL fingerspelling (letter clips)",
            "ISL",
            "letters A-Z",
            "ISL fingerspelling head",
            "Consent recorded",
            "Config done; no data yet",
        ],
        [
            "Synthetic continuous sequences",
            "ISL/ASL",
            "isolated clips stitched with transitions",
            "Continuous (CTC) training",
            "Derived",
            "Done",
        ],
    ]
)
p(
    "All data is converted once into MediaPipe landmarks (543 points per frame) and cached with a "
    "manifest of signer, language, gloss, source and licence; videos are deleted after "
    "extraction. Splits are by signer wherever signer IDs exist and are fixed in the repository. "
    "INCLUDE publishes no signer IDs and no train/test lists, so its split is by clip (15% of each "
    "sign's clips held out) and every INCLUDE result is labelled as not signer-independent."
)

h("6. Baseline models")
bullets(
    [
        (
            "B1. Bidirectional GRU. ",
            "Two-layer BiGRU over the per-frame features, mean pooling, linear "
            "classifier. The standard sequence baseline used in pose-based work such as INCLUDE [8].",
        ),
        (
            "B2. 1D-CNN + GRU. ",
            "Temporal convolutions followed by a GRU on the same features as the "
            "proposed model. A fast, strong CPU baseline (the family used by top Kaggle ASL "
            "solutions [15]).",
        ),
        (
            "B3. Plain pose Transformer (SPOTER-style). ",
            "Standard Transformer encoder with learned "
            "absolute positions instead of rotary position encoding [11]; same size as ours, so it "
            "isolates the effect of the position encoding.",
        ),
    ]
)
p(
    "All baselines receive exactly the same 449 input features (Section 7, stage 3), splits, "
    "augmentation and training budget; only the encoder differs. Latency is compared in PyTorch "
    "on one CPU thread for every model; the deployed model is additionally timed in int8 ONNX."
)

h("7. Proposed model architecture")
if os.path.exists(FIG):  # drawn by docs/submission/draw_pipeline.py
    d.add_picture(FIG, width=Inches(6.3))
    d.paragraphs[-1].paragraph_format.keep_with_next = True  # caption stays with the figure
    cap = p("Figure 1. Both directions of the conversation; only landmarks leave the browser.")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
table(
    [
        ["Stage", "Design"],
        [
            "1. Capture",
            "Webcam in the browser (getUserMedia, 16:9) or OpenCV on desktop. Video stays on "
            "the device. (done)",
        ],
        [
            "2. Landmarks",
            "MediaPipe Holistic: 21 points per hand, 9 upper-body pose points, 22 face "
            "points (lips, eyebrows, eyes) = 73 points, x and y. (done)",
        ],
        [
            "3. Preprocessing",
            "Centre on the shoulder midpoint, scale by shoulder width; mirror "
            "left-dominant signing into a canonical hand; keep missing hands as explicit presence "
            "flags (not silent zeros); add velocity, acceleration, and 8 hand-to-face / hand-to-hand "
            "distances. 449 features per frame. (done)",
        ],
        [
            "4. Shared encoder",
            "Transformer, 4 layers, d_model 192, 4 heads, rotary position "
            "encoding, pre-LayerNorm, masked attention over a 64-frame window; 1.28 M parameters. "
            "The deployed ISL model averages the probabilities of two of these, a BiGRU (B1) and a "
            "CNN-GRU (B2): 3.8 M parameters in one ONNX file. (done)",
        ],
        [
            "5. Heads (per language, from config)",
            "Isolated classification (done); CTC over glosses "
            "for continuous signing (done, trained on stitched clips); CTC over characters for "
            "fingerspelling (done, untrained: no data). A new language = a config file + a head.",
        ],
        [
            "6. Segmentation",
            "Hand motion energy with start/end hysteresis (a sign ends after 480 ms "
            "of stillness), confidence threshold and repeat suppression; the stream is resampled to "
            "25 FPS first. A bigram vocabulary check rescores the top 3 before speaking. (done)",
        ],
        [
            "7. Language layer",
            "Local LLM (Ollama) turns glosses into English/Hindi sentences under a "
            "strict JSON schema; it may reorder, add function words and inflect, but never add signs. "
            "Qwen2.5 1.5B; a faithfulness check falls back to the raw glosses. faster-whisper "
            "(speech to text) and Piper (text to speech), offline. (done)",
        ],
        [
            "8. Reverse channel",
            "Text to glosses (deterministic phrase matcher; the LLM may only reorder), "
            "then reference landmark clips per gloss drawn as an animated skeleton, fingerspelling "
            "cards for unknown words. (done)",
        ],
        [
            "9. Serving",
            "ONNX export, int8 quantisation (accuracy drop checked <= 1 point). MediaPipe "
            "runs in the browser; the landmarks go over a WebSocket to a FastAPI server on the same "
            "machine, which runs the model (changed from onnxruntime-web so one code path serves the "
            "desktop demo and the web app). React web app: interpreter, kiosk, recorder, admin. (done)",
        ],
    ]
)
p(
    "Training: the current ISL model is trained from scratch on ISL. Planned (H1): pre-train the "
    "encoder on ASL (Kaggle asl-signs), then fine-tune on ISL with the encoder frozen for the "
    "first epochs; the code for this is done and waits for the ASL data. AdamW, cosine learning rate with warm-up, label "
    "smoothing 0.1, class-balanced sampling, early stopping on the validation split, and "
    "augmentation (rotation, scale, shear, time warp, speed change, frame drop, jitter, mirroring, "
    "random hand/face masking, and trimming the clip ends as the live segmenter does)."
)

h("8. Novelty")
bullets(
    [
        "ISL first, with a planned measured study of ASL-to-ISL transfer on landmarks (H1) rather "
        "than an assumed benefit, and every result labelled with whether it is signer-independent.",
        "A complete two-way conversation loop (sign to text/speech and speech/text to sign) that "
        "runs on a laptop CPU, not a recognition model in isolation.",
        "Privacy by design: only landmarks are processed and stored; video never leaves the device.",
        "Grounded sentence building: the language model is constrained by a schema so it cannot "
        "invent signs that were not recognised, and raw glosses are always shown beside it.",
        "Extensible by configuration: a new sign language needs a dataset config and a head, not "
        "new core code.",
        "Practical deployment features for help desks: kiosk mode, in-app consented data recording "
        "and a correction-feedback loop for retraining.",
    ]
)

h("9. Evaluation metrics and protocol")
table(
    [
        ["Task", "Metrics"],
        [
            "Isolated signs",
            "Top-1 and top-5 accuracy, macro F1, per-class precision and recall, "
            "confusion matrix, most-confused sign pairs with explanations",
        ],
        ["Continuous signing", "Word error rate (WER) over glosses"],
        ["Fingerspelling", "Character error rate (CER)"],
        [
            "Sentences",
            "Faithfulness check: every recognised gloss appears, no invented signs (done); "
            "human fluency rating on a small set (planned)",
        ],
        [
            "System",
            "Model latency per window, end-of-sign-to-text latency, end-to-end FPS on a "
            "4-core CPU, model size",
        ],
    ]
)
p(
    "Protocol: test splits are by signer wherever the dataset gives signer IDs; INCLUDE has none, "
    "so its split is by clip and labelled as not signer-independent, and the signer-independent "
    "ISL test comes from consented recordings. Done: ablations of face, body, hand "
    "canonicalisation, augmentation and model size; Transformer vs CNN-GRU vs BiGRU; fp32 vs int8; "
    "simulated robustness (landmark noise, half frame rate, lost hands, seated framing, "
    "left-handed signer). Planned: with vs without ASL pre-training (H1); window length; real "
    "low-light and cluttered-background recordings; unseen signers. The single-network tables are "
    "generated automatically from the evaluation runs."
)

h("10. Preliminary results")
R = json.load(open("reports/include/results.json"))
V = R["variants"]
first = V["ours"]["summary"]
p(
    f"Single networks. INCLUDE Greetings, Pronouns, Days and Time: {first['num_classes']} ISL signs; train/val/test "
    f"{first['n']['train']}/{first['n']['val']}/{first['n']['test']} clips; split by clip, NOT "
    "signer-independent; one seed per variant. Brackets are Wilson 95% intervals. All intervals "
    "overlap, so this test set cannot rank the models: the gaps between the proposed network and "
    "the simpler baselines are one to three clips, and removing face, body or canonical-hand input "
    "shows no measurable loss yet."
)


def pct(x):
    return f"{100 * x:.1f}%"


rows = [["Model", "Test top-1 (95% CI)", "Macro-F1", "Params", "CPU ms / window (1 thread)"]]
for k, label in (
    ("ours", "Proposed (rotary Transformer)"),
    ("b1_bigru", "B1 BiGRU"),
    ("b2_cnn_gru", "B2 1D-CNN + GRU"),
    ("b3_plain_transformer", "B3 plain Transformer"),
    ("no_augment", "Ablation: no augmentation"),
    ("no_face", "Ablation: no face"),
    ("no_pose", "Ablation: no body"),
    ("no_canonical", "Ablation: no canonical hand"),
    ("small", "Ablation: 2 layers, d96"),
):
    v = V[k]
    t = v["test"]
    rows.append(
        [
            label,
            f"{pct(t['top1'])} ({pct(t['top1_ci95'][0])}-{pct(t['top1_ci95'][1])})",
            f"{t['macro_f1']:.3f}",
            f"{v['params'] / 1e6:.2f} M",
            str(v["latency_ms_1thread"]),
        ]
    )
table(rows)
rob = V["ours"]["robustness"]
d.paragraphs[-1].add_run().add_break(WD_BREAK.PAGE)  # else the next header row is stranded
names = {
    "clean": "Clean",
    "noise_0.015": "Landmark noise",
    "half_frame_rate": "Half frame rate",
    "hands_lost_20pct": "Hands lost in 20% of frames",
    "hips_hidden": "Hips hidden (seated)",
    "sitting_close": "Sitting close to the camera",
    "left_handed_signer": "Left-handed signer",
}
table(
    [["Robustness (one proposed Transformer)", "Test top-1"]]
    + [[names[k], pct(rob[k]["top1"])] for k in names]
)
p(
    "Because no single network wins, the deployed model averages four (two proposed Transformers, "
    "B1 and B2), trained on clips with trimmed ends. The setup was chosen by 5-fold "
    "cross-validation on the 563 train and validation clips; the test clips played no part in "
    "that choice. In cross-validation the single networks reach 94-96% and the average 97.5%, so "
    "it is deployed even though one Transformer happens to get one more test clip right in the "
    "table above. The first column below is the model the app used before: one Transformer, "
    "without trimming and with the earlier dominant-hand rule.",
    "Deployed model. ",
)
table(
    [
        ["Measure", "Previous (one Transformer)", "Deployed (four averaged)"],
        ["Cross-validation, whole clips (563)", "94.0%", "97.5%"],
        ["Cross-validation, live path (563)", "88.1%", "90.9%"],
        ["Test, whole clips (93)", "90 (96.8%)", "91 (97.8%; 95% CI 92.5-99.4%)"],
        ["Test, live path: exactly one correct sign", "84 (90.3%)", "88 (94.6%)"],
        ["Test, live path: a wrong word shown", "2", "0"],
        ["Test, sitting close to the camera (simulated)", "86 (92.5%)", "90 (96.8%)"],
        ["Test, heavy landmark noise (mean of 5 draws)", "71.2 (76.6%)", "88.8 (95.5%)"],
        ["Size; time per window on one CPU thread", "1.49 MB; 1.9 ms", "6.29 MB; 5.0 ms"],
    ]
)
p(
    "The live path is the motion segmenter, the model and a 0.5 confidence cutoff. Given 300 ASL "
    "clips of signs it does not know, the deployed model still shows a word for 47 (previous "
    "model: 88). Minute and second are the weakest signs. Tracking "
    "noise used to make the app pick the wrong dominant hand, because jitter counted as motion. The "
    "hand is now chosen by how far it strays from its usual position, which corrected this without "
    "retraining. Sentence building takes 0.3-0.9 s "
    "and speech 0.45 s per sentence on CPU."
)
p(
    "Two findings from testing the first 9-sign model live (27 test clips) shaped this path. "
    "(1) The motion segmenter cut most INCLUDE signs in two at mid-sign holds; ending a sign after "
    "480 ms instead of 240 ms (tuned on train/validation only) raised live accuracy from 7/27 to "
    "22/27, at the cost of the 300 ms latency target. (2) INCLUDE signers stand; simulating a "
    "seated laptop user with hands leaving the frame dropped accuracy to 14/27. Augmentation that "
    "hides the hips and crops the frame bottom raised it to 23/27.",
    "Live system. ",
)
p(
    "Not yet tested: H1 (ASL pre-training) waits for the ASL download; H2-H3 are only partly "
    "tested because INCLUDE has no signer IDs; no result here is signer-independent yet.",
    "Open. ",
)

h("11. Work plan")
table(
    [
        ["Phase", "Content", "Status (23 Dec 2026)"],
        ["1", "Landmark pipeline, isolated classifier, ONNX int8, live desktop demo", "Done"],
        [
            "2",
            "ASL import, ASL pre-training then ISL fine-tuning, language selector",
            "Done (code); ASL data partly downloaded",
        ],
        ["3", "Fingerspelling heads (ASL, ISL)", "Done (code); no training data yet"],
        [
            "4",
            "Continuous signing (CTC), LLM sentence building, speech in and out",
            "Done; CTC on " "stitched clips only",
        ],
        ["5", "Reverse channel: speech/text to sign animations", "Done"],
        ["6", "Web app: conversation view, kiosk, recorder, feedback, admin, backend", "Done"],
        [
            "7",
            "Evaluation suite, baselines, ablations, robustness, generated report",
            "Done (38 signs)",
        ],
        ["8", "Docker Compose, CI, accessibility fixes, documentation, demo script", "Done"],
    ]
)
p(
    "Next: add the INCLUDE Places and People categories and re-evaluate; run H1 once the ASL "
    "subset is complete; collect consented recordings from several signers for the first "
    "signer-independent ISL test; formal accessibility audit with deaf users."
)

h("12. Risks and mitigations")
table(
    [
        ["Risk", "Mitigation"],
        [
            "Too few ISL signers or takes",
            "Public INCLUDE videos; in-app consented recorder; ASL " "pre-training (H1)",
        ],
        [
            "INCLUDE lacks signer IDs (confirmed)",
            "Report INCLUDE by clip and say so; recorded signers "
            "give the signer-independent test",
        ],
        [
            "Training videos differ from a laptop user",
            "Seated augmentation and aspect-ratio "
            "correction (Section 10); recordings in real conditions",
        ],
        [
            "Landmarks fail in poor light",
            "On-screen guidance; low-light robustness test; recorded " "fallback demo video",
        ],
        [
            "LLM invents content",
            "Strict JSON schema, gloss-coverage check, raw glosses always shown",
        ],
        [
            "Laptop too slow",
            "int8 ONNX (5.0 ms measured); stream resampled to 25 FPS, so a slow "
            "browser changes timing less; frame rate shown on screen",
        ],
    ]
)

h("13. Ethics and privacy")
p(
    "Every recording needs recorded consent, and signers can ask for deletion. Raw video is not "
    "stored by default; only landmark coordinates are. Datasets are used under their licences. "
    "Results are reported honestly, including missed targets. Recordings will be checked by a "
    "fluent ISL signer where possible."
)

h("References")
refs = [
    "Koller, Forster, Ney. Continuous sign language recognition ... handling multiple signers. CVIU, 2015.",
    "Graves et al. Connectionist Temporal Classification. ICML, 2006.",
    "Camgoz et al. Neural Sign Language Translation. CVPR, 2018.",
    "Camgoz et al. Sign Language Transformers. CVPR, 2020.",
    "Zhou et al. Spatial-Temporal Multi-Cue Network for Continuous SLR. AAAI, 2020.",
    "Min et al. Visual Alignment Constraint for Continuous SLR. ICCV, 2021.",
    "Li et al. Word-level Deep Sign Language Recognition from Video (WLASL). WACV, 2020.",
    "Sridhar et al. INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition. ACM MM, 2020.",
    "Sincan, Keles. AUTSL. IEEE Access, 2020.",
    "Jiang et al. Skeleton Aware Multi-modal Sign Language Recognition. CVPR Workshops, 2021.",
    "Bohacek, Hruz. Sign Pose-based Transformer (SPOTER). WACV Workshops, 2022.",
    "Selvaraj et al. OpenHands. ACL, 2022.",
    "Hu et al. SignBERT. ICCV, 2021.",
    "Joshi et al. CISLR: Corpus for Indian Sign Language Recognition. EMNLP, 2022.",
    "Google / PopSign. Isolated Sign Language Recognition (asl-signs). Kaggle, 2023.",
    "Shi et al. Fingerspelling Recognition in the Wild with Iterative Visual Attention. ICCV, 2019.",
    "Duarte et al. How2Sign. CVPR, 2021.",
    "Moryossef et al. Real-Time Sign Language Detection using Human Pose Estimation. ECCV Workshops, 2020.",
    "Yin, Read. Better Sign Language Translation with STMC-Transformer. COLING, 2020.",
    "Lugaresi et al. MediaPipe. arXiv:1906.08172, 2019.",
    "Su et al. RoFormer: Rotary Position Embedding. arXiv:2104.09864, 2021.",
    "Jacob et al. Quantization ... Integer-Arithmetic-Only Inference. CVPR, 2018.",
    "Office of the Registrar General and Census Commissioner, India. Census of India 2011: "
    "disabled population by type of disability (table C-20).",
    "Indian Sign Language Research and Training Centre (ISLRTC). Directory of ISL "
    "interpreters. islrtc.nic.in.",
]
for i, r in enumerate(refs, 1):
    d.add_paragraph(f"[{i}] {r}").paragraph_format.space_after = Pt(2)

d.save(OUT)
