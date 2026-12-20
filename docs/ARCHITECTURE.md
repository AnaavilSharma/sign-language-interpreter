# Architecture

```mermaid
flowchart LR
  subgraph Browser or desktop demo
    cam[Webcam] --> mp[MediaPipe Holistic<br/>on device]
    mp --> sel[73 points x, y<br/>146 numbers a frame]
    ui[Signs, sentence,<br/>speech, reply skeleton]
  end
  subgraph Local server - FastAPI
    sel -- WebSocket, landmarks only --> seg[Motion segmenter]
    seg --> pre[Canonical hand,<br/>normalise, features]
    pre --> onnx[ONNX int8<br/>encoder + language head]
    onnx --> vc[Vocabulary check<br/>bigram prior]
    vc --> llm[Sentence: Qwen2.5 1.5B<br/>via Ollama, checked]
    llm --> tts[Piper speech]
    stt[faster-whisper] --> t2g[Text to glosses] --> rev[Reference sign library]
    db[(SQLite: users,<br/>corrections, consent)]
  end
  vc --> ui
  llm --> ui
  tts --> ui
  rev --> ui
```

Video never leaves the browser (or the desktop demo process). The server sees landmarks,
typed text and short speech clips, all processed on the same machine and not stored, except
recordings made in the recorder with consent (landmarks only).

Training uses the same `data/preprocess.py` functions on cached landmarks:
`manifest.csv + .npz -> canonicalise -> augment -> normalise -> features -> model`.

| Folder | Holds |
|---|---|
| `data/` | landmark layout, preprocessing, augmentation, extraction, manifests, splits, recorder, dataset downloaders and importers |
| `models/` | encoders (rotary Transformer and baselines), heads (classification, CTC), training, fingerspelling, ONNX export, evaluation suite |
| `inference/` | segmenter, live pipeline, desktop demo, vocabulary check, sentences, speech in and out, reverse channel |
| `server/` | FastAPI app, auth, SQLite, account tool |
| `web/` | React + TypeScript + Tailwind app: interpreter, kiosk, recorder, admin, about |
| `configs/` | language, model, experiment and evaluation YAML |
| `scripts/` | setup, data pipelines, training, demo |

A new language needs `configs/lang/<code>.yaml`, landmark data, and an experiment config that
trains a head; the demo, server and web app list it automatically once it is exported to
`artifacts/`.
