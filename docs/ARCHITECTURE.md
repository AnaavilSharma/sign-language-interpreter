# Architecture (state at Phase 1)

```mermaid
flowchart LR
  cam[Webcam<br/>OpenCV] --> mp[MediaPipe Holistic<br/>543 x 3 per frame]
  mp --> sel[Select 73 points<br/>x, y]
  sel --> seg[Motion segmenter<br/>hysteresis]
  seg -- finished sign --> pre[Canonical hand<br/>normalise<br/>features]
  pre --> onnx[ONNX int8<br/>encoder + head]
  onnx --> smooth[Threshold +<br/>repeat suppression]
  smooth --> ui[Overlay: top 3,<br/>gloss history]
```

Training uses the same `data/preprocess.py` functions on cached landmarks:
`manifest.csv + .npz -> canonicalise -> augment -> normalise -> features -> model`.

| Folder | Holds |
|---|---|
| `data/` | layout, preprocessing, augmentation, extraction, manifest, splits, recorder, download scripts |
| `models/` | encoder and heads, training, ONNX export and quantisation |
| `inference/` | segmentation, smoothing, live pipeline, desktop demo |
| `configs/` | language, model and experiment YAML |

Later phases add `nlp/`, `backend/`, `frontend/` and `eval/` as listed in the project brief.
