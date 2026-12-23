# Models

| Model | Licence | Use |
|---|---|---|
| MediaPipe Holistic Landmarker (`holistic_landmarker.task`, float16) | Apache 2.0 | landmarks, pinned by SHA-256 in `scripts/setup.sh` |
| Sign Language Interpreter encoder + heads (this repo) | this repo's licence | sign recognition |

## Encoder
Transformer, 4 layers, d_model 192, 4 heads, rotary positions, pre-LayerNorm, GELU FFN (x2),
masked mean pooling. Input: 64 frames x 449 features (73 points x/y, velocity, acceleration,
3 presence flags, 8 hand-to-face and hand-to-hand distances). About 1.3 M parameters.

## Trained models
ISL: `artifacts/isl_isolated`, 57 INCLUDE signs, the averaged probabilities of two Transformers, a
BiGRU and a CNN-GRU in one ONNX file (6.3 MB int8, 5.0 ms per window; D33). Each export writes `artifacts/<head>/card.json` with the data, the
signer-independent test accuracy (fp32 and int8 ONNX), the int8 drop and CPU latency.

One Transformer, measured on the synthetic smoke model (Apple M3, onnxruntime 1.32, 1 thread, batch 1,
64-frame window). Latency does not depend on the training data, accuracy does, so only
latency is meaningful here:

| | fp32 ONNX | int8 ONNX |
|---|---|---|
| Latency per window | 2.6 ms | 1.6 ms |
| File size | 5.2 MB | 1.5 MB |

Not yet measured: the same numbers on a 4-core mid-range x86 laptop (the target machine).
