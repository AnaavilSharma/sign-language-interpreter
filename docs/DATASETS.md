# Datasets

All raw landmarks go to `cache/landmarks/<name>/` (git-ignored) with a `manifest.csv`:
`sample_id, path, language, gloss, signer_id, source, licence, n_frames`.
Split files (which signers are train / val / test) are committed in `data/splits/`.

| Dataset | Language | Use | Licence | Status |
|---|---|---|---|---|
| INCLUDE (Zenodo 4010759) | ISL | isolated, 263 signs | CC BY 4.0 (checked on Zenodo, 2026-12-11) | download script written, not downloaded |
| Team recordings | ISL | demo vocabulary, 40 signs | project-internal, per-signer consent in `consent.jsonl` | recorder written, no recordings yet |
| Google Kaggle ISLR | ASL | isolated, 250 signs | to check before Phase 2 | Phase 2 |
| WLASL | ASL | isolated | C-UDA (research use); to check | Phase 2 |
| ASL fingerspelling (Kaggle) | ASL | fingerspelling | to check | Phase 3 |
| Synthetic (`data/synthetic.py`) | none | tests and smoke runs only | generated | done |

## INCLUDE
- 46 zip files, 56.8 GB in total. List them: `uv run python -m data.download_include --list`
- Download (all, or some categories): `uv run python -m data.download_include --out datasets/INCLUDE --only Greetings,People`
- Extract landmarks:
  `uv run python -m data.extract --input datasets/INCLUDE --output cache/landmarks/include --language isl --source INCLUDE --licence "CC BY 4.0" --workers 4`
- **Signer IDs:** the folder layout (`Category/12. Gloss/MVI_1234.MOV`) has no signer ID.
  Before reporting a signer-independent number on INCLUDE, find the signer annotation (README on
  Zenodo, or the paper's authors) and pass it with `--signer-regex` or by editing the manifest.
  Until then `data/splits.py` will refuse the split (DECISIONS.md D12).

## Team recordings (ISL demo vocabulary)
- Vocabulary: `configs/lang/isl.yaml` (40 help-desk signs). Learn each from its ISLRTC dictionary
  entry. ISLRTC videos are used only as a reference to copy; they are not redistributed.
  Put reference clips you are allowed to use in `assets/reference/isl/<gloss>.mp4` (git-ignored).
- Target: at least 6 signers, at least 20 takes per sign each, varied lighting, backgrounds,
  distances, glasses, and at least one left-handed signer.
- Record: `uv run python -m data.record_cli --signer S01` (asks for consent, saves landmarks only).
- Then: `uv run python -m data.splits --manifest cache/landmarks/isl_team/manifest.csv --out data/splits/isl_team.json`
  and commit the split file.
- Deleting a signer's data: remove `cache/landmarks/isl_team/<signer>/` and their manifest rows.
