# Datasets

All raw landmarks go to `cache/landmarks/<name>/` (git-ignored) with a `manifest.csv`:
`sample_id, path, language, gloss, signer_id, source, licence, n_frames`.
Split files (which signers are train / val / test) are committed in `data/splits/`.

| Dataset | Language | Use | Licence | Status |
|---|---|---|---|---|
| INCLUDE (Zenodo 4010759) | ISL | isolated, 263 signs | CC BY 4.0 (checked on Zenodo, 2026-12-11) | download script written, not downloaded |
| Team recordings | ISL | demo vocabulary, 40 signs | project-internal, per-signer consent in `consent.jsonl` | recorder written, no recordings yet |
| Google Kaggle ISLR (asl-signs) | ASL | isolated, 250 signs, 21 signers | competition data licence: read and record it from the competition's Data and Rules pages before publishing results | importer written (`data/import_kaggle_asl.py`), needs Kaggle login |
| WLASL | ASL | isolated, up to 2000 glosses, signer IDs | C-UDA, research use only | importer written (`data/import_wlasl.py`), videos downloaded by WLASL's own kit |
| Web videos (`data/import_url.py`) | any | top-up samples per gloss | per video, recorded in the manifest | tool written, nothing imported |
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

## Kaggle ASL (asl-signs)
One command after signing in to Kaggle and accepting the rules: `scripts/get_kaggle_asl.sh`.
The full set is one ~71 GB zip (estimated from the file list on 2026-12-11), too big for a
laptop's free disk next to everything else. So the script fetches the chosen signs' files one at
a time (`data/download_kaggle_asl_subset.py`, default the 50 signs with most clips, all 21
signers), keeps only the 73 landmark points the model uses, and deletes each parquet.
`SIGNS=250` fetches everything the same way; `SKIP_TRAIN=1` stops before training.
If you have the zip anyway, `data/import_kaggle_asl.py --input asl-signs.zip` reads it without unzipping.

## WLASL
Steps are in the docstring of `data/import_wlasl.py`. Many source videos are no longer online;
the importer reports how many are missing.

## Videos from the internet
`uv run python -m data.import_url --url <direct video link> --gloss hello --language isl --signer <id> --licence "<licence>" --source "<site>"`
(or `--file` for a video you already downloaded; `--start/--end` in seconds cut one sign out).
Only use videos whose licence allows training. The video is not kept, only its landmarks.
Train on them by pointing an experiment's manifest at `cache/landmarks/web/manifest.csv`, or
by appending their rows to another manifest.

## Long-form videos (news, lectures, dictionary reels)
`data/import_long_video.py` (D18). Extract once, then label:
- with a CSV of `start_s,end_s,gloss` → isolated-sign samples;
- with SRT/WebVTT subtitles → one sentence sample per subtitle (for Phase 4, keep a separate `--out`);
- with nothing → `<out>/<id>.segments.csv` of detected sign segments to fill in and re-run with `--labels`.
One long video usually has one signer: it adds glosses or takes, but counts as one signer in splits.
