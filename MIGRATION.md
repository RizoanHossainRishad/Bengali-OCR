# MIGRATION: one project split into Paddle_OCR (training) and Synthetic_data (generation)

Date: 2026-11-18. Paths are relative to `H:\paddleOCR\`. Nothing was deleted except two empty folders (`Paddle_OCR\PaddleOCR\.git`
and `Paddle_OCR\PaddleOCR` after their contents were moved). No git repository exists, so a snapshot of the old code is kept:
`Paddle_OCR\reports\migration\pre_migration_source_snapshot\` (old `source\core`, `utils`, `config`, `constants`, `services`, `CLAUDE.md`,
`.gitignore` as `gitignore.txt`) and `Paddle_OCR\reports\migration\README_ocr_training.pre_split.md`.

## 1. Moved (same content, new place)

| Old path | New path |
|---|---|
| `Paddle_OCR\PaddleOCR\` (PaddleOCR v3.7.0 checkout, untouched, `git status` clean) | `Paddle_OCR\source\core\PaddleOCR\` |
| `Paddle_OCR\source\models\official\PP-OCRv5_mobile_det_infer\` | `Paddle_OCR\pretrained\PP-OCRv5_mobile_det_infer\` |
| `Paddle_OCR\source\models\preview_check\` | `Paddle_OCR\reports\preview_check\` |
| `Paddle_OCR\source\models\label_qa\` | `Paddle_OCR\reports\label_qa\` |
| `Paddle_OCR\source\models\det_look_v5_line\`, `det_look_v5_word\` | `Paddle_OCR\reports\det_look_v5_line\`, `det_look_v5_word\` |
| `Paddle_OCR\source\models\raqm_check\` | `Paddle_OCR\reports\raqm_check\` |
| `Paddle_OCR\source\models\env_freeze\` | `Paddle_OCR\reports\env_freeze\` |
| `Paddle_OCR\source\models\migration_dryrun`, `migration_dryrun2` (left by `train.py --dry-run`) | `Paddle_OCR\reports\migration_dryruns\` |
| `Paddle_OCR\source\data\synthetic\_preview\` (the whole `synthetic\` folder) | `Synthetic_data\source\output\_preview\` |
| `Paddle_OCR\source\data\synthetic_preview_check\` | `Synthetic_data\source\output\synthetic_preview_check\` |
| `Paddle_OCR\source\data\corpus_preview_check\` | `Synthetic_data\source\data\corpus_preview_check\` |
| `Paddle_OCR\source\utils\synth_text.py` | `Synthetic_data\source\utils\synth_text.py` |
| `Paddle_OCR\source\utils\synth_render.py` | `Synthetic_data\source\utils\synth_render.py` |
| `Paddle_OCR\source\utils\fake_fonts.py` | `Synthetic_data\source\utils\fake_fonts.py` (edited, see 3) |
| `Paddle_OCR\source\core\gen_synthetic.py` | `Synthetic_data\source\core\gen_synthetic.py` (edited, see 3) |
| `Paddle_OCR\source\core\make_synthetic_data.ipynb` | `Synthetic_data\source\core\make_synthetic_data.ipynb` (edited, see 3) |
| `Paddle_OCR\source\core\selftest_synth.py` | `Synthetic_data\source\core\selftest_synth.py` (edited, see 3) |

To reverse a move by hand: move the new path back to the old path (create `Paddle_OCR\source\data\synthetic\` first for the preview folders).

## 2. Copied (the original stays)

| Original | Copy |
|---|---|
| `Paddle_OCR\source\utils\unicode_text.py` | `Synthetic_data\source\utils\unicode_text.py` (byte-identical, guarded by `selftest_shared`) |
| `Paddle_OCR\source\constants\shared_constants.py` (new, split out of `ocr_constants.py`) | `Synthetic_data\source\constants\shared_constants.py` (byte-identical) |
| `Paddle_OCR\source\core\selftest_shared.py` (new) | `Synthetic_data\source\core\selftest_shared.py` (byte-identical) |

## 3. Split or edited in place

| File | What changed |
|---|---|
| `Paddle_OCR\source\config\cfg_train.yml` | `synth:` section removed (now `Synthetic_data\source\config\cfg_synth.yml`, plus a `paths:` and a `rec:` copy block); added `paths.reports_root: reports`, `paths.pretrained_dir: pretrained`, `paths.paddleocr_dir: source/core/PaddleOCR`, and `labels.nukta_form: nfc` |
| `Paddle_OCR\source\constants\ocr_constants.py` | shared label/dictionary constants moved to `shared_constants.py` and re-exported; synthetic constants moved to `Synthetic_data\source\constants\ocr_constants.py`; added `MANIFEST_NAME`, `MANIFEST_SCHEMA` |
| `Paddle_OCR\source\utils\common.py` | added `DEFAULT_PADDLEOCR_DIR`, `reports_root()`, `pretrained_dir()`, `inference_dir()` |
| `Paddle_OCR\source\core\check_data.py` | reads `manifest.json` (normalization, dictionary hash, label checksums, geometry warning); reports go to `reports\data_check` |
| `Paddle_OCR\source\core\eval_pages.py`, `eval_det.py` | results go to `reports\eval_pages\<name>`, `reports\eval_det\<name>`; `--nukta` default is `labels.nukta_form` (was `synth.nukta_form`) |
| `Paddle_OCR\source\core\probe_batch_size.py` | logs go to `reports\probe_logs` |
| `Paddle_OCR\source\core\train.py` | PaddleOCR checkout falls back to `source\core\PaddleOCR`; `PADDLE_OCR_BASE_DIR` is `pretrained\` |
| `Paddle_OCR\source\core\viz_det.py`, `label_qa.py`, `services\infer_pipeline.py` | default model dirs are `source\models\<run>\inference`; docstring paths updated |
| `Paddle_OCR\source\core\export_model.sh`, `setup_check.sh` | export target `source\models\<run>\inference`; default PaddleOCR checkout; synthetic-input checks removed |
| `Paddle_OCR\source\core\selftest_eval.py`, `selftest_det.py` | no generator import: fixtures from `fixtures\`, helpers from `utils\testing.py`; work folders in `reports\selftest`; new manifest test; token round-trip test moved to `selftest_synth.py` |
| `Paddle_OCR\source\config\requirements-train.txt` | generator-only dependency comments removed |
| `Paddle_OCR\README_ocr_training.md` | split: generator sections moved to `Synthetic_data\README.md`; this file is the training manual |
| `Paddle_OCR\CLAUDE.md`, `.gitignore` | rewritten for the split; `.gitignore` gained `source/core/PaddleOCR/`, `pretrained/`, `reports/`, `source/models/*` |
| `Synthetic_data\...gen_synthetic.py` | `cfg_synth.yml` default, `label_prefix`, `manifest.json`, `GENERATOR_VERSION` |
| `Synthetic_data\...selftest_synth.py` | own `Checker`, tokens test, manifest/prefix test, export test; no `reading_order` import |
| `Synthetic_data\...fake_fonts.py` | `SELFTEST_ROOT` is `reports\selftest`; `make_master` has no trainer paths |
| `Synthetic_data\...make_synthetic_data.ipynb` | `cfg_synth.yml`, run folder in `source\output`, manifest cell, optional export cell (code cells run as a script; not run inside Jupyter) |

## 4. Output conventions that changed (same content, different default location)

| Old location | New location |
|---|---|
| `source\models\<stage or run>\` | unchanged: `source\models\<run>\` |
| `source\models\inference\<run>\` | `source\models\<run>\inference\` |
| `source\models\pretrained\`, `source\models\official\` | `pretrained\` |
| `source\models\data_check\`, `probe_logs\`, `eval_pages\`, `eval_det\` | `reports\data_check\`, `probe_logs\`, `eval_pages\`, `eval_det\` |
| `source\models\selftest\<name>\` | `reports\selftest\<name>\` |
| `source\data\synthetic\<run>\` (generator output) | generator: `Synthetic_data\source\output\<run>\`; trainer copy: `Paddle_OCR\source\data\synthetic\<run>\` |

## 5. New files

`Paddle_OCR`: `MIGRATION.md`, `source\constants\shared_constants.py`, `source\core\selftest_shared.py`, `source\utils\testing.py`,
`fixtures\` (`README.md`, `det_word_pages\`, `reading_order_pages\det_layout.jsonl`), `reports\migration\`, `reports\e2e\`, `reports\e2e_bad\`.
`Synthetic_data`: `CLAUDE.md`, `README.md`, `.gitignore`, `requirements-synth.txt`, `source\config\cfg_synth.yml`, `source\core\export_to_trainer.py`,
`source\core\selftest_shared.py`, `source\constants\*`, `source\utils\common.py`.

## 6. Test artifacts (created during the split, then deleted on request)

Deleted: `Synthetic_data\source\output\e2e_sample`, `nb_check`, `synthetic_preview_check`; `Paddle_OCR\source\data\synthetic\e2e_sample` (and the then-empty `synthetic\`); `reports\e2e`, `reports\e2e_bad`, `reports\migration_dryruns` (also listed in section 1); `Synthetic_data
eports\e2e`; all `__pycache__` folders. Section 1's `migration_dryrun*` row no longer exists on disk.

**Overwritten:** `Synthetic_data\source\output\_preview\rec.png` and `det.png` (previews carried over from the old machine) were
overwritten by the notebook test run, which draws its preview into `<output_root>\_preview`. The 11 `fonts_NN.png` sheets are untouched.
The two previews are regenerable with `gen_synthetic --preview`; the old content is not recoverable.

## 7. Not moved, not classified (decision needed)

| Path | Why |
|---|---|
| `Paddle_OCR\bangla-fonts\` | font collection with its own nested `.git`; not in the move list. `cfg_synth.yml` points at `..\Paddle_OCR\bangla-fonts` |
| `Paddle_OCR\source\constants\train.ipynb` | a Coqui TTS notebook (`pip install coqui-tts`), unrelated to OCR; stays in place |
| `Paddle_OCR\source\data\hf_cache\` | 340 MiB parquet cache of the HF page dataset (README says deletable after export); stays with the dataset copy |
| `Paddle_OCR\source\adapters\`, `source\pages\`, `.gitkeep` files | empty placeholders |
| `Paddle_OCR\requirements.txt` | empty file |
| `Paddle_OCR\.vscode\settings.json` | not created by the split |
| `Paddle_OCR\source\core\check_reading_order.py` | stays (see below); it imports only `reading_order` and `DEFAULT_PUNCT`, nothing from the generator; it reads a `det_layout.jsonl` that the generator writes, so it now defaults to the fixture `fixtures\reading_order_pages\det_layout.jsonl` |

## 8. Changes made after the split (2026-11-18, second pass)

- `Synthetic_data\source\data\fonts\`: 719 `.ttf`/`.otf` files COPIED from `Paddle_OCR\bangla-fonts\` (the original is untouched, `.git` not copied); `cfg_synth.yml` `synth.fonts_dir` is now `source/data/fonts`.
- `Synthetic_data\.venv\` created (pillow, fonttools, numpy, pyarrow, PyYAML, tqdm, colorama + the fribidi fix). `Synthetic_data\requirements.txt` added; `Paddle_OCR\requirements.txt` (was an empty file) now holds the pinned venv freeze.
- New: `selftest_labels.py` (identical in both projects), `Paddle_OCR\source\core\build_corpus.py`, `Synthetic_data\source\data\corpus\hf_train_lines.txt`, run `Synthetic_data\source\output\rec10k_v1\` and its copy `Paddle_OCR\source\data\synthetic\rec10k_v1\`, `Paddle_OCR\source\data\rec_dict.txt`.
- `cfg_train.yml`: `rec.train_labels` / `val_labels` now point at `source/data/synthetic/rec10k_v1/`.
- Per-run smoke folders in `source\models\`: `smoke_rec`, `smoke_ips`, `smoke_bs48`, `smoke_bs64`, `smoke_probe_rec`, `smoke_ps_dry`. A failed attempt was moved to `reports\smoke_rec_failed_paging_attempt`.
- Redundant, kept (not deleted): `Paddle_OCR\source\config\requirements-train.txt`, `Synthetic_data\requirements-synth.txt`.
