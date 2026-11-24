# Paddle_OCR: PaddleOCR fine-tuning for Bengali + English (detection + recognition)

> This file is the training project's README (it keeps its old name `README_ocr_training.md`). The `README.md` of the old TTS project
> that used to sit in this folder is a different project and is not touched.

Wrapper scripts around PaddleOCR **v3.7.0** (`tools/train.py`, PP-OCRv5 mobile models). The PaddleOCR checkout is never modified.
This project **trains, evaluates and exports**. Synthetic training data is made by the sibling project `Synthetic_data` (its own
README); the two share no code at import time. The only things that cross the boundary are finished dataset folders (copied by
`Synthetic_data\source\core\export_to_trainer.py`, each with a `manifest.json` that `check_data.py` verifies), one corpus text file
(written by this project's `build_corpus.py` into `Synthetic_data\source\data\corpus\`), and three files that exist as identical
copies in both projects (`source\utils\unicode_text.py`, `source\constants\shared_constants.py`, `source\core\selftest_labels.py`),
guarded by `python -m source.core.selftest_shared`.

All commands are **Windows PowerShell**, run from the project root (`Paddle_OCR\`). Each is marked **verified: ran** (executed in
the 2026-11-18 session with these arguments; shell lines like `$env:...` and `.\.venv\...` were checked in PowerShell, long runs
were executed from Git Bash with identical arguments) or **unverified: not run**. Never treat an unverified line as working.

## Start here: who should read what

This manual serves two readers. Pick your path; both use the same facts. Wording labels used throughout: **ran** = executed on this machine, **read** = taken from the
PaddleOCR v3.7.0 source, **estimate** = extrapolated, not measured, **unverified** = not run.

| You are | You want | Read, in this order |
|---|---|---|
| **New AI engineer** (new to OCR or to PaddleOCR) | to understand the concepts, then run and change things safely | "Your first day" below -> **0 Concepts** (0.1-0.7) -> 1 Setup -> 2 Commands -> 5 Folders and file structure -> `cfg_train.yml` reference -> Data requirements -> "Things that will bite you" -> the run sheet |
| **Team lead / system planner** | status, architecture decisions, capacity and risk, what is blocked on whom | **"Summary for team leads"** below (one page), then 3 Smoke results, 4 Known problems, "Final split", "Status" |

### Summary for team leads and system planners

**What this is.** A fine-tuning and evaluation workbench for printed Bengali + English OCR on PaddleOCR v3.7.0 (PP-OCRv5 mobile detector and recognizer),
running on one Windows workstation (RTX 3060 Ti 8 GB, 15.9 GB RAM). Data generation lives in the sibling project `Synthetic_data`. Not a git repository (no version control yet).

**Where we are (2026-11-22).**

| Area | State | Evidence |
|---|---|---|
| Environment | working, pinned (`requirements.txt`, 93 packages), GPU training proven | ran: Paddle GPU check, smoke trainings, `preflight` |
| Data | 10,000 synthetic recognition lines (`rec10k_v1`) pass `check_data`; 1,051 real full-page transcripts (HF dataset) split into dev 55 / test 72 (locked) / train 924 | ran |
| Detector | official pretrained PP-OCRv5 det loads and finds boxes on dev pages (31 / 25 / 33 boxes on 3 pages); **no detector fine-tuning, and no box-level ground truth to score one** (the page dataset has page text only) | ran (pictures looked at); eval_det needs det labels that do not exist yet |
| Recognizer | smoke runs only (loss 192 -> 47 in 250 steps at batch 32); **no real training yet**, accuracy still 0.0 in the smoke runs | ran |
| Page-level evaluation | tools built and self-tested; **never run on real model output** | selftests ran; `infer_pipeline` and `eval_pages` on predictions are unverified |
| Quality gates | 4 self-tests here (68 + 58 + 59 + 8 checks) and 3 in `Synthetic_data` (62 + 59 + 8), a pre-flight check, a data check | ran, all pass |

**Architecture in five lines.**
1. Two projects with a strict boundary: `Synthetic_data` makes data, `Paddle_OCR` trains and evaluates. They import nothing from each other.
2. The contract between them is a dataset folder plus `manifest.json` (normalization form, geometry, dictionary hash, label checksums); `check_data` rejects a mismatch.
3. Three files are kept byte-identical in both projects (Unicode label rules); a test fails when they drift.
4. Pipeline: detector (DB) -> recognizer (SVTR_LCNet + CTC) -> our reading-order code -> page text. Detector and recognizer are trained separately.
5. Guard rails by policy: a locked test split never used for any decision, nothing is overwritten (exports, evaluations, runs), every command is marked verified or unverified.

**Capacity and cost (this machine).**

| Item | Value | Source |
|---|---|---|
| Training speed, recognition | 60 samples/s at batch 32, 80 at 48, 89 at 64 | ran (short smoke runs, GPU shared with the desktop) |
| GPU memory | about 3.1 GB at batch 32 (+ about 1.9 GB used by Windows), 4.3 GB at batch 64 | ran |
| First planned run (10,000 lines, 30 epochs, batch 32) | about 85 minutes of pure training | **estimate**: 300,000 samples / 60 per second; validation time not included |
| A 100,000-line run, 30 epochs | roughly 9-14 hours | **estimate**: 3,000,000 samples / 60-89 per second |
| Disk | C: 31 GB free, H: 55-58 GB free; a 100,000-crop synthetic set is about 1.7 GB | free space ran; set size **estimate** |
| RAM headroom | 15.9 GB total, often under 5 GB free; commit charge is 82-84 % when idle | ran (`preflight`); this is the main operational risk |

**Key decisions already taken (and why).**

| Decision | Reason |
|---|---|
| Fine-tune from the Devanagari recognizer weights | no Bengali model exists; Devanagari is also an abugida with a headline. Only the four output layers start random |
| Line-level recognition crops of at most about 30 code points | the recognizer pools to a fixed 40 CTC steps in training |
| One normalization form for all labels (`nfc`) | the same letter stored two ways is two different labels |
| Test books locked by hash; evaluation on dev only | prevents tuning on the test set. Caveat: test books are physics and ICT textbooks, so a score may not represent literary pages |
| `--no-deps` pinned install | a second OpenCV package would otherwise overwrite `cv2` |

**Risk register.**

| Risk | Evidence | Impact | Mitigation / status |
|---|---|---|---|
| No real recognition validation data | the only validation file is synthetic | cannot pick or trust a checkpoint by accuracy | open: needs real labelled lines (dev pages hold page text only, so lines would have to be matched to detected boxes by tool or by hand) |
| Low English share in the corpus | 18 English and 284 mixed lines of 19,716 | English in synthetic crops repeats from a small vocabulary | open: needs English / mixed text |
| Long lines unproven | trained on <= 30 code points; inference length follows image width by the source, never measured | real lines of 48-72 code points may be cut or garbled | to be measured in the first evaluation |
| Memory headroom | commit 82-84 % idle; a past crash left an orphan process and failed the next run | a training run can fail or hang | `preflight` blocks above 85 %; close programs or enlarge the pagefile |
| Batch probe unreliable | failed once at batch 48 and once at 64; manual runs worked | batch choice by hand | documented; not investigated further by decision |
| cuDNN 9.5 installed vs 9.9 expected | warning in every run | unknown | open, no failure traced to it |
| Synthetic-only training | no real crops yet | synthetic-to-real gap | plan: mix real data with `train_ratios` once it exists |
| No version control, no CI | not a git repository; tests are run by hand | accidental loss, no review trail | decision needed |
| Dataset licence | the HF page dataset lists none; owner accepted use for a personal project | no redistribution | accepted, recorded under "Final split" |

**Decisions needed from the team lead.**

1. **Learning rate** for batch 32: decided and set in the config on 2026-11-25: `rec.lr: 0.0001`, `rec.warmup_epochs: 2` (judgement from PaddleOCR's own "scale in proportion" rule; not tested, so watch the first loss curve).
2. **Real validation data** for the recognizer: who labels it, and how many lines (the data section suggests at least 300).
3. **English / mixed text** for the synthetic corpus, with its licence checked.
4. **Hardware or process**: accept the memory limits (close programs, larger pagefile) or add RAM.
5. **Success criteria**: no accuracy target has been set. Candidates already measurable: page CER on dev in four variants, recognition accuracy on real validation lines, detector hmean (needs box labels).
6. **Repository**: put both projects under version control?

**Proposed roadmap (a proposal, not a commitment; dates are not estimated).**

| Step | Content | Blocked by |
|---|---|---|
| 1 | first recognition training on `rec10k_v1` (run sheet at the end), export, inference and page evaluation on 5 dev pages | decisions 1 and 4 |
| 2 | real recognition validation set | decision 2 |
| 3 | scale synthetic data to 100,000+ lines (`Synthetic_data` README, section 2.1) | decision 3 |
| 4 | retrain with real + synthetic mix, evaluate on dev, report | steps 2-3 |
| 5 | detector: judge the pretrained model on real pages; fine-tune only if it falls short (needs box labels) | a decision on annotation effort |

**Where things are.** One config file to edit: `source/config/cfg_train.yml` (key reference below). Commands in section 2, a copy-paste run sheet at the end, folder
map in section 5, problems in section 4, history of moved files in `MIGRATION.md`, rules for the AI coding assistant in `CLAUDE.md`.

### Your first day (new engineer checklist)

Each step is read-only or self-cleaning. Run them from `Paddle_OCR\` in PowerShell with `$env:PYTHONUTF8 = "1"`.

| # | Do | Why | Verified |
|---|---|---|---|
| 1 | Read part 0 (concepts) and the glossary 0.7 | the vocabulary used everywhere else | - |
| 2 | `.\.venv\Scripts\python.exe -m source.core.selftest_labels` | see the exact label rules as a table of examples | ran |
| 3 | `.\.venv\Scripts\python.exe -m source.core.selftest_eval` and `selftest_det` | the whole evaluation stack passes before you touch anything | ran |
| 4 | `.\.venv\Scripts\python.exe -m source.core.preflight` | learn what the machine can and cannot do | ran |
| 5 | Open `source\data\synthetic\rec10k_v1\rec_train.txt` and a few images next to it | see what a training sample really is | - |
| 6 | `.\.venv\Scripts\python.exe -m source.core.train --stage rec --dry-run` then read `source\models\rec\rendered_config.yml` | see the final config PaddleOCR receives (it writes only that file) | ran |
| 7 | Read `cfg_train.yml` next to its reference table | know every knob before changing one | - |
| 8 | Read "Things that will bite you" and "Known problems" | the mistakes others already made | - |

Beginner rules that are enforced by tools: never edit the PaddleOCR checkout; never view or tune on the locked test split; outputs are never overwritten, so a
re-run needs a new name; Bengali output needs `PYTHONUTF8=1`.

## 0. Concepts and architecture, from zero (engineer track: read this first)

How to read this manual: part 0 explains what OCR is and how PaddleOCR is built, so the rest makes sense. Then 1 (install), 2 (every command), 3-4
(measured results, known problems), 5 (what every folder and script is for), the configuration reference, data formats, evaluation, and last the
run sheet for the first training. Wording labels: **read** = taken from the PaddleOCR v3.7.0 source or its configs in `source\core\PaddleOCR\`;
**ran** = executed on this machine; **general knowledge** = how the method is described in the literature, not checked here.

### 0.1 What the system does, in one picture

```text
 page image
     |
     v
 [1 DETECTOR]  finds where text is           -> polygons (4 corner points per text line)          model: DB      (PP-OCRv5 mobile det)
     |
     v   cut out every polygon, straighten it, resize to height 48
 [2 RECOGNIZER] reads one crop at a time      -> text + confidence for each crop                   model: SVTR_LCNet (PP-OCRv5 mobile rec)
     |
     v
 [3 READING ORDER] (our code, source/utils/reading_order.py)  group boxes into lines, sort, join    -> page text
```

Two separate neural networks do the learning (1 and 2); step 3 is ordinary code. They are trained separately, on different data:

| | Detector | Recognizer |
|---|---|---|
| Input | a whole page image | one cropped text line (height 48, width up to 320 in training) |
| Output | text polygons | a character string |
| Training label file | `<image><TAB>[{"transcription": ..., "points": [[x,y] x4]}, ...]` | `<image><TAB><text>` |
| Judged by | precision / recall / hmean of boxes (`eval_det.py`) | accuracy and edit distance on crops; CER/WER on whole pages (`eval_pages.py`) |
| Typical fault | missed or merged lines | wrong letters, cut-off long lines |

An error you see on a page can come from any of the three steps; the run sheet ("What to look at after the run") shows how to tell them apart.

### 0.2 Why Bengali needs care

Bengali is an abugida: a consonant carries an inherent vowel, vowel signs attach before, after, above or below it, and a **hasanta** (U+09CD)
joins consonants into a **conjunct** (for example ক + ্ + ষ = ক্ষ). One glyph on the page can be several Unicode **code points**.

- **Labels count code points, not glyphs.** The recognizer's output length limit (below) is in code points, so a short-looking word with
  conjuncts can be long. `source/utils/unicode_text.py` does the counting.
- **Normalization.** The same visible letter can be stored in two ways. ড় ঢ় য় are either one code point (U+09DC, U+09DD, U+09DF, "precomposed")
  or a base letter plus the nukta U+09BC ("NFC" form). Training labels, synthetic labels and the dictionary must all use ONE form; `labels.nukta_form`
  in `cfg_train.yml` chooses it (default `nfc`) and `normalize_label` applies it. The zero-width joiner / non-joiner and the hasanta are never removed.
- **The headline (matra)** joins the letters of a word, so crops of single letters look unlike letters inside words, and word boundaries are less
  visible than in Latin text. This is one reason a Latin-trained model does not transfer directly, and why the Devanagari weights (another abugida with a
  headline) are used as the starting point (`rec.pretrained`; no official Bengali model exists).
- **Shaping.** Drawing Bengali text correctly needs a shaping engine (Pillow with raqm + FriBiDi, see section 1.4); without it the synthetic images
  show wrong conjuncts.

### 0.3 The detector: DB (Differentiable Binarization)

**read** `configs/det/PP-OCRv5/PP-OCRv5_mobile_det.yml`. Architecture: backbone **PPLCNetV3** (scale 0.75, a lightweight CNN that turns the image into
feature maps at several scales) -> neck **RSEFPN** (merges the scales, 96 channels) -> head **DBHead** (k = 50). The head predicts, for every pixel,
a *probability map* (is this text?), a *threshold map* and an *approximate binary map* built from the two; training learns all three, inference uses
the probability map.

```text
 image -> PPLCNetV3 -> RSEFPN -> DBHead -> probability map -> threshold (0.3) -> blobs -> boxes with score >= 0.6 -> unclip (x1.5) -> polygons
```

- **Training targets are made from your polygons**: each polygon is shrunk (`shrink_ratio` 0.4) into a "shrink map" and a border map is built around
  it (`MakeShrinkMap`, `MakeBorderMap`). A polygon whose short side is under 8 px (`min_text_size: 8`) or whose text is `###` is ignored. This is why
  the synthetic generator writes tiny boxes (a lone danda) as `###`.
- **Loss** `DBLoss` (**read**, `ppocr/losses/det_db_loss.py`): total = 5 x (balanced loss on the probability/shrink map; the config selects Dice as its
  main type, with hard-negative mining ratio 3) + 10 x (L1 loss on the threshold map) + 1 x (Dice loss on the binary map).
- **Inference settings** (also in the exported model's `inference.yml`): `thresh 0.3`, `box_thresh 0.6`, `unclip_ratio 1.5`, `max_candidates 1000`; the
  image is resized so the long side is 960 (`DetResizeForTest`, **read** from `pretrained\PP-OCRv5_mobile_det_infer\inference.yml`). `infer_pipeline.py`
  exposes `--det-thresh`, `--det-box-thresh`, `--unclip-ratio`, `--limit-side-len`.
- **Augmentation at training time** (in the template): flip, rotation +-10 degrees, random resize 0.5x-3x, random crop 640x640, CopyPaste.

A *line* detector draws one box per text line, not per word; `viz_det --level word` returns the same boxes (verified, see CLAUDE.md).

### 0.4 The recognizer: SVTR_LCNet with CTC (and NRTR as a training helper)

**read** `configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec.yml` and the Devanagari variant (same architecture, different dictionary).

```text
 crop 3x48x320 -> PPLCNetV3 backbone (scale 0.95) -> feature map -> pool to a sequence of time steps
                                                                         |
                          +----------------------------------------------+----------------------------------+
                          v                                                                                  v
        CTCHead: SVTR neck (2 blocks, dim 120) + linear layer                                  NRTRHead: small transformer decoder (dim 384)
        -> one character probability per time step                                             -> predicts the text one character at a time
                          |                                                                                  |
                    CTC loss  +----------------------- MultiLoss = CTCLoss + NRTRLoss ------------------------+  NRTR loss
```

- **PPLCNetV3** is the CNN that looks at the pixels. **SVTR** ("Scene Text Recognition with a Single Visual model", *general knowledge*) replaces
  the usual CNN + recurrent layers by transformer-style blocks that mix information locally (small windows; here convolution kernel [1, 3]) and
  globally (attention over the whole line). In `SVTR_LCNet` the SVTR blocks sit in the head as the "neck" (`name: svtr`, `depth: 2`, `dims: 120`,
  `use_guide: True`), on top of the light CNN: a transformer-quality reader at mobile size.
- **CTC** (Connectionist Temporal Classification, *general knowledge*): the model outputs one distribution over `dictionary + blank` per time step. To read
  the text, repeated neighbours are merged and blanks removed (`CTCLabelDecode`, greedy). So "ক ক" needs a blank between the two letters, and a label needs at
  least **`length + number of adjacent repeated characters` time steps**.
- **Why labels are limited to about 30 code points (read).** In training the backbone ends with `adaptive_avg_pool2d(x, [1, 40])`
  (`ppocr/modeling/backbones/rec_lcnetv3.py`): whatever the image width, the sequence has exactly **40 steps**. A label needing more than 40 steps cannot
  be aligned, and PaddleOCR drops such lines silently. `max_text_length: 40` and the rule "keep labels at about 30 code points or fewer" come from this.
  `check_data.py` counts the lines that break it.
- **At inference the sequence length follows the image width (read).** In evaluation mode the same layer is `avg_pool2d(x, [3, 2])`, so a wider
  crop gives more time steps, and `MultiHead.forward` returns only the CTC output (`if not self.training: return ctc_out`). The NRTR head exists only to help
  training. Whether a model trained on crops of at most 30 code points reads a 60-code-point line well has to be **measured** (section "What to look at
  after the run"); the architecture allows it, nothing here proves it.
- **Crop size and squeezing (read, `ppocr/data/imaug/rec_img_aug.py`, `resize_norm_img`).** A crop is resized to height 48; if the resulting width would
  exceed 320 it is squashed horizontally to 320. A crop wider than 320/48 = 6.7 times its height therefore loses horizontal detail. About 18% of the
  synthetic crops are wider than that (section 3).
- **Metrics in the log:** `acc` = share of crops read exactly right; `norm_edit_dis` = 1 - (edit distance / length), 1.0 is perfect.

### 0.5 How training works here

| Idea | In this project |
|---|---|
| **Fine-tuning** | start from official weights (`rec.pretrained`) instead of random numbers; layers whose shape does not fit (the output layers, because the dictionary differs) start random. The log says "shape ... not matched" for exactly four layers (section 3) |
| **Epoch / step / batch** | one epoch = every training line once; one step = one batch; steps per epoch = lines / batch size (10,000 lines at batch 32 is roughly 300-400 steps, more because multi-scale batches are smaller) |
| **Multi-scale batches** | `MultiScaleSampler` builds batches at heights 32, 48 and 64; `batch_size` is the batch at height 32, taller crops get proportionally fewer (batch 32 gives 32 / 21 / 16) so memory stays constant |
| **Optimizer and schedule** | Adam (beta 0.9 / 0.999), L2 weight decay 3e-5, learning rate `lr` with **linear warmup** for `warmup_epochs` then **cosine decay** towards 0 over `epochs` (**read**, `ppocr/optimizer/learning_rate.py`; warmup is counted in steps) |
| **Learning rate and batch size** | the official value 0.0005 belongs to an official per-card batch of 128; PaddleOCR's FAQ says to scale the learning rate in proportion when the batch changes. The value chosen for batch 32 is `rec.lr: 0.0001` with `warmup_epochs: 2` (an untested judgement, not a tuned result) |
| **Mixed precision (AMP O2)** | most maths in float16 to save memory and time, with a loss scale that protects small gradients (`amp:` in `cfg_train.yml`). If the loss turns `nan`, set `rec.use_amp: false` |
| **Augmentation** | `RecAug` (blur, noise, crop/warp, colour) and `RecConAug` (with probability 0.5 joins up to 2 extra samples to the line, so the model also sees longer text than one crop holds) at training time, on top of the noise the generator already added |
| **Evaluation** | every `eval_every_steps` the model reads `rec.val_labels` and prints `acc`; `best_accuracy` is saved when it improves, `latest` every epoch, a snapshot every `save_epoch_step` epochs |
| **Validation caveat** | the only recognition validation file right now is synthetic; it measures how well the model learned the generator, not real pages. Real validation lines are still missing |

### 0.6 Where each piece of this repository fits

```text
 Synthetic_data (sibling project)                         Paddle_OCR (this project)
 fonts + corpus + backgrounds                             check_data -> train -> export_model -> infer_pipeline -> eval_pages / eval_det
        |                                                       ^           |            |               |               |
   gen_synthetic -> run folder (images, labels, manifest) --export_to_trainer--> source/data/synthetic/<run>   source/models/<run>/
        |                                                                                   (checkpoints, train.log, inference/)
   check.py (format check)                    real data: HF pages -> export_hf_pages -> label_qa -> split_final.json (dev/test/train)
```

The locked test split of the page dataset is never viewed, drawn, run through a model or tuned on; evaluation uses the dev rows.

### 0.7 Glossary

| Term | Meaning |
|---|---|
| code point / glyph | one Unicode number / one drawn shape (a conjunct is one glyph, several code points) |
| hasanta, matra, nukta | the Bengali joining mark U+09CD, the headline over letters, the dot mark U+09BC (ড় ঢ় য়) |
| NFC / precomposed | the two ways of storing ড় ঢ় য় (section 0.2) |
| detector, recognizer | the two networks (section 0.1); DB and SVTR_LCNet are their algorithms |
| polygon / box | 4 corner points around a text line; `###` as its text means "ignore this region" |
| CTC, blank, time step | the output scheme of the recognizer (section 0.4) |
| NRTR | an auxiliary transformer head used only while training |
| checkpoint | saved training state (`latest`, `best_accuracy`, `iter_epoch_N`): weights `.pdparams`, optimizer `.pdopt`, counters `.states` |
| inference model | the exported, smaller form of a checkpoint that `infer_pipeline` loads (`inference.json/.pdiparams/.yml`) |
| epoch / step / batch | one pass over the data / one weight update / the samples used in one step |
| AMP | automatic mixed precision (float16 maths with loss scaling) |
| CER / WER | character / word error rate: edit distance divided by the reference length |
| acc, norm_edit_dis | recognition-metric names in the training log (section 0.4) |
| hmean | harmonic mean of precision and recall, the detector's headline metric |
| manifest | `manifest.json` written by the generator: how a synthetic run was made, plus checksums |
| dev / test / train | page-dataset splits; test is locked and never used for any decision |
| smoke run | a tiny training run (`--smoke`) that only proves the pipeline works |

## 1. Set up from an empty machine

Needs: Windows 10/11 x64, Python 3.12 (3.12.3 was used), Git, an NVIDIA GPU with a recent driver (RTX 3060 Ti 8 GB, driver with CUDA
13.5 support was used), internet.

```powershell
# 1.1 venv                                                                                          verified: ran
python -m venv .venv
# 1.2 pinned packages. --no-deps is required (see requirements.txt header): every transitive package is pinned, and without
#     it albumentations pulls in opencv-python-headless, a second cv2 package that overwrites opencv-contrib-python.
#     The extra index is where the CUDA 12.6 build of paddlepaddle-gpu 3.2.0 lives.
#     partially verified: `pip install --dry-run` (nothing to install) and `pip check` ran; the venv itself was built earlier with
#     `pip install paddlepaddle-gpu==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/` and `pip install paddleocr==3.7.0`,
#     so a full install from this file on a blank machine is unverified
.\.venv\Scripts\python.exe -m pip install --no-deps --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cu126/ -r requirements.txt
# 1.3 PaddleOCR v3.7.0 checkout (commit b03f46425e8ff4442b268ce449e3eef758146cd4), git-ignored, never edited   verified: ran (same URL and tag)
git clone --depth 1 --branch v3.7.0 https://github.com/PaddlePaddle/PaddleOCR.git source/core/PaddleOCR
# 1.4 environment variables. setx changes your USER environment and applies to NEW shells only: unverified: not run
setx PYTHONUTF8 1
setx PADDLEOCR_DIR "H:\paddleOCR\Paddle_OCR\source\core\PaddleOCR"
#     same settings for the current shell:                                                             verified: ran
$env:PYTHONUTF8 = "1"
$env:PADDLEOCR_DIR = "$PWD\source\core\PaddleOCR"
```

`PADDLEOCR_DIR` is optional: `train.py`, `export_model.sh` and `setup_check.sh` default to `source\core\PaddleOCR`
(lookup order: `--paddleocr-dir`, `PADDLEOCR_DIR`, `paths.paddleocr_dir` in `cfg_train.yml`, that default).

**What `pip freeze` cannot record (all in the steps above):** the CUDA index URL of `paddlepaddle-gpu`; the `--no-deps` install and why
(`albumentations==2.0.8` and `albucore==0.0.24` want `opencv-python-headless`; `pip check` therefore always reports them as
missing it, which is expected); the PaddleOCR v3.7.0 git checkout; `PYTHONUTF8`. The **fribidi DLL fix** is only needed for the
generator (`Synthetic_data\README.md`); the training project does not need it. `source\config\requirements-train.txt` is the old,
unpinned list and is redundant now (kept, not deleted).

```powershell
# 1.5 environment report (installs nothing). setup_check.sh is a bash script: use Git's bash, not the WSL bash.exe of Windows.   verified: ran
$gitBash = ((Get-Command git).Source -replace '\\cmd\\git\.exe$', '') + "\bin\bash.exe"
$env:PYTHON = "$PWD\.venv\Scripts\python.exe"
& $gitBash source/core/setup_check.sh
# 1.6 selftests                                                                                      verified: ran
.\.venv\Scripts\python.exe -m source.core.selftest_eval        # 68 checks
.\.venv\Scripts\python.exe -m source.core.selftest_det         # 58 checks, no PaddlePaddle needed
.\.venv\Scripts\python.exe -m source.core.selftest_labels      # 59 checks, exact label rules
.\.venv\Scripts\python.exe -m source.core.selftest_shared      # 8 checks, needs the sibling Synthetic_data folder
```

## 2. Every command, in order

```powershell
# --- 2.0 pre-flight before any long run: RAM, commit charge, disk, leftover python.exe, GPU, env vars, rec10k_v1 + check_data. Read-only; exits 1 on a problem.
.\.venv\Scripts\python.exe -m source.core.preflight                              # verified: ran (PowerShell)

# --- 2.1 corpus for the generator (the only thing sent to Synthetic_data). TRAIN rows only; dev, test and suspicious rows are excluded.
#         Needs reports\label_qa\run3\label_qa.tsv (step 2.9). Never overwrites.                    verified: ran (Git Bash, identical arguments)
.\.venv\Scripts\python.exe -m source.core.build_corpus --gt source/data/hf_pages/gt.jsonl --split-file source/data/hf_pages/split_final.json --qa reports/label_qa/run3/label_qa.tsv --out ../Synthetic_data/source/data/corpus/hf_train_lines.txt

# --- 2.2 data: generate and export in Synthetic_data (its README, steps 5.5 and 5.7), then list the copied label files in cfg_train.yml
#         (currently rec.train_labels / val_labels point at source/data/synthetic/rec10k_v1/).

# --- 2.3 validate labels, build rec_dict.txt, verify manifest.json; read the report first
.\.venv\Scripts\python.exe -m source.core.check_data --stage rec --build-dict   # verified: ran (Git Bash). The same command without --build-dict: verified: ran (PowerShell)
.\.venv\Scripts\python.exe -m source.core.check_data --stage det                # unverified: not run (no detection labels exist yet)

# --- 2.4 batch size. Each candidate is one short smoke training run.
.\.venv\Scripts\python.exe -m source.core.probe_batch_size --stage rec          # verified: ran; see "Known problems": 16 and 32 OK; 48 and 64 each failed once inside the probe
# the candidates the probe could not finish were run by hand and worked:       verified: ran
.\.venv\Scripts\python.exe -m source.core.train --stage rec --smoke --batch-size 64 --smoke-samples 1000 --run-name bs64

# --- 2.5 smoke test: 128 samples, 3 epochs, batch 8, evaluation every 10 iterations -> source\models\smoke_rec\
.\.venv\Scripts\python.exe -m source.core.train --stage rec --smoke             # verified: ran (Git Bash); the PowerShell form with --dry-run: verified: ran

# --- 2.6 full recognition training -> source\models\rec\ (refuses to start if the folder already holds checkpoints)
.\.venv\Scripts\python.exe -m source.core.train --stage rec                     # unverified: not run

# --- 2.7 detection training (only if the pretrained detector is not good enough; needs det_train.txt / det_val.txt)
.\.venv\Scripts\python.exe -m source.core.train --stage det                     # unverified: not run

# --- 2.8 continue an interrupted run from source\models\rec\latest
.\.venv\Scripts\python.exe -m source.core.train --stage rec --resume            # unverified: not run

# --- 2.9 label QA of the HF page dataset (detector box count vs transcript size; test rows are counted only) -> reports\label_qa\run3\
.\.venv\Scripts\python.exe -m source.core.label_qa --gt source/data/hf_pages/gt.jsonl --split-file source/data/hf_pages/split_final.json --det-model-dir pretrained/PP-OCRv5_mobile_det_infer --output reports/label_qa/run3   # verified: ran (Git Bash); ~2.5 min

# --- 2.10 look at the pretrained detector on DEV pages only (never test) -> reports\det_look_dev2_ps\
.\.venv\Scripts\python.exe -m source.core.viz_det --gt source/data/hf_pages/gt.jsonl --split-file source/data/hf_pages/split_final.json --only dev --max-images 2 --level line --det-model-dir pretrained/PP-OCRv5_mobile_det_infer --output reports/det_look_dev2_ps   # verified: ran (PowerShell)

# --- 2.11 export a trained checkpoint to an inference model -> source\models\rec\inference\ (bash script: use Git's bash)
$gitBash = ((Get-Command git).Source -replace '\\cmd\\git\.exe$', '') + "\bin\bash.exe"
$env:PYTHON = "$PWD\.venv\Scripts\python.exe"
& $gitBash ./source/core/export_model.sh rec best
#     usage text and the "rendered_config.yml not found" error for a missing run: verified: ran (PowerShell). The export itself: unverified: not run (no real checkpoint)

# --- 2.12 batch inference with the exported models (also needs source\models\det\inference or --det-model-dir)
.\.venv\Scripts\python.exe -m source.services.infer_pipeline --input TEST_IMAGES --output RESULTS --visualize --font BENGALI.ttf   # unverified: not run

# --- 2.13 page-level evaluation against full-page text (details in "Page evaluation"). Use dev rows; never evaluate or audit the locked test split.
.\.venv\Scripts\python.exe -m source.core.eval_pages --pred RESULTS --gt GT.jsonl --name run1    # unverified: not run -> reports\eval_pages\run1
```

A real training run refuses to start if its output folder already holds checkpoints; use `--resume` or `--run-name`.
`check_data.py` reads the `manifest.json` next to every exported synthetic run and fails when the run's normalization form
differs from `labels.nukta_form`, when the run recorded a dictionary hash that differs from `rec_dict.txt`, or when a label file
was edited after generation (recognition geometry differences are warnings).

PowerShell 5.1 note: do not append `2>&1` to these commands inside a script with `$ErrorActionPreference = 'Stop'`; PowerShell turns
any stderr line (pip notices, Paddle warnings) into an error.

## 3. Training smoke results on this machine (2026-11-18, estimates labelled)

Recognition, pretrained `devanagari_PP-OCRv5_mobile_rec` (the CTC/NRTR output layers do not load: dictionary size differs, expected),
10,000 synthetic training lines, RTX 3060 Ti 8 GB (about 1.7 GB of it used by Windows), AMP O2:

| Run | Batch | Steps | Loss first -> last | Mean samples/s | VRAM reserved |
|---|---|---|---|---|---|
| `smoke_rec` (128 samples, 3 epochs) | 8 | 60 | 192.3 -> 154.6 | 20.7 | 870 MB |
| `smoke_ips` (2,000 samples, 3 epochs) | 32 | 250 | 191.9 -> 47.5 | 60.2 | 3,123 MB |
| `smoke_bs48` (1,000 samples) | 48 | 8 logs | 191.3 -> 105.7 | 80.0 | 3,316 MB |
| `smoke_bs64` (1,000 samples) | 64 | 6 logs | 191.4 -> 134.7 | 88.9 | 4,301 MB |

Accuracy stays 0.0 in these runs (a few hundred steps on a tiny validation set; predictions are still empty), so they show that Paddle
trains on the GPU and the loss falls, not how good the model will be. **Estimated** time for one epoch, from 60-89 samples/s (training
only, no validation, short runs, GPU shared with the desktop): 30,000 lines about 6-8 minutes, 100,000 lines about 19-28 minutes.
The `smoke_*` run folders listed above were deleted afterwards (2026-11-18, 3.0 GB), and their stdout copies (`reports\smoke_*_stdout.txt`) were deleted on 2026-11-25.
Pretrained layers (read from the smoke run's log before it was deleted): everything loaded except four, which stay at random initialization because the
dictionary size differs: `head.ctc_head.fc.weight` [120,206] vs [120,570], `head.ctc_head.fc.bias` [206] vs [570],
`head.gtc_head.embedding.embedding.weight` [210,384] vs [574,384], `head.gtc_head.tgt_word_prj.weight` [384,210] vs [384,574]. Log line: "load pretrain successful".

## 4. Known problems (not fixed)

- **Leftover processes after a crash.** A failed probe once left a hung training process tree that held 5.7 GB of GPU memory and 6.7 GB of commit
  and made the next run fail with `WinError 1455 (paging file too small)`; it was killed by hand. This machine has 15.9 GB RAM and often
  less than 4 GB free. If a run fails with `WinError 1455` or `ArrayMemoryError`, look for leftover `python.exe` processes
  (`source\core\preflight.py` lists them) and lower `rec.num_workers`.
- **`probe_batch_size` is unreliable at batch 48 and above. Do not trust its verdict there; do not investigate it further for now.**
  Measured values (rec, 3 epochs, 1,000-sample smoke subset, AMP O2, read from `reports/probe_logs/` and `reports/probe_logs_run1/`):

  | Batch | Result in the probe | Peak VRAM (probe) | Result when started by hand |
  |---|---|---|---|
  | 16 | OK (both probe runs) | 2,165 MiB | not run by hand |
  | 32 | OK (both probe runs) | 2,802 MiB | OK (250 steps, 3,123 MB reserved, 60 samples/s) |
  | 48 | probe run 1: `ArrayMemoryError` (5.62 MiB) then `CUDA error(1), invalid argument`, stopped after 3 steps; probe run 2: finished with exit code 0 | 3,754 MiB (run 1) | OK (3,316 MB reserved, 80 samples/s) |
  | 64 | probe run 2: exit code `3221225477` (0xC0000005) after 8 logged steps | 4,419 MB reserved (log) | OK (4,301 MB reserved, 89 samples/s) |

  So the probe failed with a crash at 48 in one run and at 64 in the other, while manual runs at both sizes worked. An earlier version of
  this note said "48 crashed twice"; the logs on disk show one crash at 48 and one at 64. (`reports/probe_logs/` was overwritten by the
  second probe run; `probe_logs_run1/` is the first run's copy.) Use the probe for 16 and 32 only; pick larger batches by hand.
- **cuDNN mismatch warning in every Paddle run:** "The installed Paddle is compiled with CUDNN 9.9, but CUDNN version in your machine is
  9.5". The pip package `nvidia-cudnn-cu12` 9.5.1.17 is what `paddlepaddle-gpu==3.2.0` installed. Training ran in spite of it; whether it
  causes the sporadic probe crash is unknown.
- 18% of the synthetic crops are wider than the 320 px input at height 48 and are squeezed horizontally (`synth.rec.max_squeeze` 1.25).

## 5. Folders

| Folder | What lives there |
|---|---|
| `source/config/` | `cfg_train.yml` (**the one file you edit**), `cfg_det.yml` / `cfg_rec.yml` (templates), `requirements-train.txt` |
| `source/core/` | command-line tools, see "File structure" below; plus the `PaddleOCR/` checkout |
| `source/utils/` | `render_config`, `common`, `unicode_text` (shared copy), `ocr_schema`, `ocr_viz`, `reading_order`, `text_metrics`, `det_labels`, `testing` |
| `source/constants/` | `ocr_constants.py` (training limits), `shared_constants.py` (shared copy), `train.ipynb` (not ours: a TTS notebook, see MIGRATION.md) |
| `source/services/` | `infer_pipeline.py` (batch inference) |
| `source/data/` | the dataset copy: `hf_pages/` (page dataset, split files), `hf_cache/`, `synthetic/<run>/` (runs copied in by `export_to_trainer.py`), your real labels (`rec_train.txt`, ...), generated `rec_dict.txt` |
| `source/models/` | **only per-run folders** `<run>/`: checkpoints, logs, `rendered_config.yml`, and that run's exported model in `<run>/inference/` |
| `pretrained/` | official pretrained weights and official inference models (e.g. `PP-OCRv5_mobile_det_infer/`) |
| `reports/` | everything else produced: `data_check/`, `eval_pages/`, `eval_det/`, `probe_logs/`, `label_qa/`, detector pictures, environment freezes, self-test work folders |
| `fixtures/` | small pre-generated synthetic pages used by the self-tests (see `fixtures/README.md`) |
| `MIGRATION.md` | old path -> new path for every file that moved when the project was split |

### File structure (what every script is for)

```text
Paddle_OCR/
  README_ocr_training.md   this manual            CLAUDE.md  rules for the coding assistant      MIGRATION.md  old -> new paths
  requirements.txt         pinned venv (pip freeze, 93 packages; install with --no-deps, section 1)
  source/config/
    cfg_train.yml          THE file you edit (batch, epochs, lr, eval interval, labels, paths)
    cfg_rec.yml, cfg_det.yml   structural templates from the official PP-OCRv5 configs      requirements-train.txt  old unpinned list (redundant)
  source/core/                         run as  python -m source.core.<name>
    preflight.py           read-only machine/data check before a run (section 2.0)
    check_data.py          validate labels, build rec_dict.txt, verify manifest.json of synthetic runs
    build_corpus.py        HF TRAIN transcripts -> corpus file for Synthetic_data
    probe_batch_size.py    short smoke runs per batch size (unreliable at 48 and above, see Known problems)
    train.py               render config + launch PaddleOCR training (--smoke, --resume, --run-name, --dry-run)
    export_model.sh        checkpoint -> inference model (Git bash)        setup_check.sh  environment report
    eval_pages.py          page-level CER/WER (four variants), ground-truth audit, split proposal
    eval_det.py            detection precision/recall/F1 against a label file
    viz_det.py             draw detector boxes on pages (DEV/train only)   label_qa.py  detector box count vs transcript size
    export_hf_pages.py     Hugging Face parquet -> page images + gt.jsonl   import_ppocrlabel.py  PPOCRLabel export -> label files
    check_reading_order.py reading-order check on det_layout.jsonl
    selftest_eval.py, selftest_det.py, selftest_labels.py, selftest_shared.py   the tests (section 1.6)
    PaddleOCR/             PaddleOCR v3.7.0 checkout (git-ignored, never edited)
  source/utils/            render_config, common (paths), unicode_text (shared copy), reading_order, text_metrics, det_labels, ocr_schema, ocr_viz, testing
  source/constants/        ocr_constants.py, shared_constants.py (shared copy)
  source/services/         infer_pipeline.py (detector + recognizer over a folder of images -> JSON, schema 1.0)
  source/data/             hf_pages/ (pages, gt.jsonl, split_final.json), hf_cache/, synthetic/<run>/ (from Synthetic_data), rec_dict.txt
  source/models/<run>/     checkpoints, train.log, rendered_config.yml, inference/   (empty of runs until the first real training)
  pretrained/              official weights and the official detector inference model
  reports/                 data_check/, eval_pages/, probe_logs/, label_qa/, detector pictures, env_freeze/, selftest work folders, loose stdout logs
  fixtures/                pre-generated pages for the self-tests
```

### Script reference (what each tool reads and writes)

Run every tool from the project root as `.\.venv\Scripts\python.exe -m source.core.<name> ...` (shell scripts through Git's bash). Add `--help` to any of them.

| Tool | Reads | Writes | Notes |
|---|---|---|---|
| `preflight` | machine state, `cfg_train.yml`, `rec10k_v1`, `rec_dict.txt` | nothing | exit 1 on commit > 85 %, free RAM < 3 GB, no GPU, no `PYTHONUTF8`, bad data |
| `check_data --stage rec\|det [--build-dict]` | label files named in `cfg_train.yml`, images, `manifest.json` of synthetic runs | `reports\data_check\` report and character tables; `rec_dict.txt` with `--build-dict` | counts dropped lines (too long, characters missing from the dictionary); manifest mismatches are errors |
| `build_corpus` | `gt.jsonl`, `split_final.json`, `label_qa.tsv` | one corpus text file (path given by `--out`) | train rows only; never overwrites |
| `probe_batch_size` | `cfg_train.yml` | `reports\probe_logs\` (+ a `smoke_probe_*` run folder) | unreliable at batch 48 and above |
| `train --stage rec\|det` | `cfg_train.yml`, templates, label files, pretrained weights (downloaded into `pretrained\models\` on first use) | `source\models\<run>\` (`rendered_config.yml`, `train.log`, `latest.*`, `best_accuracy.*`, `iter_epoch_N.*`) | flags: `--smoke`, `--resume`, `--run-name`, `--batch-size`, `--epochs`, `--amp/--no-amp`, `--pretrained`, `--opt KEY=VALUE`, `--dry-run` |
| `export_model.sh rec\|det [best\|latest] [run]` | checkpoint + `rendered_config.yml` of the run | `source\models\<run>\inference\` | refuses to overwrite |
| `infer_pipeline --input DIR --output DIR` | page images, exported det + rec models | `json\`, `predictions.json`, optional `viz\` | schema 1.0; document orientation / unwarping / text-line orientation are switched off |
| `eval_pages --pred DIR --gt gt.jsonl` | prediction JSON, ground-truth page text, optional split file | `reports\eval_pages\<name>\` (`pages.tsv`, summary) | four CER/WER variants; `--audit` and `--propose-split` are other modes |
| `eval_det --gt FILE --pred DIR` | detection label file, predicted boxes | `reports\eval_det\<name>\` | precision / recall / hmean, no Paddle needed |
| `viz_det` | page images, detector | pictures in the folder given by `--output` | dev or train rows only |
| `label_qa` | `gt.jsonl`, split file, detector | `reports\label_qa\<run>\label_qa.tsv` | flags truncated transcripts; test rows only counted |
| `export_hf_pages`, `import_ppocrlabel` | Hugging Face parquet / a PPOCRLabel export | page images + `gt.jsonl` / label files | never overwrite |
| `selftest_*` | built-in fixtures | work folders in `reports\selftest\` (deleted afterwards) | no Paddle needed except where stated |

### `cfg_train.yml` reference (every key)

Precedence: command-line flag > `cfg_train.yml` > template (`cfg_rec.yml` / `cfg_det.yml`). Paths are relative to the project root.

| Key | Meaning |
|---|---|
| `paths.paddleocr_dir` | PaddleOCR checkout containing `tools/train.py` (override: `--paddleocr-dir`, then env `PADDLEOCR_DIR`) |
| `paths.data_dir` | image paths inside label files are relative to this folder |
| `paths.output_root` | per-run folders live here (`source/models`) |
| `paths.reports_root`, `paths.pretrained_dir` | where reports and downloaded/official weights go |
| `labels.nukta_form` | `nfc` or `precomposed` (section 0.2); must equal the generator's `nukta_form` |
| `runtime.gpu`, `runtime.seed` | GPU index (exported as `CUDA_VISIBLE_DEVICES`); random seed |
| `amp.level`, `amp.scale_loss`, `amp.dynamic_loss_scaling` | mixed-precision settings (section 0.5) |
| `rec.template`, `det.template` | structural template file |
| `rec.train_labels`, `rec.val_labels` (and `det.*`) | lists of label files; several files are concatenated |
| `rec.train_ratios` (and `det.*`) | optional share of each train file used per epoch, each in (0, 1]; redrawn every epoch (mix real and synthetic) |
| `rec.dict_path`, `rec.use_space_char` | character dictionary built by `check_data --build-dict`; adds the space character |
| `rec.pretrained`, `det.pretrained` | URL or local path of starting weights, or `null` to start from random |
| `epochs`, `batch_size`, `eval_batch_size`, `num_workers`, `eval_num_workers` | schedule and loader sizes; `batch_size` is per card (rec: at the smallest height) |
| `lr`, `warmup_epochs` | peak learning rate and linear warmup length (section 0.5) |
| `use_amp` | mixed precision on/off for that stage |
| `eval_every_steps`, `eval_start_step`, `eval_every_epochs` | when validation runs (`eval_every_epochs` replaces the step rule when set) |
| `print_every_steps`, `save_epoch_step` | log interval; keep a full snapshot every N epochs (`latest` and `best_accuracy` are always written) |
| `rec.max_text_length`, `rec.image_height`, `rec.image_width`, `rec.train_heights` | recognition geometry (section 0.4); width multiple of 8, heights multiples of 16 |
| `det.train_crop_size`, `det.eval_limit_side_len`, `det.eval_limit_type` | detector training crop and validation resize rule |
| `smoke.*` | sizes used by `train.py --smoke` (128 samples, 3 epochs, batch 8) |

### Typical workflows

| Goal | Steps (section 2 has the commands) |
|---|---|
| First recognition training | make data in `Synthetic_data` (`stages.rec`) -> `export_to_trainer` -> list the label files in `cfg_train.yml` -> `check_data --stage rec --build-dict` -> `preflight` -> `train --stage rec` -> `export_model.sh rec best` -> `infer_pipeline` -> `eval_pages` (run sheet at the end) |
| Detector fine-tuning | `Synthetic_data` with `stages.det: true`, `det.boxes: true` -> export -> `det.train_labels` / `det.val_labels` -> `check_data --stage det` -> `train --stage det` -> `export_model.sh det best` -> `eval_det` |
| Both models from one data run | `stages: {rec: true, det: true}` in `cfg_synth.yml`: one run folder holds `rec_*.txt` and `det_*.txt`; the two kinds of images are separate files |
| Mix real and synthetic | list both label files and set `train_ratios`, for example real 1.0 and synthetic 0.1 |

## The one file you edit

`source/config/cfg_train.yml` controls every training knob: batch size, epochs, learning rate, evaluation interval,
checkpoint frequency, AMP, image geometry, label paths, real:synthetic mix (`train_ratios`), dictionary, pretrained weights and
the label normalization (`labels.nukta_form`). `train.py` renders it on top of the templates (official PP-OCRv5 configs; each
template header lists every edit). Precedence: command-line flag > `cfg_train.yml` > template. Sized for 8 GB VRAM. The
generator settings live in `Synthetic_data/source/config/cfg_synth.yml`, not here.

## Data requirements

### What you must provide

| Item | Where | Needed for | Required? |
|---|---|---|---|
| Real recognition crops + labels | `source/data/rec_train.txt`, `rec_val.txt` (+ images) | recognition training and validation | **yes**: synthetic data cannot replace it |
| Real detection images + polygon labels | `source/data/det_train.txt`, `det_val.txt` (+ images) | detection training and validation | **yes** |
| Real held-out **test** set | any folder, same two label formats | final evaluation, comparing other OCR systems | **yes**, never used for training or checkpoint choice |

Synthetic data is not listed here: fonts, corpus and backgrounds belong to the `Synthetic_data` project.
`source/data/` is git-ignored (`.gitignore` line `data/`), so datasets and licensed material are not committed.

### Recognition labels: `source/data/rec_*.txt`

`<image path><TAB><text>`, UTF-8 without BOM, `\n` line ends, paths relative to `paths.data_dir`, forward slashes.

- **One text line per crop**, horizontal, cropped tightly with a small margin (a few percent of the line height). Vertical or curved
  text is not supported by this configuration. Include the headline (matra) and below-baseline marks inside the crop.
- **Transcribe exactly what is printed**: keep case, punctuation and spaces; do not correct spelling.
- **Length: keep lines at about 30 code points or fewer.** Training pools to a fixed 40 CTC steps and a label needs
  `length + adjacent repeated characters` steps (verified in the v3.7.0 source); longer lines are dropped silently.
  `check_data` counts them. A Bengali conjunct is 3 code points (consonant + hasanta + consonant).
- **Crop shape: width/height up to about 8.** The recognition input is `rec.image_width x rec.image_height`
  (320x48 = 6.67); a wider crop is squeezed horizontally to fit (`resize_norm_img`, verified in the source). Roughly 15-20
  Bengali characters fit without squeeze at this size. If your real lines are longer, decide **before labelling**: cut
  them into segments of a few words, or widen `rec.image_width` (a multiple of 8) and lower the batch size.
  I have not verified how inference treats lines wider than the training shape.
- **Normalization (decide once, apply to every label, real and synthetic)**: `unicode_text.normalize_label()`.
  `nfc` (default) turns ড় ঢ় য় into base letter + nukta (U+09BC); `precomposed` keeps them as single code points
  (U+09DC, U+09DD, U+09DF). The recognizer treats the two forms as different labels for the same picture, so mixing them
  costs accuracy. Set `labels.nukta_form` in `cfg_train.yml` and `synth.nukta_form` in `Synthetic_data/source/config/cfg_synth.yml` to the same choice (`check_data` fails on a mismatch with a run's `manifest.json`). The function also removes U+200B, U+FEFF, bidi marks and
  turns NBSP into a space; it never touches ZWJ, ZWNJ or the hasanta.
- **Characters**: every character in the training labels enters the dictionary. A character seen only a handful of times
  will not be learned: add samples or drop those lines. `check_data` prints the inventory and lists characters that are
  missing from the dictionary.
- **Coverage to aim for**: all Bengali consonants, vowel signs, digits (Bengali and ASCII), the common conjuncts, danda, mixed
  Bengali + English lines, numbers/dates/currency, and the English letters and punctuation your documents contain.

### Detection labels: `source/data/det_*.txt`

`<image path><TAB>[{"transcription": "...", "points": [[x,y],[x,y],[x,y],[x,y]]}, ...]` (JSON on one line, pixel coordinates).

- **One box per text line.** The box unit decides what the recognizer receives later, so it must match the recognition crops
  above (not one box per word, not per paragraph).
- Points clockwise from the top-left. Tight around the ink, including the matra and descending marks: a clipped matra
  becomes a recognition error.
- **Label every visible text region**, or mark it with the transcription `###` (ignored in training). Unlabelled text teaches
  the detector that text is background.
- Boxes smaller than 8 px on a side are ignored by DB training (verified); an image with no usable box is dropped.
- Include real variety: lighting, blur, skew, backgrounds, small text and large text, and pages without any text.

### Splits

- Validation and test are **real** images only. Synthetic images never go into validation or test.
- Split by **source** (document, page, photo session), not by crop: crops of one page share style and leak into validation
  if split randomly. `check_data` reports exact label/path overlap between train and val.
- Keep the test set untouched until the final evaluation; do not choose checkpoints or settings with it.

### Quantities (rules of thumb, **not measured on this task**; use them to plan, then look at the validation curves)

| Data | Minimum to try | Comfortable |
|---|---|---|
| Real recognition lines | about 3,000 | 20,000 or more |
| Synthetic recognition lines | 20,000 | 100,000 - 500,000 |
| Real detection pages | about 200 | 1,000 or more |
| Synthetic detection pages | 1,000 | 5,000 - 20,000 |
| Real validation (each of rec / det) | 300 lines / 50 pages | 1,000 lines / 200 pages |
| Real test | 500 lines / 100 pages | 2,000 lines / 300 pages |


### Synthetic data in training

Made by `Synthetic_data` (see its README for fonts, corpus, noise and the word/line unit). Mixing is done here: list the copied
label files in `train_labels` and thin them with `train_ratios` (per-file fraction in (0, 1], redrawn at random every epoch;
verified in `SimpleDataSet` and `tools/program.py`). Real 4,000 lines + synthetic 40,000 lines with `train_ratios: [1.0, 0.1]`
gives about 1:1 per epoch. Starting between 1:1 and 3:1 synthetic:real and comparing on the **real** validation set is a
recommendation, not a verified optimum. Synthetic `*_val.txt` files are a debugging signal only: never pick checkpoints with
them; once you have real validation data keep them out of `val_labels`.

### Where real data could come from (leads, **not verified downloads**; check each licence and card yourself)

Nothing has been downloaded and nothing is wired in; a converter (`prep_data.py`) would be written once a source is chosen.

| Source | What a web search found | Open questions |
|---|---|---|
| BaDLAD (Bengali document layout dataset, arXiv 2303.05325) | 33,695 annotated document images from six domains, about 710K polygon annotations in four classes (text-box, paragraph, image, table); the paper states CC BY-SA 4.0 | Hosting location and file format not confirmed; whether text-box polygons are line level, and whether any transcription exists, is **not confirmed**. Large. Looks useful for **detection** at most |
| Hugging Face `MdBayazid01/Bangla_OCR` | the dataset viewer shows image + short text pairs (text 4-70 characters) | licence, size and whether the images are scans or rendered text are **not checked**. A candidate for recognition crops |
| Hugging Face `sawradip/BN-synth-OCR` | name suggests synthetic OCR data | contents not seen. Synthetic, so it adds no real-image signal |
| British Library historical Bengali print (155 page images, 1713-1914, line-level XML transcriptions, public domain per the record) | found on institutional repositories, not Hugging Face or Kaggle | historical print and orthography: a small real **test** set at best, not representative of modern documents |

No Kaggle dataset with printed Bengali line crops and transcriptions turned up in the search. Text for the synthetic
corpus (separate from images): Bangla Wikipedia dumps (`dumps.wikimedia.org/bnwiki`), IndicCorp (the Bengali part is about
40M sentences; sources disagree on its licence, CC BY-NC vs CC BY-NC-SA, so non-commercial use only until checked),
OSCAR (needs an account, unfiltered, licence not stated in the results), Vacaspati (literary corpus, 11M+ sentences,
licence not stated). Whatever you choose, decide the licence question before training a model you plan to ship.

### Reading order (`source/utils/reading_order.py`)

`rebuild_page(items, line_tol=0.5, punct="attach", max_gap=3.0)` turns word boxes into page text. Items are schema-1.0
items (`box` polygon + `text`). Boxes get an angle from their edge closest to horizontal (a narrow tall box such as a danda
would otherwise look rotated by 90 degrees); two boxes are on the same line when their angles agree and the centre offset
perpendicular to the text is at most `line_tol` times the taller box; words are sorted along the line; lines top to
bottom; `punct="attach"` glues closing marks to the previous word and opening marks to the next, and decides straight
quotes from the box gaps. Columns closer together than `max_gap` box heights are still joined into one line, and
whole blocks are ordered top to bottom: this is not a layout analysis.

`check_reading_order.py` measures it on synthetic pages with a known layout (`det_layout.jsonl`; the project keeps a pre-generated
set in `fixtures/reading_order_pages/`, made by `Synthetic_data` with stand-in fonts, so no generator code is needed here) (304 pages, 5,800 to 6,400 word boxes per policy;
tiny punctuation boxes dropped as a detector trained on `###` would):

| setting | exact lines | pair F1 | merged lines (all cross-block) | split lines | order | joined text |
|---|---|---|---|---|---|---|
| `split`, `line_tol` 0.5, `max_gap` 3 | 96.5% | 0.983 | 34 | 9 | 100% | 100% |
| `attach`, `line_tol` 0.5, `max_gap` 3 | 98.4% | 0.990 | 17 | 0 | 100% | 100% |
| `split`, no gap limit | 83.8% | 0.927 | 166 | 6 | 100% | 99.9% |

The remaining errors are text blocks the synthetic page generator placed side by side a few pixels apart, which a
single-column book page does not have; do not read 96-98% as the accuracy on real pages.

### Page evaluation (`source/core/eval_pages.py`)

For a dataset of page images with full-page text, such as `swapnil7777/bangla-ocr-dataset` on Hugging Face (columns `image`
and `text`, one `train` split of 1,051 rows, no licence listed). `export_hf_pages.py` needs only `pyarrow` (no `datasets`
package), writes everything inside the workspace and exports the original image bytes:

```bash
python -m source.core.export_hf_pages --repo swapnil7777/bangla-ocr-dataset --cache-dir source/data/hf_cache --out source/data/hf_pages
python -m source.services.infer_pipeline --input source/data/hf_pages --output RESULTS_HF
python -m source.core.eval_pages --pred RESULTS_HF --gt source/data/hf_pages/gt.jsonl --name hf_run1
```

Measured on this dataset: the parquet download is 355,823,302 bytes (340 MiB in `hf_cache`) and the export is 359 MiB in
`hf_pages` (1,051 JPEG files), about 700 MiB in total; `hf_cache` can be deleted afterwards. The export writes
`hf_pages.partial` first and renames it only on success, and refuses an existing output folder.

`eval_pages.py` modes:

| Mode | What it does |
|---|---|
| evaluate (`--pred`, `--gt`) | page CER (spaces counted and ignored) and WER, micro averages with a 95% bootstrap interval over pages, a per-page TSV and a summary; pages under `--min-chars 20` are skipped and counted; `--missing empty\|skip` for pages without a prediction; `--split-file F --only dev\|test\|train` scores one split of a stored split file (the stored test hash is re-checked first). Every score is printed in **four variants** (see below) |
| `--audit` | length distribution and the empty/short rows, Unicode forms (nukta, ZWJ/ZWNJ, NFC), character inventory against the dictionary, spacing before danda and other marks, digit forms |
| `--find-boundaries` | candidate book boundaries for you to confirm: excerpts of consecutive pages from printed page numbers, running-header book titles (to see which excerpts are one book) and style change where page numbers say nothing; `--out` writes the unit starts |
| `--propose-split` | contiguous row blocks (never random rows) with a purge gap, or with `--holdout-books` whole-book holdout using `--boundaries`: `--dev-books`/`--test-books` books are held out (`--min-rows`/`--max-rows` size limits), excerpts that share a running-header title move together, and the test row list is hashed so a later change is detectable |

**Score variants.** Both sides go through `normalize_label` first, which turns every tab and line break into a space and
collapses runs of spaces. So **line breaks and empty lines never count in any variant**: a page with a blank line inside, or one
reading that breaks lines differently, scores the same as one without. A line-end hyphen, however, is kept as written
(`বিজ্ঞা-` then `নের` becomes `বিজ্ঞা- নের`), so a reading that returns the whole word is charged 2 characters and 1 word. The four
variants, always printed together and stored per page in `pages.tsv` (prefixes none, `sq_`, `hy_`, `all_`):

| Variant | What is changed, on BOTH sides, before scoring |
|---|---|
| raw | nothing |
| danda-squashed | the space before । and ॥ is deleted (the ground truth writes ' ।' in 21.8% of cases, glued in the rest) |
| hyphen-rejoined | a line-end ASCII `-` and its line break are deleted when a Bengali letter stands on both sides (blank lines in between are skipped). An em dash, a hyphen before a digit/quote/bracket and a Latin hyphen are not touched. A genuine compound hyphen at a line end (`নোটন-` / `ঝোটন`) is rejoined too, which is harmless because the same rule runs on both sides |
| danda-squashed + hyphen-rejoined | both |

On the 1,051 ground-truth pages 120 contain an empty line, 250 line ends hold a `-`, and 165 of those match the rejoin rule.

Results go to `<output_root>/eval_pages/<name>/`; an existing result, split or
boundary file is refused before any work is done.

### Final split of the HF pages (locked 2026-11-17)

The boundaries in `source/data/hf_pages/book_boundaries_proposed.txt` were accepted as they are, and the provisional split was
locked without changes as `source/data/hf_pages/split_final.json` (same rows and same hash as `split_proposed.json`; written by
re-running `--propose-split --holdout-books --dev-ids 30,32 --test-ids 29,35`). The two earlier files are kept untouched.

| Split | Books (ids) | Rows |
|---|---|---|
| dev | chemistry `রসায়ন` (30, rows 672-706), music (32, rows 765-784) | 55 |
| test (locked) | physics `পদার্থবিজ্ঞান` (29, rows 651-671 and 743-764), ICT (35, rows 927-955) | 72 |
| train / pseudo-labels | the other 34 books | 924 |

Locked-test hash (sha256 of the sorted test row list): `ea88f3de3daf46dd44dbb9d4a255c2c714955fd8dc6c6eae342b40415dced4eb`,
stored in `split_final.json`; `eval_pages --split-file ... --only test` recomputes it and refuses a file that was edited.

**Caveat: the test books are textbooks only** (physics, ICT). Their pages have running headers, tables, equations, English
terms and figure labels; story and novel pages (long running paragraphs, quotation marks, dashes, no headers) are all in
train, so a score on the test split **may not represent literary pages**. The dev books are a chemistry textbook and a music
book. The boundaries inside the header-less regions (rows 0-504, 244-275, 324-382, 623-650) were never checked by a person, so
two excerpts of one story book could still sit on different sides of the split.

Licence: the dataset lists none and the books are school textbooks. Decision of the project owner: acceptable for evaluation and
for training/pseudo-labels, as a personal project with nothing redistributed.

### Detection baseline tools

Three tools that need **no PaddlePaddle** except where marked. They share `source/utils/det_labels.py` (label parsing and
polygon geometry in pure Python; `shapely` and OpenCV are not installed on the development machine and are not needed).

| Tool | Does | Needs PaddlePaddle? |
|---|---|---|
| `viz_det.py` | runs a text **detector** over a folder (`--input`) or over pages of `source/data/hf_pages` (`--gt gt.jsonl`, narrowed by `--rows` and `--split-file/--only`), draws the boxes, writes schema-1.0 JSON (one record per page and `predictions.json`), pictures (`viz/`) and `stats.json/txt`. `--level line\|word` says what one box is; for `word` the words are also grouped into lines. With a transcript it compares box counts with the transcript's line or word count | **Only the detector mode** (default), through `paddleocr.TextDetection`. `--from-json` (boxes saved earlier) and `--from-labels` (a det label file, `###` drawn blue) run without it |
| `eval_det.py` | precision / recall / Hmean at IoU 0.5 against a det label file; reads `viz_det` / `infer_pipeline` output or a label-format `.txt`; reports counts of missed, merged, split, loose and extra boxes and recall by box height | no |
| `import_ppocrlabel.py` | validates a PPOCRLabel `Label.txt` and converts it to our det label file: point order, `###` regions, bounds, duplicates, missing images; validation-only without `--out` | no |

```bash
# look at the pretrained detector on 20 HF dev pages (needs paddleocr and an exported det model placed in `pretrained/` or `source/models/<run>/inference/`)
python -m source.core.viz_det --gt source/data/hf_pages/gt.jsonl --split-file source/data/hf_pages/split_final.json --only dev \
    --max-images 20 --level line --det-model-dir pretrained/PP-OCRv5_mobile_det_infer --output reports/det_look_v5
# score boxes against a det label file (no Paddle)
python -m source.core.eval_det --gt source/data/det_val.txt --pred RESULTS_DET --name det_run1
# convert a PPOCRLabel export (no Paddle); omit --out first to validate only
python -m source.core.import_ppocrlabel --label source/data/my_pages/Label.txt --image-root source/data/my_pages --out source/data/det_real_train.txt
```

How `eval_det.py` scores (copied from `ppocr/metrics/eval_det_iou.py`, the metric the training log prints as `hmean`):
ground truth `###`/`*` is don't-care; a prediction more than 50% inside a don't-care box is dropped; each care ground-truth box
takes the first unmatched prediction with IoU **strictly above** the threshold; micro average over images; polygons that are
invalid (fewer than 3 points, zero area, self-crossing) are skipped on either side. Difference: the overlap is computed by
`det_labels.py` instead of `shapely`. Both sides must be at the same level (word boxes against word labels).

Limits you should know: (1) the baseline needs a detection **inference model inside the workspace**; `viz_det.py` never downloads
one, and `paddleocr` would otherwise fetch the official model into its own cache folder outside the workspace. (2) The HF pages have
only page text, no boxes, so `eval_det.py` cannot score them; the detector can only be **looked at** there (box counts, heights,
the transcript comparison). (3) The PPOCRLabel format is not in the PaddleOCR v3.7.0 source (the tool moved to its own repository), so
the importer follows the PaddleOCR det label format that was read in `label_ops.py` and ignores extra keys; check it against one
real `Label.txt` before trusting a large conversion. (4) EXIF-rotated images are counted by the importer, not corrected.

### Self-tests

```bash
export PYTHONUTF8=1
python -m source.core.selftest_eval      # metrics, reading order, eval_pages (score variants, --split-file), audit, splits, boundaries, export, manifest check
python -m source.core.selftest_det       # det geometry, eval_det, import_ppocrlabel, viz_det (no PaddlePaddle)
python -m source.core.selftest_shared    # shared files identical to Synthetic_data, and no import across the two projects
python -m source.core.selftest_labels    # exact values of the label constants and normalize_label (identical file in both projects)
```

They need no pytest. Work folders are created under `reports/selftest/` and removed afterwards (`--keep` keeps them). The synthetic
pages they need are read from `fixtures/` (pre-generated once with stand-in fonts by `Synthetic_data`); this project never
imports a generator. `selftest_shared` needs the sibling folder `Synthetic_data` (or `--other PATH`).

## Inference output (schema 1.0, stable, engine-agnostic)

`RESULTS/json/<image path>.json` per image, `RESULTS/predictions.json` for all images, optional `RESULTS/viz/`.
Each item has `box` (polygon), `bbox` (`[x_min, y_min, x_max, y_max]`), `text` (raw, no normalization) and
`confidence` (0-1 or null); items are in reading order. The format is defined in `source/utils/ocr_schema.py`
(with `validate_record()`), and `run_pipeline()` in `infer_pipeline.py` accepts any engine that returns
`[{"box", "text", "confidence"}]`, so other OCR systems can write the same files for comparison.
Needs `pip install paddleocr==3.7.0` (see `requirements-train.txt`).

## Things that will bite you (from reading the v3.7.0 source; not confirmed by running it)

- **Silent drops.** Recognition lines longer than `max_text_length`, and characters missing from the dictionary,
  are skipped without any error. `check_data` counts both.
- **CTC step limit.** In training the recognition backbone pools to a fixed 40 time steps whatever `image_width` is;
  a line needs `length + adjacent repeated characters` steps, so keep Bengali lines to roughly 30 code points.
- **Squeezed crops.** A crop wider than `image_width/image_height` is shrunk horizontally, which hurts Bengali most
  because the marks are thin. The generator (`Synthetic_data`) never emits crops wider than `synth.rec.max_squeeze` times that aspect, using a copy of
  `rec.image_width/image_height` kept in its own `cfg_synth.yml` (`manifest.json` records it; `check_data` warns on a difference).
- **Bengali nukta letters.** NFC *decomposes* ড় ঢ় য় into base + U+09BC. Pick one form for all labels and keep it.
- **Pretrained output layers.** The dictionary differs from every official one (none contains Bengali), so the CTC/NRTR
  output layers do not load (logged as "shape ... not matched"); the backbone does. This is expected.
- **Tiny boxes.** Detection boxes under 8 px on a side are ignored during training.
- **`train_ratios` above 1.0 are impossible**: PaddleOCR samples a fraction of each file without repeating lines.
- **The 40-step limit is the same for all three recognizers** (PP-OCRv5 mobile, server and the Devanagari mobile model):
  training pools to `[1, 40]` in `rec_lcnetv3.py:563-566` (mobile and Devanagari: PPLCNetV3) and
  `rec_pphgnetv2.py:1412-1416` (server: PPHGNetV2_B4 with `text_rec: True`); evaluation uses `avg_pool2d([3, 2])`, so the
  step count there grows with the input width. The legacy `tools/infer/predict_rec.py:237,607-612` widens the input to the
  widest crop in the batch. The `paddleocr` pip package delegates to PaddleX (`pyproject.toml:50`), whose resize code is not
  in this repository and was not read; whether a model trained with 40 steps reads longer lines well was not run.


## Status

Verified on the training machine (Windows, RTX 3060 Ti, paddlepaddle-gpu 3.2.0 cu126, paddleocr 3.7.0), 2026-11-18: `paddle.utils.run_check()`,
`viz_det` with the official PP-OCRv5 mobile det model, `label_qa`, `build_corpus`, the four self-tests, `check_data` on an exported 10,000-line
synthetic run, `probe_batch_size` (partly, see Known problems), and recognition smoke trainings (loss falls; see section 3). Never run: a full
training, detection training, `--resume`, `export_model.sh` on a real checkpoint, recognizer inference, `infer_pipeline.py`, `eval_pages` on predictions.
Not written yet: `prep_data.py` (convert your annotation export to the label formats above), `eval_rec.py`.

## First recognition training: run sheet

Written 2026-11-18. Windows PowerShell, run from `H:\paddleOCR\Paddle_OCR`. **Every command marked "unverified: not run" was not executed when
this sheet was written**; only the ones marked "verified: ran" were. Never use the locked test split in any step (the page list below is DEV only).

**Learning rate is set.** `cfg_train.yml` has `rec.lr: 0.0001` and `rec.warmup_epochs: 2` (the official PP-OCRv5 value is 0.0005, written for
a much larger batch per card; the lower value is an untested judgement for batch 32). Batch, workers and epochs were also set for this run:
`rec.batch_size: 32` (at height 32; heights 48 and 64 get 21 and 16), `rec.num_workers: 2`, `rec.epochs: 30`, evaluation every 500 steps on the
synthetic validation file, `latest` and `best_accuracy` are saved by PaddleOCR (plus a snapshot every 10 epochs). To change the learning rate,
edit `rec.lr` in `source\config\cfg_train.yml` (or pass `--opt Optimizer.lr.learning_rate=VALUE` to `train.py`, unverified).

### 1. Pre-flight (read-only)

```powershell
cd H:\paddleOCR\Paddle_OCR
$env:PYTHONUTF8 = "1"
$env:PADDLEOCR_DIR = "H:\paddleOCR\Paddle_OCR\source\core\PaddleOCR"
.\.venv\Scripts\python.exe -m source.core.preflight          # verified: ran (exit 0, one warning when PADDLEOCR_DIR was not set; the FAIL branch was exercised with lowered thresholds)
```

It exits 1 and says why if commit charge is above 85 %, free RAM is below 3 GB, the GPU is not visible to Paddle, `PYTHONUTF8` is not
`1`, `rec10k_v1` is missing or `check_data` fails. It lists leftover `python.exe` processes of the two project venvs but never ends them:
decide yourself, then `Stop-Process -Id <PID> -Force` (or `taskkill /PID <PID> /T /F` for the whole tree).
Do not start training while it prints FAIL. The machine has 15.9 GB RAM and a 27.7 GB commit limit; with the desktop open the commit
charge was already 82-84 % before any training. Close the browser and other large programs first.

### 2. Start training in the background, with a log file

```powershell
# unverified: not run
$stamp = Get-Date -Format "yyyyMMdd_HHmm"
$out = "reports\train_rec_$stamp.log"; $err = "reports\train_rec_$stamp.err.log"
$p = Start-Process -FilePath "$PWD\.venv\Scripts\python.exe" -ArgumentList "-m","source.core.train","--stage","rec" `
     -WorkingDirectory $PWD -RedirectStandardOutput $out -RedirectStandardError $err -WindowStyle Hidden -PassThru
$p.Id | Set-Content "reports\train_rec_$stamp.pid"; "started PID $($p.Id), log $out"
```

The run folder is `source\models\rec\` (checkpoints, `rendered_config.yml`, PaddleOCR's own `train.log`). `train.py` refuses to start if that
folder already holds `.pdparams`/`.pdopt`/`.states` files (verified: ran against a scratch folder); use `--run-name rec_v2` for a second
attempt. A hidden window is used so that closing a console does not kill the run.

Watch the log live (Ctrl+C stops only the watching):

```powershell
Get-Content .\source\models\rec\train.log -Wait -Tail 20         # unverified: not run; wrapper log is reports\train_rec_<stamp>.log
```

Optional one-line monitor, a new line every 60 s (Ctrl+C to stop):

```powershell
# unverified: not run
while ($true) { $o = Get-CimInstance Win32_OperatingSystem; $c = 100*($o.TotalVirtualMemorySize-$o.FreeVirtualMemory)/$o.TotalVirtualMemorySize
  "{0:HH:mm:ss} commit {1:N0}%  free RAM {2:N1} GB  GPU {3}" -f (Get-Date), $c, ($o.FreePhysicalMemory/1MB), (nvidia-smi --query-gpu=memory.used --format=csv,noheader); Start-Sleep 60 }
```

### 3. What to watch, and when to stop

| Where | Look at | Stop when |
|---|---|---|
| Task Manager > Performance > Memory | **Committed** (first number / second number) | above **90 %** of the second number (about 25 GB of 27.7 GB) |
| Task Manager > Performance > Memory | **Available** | below **1 GB** |
| Task Manager > Performance > GPU > Dedicated GPU memory | used / 8 GB | above about **7.5 GB**; training itself used 3-4 GB at batch 32 in the smoke runs, the desktop uses about 1.9 GB |
| `train.log` | `loss` | `nan` or `inf`; or no change for several thousand steps after the first epoch |
| `train.log` | `acc` / `norm_edit_dis` at each `cur metric` line | stays 0.0 / near 0 after 2-3 epochs |
| Task Manager > Details | `python.exe` count | more than 3-4 python.exe of this run, or two runs at once |

An orphan from a crashed earlier run holds GPU memory and commit and makes the next start fail with `WinError 1455`: run the pre-flight again
after any crash.

### 4. Stop safely, and resume

```powershell
# stop (unverified: not run). taskkill /T ends the launcher python.exe and the base python.exe it started
$pid_ = [int](Get-Content (Get-ChildItem reports\train_rec_*.pid | Sort-Object LastWriteTime | Select-Object -Last 1))
taskkill /PID $pid_ /T /F
# afterwards: no python.exe of the venv may remain (run preflight; it lists them)

# resume from source\models\rec\latest (the same 30-epoch schedule continues; the pretrained weights are not loaded again)
.\.venv\Scripts\python.exe -m source.core.train --stage rec --resume        # unverified: not run (the config rendering was verified: ran, checkpoints = ...\latest, pretrained_model = null)
```

By the PaddleOCR source (`tools\program.py`, read only) `latest` is written after every epoch and `best_accuracy` whenever the validation
accuracy improves, so a kill loses at most the current epoch. Not observed. `--resume` fails with a clear message if `latest.pdparams` is missing (verified: ran).

### 5. Export the best checkpoint

```powershell
# unverified: not run (export_model.sh is a bash script; use Git's bash, not the WSL bash.exe)
$gitBash = ((Get-Command git).Source -replace '\\cmd\\git\.exe$', '') + "\bin\bash.exe"
$env:PYTHON = "$PWD\.venv\Scripts\python.exe"
& $gitBash ./source/core/export_model.sh rec best        # -> source\models\rec\inference\ (aborts if it already exists)
```

"best" is chosen by the **synthetic** validation accuracy, which says little about real pages (see the comment on `rec.val_labels` in
`cfg_train.yml`). The export refuses to overwrite `inference\`, so a second export (for example `latest`) needs the first one moved away by you.

### 6. Inference on 5 DEV pages with the pretrained detector

```powershell
# 6.1 guard: the five rows must all print 'dev'                                       verified: ran (printed dev x5)
.\.venv\Scripts\python.exe -c "import json; s=json.load(open('source/data/hf_pages/split_final.json', encoding='utf-8'))['rows']; print([s[str(r)] for r in (672,680,690,770,780)])"
# 6.2 copy those five pages (keep the images\ sub-folder: eval_pages matches 'images/00672.jpg')   unverified: not run
$dst = "reports\dev5_infer\input\images"; New-Item -ItemType Directory -Path $dst | Out-Null
foreach ($r in 672,680,690,770,780) { Copy-Item ("source\data\hf_pages\images\{0:D5}.jpg" -f $r) $dst }
# 6.3 detector = pretrained, recognizer = your export (+ pictures with the recognized text)   unverified: not run
.\.venv\Scripts\python.exe -m source.services.infer_pipeline --input reports\dev5_infer\input --output reports\dev5_infer\results `
   --det-model-dir pretrained\PP-OCRv5_mobile_det_infer --rec-model-dir source\models\rec\inference --visualize --font "..\Synthetic_data\source\data\fonts\Solaiman Lipi.ttf"
```

Outputs: `results\json\images\<page>.json`, `results\predictions.json`, `results\viz\images\<page>.png`. An existing results folder is refused
(add `--overwrite` only on purpose).

### 7. Page-level evaluation (all four CER variants)

```powershell
# unverified: not run. --only dev keeps dev rows, --missing skip ignores the dev pages that were not predicted
.\.venv\Scripts\python.exe -m source.core.eval_pages --pred reports\dev5_infer\results --gt source\data\hf_pages\gt.jsonl `
   --split-file source\data\hf_pages\split_final.json --only dev --missing skip --name dev5_run1
```

The printout shows page CER and WER in four variants: **raw**, **danda-squashed**, **hyphen-rejoined**, **danda-squashed + hyphen-rejoined**
(definitions: "Score variants" in the section "Page evaluation" above). Files: `reports\eval_pages\dev5_run1\pages.tsv` and the summary next to it.

**Reading `pages.tsv`** (tab separated, one row per page):

| Column | Meaning |
|---|---|
| `row`, `image` | page id and path; `status` is `ok` or the reason a page was skipped (short transcript, no prediction) |
| `ref_chars`, `hyp_chars` | characters in the reference / prediction after normalization. A big gap means lost or invented text |
| `items`, `lines` | detected boxes and the text lines rebuilt from them |
| `char_edits`, `cer`, `word_edits`, `ref_words`, `wer` | the raw variant. The same five columns exist with prefixes `sq_` (danda-squashed), `hy_` (hyphen-rejoined) and `all_` (both) |
| `ns_edits`, `ns_chars`, `ns_cer` | CER with spaces ignored |

```powershell
# worst pages first                                                                  unverified: not run
Import-Csv .\reports\eval_pages\dev5_run1\pages.tsv -Delimiter "`t" | Sort-Object {[double]$_.all_cer} -Descending |
  Format-Table row, status, ref_chars, hyp_chars, items, lines, cer, all_cer, ns_cer -AutoSize
```

### What to look at after the run

1. **Loss curve** (`source\models\rec\train.log`, lines with `CTCLoss`, `NRTRLoss`, `loss`): it should fall steadily (smoke runs: 192 to about 47 in 250
   steps at batch 32). A plateau far above 10, spikes, or `nan` mean the learning rate is wrong or AMP is unstable (`rec.use_amp: false` is the fallback).
2. **Validation accuracy** (`cur metric, acc, norm_edit_dis` every 500 steps): it should leave 0 within the first epochs. It is measured on synthetic
   crops of the same generator as the training data, so a high value only shows that the model learned the generator, not real pages.
3. **Long-line behaviour**: the model trained on crops of at most 30 code points, while real printed lines are longer. Open the `viz` pictures and
   compare the recognized text with the page line by line. Signs of a length problem: the end of long lines is cut off or garbled while short
   lines are fine; repeated letters collapse; `hyp_chars` far below `ref_chars` on pages with long lines.
4. **Telling the error sources apart:**

| Source | What you see |
|---|---|
| **Detection** | boxes missing, merged or split in the `viz` picture; `items` far from the real line count; `hyp_chars` much smaller than `ref_chars` (deletions) while the lines that were found read well |
| **Recognition** | the right boxes, but wrong characters inside them (conjuncts, matra, similar letters, digits); also the cut-off end of long lines. `items` and `lines` look right, `cer` is high |
| **Reading order** | every line reads correctly, but lines or columns appear in the wrong sequence; `hyp_chars` is close to `ref_chars` yet `cer` is high (big edit distance from moved blocks); the numbered boxes in the `viz` picture are out of sequence |
