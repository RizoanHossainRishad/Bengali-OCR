# Synthetic_data: synthetic Bengali + English training data for PaddleOCR

Generates **recognition crops** and **detection pages** and writes them in the exact label format PaddleOCR training uses. This
project only generates data; it never trains or evaluates. The training project is the sibling `Paddle_OCR` (folder next to
this one). The two share no code at import time: a finished run is copied over by `source\core\export_to_trainer.py`, and three
files exist as identical copies in both projects (`source\utils\text\unicode_text.py`, `source\constants\shared_constants.py`,
`source\utils\selftest\selftest_labels.py`), guarded by `python -m source.utils.selftest.selftest_shared`.

**Contents:** "Run it" (step-by-step recognition and detection pipelines), 0 concepts, theory, code walkthrough and how the generator works, 1 install, 2 inputs and what to collect for 100,000+ samples, 3 choosing what to generate
(recognition / detection / both, boxes on or off), 4 `check.py`, 5 every command, 6 run folder and manifest, 7 layout and file structure,
8 `cfg_synth.yml` reference, 9 reference (fonts, corpus, noise, word units), 10 pitfalls. Part 0.6 explains every image augmentation and how to switch each one on or off.

All commands below are **Windows PowerShell**, run from the project root (`Synthetic_data\`). Each command is marked
**verified: ran** (executed during the 2026-11-18 session with these arguments; the shell lines `$env:...` and `.\.venv\...` were
verified in PowerShell, long runs were executed from Git Bash with the same arguments) or **unverified: not run**.

## Start here: who should read what

This manual serves two readers. Pick your path; both use the same facts. Wording labels: **ran** = executed on this machine, **read** = taken from this project's code,
**estimate** = extrapolated, not measured, **unverified** = not run.

| You are | You want | Read, in this order |
|---|---|---|
| **New AI engineer** (new to OCR or to synthetic data) | to understand what the data is and run the generator safely | "Your first day" below -> **0 Concepts** -> 1 Install -> 2 Inputs -> 3 What to generate -> 4 `check.py` -> 5 Commands -> 7 File structure -> 8 Config reference -> 10 Pitfalls |
| **Team lead / system planner** | capability, throughput, what inputs the team must supply, risks, decisions | **"Summary for team leads"** below, then 2.1 (inputs), 6 (manifest), 10 (pitfalls) |

### Summary for team leads and system planners

**What this is.** A reproducible generator of synthetic Bengali + English OCR training data for PaddleOCR: recognition crops (image + text) and detection pages
(image + boxes + transcripts + corner coordinates), in the exact label formats the trainer reads. It never trains. The trainer is the sibling project `Paddle_OCR`.

**Capability.**

| Capability | State | Evidence |
|---|---|---|
| Recognition crops (line or word level) | working, 10,000 made and accepted by the trainer's data check | ran |
| Detection pages with boxes, transcripts and 4 corner coordinates | working at small scale: 40 pages / 297 boxes with real fonts, 12-page runs in the self-test | ran; **not run at thousands of pages** |
| Switch per model (`synth.stages`) and boxes on/off (`synth.det.boxes`) | working; boxes-off verified only in the self-test with stand-in fonts | ran (self-test) |
| Format check before and after generation (`check.py`) | working | ran on both existing runs |
| Reproducibility | every sample derives from `(seed, stage, split, index)`; 1 or many workers give identical files | ran (self-test) |
| Safety | existing run folders and label files are never overwritten; the exporter verifies checksums and refuses to overwrite | ran (self-test) |

**Throughput and size.** Measured: 10,000 crops in 26 s with 4 workers, 170 MB (about 17 KB per crop). **Estimates:** 100,000 crops about 4-5 minutes and 1.7 GB; one detection
page about 150 KB, generation time per page not measured at scale. The bottleneck for 100,000+ samples is not compute but **text**: see below.

**What the team must supply for 100,000+ samples** (details and formats in section 2.1).

| Input | Today | Needed | Owner action |
|---|---|---|---|
| Text corpus | 19,716 usable lines (19,414 Bengali, 18 English, 284 mixed) | 50,000-100,000+ distinct lines, with real English and mixed lines | collect or license text; only train-split text, never dev / test page text |
| Fonts | 278 usable fonts, 133 Bengali families | 10+ families is the minimum; already met | optional: add more families, English-only fonts |
| Backgrounds | none (procedural paper-like backgrounds) | 20-200 real photos without text | optional, improves realism and detector robustness |

At the current corpus a 100,000-sample run reuses each line about 3.9 times and English text repeats heavily; `check.py inputs --target 100000` reports this number for any corpus.

**Quality gates.** `check.py inputs` (before), `check.py run` (after), the self-tests (62 generator checks, 67 with real fonts, 37 augmentation checks, plus label rules and project isolation), and the trainer's own
`check_data`, which reads `manifest.json` and fails on a mismatch in normalization, dictionary hash or label checksums.

**Risk register.**

| Risk | Evidence | Mitigation / status |
|---|---|---|
| Synthetic-to-real gap | synthetic data cannot teach camera noise, handwriting, damaged paper, real typography | mix with real data in the trainer (`train_ratios`); never validate on synthetic data |
| Font memorization | the model can learn the supplied fonts instead of letters | many families, family-balanced sampling; add more families |
| Narrow English vocabulary | 490 English words available for mixing | add English / mixed corpus text |
| Squeezed crops | 18 % of crops are wider than the recognizer input (320 px at height 48) | `max_squeeze` limits width; the trainer squeezes the rest; measure its effect |
| Label-length limit | labels longer than about 30 code points cannot be aligned by the recognizer | enforced by the generator (`chars_max` 30) |
| Test-set leakage | corpus text that appears in a test page would inflate scores | rule: only train-split text; `build_corpus` in the trainer enforces it for the shipped file |
| Detection pages at scale unproven | only 40-page real-font run | run a few thousand pages and `check.py run` before relying on it |
| Licences | fonts and corpus text come from third parties | owner checks each licence; nothing here downloads either |

**Decisions needed from the team lead.**

1. **Corpus source and licence** for English and mixed text (the main blocker for a good 100,000+ set).
2. **Target sizes**: how many recognition crops and detection pages, and in what text mix (`text_mix`).
3. **Line or word units**: `unit: line` (default, what the trainer currently uses) or `word` (one crop / box per word; selftested, no large run).
4. **Whether to generate detection data now**: it only matters if the pretrained detector is judged insufficient on real pages.

**New to the code?** Read `docs\CODE_GUIDE.md` first: a plain-language tour of the system diagram, the code layout and how one image is made.

### Your first day (new engineer checklist)

Run from `Synthetic_data\` in PowerShell with `$env:PYTHONUTF8 = "1"`. All steps are read-only except step 5, which overwrites only `source\output\_preview\rec.png`.

| # | Do | Why | Verified |
|---|---|---|---|
| 1 | Read part 0 (concepts) | what a sample is and how it is made | - |
| 2 | `.\.venv\Scripts\python.exe -m source.core.selftest_synth` | the generator passes its own checks | ran |
| 3 | `.\.venv\Scripts\python.exe -m source.core.check inputs --target 100000` | learn what is in the input folders and what is missing | ran |
| 4 | `.\.venv\Scripts\python.exe -m source.core.check run demo_full_v1` | see what a correct run looks like (it holds recognition crops and detection pages) | ran |
| 5 | `.\.venv\Scripts\python.exe -m source.core.gen_synthetic --stage rec --preview 12`, then open `source\output\_preview\rec.png` | look at the samples before generating thousands | ran |
| 6 | Open `source\output\demo_full_v1\det_train.txt` and one `det\images\...jpg` | see boxes, transcripts and coordinates for a page | - |
| 7 | Read `cfg_synth.yml` next to its reference (section 8) | every knob before changing one | - |
| 8 | Read section 10 (pitfalls) | mistakes already found | - |

Beginner rules enforced by tools: a run never overwrites (use a new `--run-name`); `nukta_form` must match the trainer's `labels.nukta_form`; the `rec:` block in `cfg_synth.yml`
is a hand-kept copy of the trainer's geometry; never put test-page text in the corpus.

## Run it: the two pipelines, step by step

Pick your **quest**. Every level has one command, one thing to look at, and one pass condition. Do not skip a level: a skipped check is how a bad
10,000-image run gets made. All commands run from `Synthetic_data\` in PowerShell. Labels: **ran** = executed on this machine in an earlier session,
**read** = taken from the code, **unverified** = not run at that size. Counts such as 20,000 are just numbers you type.

```text
                         +-------------------------- the same 6 levels for both quests --------------------------+
  LEVEL 0     LEVEL 1        LEVEL 2          LEVEL 3          LEVEL 4         LEVEL 5          LEVEL 6
  setup   ->  check inputs -> set the switches -> preview (look!) -> generate  -> check the run -> export
  (once)      (read-only)     (cfg or flags)      (scratch png)     (new folder)   (read-only)       (to trainer)
                                  |
              +-------------------+--------------------+
              | QUEST A: recognition (rec)             | QUEST B: detection (det)
              | output: cropped text lines + text      | output: whole pages + boxes + text
              | trains: the RECOGNIZER (reads a crop)  | trains: the DETECTOR (finds lines on a page)
              +----------------------------------------+
```

### Which quest do I need?

| I want to train | Quest | `--stage` | Needs | Notes |
|---|---|---|---|---|
| the **recognizer** (image of one line -> text) | **A** | `rec` | corpus + fonts | start here; this is what the trainer uses today (10,000 crops made and accepted) |
| the **detector** (page -> boxes) | **B** | `det` | corpus + fonts, backgrounds optional | only worth it if the pretrained detector fails on your real pages |
| both in one go | A + B | `all` (default) | same | the two image sets are separate files; crops are not cut from pages |
| page images + page text, **no coordinates** | B-lite | `det` + `--no-boxes` | same | **not a detector training set**; for page-level evaluation only |

### Level 0: setup (once)

Follow section 1 (venv, pinned packages, fribidi fix), then in every new PowerShell window:

```powershell
$env:PYTHONUTF8 = "1"        # Bengali text through pipes; without it you may see garbled output
.\.venv\Scripts\python.exe -c "from PIL import features; print(features.check('raqm'))"   # must print True
```

Pass condition: `True`. If it prints `False`, the generator refuses to run (Bengali conjuncts would be drawn wrongly): redo the fribidi fix.

### Level 1: check the inputs (read-only, writes nothing)

```powershell
.\.venv\Scripts\python.exe -m source.core.check inputs --target 20000
```

Use your real target number for `--target`. Look at three lines of the report: **usable corpus lines**, **usable fonts**, and **reuse per line** (a warning above 5 means
the corpus is too small for that many samples: the model will memorize sentences). Pass condition: exit code 0 (warnings are allowed, errors are not).

### Quest A: recognition data (crops + text)

```text
  corpus line --> pick font --> draw Bengali/English text --> paper background --> light noise --> crop PNG
                                                                                                   |
                                                                       rec_train.txt:  rec/images/0000/train_0000007.png <TAB> বাংলাদেশ ২০২৪
```

| Level | Command | What to look at | Pass condition |
|---|---|---|---|
| 2 Switch | nothing to edit: `--stage rec` already selects recognition. Optional knobs in `cfg_synth.yml`: `synth.rec.count`, `synth.rec.chars_max` (keep about 30), `synth.rec.noise_level`, `synth.rec.augmentations` (switch each augmentation on or off, part 0.6), `synth.text_mix` | - | `rec:` block equals the trainer's `rec.image_*` and `nukta_form` equals the trainer's `labels.nukta_form` |
| 3 Preview | `.\.venv\Scripts\python.exe -m source.core.gen_synthetic --stage rec --preview 12` | open `source\output\_preview\rec.png` (overwritten each time) | letters are not boxes, conjuncts look joined, text is readable, noise is not destroying the glyphs |
| 4 Generate | `.\.venv\Scripts\python.exe -m source.core.gen_synthetic --stage rec --rec-count 20000 --run-name rec20k_v1` | `source\output\rec20k_v1\generation_report.txt` | the run folder is new (an existing name stops the run before anything is written) |
| 5 Check | `.\.venv\Scripts\python.exe -m source.core.check run rec20k_v1` | warnings list | exit code 0 |
| 6 Export | `.\.venv\Scripts\python.exe -m source.core.export_to_trainer --run rec20k_v1` | `Paddle_OCR\source\data\synthetic\rec20k_v1\` | `export_checksums.sha256` exists; the trainer's `check_data` then passes |

Word-level crops instead of line-level: add `--unit word --punct attach` (or `split`) at Level 4 (**selftested, no large run**; trade-offs in section 9).
Heavier or lighter noise: `--noise-level mild|medium|heavy`; single augmentations (blur, JPEG, rotation, perspective ...) are switched and tuned in `cfg_synth.yml` (part 0.6). The validation size comes from `synth.rec.val_count` (no flag for it).
Run size reference: 10,000 crops took 26 s with 4 workers and about 170 MB (**ran**); 20,000 is **estimate** twice that.

### Quest B: detection data (pages + boxes + text)

```text
  random page size --> 1-5 text blocks (1-6 lines each, rotated up to +-4 deg) --> distractor shapes (NOT labeled)
        --> tight ink box per line, 4 corners --> light noise --> page JPG
                                                                      |
   det_train.txt:  det/images/0000/train_0000000.jpg <TAB> [{"transcription": "...", "points": [[x,y],[x,y],[x,y],[x,y]]}, ...]
```

| Level | Command | What to look at | Pass condition |
|---|---|---|---|
| 2 Switch | `--stage det` selects detection. Optional knobs: `synth.det.count`, `synth.det.val_count`, `synth.det.blocks`, `synth.det.font_size` (min 14 or more), `synth.det.max_rotation`, `synth.det.distractors`, `synth.det.augmentations` (blur, noise, perspective ... on or off, part 0.6), `synth.det.boxes` (true = coordinates written) | - | `synth.det.boxes: true` for a real detector set |
| 3 Preview | `.\.venv\Scripts\python.exe -m source.core.gen_synthetic --stage det --preview 6` | open `source\output\_preview\det.png` | boxes hug the ink including the headline (matra) and marks below the baseline; distractor shapes have no box |
| 4 Generate | `.\.venv\Scripts\python.exe -m source.core.gen_synthetic --stage det --det-count 1000 --run-name det1k_v1` | `generation_report.txt`, one image from `source\output\det1k_v1\det\images\` | new run folder; `det_train.txt` has one JSON list per page |
| 5 Check | `.\.venv\Scripts\python.exe -m source.core.check run det1k_v1` | warnings | exit code 0 (every box has text, at least 4 points, non-zero size, inside the image) |
| 6 Export | `.\.venv\Scripts\python.exe -m source.core.export_to_trainer --run det1k_v1` | `Paddle_OCR\source\data\synthetic\det1k_v1\` | checksums file written |

Status: runs of 12 and 40 pages were executed (**ran**); 1,000 pages and more are **unverified**. Run a few hundred pages and look at them before a large run.
Pages without coordinates: add `--no-boxes` at Level 4; the run then writes `det_<split>_pages.txt` (page transcripts) and is **not** a detector training set.
One box per word instead of per line: add `--unit word` (**selftested**).

### Quest A + B in one run

```powershell
.\.venv\Scripts\python.exe -m source.core.gen_synthetic --stage all --rec-count 20000 --det-count 1000 --run-name both_v1
```

The two sets share the corpus, fonts, normalization and noise code but are drawn independently. A 300 crops + 40 pages run (`demo_full_v1`) was executed (**ran**).
You can also keep `cfg_synth.yml` `synth.stages` at `{rec: true, det: true}` and omit `--stage`; the flag always wins over the file.

### When a level fails

| Symptom | Likely cause (read from the code and checks) | What to do |
|---|---|---|
| `raqm` is `False` / the generator refuses to start | fribidi DLL or `.pth` missing in this venv | redo the fribidi fix (section 1) |
| run stops at once, "run folder exists" | run names are never reused | choose a new `--run-name` |
| `check inputs` warns about reuse above 5 | corpus too small for the target | add distinct corpus lines (section 2.1) or lower the target |
| preview shows empty boxes or broken conjuncts | a font that lacks glyphs or shapes badly | list it in `synth.exclude_fonts`, look again with `--font-sheet` |
| trainer's `check_data` fails on normalization or dictionary hash | `nukta_form` or `dictionary_path` differs from the trainer | align `cfg_synth.yml` with the trainer's `cfg_train.yml`, make a new run |
| `check run` reports checksum mismatch | a label file was edited after generation | regenerate under a new name; never hand-edit label files |

## 0. Concepts and how the generator works (engineer track: read this first)

How to read this manual: part 0 explains what data the two OCR models need and how the generator makes it. Then 1 (install), 2 (what you must
collect and where to put it, for 100,000+ samples), 3 (choosing what to generate: recognition, detection, boxes on/off), 4 (`check.py`), 5 (every
command), 6 (run folder and manifest), 7 (file structure), 8 (configuration reference), 9 (reference), 10 (pitfalls). Labels: **read** = from the code
of this project, **ran** = executed here, **estimate** = not measured.

### 0.1 What the two models learn from

PaddleOCR reads a page in two steps: a **detector** finds the text lines (needs pages with boxes), a **recognizer** reads one cropped line (needs
crops with text). Each model has its own label file format (the concepts are explained in `Paddle_OCR\README.md`, part 0):

| Model | Image | Label file line | Example (shortened) |
|---|---|---|---|
| Recognizer | a crop of one text line (or one word) | `<image path><TAB><text>` | `synthetic/run1/rec/images/0000/train_0000007.png<TAB>বাংলাদেশ ২০২৪` |
| Detector | a page with several text blocks | `<image path><TAB>[{"transcription": "<text>", "points": [[x,y],[x,y],[x,y],[x,y]]}, ...]` | `synthetic/demo_full_v1/det/images/0000/train_0000000.jpg<TAB>[{"transcription": "is no pill", "points": [[150, 326], [396, 339], [393, 388], [148, 375]]}, ...]` (real line of the demo run, shortened) |

`points` are the four corners of the box around one text line (or word, with `--unit word`) in pixel coordinates, starting at the top left and going clockwise;
the box of a rotated block is tilted, as in the example. A box
whose text is `###` is an "ignore this region" box (used for marks under 8 px). Image paths are relative to the trainer's data folder, which is why every
path starts with the label prefix and the run name.

### 0.2 How one sample is made (pipeline)

```text
 corpus line ----------------------------------------------------------------------------.
 (or random numbers / random syllables)                                                    |
        |  TextSampler: pick a kind (bengali / english / mixed / numeric / graphemes)     |
        |  by text_mix weights, cut a random run of whole words (length chars_min..max)    |
        v                                                                                 |
 normalize_label  (one nukta form, no stray invisible marks)                              |
        v                                                                                 |
 FontBank.plan   choose a font family at random, then a weight; every code point of the   |
                 text must be in that font (otherwise another font is tried)              |
        v                                                                                 |
 draw_mask       Pillow + raqm shapes Bengali conjuncts; result is an ink mask            |
        v                                                                                 |
 background + ink colour (procedural paper, or one of your background images)             |
        v                                                                                 |
 augment         source\core\augmentations: geometric (optional, off by default) then photometric (blur, grain, JPEG ...)   |
        v                                                                                 v
 image file  +  label line (text for rec; polygons + text for det)  ->  rec_*.txt / det_*.txt  +  manifest.json
```

- **Recognition crops** (`make_rec`): one crop per sample. Text longer than `chars_max` or one that would need more than 40 CTC steps is rejected and
  redrawn; a crop wider than the trainer's input aspect times `max_squeeze` loses its last word and is drawn again.
- **Detection pages** (`make_det`): a page of random size gets 1-5 text blocks (each 1-6 lines, one size and one preferred font per block, left / centre / right
  aligned, 70% of the blocks rotated by up to +-4 degrees), placed without overlap, plus 0-6 non-text lines, rectangles and ellipses that must NOT be
  detected. Each box is the **tight ink box** of the drawn line (or word), computed from the rendered pixels, so it contains the headline and the marks
  below the baseline. Rotating a block rotates its box corners the same way.
- **Both kinds are made separately**: recognition crops are not cut out of the detection pages. They use the same corpus, fonts, normalization and noise code.
- **Reproducible (read):** every sample is drawn from `random.Random("<seed>:<stage>:<split>:<index>:<attempt>")`, so one worker or many give
  byte-identical files, and a rejected sample is retried with a new `attempt` (up to 10 times for recognition, 3 for detection).
- **Train / validation split (read):** a corpus line goes to validation when `crc32(line) % 100 < val_percent` (default 2%), so the same line is never in
  both. The synthetic validation files are a debugging signal only: never choose a checkpoint with them.
- **Photometric noise by default, geometric only if you ask.** Blur, grain, JPEG and similar effects are on (preset `medium`). Geometric effects (rotation, perspective,
  scaling, random crop, elastic) are **off** in every preset; when you switch one on, the text corners are moved with the picture, so crops and boxes stay correct
  (part 0.6). The trainer also adds its own geometric augmentation at training time, so start with them off.

### 0.3 What synthetic data can and cannot do

It gives Bengali coverage (conjuncts, rare letters, vowel signs), font diversity, numeric and date formats and cheap detection pages, and it lets you test the
whole pipeline before real data exists. It cannot teach real camera noise, handwriting, damaged paper or the typography of your real documents, and the model can
memorize the fonts you supplied. Details and the two measured risks are in "Reference" below.

### 0.4 Theory: why the design looks like this

Background explanations (general OCR knowledge, not measurements of this project) followed by where each idea shows up in the code or config.

**Why synthetic data at all?** A model learns from (input, correct answer) pairs. Real labeled pages are slow and expensive to get; a synthetic pair is free and its
answer is **exactly right by construction**, because the generator wrote the text before it drew it. The price is a *domain gap*: synthetic images are cleaner and
more regular than real scans, so the trainer mixes real and synthetic data and judges the model on real data only.

```text
  real data       : few, messy, answers typed by humans (can contain mistakes)
  synthetic data  : many, tidy, answers always exact      -> use for coverage; never for choosing the final model
```

**Recognizer and CTC (why labels are short).** The recognizer turns a crop into a sequence of "time steps" (here 40, read from the manifest/`rec:` geometry), and CTC
decoding must fit the whole label into those steps. A repeated letter needs an extra blank step between the two copies. Rule of thumb used by the generator:
steps needed = label length + adjacent repeated characters, so labels stay around 30 code points (`rec.chars_max`) and anything needing more than 40 steps is rejected.

```text
  crop (48 px high, 320 px wide)  -->  40 time steps  -->  "ব া ং লা দে শ"   (label must fit in 40 steps incl. blanks between repeats)
```

**Why crops are limited in width (`max_squeeze`).** The recognizer takes a fixed-shape input (48x320 here). A wider crop is shrunk horizontally, which squeezes
Bengali glyphs and hurts accuracy most. The generator therefore drops crops wider than `max_squeeze` times the input aspect and redraws.

**Detector and the tight ink box.** The detector learns to outline text regions. Its training label is a polygon per line (4 corners, clockwise from top left). The generator
computes the polygon from the **rendered pixels** (not from font metrics), so it includes the headline (matra) and marks below the baseline; a rotated block rotates its corners
with the same angle. Boxes smaller than 8 px are written as `###` (ignore) because DB-style detector training skips such boxes. Distractor rectangles and lines are drawn
**without** boxes on purpose: they teach "this is not text".

```text
   Tight ink box (good)                       Font-metric box (bad: cuts matra / lower marks)
   +--------------------+                     +--------------------+
   |  ------ matra ---- |                     |                    |
   |  বাংলাদেশ          |                     |  বাংলাদেশ          |
   +--------------------+                     +--------------------+
```

**Photometric first, geometric only when asked.** Blur, grain, JPEG, uneven light and ink bleed change colors, not geometry, so stored text and polygons stay correct without any extra work.
A rotation or perspective warp moves the pixels, so a stored polygon would be wrong unless it is moved too. That is why geometric augmentations are off by default and, when you switch one on,
carry the text corners along (details and guarantees in part 0.6). The trainer also applies geometric augmentation itself, on the image and its label together, at training time; stacking both can be too much.

**Why every sample is reproducible.** Each sample draws from its own random generator seeded by `"<seed>:<stage>:<split>:<index>:<attempt>"`. The result does not depend on how many
workers ran or in which order, so a run can be repeated byte for byte, and a failed sample is retried with a new `attempt` instead of shifting every later sample.

**Why validation text is hashed, not shuffled.** A corpus line goes to validation when `crc32(line) % 100 < val_percent`. The same line always lands on the same side, so a sentence
can never be in both train and validation, even across separate runs.

**Why the corpus is the real bottleneck.** Images are cheap; *distinct text* is not. With few distinct lines and many samples, each sentence appears many times in different fonts and
the recognizer can memorize sentences instead of learning letters. `check.py inputs --target N` prints how many times each line would be reused.

**Why fonts are sampled by family.** A family shipped as dozens of weights (Noto) would dominate a per-file random choice. The generator picks a family first, then a weight, so each family is equally likely.
A font is used for a line only if it contains every code point of that line, so a label never names a letter the picture shows as an empty box.

**Why `manifest.json` exists.** The two projects share no code, only data. The manifest records how the data was made (normalization, unit, punctuation policy, seed, generator version, geometry,
charset and dictionary hashes, label checksums), so the trainer can refuse data that does not match its own settings instead of silently training on it.

### 0.5 How the code runs (read this before changing the generator)

Everything below was read from `source\core\gen_synthetic.py` and the two `synth_*.py` modules. Function names are real; line numbers are left out because they move.

**Big picture: three layers.**

```text
  YOU:   cfg_synth.yml  +  CLI flags            (flags override a private copy of the config; the yml file is never changed)
           |
  LAYER 1  gen_synthetic.main()  ->  prepare()  ->  run_generation()          the orchestrator: decides WHAT to make
           |                                |
  LAYER 2  make_rec(job) / make_det(job)    |   one job = one image + its label, runs inside a worker process
           |                                |
  LAYER 3  synth_text (WHAT to write)   synth_render (HOW to draw it)         no knowledge of runs, folders or labels
```

**Step 1: `main()` (what happens when you press Enter).**

1. `load_master()` reads `cfg_synth.yml`; the `synth:` part is deep-copied, so CLI flags (`--rec-count`, `--unit`, `--noise-level`, `--no-boxes` ...) change only the copy.
2. `resolve_stages()` decides `rec`, `det` or both (`--stage` beats `synth.stages`).
3. `prepare()` runs `validate_cfg()` (e.g. det font minimum 14 px, `backgrounds_share` within 0 to 1), builds the `FontBank` (scans and filters fonts), loads the `Corpus`
   (reads `*.txt`, splits train/val by the crc32 hash) and builds one `TextSampler` per `(stage, split)`. **Nothing is written yet.**
4. `main()` then branches: `--check-inputs` prints a report, `--font-sheet` draws every font, `--preview N` draws N samples to `_preview\<stage>.png`, otherwise `run_generation()`.

**Step 2: `run_generation()` (the real run).**

```text
  refuse if run folder exists  ->  mkdir  ->  for each stage:
        run_jobs():  build_jobs -> [("train",0) ... ("val",499)]  ->  multiprocessing Pool(workers)
                      each worker: _init_worker() loads its own FontBank, gets the shared samplers  ->  _run_job -> make_rec | make_det
        write_labels():   rec_train.txt / rec_val.txt  (+ meta_rec.tsv)     or     det_train.txt / det_val.txt  (+ det_layout.jsonl)
        stage_report():   counts, rejects, font usage ...
  -> write_manifest() (checksums of the label files)  ->  generation_report.txt
```

Workers finish in any order (`imap_unordered`); results are sorted by `(split, index)` afterwards, so the label files are identical for 1 or many workers.

**Step 3: `make_rec(job)`: one recognition crop.** A job is `(split, idx)`. The text *kind* (bengali / english / mixed / numeric / graphemes) is drawn once per sample from `text_mix`; up to `REC_ATTEMPTS` attempts redraw text **within that kind** so the mix does not drift. One attempt:

```text
  sampler.sample() -> normalize_label()
     -> too long (> chars_max)?            reject "too_long"
     -> fits_ctc() fails (>40 CTC steps)?  reject "ctc_unalignable"
     -> bank.plan(): a font family that covers every code point?   none -> reject "no_font_covers_text"
     -> draw_mask(): Pillow+raqm shapes the text -> ink mask
     -> crop wider than max_aspect?  drop the LAST WORD and draw again (single word -> reject)
     -> make_background()  (crop of your photo with probability backgrounds_share, else procedural)
     -> paste ink in a contrast colour (pick_fg) -> augment (geometric if enabled, then photometric noise) -> save PNG, return label text
```

**Step 4: `make_det(job)`: one detection page.**

```text
  random page size W x H  ->  make_background()  ->  draw 0-6 distractor lines/rectangles/ellipses (NO label)
  for each text block (1-5):
      one font size + one preferred font  ->  _fit_line() x (1-6 lines)   (a line too wide loses its last word)
      stack lines (left / centre / right aligned) into one mask  ->  per-line (or per-word) tight ink box
      rotate the block (70%: +-max_rotation) and rotate the box corners with it
      try 25 random positions that do not overlap an earlier block   (none free -> block dropped, "no_free_space")
      paste ink onto the page; a box smaller than 8 px is written as "###"
  no text block placed at all -> reject the page and retry (up to DET_ATTEMPTS)
  augment (box corners move with the page if a geometric augmentation fired) -> save JPG -> label = JSON list of {"transcription", "points"}  (or only the page text when boxes are off)
```

**Where the randomness lives.** `_rng(stage, split, idx, attempt)` returns a `random.Random` and a numpy generator seeded from `"<seed>:<stage>:<split>:<idx>:<attempt>"`. Every
random choice inside one sample comes from them, which is why output does not depend on worker count. If you add a new random choice, draw it from that `rng`; using the global `random`
module would silently break reproducibility (and you would have to bump `GENERATOR_VERSION`).

**What lives where (when you want to change something).**

| I want to change | Look in | Remember |
|---|---|---|
| which sentences / numbers appear | `synth_text.py`: `Corpus`, `TextSampler`, `numeric_text`, `tokenize` | keep `normalize_label` (shared file) in the path |
| fonts: which are used, how a line is drawn | `synth_render.py`: `scan_fonts`, `FontBank.plan`, `draw_mask`, `draw_word_line` | every code point must be covered by the chosen font |
| background look | `synth_render.py`: `make_background`, `load_backgrounds` | changing the draw order changes output for the same seed |
| any augmentation (blur, noise, rotation ...) | `source\core\augmentations\`: `photometric.py`, `geometric.py`, `presets.py`, `pipeline.py` | a geometric one must carry the `pts` it receives; run `selftest_augmentations` |
| page layout, distractors, box rules | `gen_synthetic.py`: `make_det`, `_fit_line` | boxes must stay inside the image; the `###` rule is for boxes under 8 px |
| label files, report, manifest | `gen_synthetic.py`: `write_labels`, `stage_report`, `write_manifest` | the trainer's `check_data` reads the manifest |
| format check, export | `check.py`, `export_to_trainer.py` | independent of the generator: they only read a finished run folder |

After any change that alters output for the same config and seed, bump `GENERATOR_VERSION` in `source\constants\ocr_constants.py` and run `selftest_synth`.

### 0.6 Augmentations: what they are, why we use them, and how to control them

**What is an augmentation?** A clean synthetic image looks too perfect. Real photos and scans are blurry, noisy, tilted, badly lit and compressed. An
*augmentation* is one small "damage" step applied to the finished image, so the model also practises on imperfect pictures. This project has **15** of them. Each one can be switched on or off and
tuned in `source\config\cfg_synth.yml`. The code lives in `source\core\augmentations\`.

**Two families, one important difference.**

| | Photometric | Geometric |
|---|---|---|
| Changes | colours, sharpness, brightness (pixels stay where they are) | the *position* of pixels (rotate, stretch, warp, crop) |
| Effect on labels | none: text and boxes are still exactly where they were | the text moves, so the labels must move with it |
| How this project handles labels | nothing to do | every geometric step also moves a list of points (the text corners) and the generator rewrites the boxes from them |
| Default | **on** (presets `mild` / `medium` / `heavy`) | **off** in every preset; you switch each one on yourself |
| Count | 10 | 5 |

**All 15, in the order they are applied** (geometric first, then photometric: the camera "sees" the tilted page, then adds its own noise).

| # | Name | Family | What it imitates | Main settings (default) | Notes |
|---|---|---|---|---|---|
| 1 | `scaling` | geometric | zoom in/out, a stretched or squeezed print | `scale_x` [0.85, 1.15], `scale_y` [0.85, 1.15], `keep_aspect` false | different x/y factors change the shape of letters; use `keep_aspect: true` for a uniform zoom |
| 2 | `rotation` | geometric | a slightly tilted page | `max_angle` 3.0 degrees | the canvas grows so nothing is cut; new corners are filled with the background's average colour |
| 3 | `perspective` | geometric | a camera looking from the side | `strength` 0.04 (max 0.3) | each image corner moves by up to `strength` x the image size |
| 4 | `random_crop` | geometric | loose framing, text near the edge | `max_fraction` 0.08 | trims margins only; it never cuts into text (it uses the text corners to stay clear) |
| 5 | `elastic` | geometric | wavy paper, rubber-sheet distortion | `alpha` 4.0 px, `cell` 24 px | `alpha` = biggest push, `cell` = size of one wave; **not allowed for detection pages with boxes** |
| 6 | `gaussian_blur` | photometric | out-of-focus camera | `sigma` [0.3, 1.2] | small crops cap the blur automatically |
| 7 | `motion_blur` | photometric | a shaky hand | (probability only) | 5x5 line kernel, random direction |
| 8 | `shadow` | photometric | uneven lighting | `strength` [0.15, 0.55] | a smooth dark ramp across the image |
| 9 | `ink_bleed` | photometric | worn or bleeding print | (probability only) | thickens or thins strokes by 1 px; skipped on crops under 28 px high |
| 10 | `gaussian_noise` | photometric | camera sensor grain | `sigma` [3, 12], `color_prob` 0.3 | `color_prob` = chance the noise differs per colour channel |
| 11 | `speckle` | photometric | dust, scanner dirt | `fraction` [0.0005, 0.01] | share of pixels turned black or white |
| 12 | `low_resolution` | photometric | a small image blown up | `scale` [0.55, 0.85] | shrinks to this share of the size, then enlarges |
| 13 | `jpeg` | photometric | compression artefacts | `quality` [35, 90] | lower quality = stronger blocks |
| 14 | `brightness_contrast` | photometric | too dark / too flat | `contrast` [0.75, 1.15], `brightness` [0.8, 1.18] | 1.0 = unchanged; `[1, 1]` leaves one of them alone |
| 15 | `fade` | photometric | faded print | `amount` [0.2, 0.5] | pulls colours toward the image's average |

Every augmentation also has `prob` (chance that it fires on an image that is augmented at all). Print the live list with defaults:
`.\.venv\Scripts\python.exe -m source.core.gen_synthetic --list-augmentations`.

**How an image goes through the pipeline** (this is `Pipeline.apply` in `source\core\augmentations\pipeline.py`).

```text
   finished image (text + background already drawn)
        |
   GATE      one coin flip with chance  <stage>.augment_prob   (default 0.7)
        |        heads -> continue          tails -> the image stays perfectly clean
        v
   for each ENABLED geometric augmentation, in order:   one coin flip with ITS OWN prob, then apply it
        scaling -> rotation -> perspective -> random_crop -> elastic
        (the text corners are moved together with the pixels)
        |
   recognition only: is the result wider than the trainer's input allows (max_squeeze)?  yes -> throw the geometric part away
        |
   for each ENABLED photometric augmentation, in order:  one coin flip with ITS OWN prob, then apply it
        gaussian_blur -> motion_blur -> shadow -> ink_bleed -> gaussian_noise -> speckle
        -> low_resolution -> jpeg -> brightness_contrast -> fade
        v
   saved image
```

Think of `augment_prob` as "how often does an image get damaged at all", and each `prob` as "given that it is damaged, how likely is this particular damage".

**Where the settings come from: `noise_level` chooses the source.** `rec:` and `det:` in `cfg_synth.yml` each have their own `noise_level` and their own `augmentations:` table.

```text
   <stage>.noise_level
        |
        +-- custom   (the default in cfg_synth.yml)  -->  the stage's own `augmentations:` table, exactly as written
        |
        +-- off | mild | medium | heavy  ----------->  a ready-made bundle from presets.py;  the table is IGNORED
```

The table lists **all 15 augmentations, one row each, with every setting written out**. As shipped, the 10 photometric rows hold the numbers of the `medium` preset and the 5 geometric rows are `enabled: false`:

```yaml
synth:
  rec:
    noise_level: custom
    augmentations:
      rotation:       {enabled: false, prob: 0.5, max_angle: 3.0}                    # geometric: off until enabled: true
      gaussian_blur:  {enabled: true,  prob: 0.45, sigma: [0.3, 1.2]}                # photometric: on
      jpeg:           {enabled: true,  prob: 0.45, quality: [35, 90]}
      # ... 12 more rows, see source/config/cfg_synth.yml
```

To change something you edit the numbers in that row, for example:

```yaml
      rotation:       {enabled: true,  prob: 0.4, max_angle: 4.0}                    # switched ON, stronger tilt
      jpeg:           {enabled: false, prob: 0.45, quality: [35, 90]}                # switched OFF
      gaussian_blur:  {enabled: true,  prob: 0.45, sigma: [1.0, 2.0]}                # stronger blur
```

Rules that explain every surprise:

- **Nothing happens unless `noise_level: custom`.** With `mild`, `medium`, `heavy` or `off` the table is ignored on purpose, so a preset name can never half-override your numbers. If you edit the table and see no change, check `noise_level`.
- **`enabled` decides on or off.** A row without `enabled: true` is off, even if it has a `prob`. A row you delete is off. A setting you delete from a row falls back to the built-in default.
- **`prob`** is the chance (0 to 1) that this augmentation fires on an image that is augmented at all. **`prob: 0`** keeps the row on but it never fires; **`enabled: false`** removes it. Both give clean images for that effect.
- **`rec` and `det` are independent.** To use the same settings for both, copy the rows (the `det` table has the same 15 rows).
- **The command line wins for one run:** `--noise-level mild|medium|heavy|off` uses that preset for both stages; `--noise-level custom` uses the tables.
- **`synth.augmentations`** (one shared table) no longer exists; if it is non-empty the run stops and tells you where to put the table.
- Mistakes are caught before any image is made: an unknown name, an unknown setting, a range written backwards (`[90, 40]`), a value outside its safe limits, or `prob` above 1 all stop the run with a clear message.

**Why geometric augmentations are special for each model.**

| Sample | Points that follow the picture | What is guaranteed |
|---|---|---|
| Recognition crop | the 4 corners of the ink box | `random_crop` never cuts into the text; rotation and perspective grow the canvas so no letter leaves the image; a result that becomes too wide is dropped |
| Detection page, boxes on | every corner of every text box | boxes are rewritten from the moved corners and kept inside the page; a box that shrinks below 8 px becomes `###` (ignore) |
| Detection page, boxes off | none | `random_crop` is refused (nothing protects the text); `elastic` is allowed |

`elastic` is refused for detection pages with boxes because a wavy warp bends straight box edges: four corners can no longer describe the text exactly. The generator stops with a message instead of writing wrong boxes.

**Should I switch geometric augmentations on at all?** Guidance, not a measurement:

- The trainer (PaddleOCR) already applies its own geometric augmentation while training (`RecAug` and friends). Adding more here *stacks* on top of it. Start with them **off**, compare results on real data, then add a little.
- They help most when your **real** images are tilted, photographed at an angle or loosely cropped. For clean scans keep them off.
- For detection, a small `perspective` and `scaling` teach the detector to find text at different sizes and viewpoints. The block rotation (`det.max_rotation`) already tilts every text block.
- Keep ranges modest. Large angles or strong `elastic` make Bengali conjuncts hard to read, and then the label says one thing while the image shows another.

**How to choose values from your real data** (suggested starting points, not measured results).

| Your real images are | Suggested start |
|---|---|
| clean scans | `noise_level: mild` (no geometric) |
| phone photos of documents | `noise_level: custom`; in the table: `rotation` `enabled: true` (max_angle 3), `perspective` `enabled: true` (strength 0.05), higher `prob` for `gaussian_noise` and `jpeg` (a preset such as `heavy` ignores the table, so it cannot be combined with geometric rows) |
| old or faded print | `noise_level: custom`; in the table: `fade` and `ink_bleed` with a higher `prob` (for example 0.4) |
| screenshots | `noise_level: custom`; in the table: `shadow` and `motion_blur` `enabled: false` |

**How to verify what you set.**

1. `--list-augmentations` prints every name with its defaults.
2. `--preview 12` (recognition) or `--stage det --preview 6` (detection) draws samples into `source\output\_preview\`. The detection preview draws the boxes in red, so you can check they still hug the text after geometric augmentation.
3. `generation_report.txt` in every run lists where the settings came from (the table or a preset) and every augmentation that was on, with its numbers.
4. `.\.venv\Scripts\python.exe -m source.core.selftest_augmentations` runs 37 checks: how the table and presets resolve, that the table shipped in `cfg_synth.yml` has all 15 rows in both stages and equals preset `medium`, validation, that moved corners still sit on the text, that `random_crop` never removes text, same seed = same pixels, and a real run with all geometric ones on.

**Compatibility.** The table shipped in `cfg_synth.yml` has exactly the numbers of preset `medium`, so the default output is what it was before augmentations became configurable. This was checked by generating the same small dataset (150 + 10 crops and 12 + 3 pages) before the change and after it:
the shipped config (`custom`), `--noise-level medium`, `--noise-level heavy` and `--noise-level mild` each gave 175 images and all label files byte-for-byte identical to the old output. So older runs stay reproducible, and `GENERATOR_VERSION` was not bumped.

## 1. Set up from an empty machine

Needs: Windows 10/11 x64, Python 3.12 (3.12.3 was used), internet for the downloads below.

```powershell
# 1.1 venv                                                                 verified: ran
python -m venv .venv
# 1.2 pinned packages (pip freeze of the working venv, see requirements.txt)  verified: ran
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# 1.3 UTF-8 mode (Bengali text through pipes and subprocesses)
setx PYTHONUTF8 1           # unverified: not run (it changes your user environment; applies to NEW shells only)
$env:PYTHONUTF8 = "1"        # same setting for the current shell; verified: ran
```

Activation is optional: every command below calls `.\.venv\Scripts\python.exe` directly. To activate anyway:
`.\.venv\Scripts\Activate.ps1` (**unverified: not run**; if PowerShell blocks scripts use the direct path).

### fribidi fix (required on Windows)

The Pillow wheel bundles libraqm (Bengali conjunct shaping) but needs a FriBiDi DLL; without it
`PIL.features.check("raqm")` is `False` and the generator refuses to run. Source: conda-forge package
`fribidi-1.0.18-hfd05255_0` (win-64, 67,992 bytes), SHA-256 `beb4dad871f0e1fcfb088698ec08898bca9f4b0b385053aafafe4eee352654b5`.
The DLL goes **inside the venv**, plus a `.pth` file that puts that folder on `PATH` at interpreter start. Both are needed: a
venv's `python.exe` is a launcher for the base `python.exe`, so a DLL next to the venv's exe is not found, and
`os.add_dll_directory` does not work for it (tested); plain `PATH` does.

```powershell
# verified: ran (in a throwaway venv, 2026-11-18)
$work = Join-Path $env:TEMP "fribidi_dl"
New-Item -ItemType Directory -Force $work | Out-Null
Invoke-WebRequest "https://conda.anaconda.org/conda-forge/win-64/fribidi-1.0.18-hfd05255_0.conda" -OutFile "$work\fribidi.zip"
if ((Get-FileHash "$work\fribidi.zip" -Algorithm SHA256).Hash.ToLower() -ne "beb4dad871f0e1fcfb088698ec08898bca9f4b0b385053aafafe4eee352654b5") { throw "SHA-256 mismatch: do not use this file" }
Expand-Archive "$work\fribidi.zip" "$work\x" -Force
tar -xf "$work\x\pkg-fribidi-1.0.18-hfd05255_0.tar.zst" -C $work Library/bin/fribidi-0.dll
Copy-Item "$work\Library\bin\fribidi-0.dll" ".\.venv\Scripts\fribidi-0.dll"
Set-Content -Path ".\.venv\Lib\site-packages\fribidi_path.pth" -Encoding ascii -Value 'import os, sys; os.environ["PATH"] = os.path.join(sys.prefix, "Scripts") + os.pathsep + os.environ.get("PATH", "")'
.\.venv\Scripts\python.exe -c "from PIL import features; print(features.check('raqm'))"    # must print True
```

(`tar` is the Windows 11 built-in bsdtar, which reads `.zst`. The `.conda` file is a zip that holds a zstd-compressed tar.)

## 2. Inputs

| What | Where | Status |
|---|---|---|
| Fonts | `source\data\fonts\` (719 `.ttf`/`.otf` files copied from the old `bangla-fonts` collection; 278 pass the font policy) | present |
| Corpus | `source\data\corpus\*.txt`, UTF-8, one line per corpus line | `hf_train_lines.txt` (19,873 lines) built by the **trainer's** `build_corpus.py` from HF **train** transcripts only (see `Paddle_OCR\README.md`). This file is the only thing that crosses between the projects |
| Backgrounds | `source\data\backgrounds\` | optional; procedural backgrounds when absent |

### 2.1 What to collect for 100,000+ samples, and where to put it

You supply three kinds of raw material; the generator never modifies them. Put the files in these folders (paths come from `synth.fonts_dir`,
`synth.corpus_dir`, `synth.backgrounds_dir` in `source\config\cfg_synth.yml`, so you can point them elsewhere):

| What | Folder | Accepted format | How much for 100,000+ samples | Quality rules |
|---|---|---|---|---|
| **Text corpus** (the most important) | `source\data\corpus\` (any file name, subfolders searched) | `*.txt`, **UTF-8 without BOM**, one sentence or paragraph per line | roughly 50,000-100,000 distinct usable lines or more. Every line is reused about `samples x text share / lines` times; `check.py inputs --target N` computes it and warns above 5 | real Bengali sentences; English lines and natural mixed Bengali-English lines (names, addresses, brands); no markup, no `== headings ==` (dropped), no lines in other scripts (dropped), no copied dev/test page text (see below). Numbers, dates, money and random syllables are made by the generator, you need not supply them |
| **Fonts** | `source\data\fonts\` (subfolders searched) | `.ttf` / `.otf` (not `.ttc`, not zip) | the more families the better: at least 10 Bengali families, 30+ is comfortable (now 278 usable fonts in 133 families) | must contain real Unicode Bengali **and** a Bengali shaping table; legacy ANSI/Bijoy fonts (SutonnyMJ, `... MJ`) are rejected even for English. Plain English fonts can go in `synth.latin_fonts_dir` (optional) |
| **Backgrounds** (optional) | `source\data\backgrounds\` | `.png .jpg .jpeg .bmp .webp` | 20-200 real paper / wall / sign / screen photos | at least 640x480 (smaller ones are enlarged and blur); **no text in them**, because unlabeled text in a background teaches the detector that real text is background. Text is drawn on a random crop of one of them. Used for `synth.backgrounds_share` of the images (default 0.3, set 1.0 for always); procedural backgrounds fill the rest, and an empty folder is fine. Helps detection pages most |

**Current state (read by `check.py inputs`):** corpus = one file, 19,716 usable distinct lines (19,414 Bengali, 18 English, 284 mixed), so 100,000 samples
would reuse each line about 3.9 times and English would repeat heavily; the missing material is English and mixed text. Fonts are sufficient; no backgrounds yet.

**Never put text from the locked test split into the corpus, and keep dev pages out of it as well.** The corpus file made by `build_corpus.py` uses train rows
only; anything else you add must be checked against that rule by you, because a model that was trained on the text of a page it is later tested on gives
meaningless scores.

**Licences are yours to check**: nothing here downloads text or fonts for you.

**Size and time.** Measured: 10,000 recognition crops took 26 s with 4 workers and 170 MB (about 17 KB per crop). **Estimates, not measured at that size:**
100,000 crops about 4-5 minutes and 1.7 GB; one detection page about 150 KB, so 10,000 pages about 1.5 GB; time per page not measured at scale. The generation
report (`generation_report.txt`) lists the seconds of the run.

**Recipe for a 100,000-sample recognition set** (after filling the folders):

```powershell
.\.venv\Scripts\python.exe -m source.core.check inputs --target 100000                        # 1. are the inputs usable? (read-only)
.\.venv\Scripts\python.exe -m source.core.gen_synthetic --stage rec --preview 12              # 2. look at source\output\_preview\rec.png
.\.venv\Scripts\python.exe -m source.core.gen_synthetic --stage rec --rec-count 100000 --run-name rec100k_v1   # 3. generate
.\.venv\Scripts\python.exe -m source.core.check run rec100k_v1                                # 4. is the output in the right format?
.\.venv\Scripts\python.exe -m source.core.export_to_trainer --run rec100k_v1                  # 5. copy to Paddle_OCR (checksummed, never overwrites)
```

Steps 1 and 4 and the same commands for a 300 + 40 sample run were executed (**ran**); the 100,000-sample generation itself has **not** been run.

## 3. Choosing what to generate: recognition, detection, boxes on or off

Everything is switched in `cfg_synth.yml` (the command-line flags override it for one run):

| Setting | Values | Effect |
|---|---|---|
| `synth.stages.rec` | `true` / `false` | make recognition crops: `rec_train.txt`, `rec_val.txt` |
| `synth.stages.det` | `true` / `false` | make detection pages: `det_train.txt`, `det_val.txt`, `det_layout.jsonl` |
| `synth.det.boxes` | `true` (default) / `false` | `true`: compute the 4 corner coordinates of every box and write them with its transcript (full PaddleOCR detection format). `false`: do not compute or write any coordinate; pages are drawn and each gets only its page transcript in `det_<split>_pages.txt` (`<image><TAB><JSON string>`, blocks ordered top to bottom) |
| `synth.rec.count`, `synth.det.count` (+ `val_count`) | numbers | how many samples; `--rec-count`, `--det-count` override |

| I want | `stages` | Command |
|---|---|---|
| data for the **recognizer** only | `{rec: true, det: false}` | `gen_synthetic --run-name X` (or `--stage rec`) |
| data for the **detector** only, with boxes and transcripts | `{rec: false, det: true}`, `det.boxes: true` | `gen_synthetic --run-name X` (or `--stage det`) |
| **both** models in one run (boxes + transcripts + coordinates for det, text crops for rec) | `{rec: true, det: true}` | `gen_synthetic --run-name X` (the default) |
| detection pages **without** coordinates | `det.boxes: false` or `--no-boxes` | `gen_synthetic --stage det --no-boxes --run-name X` |

A run with `det.boxes: false` is **not a detector training set** (`check.py` still accepts it as a valid page-transcript set, and the manifest records
`det_boxes: false`). `--stage` on the command line always wins over `synth.stages`. Verified: the stage and boxes switches, both label formats, `check.py`
on a boxes-on run (stand-in fonts, selftest) and a real-font run `demo_full_v1` (300 crops + 40 pages = 297 boxes train, with `det.boxes: true`); the
boxes-off mode was run only inside the selftest, not with real fonts.

Detection label example, from a real run (`source\output\demo_full_v1\det_train.txt`): one line is `synthetic/demo_full_v1/det/images/0000/train_0000000.jpg`
followed by a TAB and a JSON list; every item has `"transcription"` (the text, or `###`) and `"points"` (four `[x, y]` corners).
`--unit word` makes one box per word instead of per line (`--punct attach|split` decides what happens to the danda and quotes).

## 4. Checking the data: `check.py`

`source\core\check.py` is read-only (writes nothing, deletes nothing). Exit code 0 = no error, 1 = at least one error, 2 = it could not start.

```powershell
.\.venv\Scripts\python.exe -m source.core.check inputs [--target 100000]        # BEFORE generating
.\.venv\Scripts\python.exe -m source.core.check run <run-name or folder> [--sample 2000] [--deep]   # AFTER generating
```

| Mode | What it checks |
|---|---|
| `inputs` | **Corpus:** every `*.txt` is valid UTF-8; counts usable, blank, duplicate, heading, no-letter and foreign-character lines; Bengali / English / mixed split; length percentiles; whether `text_mix` has text for every kind it weights; how many times each line would be reused for `--target` samples. **Fonts:** raqm present (Bengali shaping), how many fonts are usable, Bengali families, why others are rejected. **Backgrounds:** every image opens, large enough. **Disk:** space needed against space free. **Config:** `validate_cfg` problems |
| `run` | `manifest.json` has every key; each label file matches its recorded checksum (an edited file fails); every line has a TAB, an image path that starts with `<prefix>/<run>/`, an image that exists and opens (a sample of `--sample` per file, all with `--deep`); **rec:** text is not empty, is normalized, is within `max_text_length` and fits the 40 CTC steps, crop height >= 8 px; **det:** valid JSON list, every box has non-empty `transcription` and at least 4 `[x, y]` points, non-zero size, inside the image; **pages:** the label is a JSON string; images listed twice; train/val text overlap; samples that failed all attempts |

Warnings do not fail the check (for example crops under 8 px wide, which are legitimate single-letter crops; crops much wider than the recognizer input;
text shared between train and validation; a corpus line reused more than 5 times). Findings on the existing data: `check run rec10k_v1` passes (2,000 of 10,000
train crops and all 500 validation crops opened; warnings: one crop 6 px wide, 29 texts in both train and validation); `check inputs --target 100000` passes with the
two English-text warnings above. After exporting, the trainer runs its own check (`Paddle_OCR` `check_data`), which also verifies the manifest.

## 5. Every command, in order

```powershell
# 5.1 selftests (stand-in fonts; --real-fonts also uses the fonts above; selftest_synth has 62 checks, 67 with --real-fonts)   verified: ran (both)
# selftest_augmentations (37 checks): augmentation switches, validation, geometry that carries points, a real run   verified: ran
.\.venv\Scripts\python.exe -m source.core.selftest_synth
.\.venv\Scripts\python.exe -m source.core.selftest_synth --real-fonts
.\.venv\Scripts\python.exe -m source.core.selftest_augmentations
.\.venv\Scripts\python.exe -m source.utils.selftest.selftest_labels          # exact label rules, 59 checks
.\.venv\Scripts\python.exe -m source.utils.selftest.selftest_shared          # needs the sibling Paddle_OCR folder

# 5.2 are fonts and corpus usable? writes nothing                                               verified: ran
.\.venv\Scripts\python.exe -m source.core.gen_synthetic --check-inputs

# 5.2a stricter check of corpus, fonts, backgrounds, config and disk, with a reuse estimate for your target size; writes nothing   verified: ran
.\.venv\Scripts\python.exe -m source.core.check inputs --target 100000

# 5.3 look at every usable font (writes source\output\_preview\fonts_NN.png)                    unverified: not run in this layout (it overwrites the 11 font sheets in source\output\_preview)
.\.venv\Scripts\python.exe -m source.core.gen_synthetic --font-sheet

# 5.4 look at a contact sheet before generating (writes source\output\_preview\rec.png; overwritten each time)   verified: ran
.\.venv\Scripts\python.exe -m source.core.gen_synthetic --stage rec --preview 12

# 5.5 generate: 10,000 recognition lines, line mode, attach punctuation, no detection pages,
#     labels <= 30 code points (synth.rec.chars_max), 500 synthetic val lines (default); ~30 s
#     verified: ran (Git Bash, identical arguments; refuses to overwrite, so change --run-name to run it again)
.\.venv\Scripts\python.exe -m source.core.gen_synthetic --stage rec --rec-count 10000 --unit line --punct attach --noise-level medium --run-name rec10k_v1

# 5.5a recognition + detection (boxes, transcripts, coordinates) in one run: 300 crops + 40 pages      verified: ran (run name demo_full_v1)
.\.venv\Scripts\python.exe -m source.core.gen_synthetic --rec-count 300 --det-count 40 --run-name demo_full_v1

# 5.6 check a finished run against the PaddleOCR label formats; writes nothing                  verified: ran (rec10k_v1, demo_full_v1)
.\.venv\Scripts\python.exe -m source.core.check run rec10k_v1

# 5.6a manifest: read it; the trainer verifies it later (Paddle_OCR check_data)                verified: ran
Get-Content .\source\output\rec10k_v1\manifest.json

# 5.7 copy the run to the trainer (checksums, refuses to overwrite)    verified: ran (Git Bash, identical arguments)
.\.venv\Scripts\python.exe -m source.core.export_to_trainer --run rec10k_v1
```

Which data a run makes (recognition, detection, both, with or without coordinates) is set in `cfg_synth.yml` and described in section 3;
`--stage det --det-count 1000` makes detection pages only (**unverified at that size**: runs of 12 and 40 pages were verified). Word-level data: add `--unit word --punct split` or `--punct attach`
(selftested, no large run).

Every setting lives in `source\config\cfg_synth.yml` or on the command line; there is no notebook.

## 6. Run folder and manifest

Image paths inside the label files are `<synth.label_prefix>/<run>/...` (default prefix `synthetic`), so the run folder is copied to
`Paddle_OCR\source\data\synthetic\<run>\` without rewriting any label. Every run writes `manifest.json`:

| Field | Meaning |
|---|---|
| `normalization` | `nfc` or `precomposed` (the nukta form of ড় ঢ় য়); the trainer's `labels.nukta_form` must equal it |
| `unit`, `punct`, `seed`, `generator_version` | how the data was made (`punct` is the word-level policy, `split` or `attach`) |
| `stages`, `det_boxes` | which data the run holds (`rec`, `det`), and whether detection pages carry coordinates (`null` when there are no detection pages) |
| `rec_geometry` | copy of the trainer's `rec.image_height/image_width/max_text_length` that the generator used |
| `charset_size`, `charset_sha256` | characters of the recognition labels and a hash of the sorted set |
| `dictionary_sha256` | SHA-256 of the trainer's `rec_dict.txt` if `synth.dictionary_path` is set, else `null`; the trainer fails on a mismatch |
| `label_files_sha256` | checksum of every label file; `export_to_trainer.py` and `check_data.py` verify them |

`export_to_trainer.py` verifies the manifest, the label checksums and that every image exists, copies to `<dest>.partial`,
re-reads every file to compare checksums, writes `export_checksums.sha256`, and only then renames. It refuses to overwrite.

## 7. Layout and file structure

| Folder | What lives there |
|---|---|
| `source\config\cfg_synth.yml` | **the one file you edit**: generator settings (`synth:`), a copy of the trainer's recognition geometry (`rec:`), `paths.data_dir` |
| `source\core\` | `gen_synthetic.py`, `check.py`, `export_to_trainer.py`, `selftest_synth.py`, `selftest_augmentations.py` |
| `source\core\augmentations\` | the 15 image augmentations: `photometric.py`, `geometric.py`, `presets.py` (off / mild / medium / heavy), `pipeline.py` (settings, validation, applying) |
| `source\constants\` | `ocr_constants.py`, `shared_constants.py` (shared copy) |
| `source\utils\selftest\` | `selftest_labels.py`, `selftest_shared.py` (identical files in Paddle_OCR) |
| `source\utils\`, `source\constants\` | generator logic, shared copies, `fake_fonts` (self-test fixtures only) |
| `source\data\` | inputs: `fonts\`, `corpus\`, `corpus_preview_check\` (throw-away corpus), optional `backgrounds\` |
| `source\output\<run>\` | finished datasets: `rec\images`, `det\images`, label files, `meta_rec.tsv`, `det_layout.jsonl`, `generation_report.txt`, `manifest.json` |
| `reports\` | self-test work folders |

### File structure (what every script is for)

```text
Synthetic_data/
  README.md                this manual          CLAUDE.md  rules for the coding assistant
  requirements.txt         pinned venv (7 packages)
  .venv/                   own Python environment (Pillow with raqm after the fribidi fix)
  source/config/
    cfg_synth.yml          THE file you edit: synth settings, rec: copy of the trainer's geometry, paths.data_dir
  source/core/                         run as  python -m source.core.<name>
    gen_synthetic.py       the generator: --check-inputs, --font-sheet, --preview N, --stage rec|det|all, --run-name
    check.py               read-only format check: `inputs` before generating, `run <name>` after (section 4)
    export_to_trainer.py   verified copy of a finished run into Paddle_OCR\source\data\synthetic\<run> (never overwrites)
    selftest_synth.py      generator self-test (62 checks, 67 with --real-fonts)
    selftest_augmentations.py   augmentation self-test (37 checks)
    augmentations/         photometric.py, geometric.py (move text corners too), presets.py (noise_level), pipeline.py (read settings, validate, apply)
  source/constants/        ocr_constants.py (generator limits, GENERATOR_VERSION), shared_constants.py (shared copy)
  source/utils/            synth_text (corpus, text sampling), synth_render (fonts, drawing, backgrounds, polygon maths), common (paths, config), fake_fonts (self-test stand-in fonts only)
    text/unicode_text.py   shared copy
    selftest/              selftest_labels.py (exact label rules) and selftest_shared.py (shared files identical, no cross-project import); identical files in Paddle_OCR
  source/data/             INPUTS: fonts/ (719 files), corpus/hf_train_lines.txt, corpus_preview_check/ (throw-away), backgrounds/ (optional)
  source/output/<run>/     FINAL datasets: rec/images, det/images, rec_*.txt, det_*.txt, meta_rec.tsv, det_layout.jsonl, generation_report.txt, manifest.json
  source/output/_preview/  scratch pictures (rec.png, det.png, fonts_NN.png), overwritten by --preview / --font-sheet
  reports/                 self-test work folders
```

`reports\` and `source\output\_preview\` are the only places a command overwrites or removes anything by design.

## 8. `cfg_synth.yml` reference (every key)

Paths are relative to the project root. Precedence: command-line flag > this file. Every key below lives under `synth:` unless a section is named.

| Key | Meaning |
|---|---|
| `paths.data_dir` | image paths in label files are relative to this folder (`source/output`) |
| `rec.image_height`, `rec.image_width`, `rec.max_text_length` (top-level `rec:`) | hand-kept **copy** of the trainer's recognition geometry (`Paddle_OCR` `cfg_train.yml`); decides the widest crop and is written into the manifest |
| `output_root`, `run_name` | a run lands in `<output_root>/<run_name>/`; an existing folder is never reused (`--run-name`) |
| `label_prefix` | prefix of every image path in the label files; the exporter copies the run to `<trainer data>/<prefix>/<run>/` |
| `dictionary_path` | optional trainer `rec_dict.txt`; its hash goes into the manifest (null = not recorded) |
| `fonts_dir`, `latin_fonts_dir`, `exclude_fonts`, `dedupe_fonts`, `require_shaping` | font inputs and filters (section 2.1); `exclude_fonts` drops fonts by name fragment |
| `corpus_dir`, `max_corpus_lines`, `corpus_drop_foreign_chars`, `val_percent` | corpus input, cap on lines read, drop lines with characters outside the Bengali + ASCII + punctuation set, share of lines hashed into validation |
| `backgrounds_dir`, `backgrounds_share` | optional folder of real background photos (text is drawn on a random crop of one), and the chance (0-1, default 0.3) that a crop or page uses one instead of a procedural background; empty or missing folder = procedural only |
| `stages.rec`, `stages.det` | which data a run makes (section 3) |
| `seed`, `workers` | reproducibility seed; parallel processes |
| `nukta_form` | `nfc` or `precomposed`; **must equal** `labels.nukta_form` in the trainer's `cfg_train.yml` |
| `layout` | `run` (label files inside the run folder, default) or `flat` (at the data root; not for the exporter) |
| `unit` | `line` (one crop / box per text line) or `word` (one per word) |
| `punct` | word unit only: `attach` (marks stay with their word, default) or `split` (marks are their own units; tiny ones become `###`) |
| `word.punct_only_share` | with `split`: share of recognition crops that are one punctuation mark |
| `text_mix` | relative weights of `bengali`, `english`, `mixed`, `numeric`, `graphemes` (random syllables, keep small) |
| `rec.count`, `rec.val_count` | training and validation crops |
| `rec.chars_min`, `rec.chars_max` | label length in code points; keep `chars_max` at about 30 (CTC limit) |
| `rec.font_size` | pixel range of the font size |
| `rec.max_squeeze` | widest crop kept, as a multiple of the recognizer input aspect (320/48) |
| `rec.augment_prob`, `rec.noise_level` | share of crops augmented at all; `custom` = use the `rec.augmentations` table (default), or a preset `off` / `mild` / `medium` / `heavy` (the table is then ignored) |
| `rec.augmentations`, `det.augmentations` | the table of all 15 augmentations of that stage: one row each, `{enabled, prob, <settings>}`; only used when `noise_level: custom`; the old shared `synth.augmentations` is gone (part 0.6) |
| `det.count`, `det.val_count` | training and validation pages |
| `det.boxes` | compute and write box coordinates (true) or page transcripts only (false), section 3 |
| `det.image_width`, `det.image_height` | page size ranges |
| `det.blocks`, `det.lines_per_block` | text blocks per page, lines per block |
| `det.font_size` | pixel range; boxes under 8 px are ignored by detector training, so keep the minimum at 14 or more |
| `det.chars_max` | longest text line on a page |
| `det.max_rotation` | each block is rotated by a random angle within +-this many degrees (70% of blocks) |
| `det.distractors` | non-text lines, rectangles and ellipses per page (not labeled) |
| `det.augment_prob`, `det.noise_level` | as for recognition; `elastic` needs `det.boxes: false`, `random_crop` needs `det.boxes: true` |

## 9. Reference

### Synthetic data: what it is for, and what it is not

It is for **Bengali coverage** (conjuncts, rare letters and vowel signs), **font diversity**, **numeric fields**
(dates, phone numbers, prices, ids in Bengali and ASCII digits), cheap **detection pages**, and for exercising the whole
pipeline before real data exists. It cannot teach real camera noise, handwriting, damaged paper or the typography of your
real documents. Two risks to manage: the model memorizes the fonts you supplied, and text content follows your corpus,
so use a corpus close to your real documents.

- **Fonts.** Set `synth.fonts_dir` (currently `source/data/fonts`, subfolders searched, hidden folders such as `.git` skipped).
  Aim for 10 or more Bengali families. Each font is checked with `fontTools` and a test render:
  it must contain every Bengali consonant, vowel sign, digit, hasanta and nukta, draw them as distinct non-blank glyphs,
  and carry a Bengali shaping table (GSUB `bng2`/`beng`). Every line is drawn only with fonts that contain all its
  code points, so a label never names a letter the picture shows as an empty box.
  **Legacy ANSI/Bijoy fonts (SutonnyMJ and the many `... MJ` fonts) are rejected even for English**: they have no
  Unicode Bengali, and their ASCII codes draw Bengali-shaped glyphs, which would put Bengali letters under an English
  label (confirmed by rendering `Hello World 2024 Tk.` with them). Latin text is therefore drawn only with fonts that
  also carry real Unicode Bengali, or with plain Latin fonts you put in `synth.latin_fonts_dir`.
  Fonts are sampled **by family** (every family equally likely, then a random weight inside it), so a family shipped as
  dozens of weight/width files (Noto) does not dominate. Byte-identical copies are kept once. `synth.exclude_fonts`
  drops fonts by name fragment: use `--font-sheet` to look at every usable font, because a font can have all the glyphs
  and still shape conjuncts badly. `.ttc` collections are skipped.
- **Corpus.** UTF-8 `.txt`, one sentence or paragraph per line, any language mix (each line is classified by script).
  Lines are hashed into train/val, so a line cannot appear in both. `synth.text_mix` sets the share of `bengali`,
  `english`, `mixed` (always contains both scripts), `numeric` and `graphemes` (random syllables; not real language, keep it small).
- **Amount.** `synth.rec.count` / `synth.det.count` (and `val_count`) in `cfg_synth.yml`, or `--rec-count` /
  or `--det-count`. 10,000 and 20,000 are just numbers you type.
- **Output.** Images in `source/output/<run>/{rec,det}/images/`, plus `meta_rec.tsv` (kind, fonts, size per crop),
  `det_layout.jsonl` (which boxes share a line) and `generation_report.txt` (counts, label lengths, crop aspect ratios, font usage,
  rare characters) and `manifest.json` in the run folder. Label files are in exactly the real-data format.
  **Nothing is overwritten**: an existing run folder stops the run before any file is written.
- **Augmentation / noise.** Full explanation, all 15 augmentations and examples: part 0.6. In short: `noise_level` per stage picks a preset: `off`, `mild` (light blur, grain, JPEG),
  `medium` (adds uneven lighting, dust, ink bleed, faded print), `heavy` (strong blur/grain/JPEG, motion blur, shadows, speckles);
  `augment_prob` is the share of images touched at all. On top of the preset, `augmentations:` in `cfg_synth.yml` switches single augmentations on or off and sets their strength.
  The five geometric ones (scaling, rotation, perspective, random_crop, elastic) are off in every preset; when on, they move the text corners with the picture.
  PaddleOCR's own `RecAug`/`RecConAug` add geometry and colour changes at training time too (each branch has probability 0.4 in v3.7.0). Choose the level from your real
  images: clean scans `mild`, phone photos or old print `heavy`; look at `--preview` for each.
- **Reproducible.** Every sample derives from `(seed, stage, split, index)`; one worker or many gives byte-identical output.


### Word-level units (`--unit word`, `synth.unit: word`)

`unit: line` (default) makes one crop and one polygon per text line. `unit: word` makes one crop per word and one polygon
per word. The polygon is the tight box around the **rendered ink** of that word, so it contains the headline (matra) and
every mark below the baseline; this was checked on rendered pixels (30 pages with the real Bengali fonts: 0 ink pixels
outside any polygon, no polygon without ink). Everything else is unchanged:
font coverage per word, `normalize_label`, the hashed corpus split, no overwrites. `det_layout.jsonl` (run folder) records
which words share a line, for `check_reading_order`.

`--punct` decides what happens to the danda, comma, quotes and brackets around a word; **the default is `attach`**, the same
default as `rebuild_page(punct="attach")` below (one constant, `DEFAULT_PUNCT`; the two settings mean different things: one decides
what a crop or polygon contains, the other how recognized words are joined into text). `generation_report.txt` repeats this
table with the numbers measured in that run:

| | `attach` (default) | `split` |
|---|---|---|
| one unit is | the word alone; marks are separate units | a word with its marks ("দেশ।") |
| detection | a mark polygon under 8 px on a side is written as `###` and ignored by DB training, so marks are never learned as text (measured on 28 pages: 54 of 70 punctuation polygons) | no tiny boxes |
| recognition label | the same word has one label whatever follows it; a small share of crops (`synth.word.punct_only_share`) are a lone mark | word + mark must be read together |
| page text | the danda must be reassembled by the reading-order helper, and only if the detector finds it | the danda arrives glued to its word |
| main risk | at inference a detector box that absorbs a neighbouring danda gives the recognizer an input it never saw in training | the label vocabulary multiplies (word x mark) |

What is not known: how often a trained detector's boxes absorb an adjacent danda. Run `eval_pages.py` once per policy on
real pages to decide. Punctuation split off from a word is only the leading and trailing marks; marks inside a token
(`3.14`, `১২/০৮/২০২৪`, `www.a.com`) stay. `%`, `৳`, `$`, `₹` stay attached to numbers.

## 10. Things that bite you

- **Augmentation surprises** (details in part 0.6).
  If you edit the `augmentations:` table and nothing changes, check `noise_level`: only `custom` reads the table; `mild`, `medium`, `heavy` and `off` ignore it on purpose.
  A row such as `rotation: {prob: 0.4, max_angle: 4}` without `enabled: true` stays off.
  Geometric augmentations stack on top of the trainer's own `RecAug`; too much tilt or elastic makes Bengali conjuncts unreadable while the label stays the same.
  `elastic` is refused for detection pages with boxes, `random_crop` for detection pages without boxes (the run stops with a message, nothing is written).
  A recognition crop that becomes too wide after geometry loses the geometry (not the crop). If you set a very high `scale_x`, most crops silently stay unaugmented geometrically: look at the preview.
- **Squeezed crops.** A crop wider than `image_width/image_height` is shrunk horizontally by the trainer, which hurts Bengali most.
  The generator never emits crops wider than `synth.rec.max_squeeze` times that aspect, computed from `rec:` in `cfg_synth.yml`
  (measured in the 10k run: 18% of crops are wider than the 320 px input at height 48). That `rec:` block is a hand-kept copy of the
  trainer's geometry; `check_data` warns when the manifest differs.
- **CTC step limit.** The trainer pools recognition features to 40 time steps; a label needs `length + adjacent repeated characters`
  steps, so keep `synth.rec.chars_max` at about 30 (the 10k run: longest label 30 code points, 35 CTC steps).
- **Pillow without raqm** draws Bengali conjuncts wrongly; the generator refuses to run (see the fribidi fix).
- **Corpus lines are printed lines**, not sentences: the HF transcripts break words at line ends with a hyphen, and English text is rare
  (17 English and 281 mixed lines), so English words in the crops come from a small vocabulary (490 words).
- **Status:** generator, its selftests and a 10,000-line run through `export_to_trainer.py` into the trainer's `check_data` were run
  (Windows, 2026-11-18). The previews were looked at by the assistant, not yet by you.
