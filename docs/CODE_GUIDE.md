# Code guide for new engineers

Written for: a junior engineer who knows basic Python but is new to OCR and to this project.
Goal of this guide: after reading it once (about 25 minutes) you understand **what the system does, why it is built this way, where every piece of code lives, and how to change it safely**.
Use `README.md` as the manual for commands and every setting; use this file to understand the *ideas and the code*.

How to read it: every part follows the same pattern. First **what** it is in plain words, then **why** it exists, then **how** it works, then a small example.
Everything here was read from the code in `source/`. Where something was not checked, section 15 says so.

---

## 1. The one-sentence version

> This project **draws fake pictures of text** (with known answers) so that a text-reading AI (PaddleOCR) has lots of practice material.

Because the program writes the text *before* it draws it, the answer is always 100% correct. That is the whole trick.

```text
   real life:       photo of a page --(human types the text, can make mistakes)--> label
   this project:    text  --(program draws it)-->  picture            label = the same text, always correct
```

## 2. Words you will see

| Word | Simple meaning | Example in this project |
|---|---|---|
| **OCR** | a program that reads text from an image | PaddleOCR |
| **Detector** | finds *where* text is on a page (draws boxes) | learns from `det_train.txt` |
| **Recognizer** | reads *what* one cropped line of text says | learns from `rec_train.txt` |
| **Label** | the correct answer that goes with an image | `বাংলাদেশ ২০২৪` |
| **Corpus** | a text file with many real sentences, one per line | `source/data/corpus/hf_train_lines.txt` |
| **Font** | a file that holds the shapes of letters | `source/data/fonts/*.ttf` |
| **Run** | one execution that creates one new dataset folder | `source/output/rec10k_v1/` |
| **Manifest** | a receipt (`manifest.json`) describing how a run was made | settings + checksums |
| **Augmentation** | one small "damage" step applied to a finished image (blur, noise, tilt ...) | `gaussian_blur`, `rotation` |
| **Photometric** augmentation | changes colours / sharpness; pixels stay where they are | blur, JPEG, noise |
| **Geometric** augmentation | moves pixels: rotate, stretch, warp, crop | rotation, perspective |
| **Preset** | a ready-made bundle of augmentation settings | `noise_level: medium` |
| **prob** | the chance (0 to 1) that something happens to an image | `prob: 0.45` = 45 % |
| **Polygon / box** | the 4 corner points around one line of text on a page | `[[150,326],[396,339],[393,388],[148,375]]` |
| **Seed** | a number that makes "random" choices repeatable | `seed: 2024` |

## 3. The system at a glance

```text
 WHAT YOU PROVIDE                 THE GENERATOR (this repo)                         WHAT COMES OUT
 ----------------                 -------------------------                         --------------

 corpus/*.txt   (sentences) ---+                                          +--> rec/images/*.png  + rec_train.txt, rec_val.txt
 fonts/*.ttf    (letter shapes)+--> gen_synthetic.py --> draws images --->+--> det/images/*.jpg  + det_train.txt, det_val.txt
 backgrounds/*  (photos, optional)+      ^                                +--> manifest.json  (receipt with checksums)
                                         |                                +--> generation_report.txt (numbers about the run)
                                cfg_synth.yml (settings)                             |
                                + command-line flags                                 v
                                                                          check.py  (is the output valid? read-only)
                                                                                     |
                                                                                     v
                                                                          export_to_trainer.py  (copy to Paddle_OCR, verify checksums)
                                                                                     |
                                                                                     v
                                                                          Paddle_OCR trains the models   (a SEPARATE project)
```

Two projects, one rule: **they never import each other's code.** They only exchange *files* (the corpus comes in, finished runs go out). Three files exist as identical
copies in both projects (see section 11).

## 4. Where the code lives

```text
Synthetic_data/
  source/
    config/cfg_synth.yml        <- the ONE settings file you edit
    core/                       <- programs you RUN
        gen_synthetic.py            the generator (the main program)
        check.py                    checks inputs before and a run after (read-only)
        export_to_trainer.py        copies a finished run to Paddle_OCR safely
        selftest_synth.py           the generator's own tests (62 checks)
        selftest_augmentations.py   the augmentation tests (37 checks)
        augmentations/              <- the 15 image augmentations (section 9)
            photometric.py              10 colour / sharpness effects
            geometric.py                5 position effects (they also move the text corners)
            presets.py                  the ready-made bundles off / mild / medium / heavy
            pipeline.py                 reads settings, validates them, applies them to an image
    utils/                      <- helper code the programs USE
        synth_text.py               decides WHAT text to write
        synth_render.py             decides HOW to draw it (fonts, text masks, backgrounds, polygon maths)
        common.py                   tiny helpers: project root, path and yaml loading
        fake_fonts.py               stand-in fonts, only for the self-test
        text/unicode_text.py        label cleaning (shared copy with Paddle_OCR)
        selftest/                   tests for label rules and shared files
    constants/                  <- fixed numbers (limits, GENERATOR_VERSION, label rules)
    data/                       <- INPUTS you provide (git-ignored)
    output/                     <- finished runs (git-ignored)
  docs/CODE_GUIDE.md            <- this file
```

Rule of thumb: **`core/` = verbs (do something), `utils/` = nouns and tools (be used).** `core/augmentations/` sits in `core/` because it is a pipeline of actions applied to every image.

## 5. Who calls whom

```text
 you type:  python -m source.core.gen_synthetic --stage rec --run-name X
                        |
                  gen_synthetic.py                      (the orchestrator: decides WHAT to make, not HOW to draw)
              /       |         |           \
      common.py  synth_text.py  synth_render.py   core/augmentations/
   (paths, yaml) (which text?)  (draw: fonts,      (damage the finished image:
                                 background)        blur, noise, tilt ...)
                       \            /
                      unicode_text.py  (clean the label so it is always written one way)
```

`check.py` and `export_to_trainer.py` do **not** call the generator. They only read a finished run folder. You can change one without touching the other.
`core/augmentations/` imports two small helpers from `synth_render.py` (`luminance`, `rotate_points`), and `synth_render.py` imports nothing from it: dependencies point one way only.

## 6. What happens when you run the generator

Command: `python -m source.core.gen_synthetic --stage rec --rec-count 20000 --run-name rec20k_v1`

```text
 STEP 1  main()               read cfg_synth.yml, copy it, apply your flags to the COPY (the file itself is never changed)
 STEP 2  prepare()            validate settings (including the augmentation settings) -> scan fonts (FontBank) -> read corpus (Corpus)
                              -> build one TextSampler per split.   Nothing is written to disk yet; bad input stops here with a clear message
 STEP 3  run_generation()     refuse if the run folder already exists -> create it
 STEP 4  run_jobs()           make a list of jobs [("train",0), ("train",1) ... ("val",499)]
                              hand them to a pool of worker processes (synth.workers = 4)
                              each worker starts by calling init_state(): fonts, samplers, and the augmentation Pipelines (one for rec, one for det)
 STEP 5  make_rec(job)        each worker turns one job into one image + one label  (section 7)
 STEP 6  write_labels()       put all labels into rec_train.txt / rec_val.txt, sorted so the file is the same for 1 or 4 workers
 STEP 7  write_manifest()     compute checksums of the label files -> manifest.json;  write generation_report.txt
                              (the report also lists the final augmentations used)
```

Why a pool of workers? Drawing 20,000 images one by one is slow; 4 processes draw 4 at once. Each worker has its own copy of the font list and of the augmentation pipeline.

## 7. How ONE recognition image is made (`make_rec`)

Think of it as a small assembly line. If any station fails, the sample is thrown away and **retried with new random text** (up to a limit).

```text
 [1 PICK TEXT]   TextSampler: choose a kind (bengali / english / mixed / numeric / graphemes) by the weights in text_mix,
       |         then cut a random run of whole words out of a random corpus line
       v
 [2 CLEAN]       normalize_label(): one spelling for the nukta letters, no invisible junk characters
       |
       +--> too long (more than chars_max = 30 characters)?        throw away  ("too_long")
       +--> too hard for the model's 40 time-steps (fits_ctc)?     throw away  ("ctc_unalignable")
       v
 [3 PICK FONT]   FontBank.plan(): choose a font FAMILY at random, then one weight of it.
       |         The font must contain EVERY character of the text, otherwise another font is tried; none fits -> throw away
       v
 [4 DRAW INK]    draw_mask(): Pillow + raqm shape the text (Bengali conjuncts join correctly) -> a black/white "ink mask"
       |         cropped tight around the ink
       +--> picture too wide for the model's input?   drop the LAST WORD and draw again
       v
 [5 BACKGROUND]  make_background(): with probability backgrounds_share use a random crop of YOUR photo, else a procedural paper-like one
       v
 [6 COLOUR]      pick_fg(): choose an ink colour with strong contrast against the background, paste the ink
       v
 [7 AUGMENT]     Pipeline.apply(): geometric augmentations (if you switched any on) then photometric ones (blur, grain, JPEG ...).
       |         The ink box corners travel with the picture, so the text can never be cut off.
       v
 [8 SAVE]        write the PNG; return the label text  ->  later one line in rec_train.txt:   <image path> <TAB> <text>
```

### Tiny worked example (made-up numbers)

```text
 corpus line : "ঢাকা বাংলাদেশের রাজধানী এবং বৃহত্তম শহর।"
 [1] cut      : "বাংলাদেশের রাজধানী"          (whole words, 18 characters)
 [2] clean    : same (already clean)
 [3] font     : family "Noto Sans Bengali", weight Regular  (covers every character)
 [4] ink mask : 310 x 52 pixels
 [5] background: 30% chance -> your photo crop, else a plain paper colour
 [7] augment  : light blur + JPEG
 [8] label line: synthetic/rec20k_v1/rec/images/0000/train_0000007.png<TAB>বাংলাদেশের রাজধানী
```

(The numbers are illustrative; the logic is from `make_rec`.)

## 8. How ONE detection page is made (`make_det`)

A detector needs a whole page with several pieces of text and their positions.

```text
 random page size (e.g. 900 x 700)  ->  background  ->  draw 0-6 "distractors" (lines / rectangles / ellipses with NO label)
 repeat 1-5 times (text blocks):
     choose a font size and a favourite font   ->  make 1-6 text lines with _fit_line()
     stack the lines (left / centre / right aligned) into one block image
     measure the TIGHT INK BOX of each line (from the drawn pixels)
     rotate the block a little (70% of the time, up to +-4 degrees) and rotate the box corners the same way
     find a free spot that does not overlap earlier blocks (25 tries, else skip this block)
     paste the block; a box smaller than 8 pixels is labelled "###" (= "ignore")
 AUGMENT the whole page: Pipeline.apply() gets every box corner; if a geometric augmentation fired, _refresh_boxes() writes the moved
     corners back into the labels (kept inside the page; boxes that became smaller than 8 px turn into "###")
 save JPG
 label = a JSON list:  [{"transcription": "...", "points": [[x,y],[x,y],[x,y],[x,y]]}, ...]
```

Why distractors? So the detector also learns what is **not** text.
Why is the box measured from pixels? A font's official box can cut off the Bengali headline (matra) or marks below the baseline. Measuring the real ink avoids that.

## 9. Augmentations: the idea and the code

### 9.1 What and why

A freshly drawn image is too clean. Real images are blurry, noisy, tilted, badly lit, compressed. An **augmentation** damages the finished image a little, so the model learns to read imperfect pictures too.
There are **15**, in two families:

```text
   PHOTOMETRIC  (10)   change COLOURS / SHARPNESS.   pixels stay where they are      -> labels need no change     ON by default (presets)
   GEOMETRIC    (5)    change POSITIONS.             pixels move (rotate, warp ...)  -> labels must move too     OFF by default
```

Photometric: `gaussian_blur`, `motion_blur`, `shadow`, `ink_bleed`, `gaussian_noise`, `speckle`, `low_resolution`, `jpeg`, `brightness_contrast`, `fade`.
Geometric: `scaling`, `rotation`, `perspective`, `random_crop`, `elastic`.
The table with what each one imitates and its settings is in `README.md` part 0.6 (and `--list-augmentations` prints it).

### 9.2 The files

```text
 core/augmentations/
   presets.py      PRESETS = {off, mild, medium, heavy}  each is {augmentation name: its settings}
   photometric.py  10 functions   fn(img, rng, np_rng, p) -> img                     + SPECS list
   geometric.py     5 functions   fn(img, pts, rng, np_rng, p, fill) -> (img, pts)   + SPECS list
   pipeline.py     build_pipeline(cfg, stage)  ->  Pipeline        validate_augmentations(cfg) -> problems
                   Pipeline.apply(img, rng, np_rng, pts, fill, max_aspect) -> (img, pts, moved)
```

Words in those signatures: `img` = the picture; `rng` = this sample's random generator (see section 12); `np_rng` = numpy's random generator, only for per-pixel noise;
`p` = the settings of this one augmentation (a dict such as `{"prob": 0.45, "sigma": [0.3, 1.2]}`); `pts` = a list of `(x, y)` points that must follow the picture;
`fill` = colour for new canvas created by rotation or perspective.

`SPECS` is a list of `(name, function, default settings)`. It is a **registry**: the one place where "an augmentation exists". The pipeline, the validator, `--list-augmentations`
and the tests all read it, so adding an entry there is enough for the rest to know about it.

### 9.3 From yml file to a working Pipeline

`rec:` and `det:` in `cfg_synth.yml` each have a `noise_level` and an `augmentations:` table (all 15 rows, every setting written out, so you can see and edit every number).

```text
  cfg_synth.yml                                  (you edit this)
      |
  validate_augmentations(cfg)                    at prepare(): unknown name? backwards range? value outside safe limits? elastic with boxes?  -> stop with a message
      |
  build_pipeline(cfg, "rec")  /  ("det")         at init_state(), once per worker process and stage
      |
      +-- noise_level == "custom"   ->  read the stage's table: a row counts only with  enabled: true;  missing settings use the defaults in SPECS
      +-- noise_level == a preset   ->  read PRESETS[...] from presets.py;  the table is ignored
      |
      |   then keep only the enabled ones, in the fixed order  ->  list of Step(name, function, settings)
      v
  Pipeline(steps, gate = <stage>.augment_prob, source = "where the settings came from")
      |
  make_rec / make_det call  pipeline.apply(...)  for every image
```

Why one source at a time (table OR preset) and not "preset plus overrides"? Layering looks flexible but hides the final numbers: you would have to add up three places in your head. With one source, what you read in the
table is exactly what runs. `generation_report.txt` repeats the final list of every run.

Why build it once and not per image? Reading and combining settings per image would be slow and repeat the same work 20,000 times.

### 9.4 What `Pipeline.apply` does for one image

```text
  steps empty?  or  coin flip (gate) says "leave it clean"      ->  return the image untouched
  for each geometric step:  coin flip with its own prob  ->  img, pts = step.fn(...)
  recognition only:  result too wide for the model?  ->  undo all geometric steps
  for each photometric step: coin flip with its own prob ->  img = step.fn(...)
```

### 9.5 Points that follow the picture (the key idea of geometric augmentation)

A box around the word is just numbers (corner coordinates). If we rotate the picture but not the numbers, the box no longer matches the text and the label is **wrong**. So every geometric function
receives the points, moves them exactly like the pixels, and returns both.

Small computed example: `scaling` makes a 200 x 50 picture 300 x 50 (x factor 1.5, y factor 1.0). A box corner at (190, 8) moves to (190 x 1.5, 8 x 1.0) = (285, 8). The picture and the point stay in agreement.

What the points are:

| Sample | The points | The rule they enforce |
|---|---|---|
| recognition crop | the 4 corners of the ink box | `random_crop` may only trim outside them; the text is never cut off |
| detection page | every corner of every text box (4 per box) | afterwards `_refresh_boxes()` writes them into the labels, clamps them inside the page, and re-decides `###` |
| detection, boxes off | none | nothing to protect, so `random_crop` is refused and `elastic` is allowed |

How each geometric function keeps its promise: `rotation` and `perspective` **enlarge** the canvas (nothing leaves the image) and fill the new corners with the background's average colour;
`scaling` just resizes; `random_crop` computes the allowed trim from the points; `elastic` pads the image first and cannot move polygons exactly, so it is refused for detection boxes.
`perspective` uses a *homography* (the 8-number formula that maps a flat picture onto a tilted view); the same formula moves the points.

### 9.6 Why this design (decisions you might question)

| Decision | Reason |
|---|---|
| Geometric augmentations are OFF in every preset | the trainer already applies geometric augmentation; stacking both can be too much. You opt in per augmentation |
| Geometric first, photometric second | a real camera sees the tilted page first and then adds its own noise and compression |
| One `prob` per augmentation plus one gate | the gate says "is this image damaged at all", each `prob` says "which damage"; both are easy to reason about |
| A table row only counts with `enabled: true` | so a half-written row cannot silently turn on an effect you did not intend |
| The presets (`mild`, `medium`, `heavy`, `off`) still work, and the shipped table equals `medium` | old configs and old runs keep their meaning; a test checks that table and preset agree |
| The registry (`SPECS`) | one list to extend; validation, docs and tests follow |

### 9.7 Add a new augmentation (checklist)

1. Write the function in `photometric.py` (`fn(img, rng, np_rng, p) -> img`) or `geometric.py` (`fn(img, pts, rng, np_rng, p, fill) -> (img, pts)`). Take every random number from `rng` / `np_rng`.
2. Add `("my_name", my_function, {"prob": ..., <settings>})` to that file's `SPECS`, at the position where it should run.
3. Add safe limits for every setting in `LIMITS` in `pipeline.py` (otherwise nobody can mis-set it without an error, but nothing stops absurd values).
4. Decide if a preset should switch it on. If you add it to a preset, output changes for that preset: bump `GENERATOR_VERSION`. If it is opt-in only, nothing else changes.
5. Add checks to `selftest_augmentations.py` (geometric: points must still sit on the content). Run it.
6. Document it: the comment block in `cfg_synth.yml` and the table in `README.md` part 0.6.

## 10. Two ideas that are easy to miss (everywhere in the code)

**A. Every sample is reproducible.** Each sample gets its own random generator seeded with the text `"<seed>:<stage>:<split>:<index>:<attempt>"` (function `_rng`).
Same settings + same seed = the same files, byte for byte, whether you use 1 worker or 8.
*Practical rule:* when you add something random, take it from the `rng` you were handed. Never use the global `random` module: it silently breaks reproducibility.

**B. Train and validation never share a sentence.** A corpus line goes to validation when `crc32(line) % 100 < val_percent`. The same line always lands on the same side.
Synthetic validation files are only a debugging signal. The real model is judged on *real* data.

## 11. Rules that protect you (do not break these)

| Rule | Why |
|---|---|
| Never put text from the **test split** (or dev pages) into the corpus | otherwise the model "studies the exam" and scores mean nothing |
| A run **never overwrites** an existing folder | datasets stay trustworthy; use a new `--run-name` |
| A geometric augmentation must move the `pts` it receives exactly like the pixels | otherwise box labels no longer match the text |
| Geometric augmentations stay OFF in presets | the trainer also augments geometrically; you opt in per augmentation |
| `rec:` in `cfg_synth.yml` must equal the trainer's `cfg_train.yml` values | crop width and label length depend on it |
| `nukta_form` must equal the trainer's `labels.nukta_form` | the trainer refuses data with a different spelling form |
| `unicode_text.py` and `shared_constants.py` are **identical copies** in both projects | edit both in the same step; `selftest_shared` fails if they differ |
| Output changes for the same config + seed -> bump `GENERATOR_VERSION` | so people know old and new datasets differ |
| Everything written into the repo (code, comments, docs) is English | project convention |

## 12. How to change code without breaking reproducibility

The order of random draws is part of the output. If a function draws `rng.uniform(...)` and then `rng.randint(...)`, swapping them changes every image made with that seed.
Safe: adding a new option that is OFF by default and draws nothing while off. Not safe: reordering existing draws. After a change run:

```powershell
.\.venv\Scripts\python.exe -m source.core.selftest_synth            # 62 checks
.\.venv\Scripts\python.exe -m source.core.selftest_augmentations    # 37 checks
.\.venv\Scripts\python.exe -m source.utils.selftest.selftest_shared # shared files still identical
```

When the augmentation code was moved into `core/augmentations/`, this was proven the strong way: the same small dataset (150 + 12 samples, three presets) was generated before and after,
and all 525 images and all label files were byte-identical.

## 13. Your first hour (suggested path)

1. Read this file, then skim `README.md` "Start here" and part 0.6.
2. Run the self-tests (section 12). Expect `62 of 62`, `37 of 37` and `8 of 8` checks passed.
3. Run `.\.venv\Scripts\python.exe -m source.core.gen_synthetic --list-augmentations` and read the 15 names.
4. Run `... --stage rec --preview 12` and open `source\output\_preview\rec.png`.
5. Run `... --stage det --preview 6` and open `source\output\_preview\det.png`. Find a box, a distractor, a rotated block.
6. Open `source/core/gen_synthetic.py`, find `make_rec`, and match each station in section 7 to the code. Then open `source/core/augmentations/pipeline.py` and find `Pipeline.apply`.
7. Safe experiment: in `cfg_synth.yml` set `augmentations: {rotation: {enabled: true, max_angle: 6, prob: 1.0}}`, preview again, and watch the text tilt. Remove it afterwards.

## 14. "Where do I change X?"

| I want to... | Open | Notes |
|---|---|---|
| add more sentences | drop a `.txt` into `source/data/corpus/` | UTF-8, one line per sentence, no test text |
| use my own backgrounds | drop images into `source/data/backgrounds/` | no text inside them; set `synth.backgrounds_share` |
| add fonts | drop `.ttf` / `.otf` into `source/data/fonts/` | must have real Unicode Bengali + shaping tables |
| switch one augmentation on or off, or change its strength | `cfg_synth.yml`: the `augmentations:` table inside `rec:` or `det:` (keep `noise_level: custom`) | README part 0.6 |
| use a ready-made damage level | `cfg_synth.yml`: `rec.noise_level` / `det.noise_level`, or `--noise-level` | `off`, `mild`, `medium`, `heavy` (the table is then ignored) |
| change what a preset contains | `core/augmentations/presets.py` | changes output for that preset: bump `GENERATOR_VERSION` |
| add a new augmentation | section 9.7 | |
| change the text mix | `cfg_synth.yml` `text_mix` | weights, need not add to 1 |
| change page layout (blocks, lines, rotation) | `cfg_synth.yml` `det:`; logic in `make_det` | |
| change label rules | `unicode_text.py` **in both projects** | then run `selftest_labels` and `selftest_shared` |

## 15. Common beginner questions

**Why do I get "raqm is False"?** Pillow cannot shape Bengali without a FriBiDi DLL on Windows. The generator refuses to run rather than draw broken letters. Fix: README section 1, "fribidi fix".

**Why is a font skipped?** It misses a Bengali letter, lacks shaping tables, or is a legacy "Bijoy / MJ" font. `check inputs` lists the reasons.

**Why was my sample rejected?** Look at the "rejects" lines in `generation_report.txt` (`too_long`, `no_font_covers_text`, `no_free_space` ...). A few are normal; thousands mean the corpus or fonts do not suit the settings.

**Why does my `rotation: {max_angle: 5}` do nothing?** A row only counts with `enabled: true`. Write `rotation: {enabled: true, prob: 0.5, max_angle: 5}`.

**I changed numbers in the augmentations table but the images look the same.** Check `noise_level` of that stage: only `custom` reads the table. `mild`, `medium`, `heavy` and `off` ignore it. Also check that you edited the right stage (`rec:` and `det:` have separate tables) and that the command line has no `--noise-level` (it overrides both stages).

**Why does the run stop saying "elastic ... detection pages with boxes"?** A wavy warp cannot move box corners exactly. Turn it off for `det`, or set `synth.det.boxes: false` (then the pages have no coordinates and are not a detector training set).

**Can I edit a label file by hand?** No. `manifest.json` stores its checksum, so `check.py` and the trainer will reject it. Regenerate under a new run name.

**Is it safe to experiment?** Yes for `--preview`, `check` and settings changes: they write nothing important. Real runs create a *new* folder every time.

## 16. What was and was not verified when this guide was written

Verified (ran): the three self-tests pass (62, 37, 8 checks); default output is byte-identical to before the augmentation refactor (the shipped table and each of `--noise-level medium|heavy|mild` gave 175 identical images and identical labels in a 150 + 10 crops, 12 + 3 pages run); a small real-font run with
`scaling`, `rotation`, `perspective` and `random_crop` switched on passed `check.py`, and its detection preview showed the boxes still following the tilted text.

Not verified: `scan_fonts()` and the inside of `Corpus`/`FontBank` were not read line by line; the worked examples in sections 7 and 9.5 use made-up or hand-computed numbers, not a real run;
no large run (thousands of images) was made with geometric augmentations on; whether geometric augmentation here *improves* a trained model has not been measured.
