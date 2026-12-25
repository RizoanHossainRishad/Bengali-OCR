# Synthetic Data for Bengali–English OCR

**A configurable, Unicode-aware synthetic dataset generator for PaddleOCR recognition and detection.**

Generate labeled text crops and document pages from UTF-8 corpora, Unicode fonts and optional background images. The generator creates the image and its ground truth together, supports Bengali, English, mixed-script and numeric text, and enforces recognition constraints before handing data to the training pipeline.

![Python](https://img.shields.io/badge/Python-3.12%20target-3776AB?logo=python&logoColor=white) ![PaddleOCR](https://img.shields.io/badge/Target-PaddleOCR-165C63) ![Generator](https://img.shields.io/badge/Generator-v2.0-165C63) ![Unicode](https://img.shields.io/badge/Unicode-NFC-64748B)

> **Dataset at a glance — `rec_mixed_v1`:** 200,000 training crops · 500 validation crops · 417 distinct recorded font names · five text sampling categories. These figures are calculated from the run's recognition metadata, not estimates of the configured sample counts.

[Quick start](#quick-start) · [Dataset analysis](#dataset-analysis-rec_mixed_v1) · [Pipeline](#system-architecture) · [Data norms](#text-normalization-and-label-contract) · [Recognition](#recognition-data-generation) · [Detection](#detection-data-generation) · [Augmentation](#augmentation-pipeline) · [Export](#export-to-paddleocr) · [Quality checks](#quality-checks-and-tests)

## Contents

| Topic | Sections |
|---|---|
| Understand | [Introduction](#introduction), [Features](#key-features), [Architecture](#system-architecture) |
| Explore the data | [Dataset analysis](#dataset-analysis-rec_mixed_v1), [Text normalization](#text-normalization-and-label-contract), [Text sampling](#text-sampling-and-split-strategy), [Fonts and rendering](#font-selection-and-bengali-shaping) |
| Generation internals | [Recognition](#recognition-data-generation), [Detection](#detection-data-generation), [Augmentations](#augmentation-pipeline) |
| Run the project | [Quick start](#quick-start), [Configuration](#configuration-reference), [CLI reference](#command-line-reference), [Output format](#output-format), [Export](#export-to-paddleocr) |
| Assess and maintain | [Quality checks](#quality-checks-and-tests), [Performance](#performance-and-reproducibility), [Limitations](#limitations-and-next-steps), [Troubleshooting](#troubleshooting), [Repository structure](#repository-structure), [Contact and license](#author-contact-and-license) |

## Introduction

### Why synthetic OCR data?

A recognition model needs many image–text pairs. Collecting and manually transcribing enough real Bengali documents is expensive, especially when the target includes rare conjuncts, mixed Bengali–English text, different number systems, punctuation and diverse fonts. Synthetic generation makes these combinations controllable: the transcript is known before the image is rendered.

Bengali is particularly interesting for OCR because a single visible cluster may contain several Unicode code points. Vowel signs, hasanta (virama), nukta, joiners and conjunct shaping affect what appears on the page. A visually plausible crop is not enough: the encoded label must also be valid for the recognizer's dictionary and sequence budget.

This project addresses the **data creation side** of that problem. It does not train an OCR model; it produces the inputs that a separate training project consumes. The emphasis is on label correctness, configurable visual diversity, predictable data splits and safe, reproducible handoff.

### Project ecosystem

```mermaid
flowchart TB
    corpus["UTF-8 corpus"] --> gen["Synthetic data generator"]
    fonts["Unicode fonts"] --> gen
    bg["Optional backgrounds"] --> gen
    cfg["YAML configuration"] --> gen
    gen --> rec["REC: crops + transcripts"]
    gen --> det["DET: pages + polygons"]
    rec --> verify["Checks + manifest"]
    det --> verify
    verify --> export["Checksum-verified export"]
    export --> trainer["PaddleOCR training project"]
    trainer --> model["Trained OCR models"]
    classDef focus fill:#165C63,color:#fff,stroke:#10444A
    class gen,verify focus
```

The generator and trainer are independent Python projects. They exchange files, not runtime imports. See the [Bengali-OCR project](https://github.com/RizoanHossainRishad/Bengali-OCR) for the training side. Recognition is enabled in the supplied generator configuration; detection is implemented but disabled by default.

## Key features

| Capability | Implementation |
|---|---|
| Bilingual recognition | Bengali, English and mixed-script word/line crops |
| Numeric and rare-cluster coverage | Synthetic dates, amounts, identifiers, Bengali digits and random Bengali grapheme sequences |
| Unicode-aware labels | NFC or project-specific precomposed nukta representation, shared normalization rules |
| Font quality screening | Unicode coverage, Bengali shaping tables, glyph-render sanity checks, exclusion list and deduplication |
| Font diversity | Family-balanced selection and per-script fallback |
| Recognition constraints | Code-point limit, CTC alignment budget, aspect-ratio guard, bounded retries |
| Detection labels | Multi-block pages, word/line quadrilaterals, ignored tiny regions and layout metadata |
| Page-transcript mode | Generate page images and transcripts without boxes for page-level experiments |
| Appearance control | Procedural/real backgrounds, geometric and photometric effects, configurable probabilities |
| Reproducibility | Per-job seeds, ordered label output, serial or multiprocessing execution |
| Quality and traceability | Preflight, previews, font sheets, metadata, reports, manifests and self-tests |
| Trainer integration | Export with path preservation and SHA-256 verification; refuse overwriting existing runs |

## Dataset analysis: `rec_mixed_v1`

The following results were computed directly from `meta_rec.tsv` for the recorded recognition run. Metadata records the generated crop path, sampling kind, font name(s), nominal font size and final pixel dimensions. It does not include the transcript, image bytes, augmentation flags or elapsed time; those cannot be reconstructed from this file alone.

### Sample distribution

| Sampling category | Configured weight | Training crops | Train share | Validation crops | Val share |
|---|---:|---:|---:|---:|---:|
| Bengali | 40% | 80,350 | 40.18% | 204 | 40.80% |
| English | 25% | 49,649 | 24.82% | 143 | 28.60% |
| Mixed-script | 15% | 29,883 | 14.94% | 60 | 12.00% |
| Numeric | 15% | 30,054 | 15.03% | 65 | 13.00% |
| Graphemes | 5% | 10,064 | 5.03% | 28 | 5.60% |
| **Total** | **100%** | **200,000** | **100%** | **500** | **100%** |

```text
Training mix (each block ≈ 2 percentage points)
Bengali     ████████████████████  40.18%
English     ████████████          24.82%
Mixed       ███████               14.94%
Numeric     ████████              15.03%
Graphemes   ███                    5.03%
```

Weights are sampling probabilities, not exact quotas. `kind` is the generator's chosen sampling category, not an independent script classification of the final label. Numeric templates may contain letters and symbols; grapheme samples are artificial syllables, not necessarily meaningful words. The optional `language_percent` mode assigns Bengali/English jobs using rounded cumulative quotas, separately for each split.

### Font and image statistics

| Metric | Training | Validation |
|---|---:|---:|
| Distinct recorded font names | 417 | 225 |
| Median nominal font size | 44 px | 44 px |
| Median crop width | 220 px | 223.5 px |
| Median crop height | 49 px | 48 px |
| Median width/height ratio | 4.72 | 4.60 |
| 95th percentile width | 511 px | 470.1 px |
| 95th percentile height | 88 px | 87 px |
| 95th percentile aspect ratio | 7.81 | 7.81 |
| Width range | 4–1,152 px | 28–788 px |
| Height range | 3–165 px | 12–124 px |
| Maximum aspect ratio | 8.3333 | 8.3125 |

Percentiles use linear interpolation over metadata values. Font counts refer to distinct recorded names, **not** independently verified families or font files. None of the supplied rows contains a `+`-joined multi-font plan, although the code supports fallback plans.

### Metadata quality audit

| Check | Observed result |
|---|---:|
| Rows | 200,500 |
| Unique image paths | 200,500 |
| Missing metadata fields | 0 |
| Nonpositive dimensions | 0 |
| Crops exceeding the current aspect cap of 8.3333… | 0 |
| Crops narrower than 8 px | 36 (training) |
| Crops shorter than 8 px | 31 (training) |

The narrow crops may be valid single-character samples. The 31 short crops deserve inspection: the run checker treats heights below 8 px as errors when it opens those images. A nominal 24–64 px font size does not guarantee a minimum tight-ink height (e.g. punctuation can have very little vertical ink). The metadata alone cannot establish whether these images are legible or correctly labeled.

> **Evaluation boundary:** This is a dataset audit, not an OCR accuracy benchmark. The 500 synthetic validation examples are a debugging signal; a separately labeled real-document set and an independent test set are needed for generalization claims. No actual recognition accuracy, generation throughput or visual quality score is inferred from metadata.

## Quick start

Run from the repository root (the directory containing `source/`). The examples use PowerShell on Windows. The generator itself uses CPU-side Python/Pillow/NumPy; PaddlePaddle and a GPU are not required to generate data.

### 1. Install dependencies

Python 3.12 is a reasonable target for the original project layout. The commands below install dependencies identified from source imports; they are not a reproduction of an original lockfile (none was supplied). A clean Windows installation should be verified locally.

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install Pillow numpy fonttools PyYAML tqdm
$env:PYTHONUTF8 = '1'
```

`tqdm` is optional (progress display). Verify Bengali shaping support:

```powershell
& $py -c "from PIL import features; print('RAQM:', features.check('raqm'), 'HarfBuzz:', features.check('harfbuzz'))"
```

Both should report `True`. On Linux/macOS, use the virtual environment's `bin/python` instead of `Scripts/python.exe`.

### 2. Supply local inputs

| Path from repository root | What to place there |
|---|---|
| `source/data/corpus/` | UTF-8 `.txt` files, one sentence per line; sufficient Bengali and English text |
| `source/data/fonts/` | Unicode Bengali `.ttf`/`.otf` files |
| `source/data/fonts_latin/` | Optional trusted Latin fonts |
| `source/data/backgrounds/ambientcg/` | Optional text-free photos/scans; otherwise procedural backgrounds |
| `synth.dictionary_path` | Optional path to the exact trainer recognition dictionary |

The reviewed source package contains code and configuration, not the real corpus, fonts, background images or trainer dictionary. Supply assets that you are authorized to use. The generator does not download them automatically.

### 3. Check inputs and inspect fonts

```powershell
& $py -m source.core.check inputs --target 200000
& $py -m source.core.gen_synthetic --stage rec --check-inputs
& $py -m source.core.gen_synthetic --stage rec --font-sheet
& $py -m source.core.gen_synthetic --stage rec --preview 12
```

Inspect `source/output/_preview/fonts_*.png` and `rec.png`. Look for correctly formed conjuncts, readable Latin glyphs, complete matras and vowel signs, correct punctuation and matching labels. Input-check warnings should be investigated before scaling.

### 4. Generate a small run first

In `source/config/cfg_synth.yml`, temporarily reduce `synth.rec.val_count` to a small number (e.g. 50). The CLI can override training counts, but not validation counts.

```powershell
& $py -m source.core.gen_synthetic --stage rec --rec-count 1000 --workers 1 --run-name rec_smoke_v1
& $py -m source.core.check run rec_smoke_v1 --deep
```

After inspection, restore `synth.rec.val_count: 500`. Do not reuse an existing run name. A small generation test is recommended before scheduling a large run.

### 5. Generate the full recognition dataset

```powershell
& $py -m source.core.gen_synthetic --stage rec --rec-count 200000 --workers 4 --run-name rec_mixed_v1
& $py -m source.core.check run rec_mixed_v1
```

The default run directory is `source/output/rec_mixed_v1/`. If that directory already exists, choose a new name. Generation refuses to overwrite existing runs.

### 6. Optional detection or word-level experiments

```powershell
# Detection with word-level polygons
& $py -m source.core.gen_synthetic --stage det --unit word --punct attach --det-count 100 --run-name det_words_v1

# Page transcripts without coordinates
& $py -m source.core.gen_synthetic --stage det --no-boxes --det-count 100 --run-name det_pages_v1

# Generate recognition and detection together (counts from configuration)
& $py -m source.core.gen_synthetic --stage all --run-name joint_v1
```

For a small word recognition experiment, use `--stage rec --unit word --punct split --rec-count 1000 --run-name rec_words_v1`. The global `unit` applies to both stages when generated together.

## System architecture

```mermaid
flowchart TB
    C["Read configuration"] --> P["Prepare inputs and validate settings"]
    P --> T["Corpus + TextSampler"]
    P --> F["FontBank"]
    P --> B["Background pool"]
    P --> A["Stage-specific augmentation pipeline"]
    T --> J["Seeded train/val generation jobs"]
    J --> R["make_rec: text crops"]
    J --> D["make_det: document pages"]
    F --> R
    F --> D
    B --> R
    B --> D
    A --> R
    A --> D
    R --> O["PNG/JPEG + labels + metadata"]
    D --> O
    O --> M["Generation report + manifest"]
    M --> V["Read-only run checks"]
    V --> X["Verified export to trainer"]
    classDef focus fill:#165C63,color:#fff,stroke:#10444A
    class R,D focus
```

The major implementation modules have separate responsibilities:

| Layer | Source | Role |
|---|---|---|
| Configuration | [`cfg_synth.yml`](source/config/cfg_synth.yml) | Inputs, policies, counts, geometry and damage settings |
| Orchestration | [`gen_synthetic.py`](source/core/gen_synthetic.py) | Preparation, workers, sample creation, labels and manifests |
| Linguistic content | [`synth_text.py`](source/utils/synth_text.py) | Corpus, categories, numeric templates, tokens and graphemes |
| Typography | [`synth_render.py`](source/utils/synth_render.py) | Font scanning, shaping, masks, layout and background rendering |
| Label contract | [`unicode_text.py`](source/utils/text/unicode_text.py) | Unicode normalization, allowed characters and CTC rules |
| Augmentation | [`augmentations/`](source/core/augmentations/) | Geometry, appearance, presets and effect ordering |
| Quality gates | [`check.py`](source/core/check.py) | Input audit and generated-run checks |
| Handoff | [`export_to_trainer.py`](source/core/export_to_trainer.py) | Verified file transfer to the training project |

## Text normalization and label contract

### A visible character is not always one code point

Consider the Bengali conjunct `ক্ত`. Its encoded sequence is `ক` (U+0995), `্` (U+09CD), `ত` (U+09A4). A shaping engine may draw it as one cluster, while Python's `len()` counts three code points. Recognition limits in this generator are defined in code points, not visual glyphs.

```text
Unicode text:   ক + ্ + ত
Code points:    0995 09CD 09A4   (3)
Shaped cluster: ক্ত
```

### Normalization rules

`normalize_label()` applies NFC, optionally rejoins the three special nukta letters into their precomposed forms, removes selected invisible formatting marks, replaces tabs/newlines/CR/NBSP with spaces, collapses consecutive spaces and strips outer spaces.

| Input or rule | Behavior | Why |
|---|---|---|
| NFC | Default; `ড়`, `ঢ়`, `য়` normalize to base + nukta | Consistent Unicode representation |
| `precomposed` | Rejoins U+09DC/U+09DD/U+09DF after NFC | Compatibility with an existing dictionary using those single code points |
| Hasanta U+09CD | Preserved | Essential for conjuncts |
| ZWJ U+200D / ZWNJ U+200C | Preserved | Can change shaping |
| U+200B, U+FEFF, U+200E, U+200F, U+2060 | Removed | Selected non-content formatting marks |
| Whitespace | Normalized to single ordinary spaces | Stable labels and TSV parsing |
| Foreign scripts | Corpus lines containing unsupported characters dropped by default | Prevent unintended character classes |

The allowed-character policy includes named Bengali-block code points, ASCII letters/digits/punctuation, space, joiners and selected typographic symbols (including danda `।`, double danda `॥`, curly quotes and `₹`). It is an allowlist, **not** proof that every character is present in the trainer dictionary or renderable by every font.

**Dictionary compatibility:** Keep `synth.nukta_form` aligned with the trainer's `labels.nukta_form`. Preserve the trainer dictionary's exact character order when reusing checkpoint weights. Setting `synth.dictionary_path` records its SHA-256 in the manifest; the generator does not use that file to filter all candidate labels. Actual dictionary coverage must be checked in the training pipeline.

### Why CTC imposes a length budget

CTC (Connectionist Temporal Classification) decodes a sequence of predictions into text. Adjacent identical target characters require an intervening blank so the decoder does not collapse them into one character.

For this project's configured trainer contract, the PPLCNetV3 recognition backbone has a fixed **40-step training budget** (recorded in `shared_constants.py` from trainer-source inspection). The minimum number of steps for a target is:

```text
required_steps = number_of_code_points + adjacent_equal_pairs
```

| Example | Code points | Adjacent equal pairs | Required CTC steps | Fits 40? |
|---|---:|---:|---:|---|
| `ক্ত` | 3 | 0 | 3 | Yes |
| `book` | 4 | 1 | 5 | Yes |
| `1111` | 4 | 3 | 7 | Yes |
| 20 copies of `১` | 20 | 19 | 39 | Yes |
| 21 copies of `১` | 21 | 20 | 41 | No |

A label can be shorter than 40 code points and still be unalignable. The supplied recognition config sets `chars_max: 30` for headroom, and `make_rec()` separately rejects labels that exceed the CTC budget. The 40-step limit here is a **training compatibility constraint**, not a universal PaddleOCR inference limit. Other heads or trainer configurations can impose additional restrictions.

## Text sampling and split strategy

### Corpus preparation

Put UTF-8 `.txt` files under `source/data/corpus/`, one sentence per line. The loader recursively reads sorted files, normalizes text, skips wiki-style headings and lines without recognized script letters, optionally removes foreign-script lines, and groups content into Bengali, English and mixed pools.

```mermaid
flowchart TB
    A["UTF-8 corpus lines"] --> N["Normalize Unicode + whitespace"]
    N --> Q{"Usable script and characters?"}
    Q -->|No| R["Skip line"]
    Q -->|Yes| H["CRC32 of normalized line"]
    H -->|Below val threshold| V["Validation corpus pools"]
    H -->|Otherwise| T["Training corpus pools"]
    V --> S["TextSampler"]
    T --> S
    G["Numeric and grapheme generators"] --> S
    S --> L["Whole-word chunk or single token"]
```

`crc32(line.encode('utf-8')) % 100 < val_percent` assigns the same normalized sentence to the same split. With `val_percent: 2`, approximately 2% of source lines enter validation; this is independent of `rec.val_count` (500 generated validation crops).

The loader does not deduplicate repeated corpus lines. Hash splitting reduces exact source-sentence overlap, but extracted words, numeric fields and grapheme sequences may recur in both sets. English splice words and natural mixed tokens are collected from training pools and can also be used for validation sampling. Do not interpret the split as strict lexical or font-level isolation.

### Five sampling categories

| Kind | How content is produced | Illustrative transcript |
|---|---|---|
| `bengali` | Whole-word window from Bengali corpus lines | `বাংলাদেশ একটি দেশ` |
| `english` | Whole-word window from English corpus lines | `Printed document` |
| `mixed` | Natural mixed lines or English words inserted into Bengali chunks | `Invoice নম্বর` |
| `numeric` | One of 20 numeric templates, optionally translated to Bengali digits | `৳ ১,২৫০.০০` |
| `graphemes` | Artificial Bengali syllables/conjunct combinations | `ক্ত্র` |

Examples illustrate possible kinds; they are not transcriptions recovered from the recorded dataset. Numeric templates cover dates, telephone numbers, currency, percentages, times, IDs and other fields. Grapheme sampling exposes rare character combinations without requiring them to occur frequently in natural language. It is not a substitute for natural-language coverage.

The sampler chooses whole words rather than cutting arbitrary Unicode substrings. In recognition, the selected kind remains fixed across up to ten outer retries to reduce distribution drift. Failed jobs can still alter the final mix. `chars_min` guides sampling, not a guaranteed lower bound on every accepted crop.

### Word versus line mode

| Setting | Recognition crop | Detection annotation |
|---|---|---|
| `unit: line` | One text line | One polygon per line |
| `unit: word`, `punct: attach` | Word with surrounding punctuation retained | Word polygon includes attached marks |
| `unit: word`, `punct: split` | Word or punctuation-only crop | Separate polygons for words and boundary punctuation |

For example, in split mode `দেশ।` becomes a word token `দেশ` and a tight closing punctuation token `।`. `tokenize()` carries `(text, gap_before, is_punct)` and `join_tokens()` reconstructs spacing. Internal punctuation is not blindly stripped; numeric/name symbols are deliberately treated differently. `word.punct_only_share` controls the chance of punctuation-only recognition crops in split mode (disabled when exact language assignment is active).

Match the recognizer's training unit to the detector's expected output. A line recognizer trained on short crops may struggle when an upstream detector produces long paragraphs; a word recognizer expects different segmentation.

## Font selection and Bengali shaping

A Unicode font is not merely a drawing style. The font must encode the correct characters and support the shaping substitutions required for Bengali conjuncts.

```mermaid
flowchart TB
    A["TTF / OTF collection"] --> B["Exclude names and duplicate bytes"]
    B --> C["Inspect Unicode cmap"]
    C --> D["Check Bengali GSUB and rendered glyphs"]
    D --> E["Usable font bank"]
    L["Trusted Latin font folder"] --> C
    E --> F{"One font covers the transcript?"}
    F -->|Yes| G["Family-balanced font choice"]
    F -->|No| H["Split script runs and select fallback fonts"]
    G --> I["Shape and render ink mask"]
    H --> I
```

- `cmap` maps Unicode code points to font glyphs. Bengali core coverage and ASCII coverage are inspected using FontTools.
- `GSUB` (Glyph Substitution) supplies shaping rules; with `require_shaping: true`, a Bengali-capable font must contain `bng2` or `beng` script tags.
- `_bengali_renders()` tests consonant masks for blank/identical rendering. It accepts at most one blank and requires at least 26 distinct shapes.
- The scanner rejects unreadable fonts, excludes configured name fragments, skips TTC collections and optionally deduplicates byte-identical files via MD5. Plain Latin fonts belong in `fonts_latin`; legacy ANSI/Bijoy fonts should not be used for English labels.
- `FontBank.pick()` selects a family first, then a member, preventing families with many style files from dominating solely because of file count. Family names are inferred from file stems rather than authoritative font-family metadata.
- `FontBank.plan()` prefers a single covering font; if unavailable, it splits into script runs and attempts compatible fonts. The Pillow font objects are cached by file and size.

Pillow must have RAQM/HarfBuzz support; simple code-point-by-code-point drawing can destroy Bengali shaping. The preflight checks both features.

**Important limitation:** Screening is heuristic, not a visual correctness guarantee. The current `FontBank.covering()` checks coverage and Bengali eligibility but does not explicitly require `has_latin` for non-Bengali runs. Review English glyphs and mixed-script fallback in the font sheet; refine the eligibility policy if unsuitable glyphs are observed.

## Recognition data generation

The recognition generator is the main enabled workflow in the supplied configuration. It creates a variable-size RGB crop and one normalized transcript, preserving the exact text used for rendering.

```mermaid
flowchart TB
    J["Job: split + index + fixed kind"] --> S["Sample text and normalize"]
    S --> C{"Length and CTC valid?"}
    C -->|No| Retry["Retry with fresh text in same kind"]
    C -->|Yes| F["Select font plan and size"]
    F --> M["Shape text into grayscale ink mask"]
    M --> P["Tight ink crop + random padding"]
    P --> W{"Width / height within limit?"}
    W -->|No: multiple words| Trim["Trim last whole word"]
    Trim --> C
    W -->|No: single word| Retry
    W -->|Yes| B["Composite ink on background"]
    B --> A["Apply configured augmentations"]
    A --> I["Save PNG"]
    W -->|Accepted transcript| Y["Ground-truth text"]
    I --> Pair["Image path + TAB + transcript"]
    Y --> Pair
    Retry --> S
    Retry -.-> Fail["Reject job after retry budget"]
    classDef focus fill:#165C63,color:#fff,stroke:#10444A
    class Pair focus
```

Rendering or missing-font failures also trigger a retry. If trimming a mixed-script line removes a script, the candidate is rejected rather than silently becoming monolingual.

### From text to pixels

| Step | Implementation and reasoning |
|---|---|
| 1. Normalize | Apply the shared label contract before measuring text |
| 2. Constrain | Reject more than 30 code points (current config) or unalignable CTC targets |
| 3. Plan fonts | Select full-line font or compatible script runs |
| 4. Render mask | Draw antialiased ink with a shared baseline on a generous grayscale canvas |
| 5. Tight crop | Use nonzero ink bounds; reject empty or canvas-clipped masks |
| 6. Pad | Random horizontal padding up to 0.9× ink height per side; vertical up to 0.35×, at least one pixel; word mode enforces at least 4 px horizontal padding |
| 7. Fit geometry | Redraw after whole-word trimming, or reject if a single word cannot fit |
| 8. Composite | Place ink mask onto a contrasting RGB background |
| 9. Augment | Geometry first (if enabled), appearance second; preserve transcript |
| 10. Persist | Save lossless PNG, matching label and metadata |

The fundamental invariant is **change how text looks without changing the text it represents**. The generator saves the final trimmed transcript, not the original sampled sentence.

### Aspect-ratio guard

The trainer's nominal recognition input is 320 × 48 pixels. Raw images are not forcibly resized to this shape by the generator. Instead, the generator limits their aspect ratio using the trainer geometry:

```text
max_aspect = (image_width / image_height) × max_squeeze
           = (320 / 48) × 1.25
           = 8.333333...
```

For a 48 px-high crop, 400 px width is the limit under this policy. A 450 × 48 crop has ratio 9.375 and is too wide. Reducing width by trimming whole words protects the label and avoids excessive horizontal squeeze at training time. Geometry augmentation that exceeds the cap is rolled back before photometric effects run.

### Backgrounds and ink

`make_background()` uses an optional real photo/scan crop with `backgrounds_share` probability when images exist; failed reads fall back to procedural backgrounds. Procedural modes are solid color (50%), gradient (20%) or paper-like grain (30%), conditional on the procedural path. The base colors vary from light paper to darker and colored surfaces. `pick_fg()` tries to maintain strong luminance contrast against the background mean; local contrast can still vary on textured backgrounds.

### Preview actual samples

Generate a contact sheet containing rendered crops and their corresponding labels:

```powershell
python -m source.core.gen_synthetic --stage rec --preview 12
```

Open `source/output/_preview/rec.png`. This calls the actual generation functions with in-memory images instead of saving a dataset. Preview output may be resized for display and is not a benchmark. For a public gallery, use actual generated crops/contact sheets, not fabricated predictions. The recorded dataset's image files are not included in the metadata audit above.

## Detection data generation

Detection generates full pages rather than individual recognition crops. It is an optional stage (`synth.stages.det: false` in the supplied config).

```mermaid
flowchart TB
    A["Sample page size + background"] --> B["Draw non-text distractors"]
    B --> C["Sample text blocks and render lines"]
    C --> D["Align lines on shared baselines"]
    D --> E["Rotate and place non-overlapping blocks"]
    E --> F{"Polygon annotations enabled?"}
    F -->|Yes| G["Transform ink polygons to page coordinates"]
    F -->|No| H["Collect ordered block transcripts"]
    G --> I["Apply image and polygon-safe effects"]
    H --> J["Apply permitted effects"]
    I --> K["JPEG + detection labels + layout JSONL"]
    J --> L["JPEG + page transcript labels"]
```

| Setting | Supplied DET configuration |
|---|---|
| Train / validation pages | 1,000 / 50 (when enabled) |
| Canvas width / height | 640–1,280 / 480–960 px |
| Blocks / lines per block | 1–5 / 1–6 attempted |
| Font size | 18–56 px |
| Target maximum text length | 45 code points |
| Block rotation | Up to ±4°, attempted for 70% of blocks |
| Alignment | Left 60%, center 30%, right 10% |
| Non-text distractors | 0–6 lines, rectangles or ellipses |
| Page encoding | JPEG, quality 70–95 |

The generator uses tight ink boxes, translates and rotates points as blocks are positioned, and tracks word/line membership in `det_layout.jsonl`. It avoids overlapping block placement; blocks that cannot fit may be skipped. Tiny regions below the 8 px detection threshold are marked `###`, meaning ignored for detection training. Detection text is not constrained by recognition CTC because the detector learns locations, not character sequences.

`--no-boxes` writes page-level transcripts ordered by block vertical position, rather than polygon annotations. These are useful for page-level experiments, **not detector training labels**, and do not guarantee complex document reading order.

## Augmentation pipeline

Augmentation introduces visual variation after rendering. Geometric effects modify pixel locations and must transform annotation points consistently; photometric effects modify appearance without moving coordinates.

```mermaid
flowchart LR
    A["Rendered image + points"] --> G{"Global gate"}
    G -->|Skip| O["Original sample"]
    G -->|Enter| B["Geometric effects"]
    B --> C["REC aspect guard"]
    C --> D["Photometric effects"]
    D --> E["Final image + points"]
```

Each effect has its own conditional probability. With `augment_prob = 0.20` and `gaussian_noise.prob = 0.10`, the nominal probability of that effect firing is 0.20 × 0.10 = 2%. Multiple effects may fire on one image, or none may fire after the global gate opens.

### Actual supplied recognition settings

The current YAML uses a deliberately light custom policy, not the heavier presets:

| Effect | Enabled | Conditional probability | Nominal overall probability | Parameters |
|---|---|---:|---:|---|
| Gaussian noise | Yes | 10% | 2% | sigma 1–2; grayscale noise |
| Brightness/contrast | Yes | 50% | 10% | both factors 0.98–1.02 |
| All geometric effects | No | — | 0% | — |
| Remaining photometric effects | No | — | 0% | — |

The global gate is 20%. These are configured probabilities, **not measured frequencies in `rec_mixed_v1`**; metadata does not record which effects fired. Procedural background grain and trainer-side augmentation are separate from this gate.

### Supported effects

| Type | Effect | Purpose |
|---|---|---|
| Geometric | `scaling` | Vary letter dimensions and aspect ratio |
| Geometric | `rotation` | Tilt image and expand canvas |
| Geometric | `perspective` | Simulate oblique camera views; transform points |
| Geometric | `random_crop` | Trim margins while protecting tracked ink/boxes |
| Geometric | `elastic` | Local nonrigid distortions; incompatible with DET polygons |
| Photometric | `gaussian_blur` | Defocus |
| Photometric | `motion_blur` | Motion smear |
| Photometric | `shadow` | Uneven illumination |
| Photometric | `ink_bleed` | Thicker/thinner strokes; skipped on short crops |
| Photometric | `gaussian_noise` | Sensor noise or grain |
| Photometric | `speckle` | Dust-like black/white pixels |
| Photometric | `low_resolution` | Downsample then upscale |
| Photometric | `jpeg` | Compression artifacts |
| Photometric | `brightness_contrast` | Exposure/contrast variations |
| Photometric | `fade` | Reduce contrast toward the image mean |

`noise_level` can be `off`, `mild`, `medium`, `heavy` or `custom`. Presets replace the stage's custom table and leave geometry disabled. The stage's global gate still applies. DET with polygons cannot enable elastic distortion; DET without polygons cannot enable random crop because there are no tracked points to protect. These combinations are rejected during configuration validation.

## Configuration reference

[`source/config/cfg_synth.yml`](source/config/cfg_synth.yml) is the central configuration. The top-level `rec` section describes the **trainer contract**; `synth.rec` controls **generation**. These are not interchangeable.

| Parameter | Supplied value | Meaning |
|---|---|---|
| `rec.image_width` / `image_height` | 320 / 48 | Trainer nominal input dimensions |
| `rec.max_text_length` | 40 | Trainer maximum text length contract |
| `synth.run_name` | `synth_v1` | Default output name |
| `synth.seed` | 2024 | Deterministic job seed |
| `synth.workers` | 4 | Process count |
| `synth.stages` | REC true, DET false | Default active stages |
| `synth.nukta_form` | `nfc` | Label normalization |
| `synth.unit` / `punct` | `line` / `attach` | Granularity and word punctuation policy |
| `synth.val_percent` | 2 | Source-line hash split threshold (%) |
| `synth.max_corpus_lines` | 100,000,000 | Accepted corpus-line cap; reduce for RAM constraints |
| `synth.require_shaping` / `dedupe_fonts` | true / true | Font filtering policies |
| `synth.backgrounds_share` | 0.3 | Real-background probability if available |
| `synth.dictionary_path` | null | Optional dictionary fingerprint source |
| `synth.rec.count` / `val_count` | 200,000 / 500 | Requested recognition counts |
| `synth.rec.chars_min` / `chars_max` | 1 / 30 | Target code-point range |
| `synth.rec.font_size` | [24, 64] | Nominal rendering size in px |
| `synth.rec.max_squeeze` | 1.25 | Allowed raw-to-model aspect multiplier |
| `synth.rec.augment_prob` | 0.2 | Recognition augmentation gate |
| `synth.det.augment_prob` | 0.7 | Detection augmentation gate |
| `synth.rec.noise_level` / `det.noise_level` | custom / custom | Stage-specific effects |
| `synth.layout` / `label_prefix` | run / synthetic | Output placement and trainer-relative paths |

For example, edit the corresponding existing sections (keep other required configuration keys):

```yaml
synth:
  stages: {rec: true, det: false}
  unit: line
  text_mix: {bengali: 0.40, english: 0.25, mixed: 0.15, numeric: 0.15, graphemes: 0.05}
  rec:
    count: 200000
    val_count: 500
    chars_min: 1
    chars_max: 30
    font_size: [24, 64]
    max_squeeze: 1.25
    augment_prob: 0.2
    noise_level: custom
    augmentations:
      gaussian_noise: {enabled: true, prob: 0.1, sigma: [1, 2], color_prob: 0.0}
      brightness_contrast: {enabled: true, prob: 0.5, contrast: [0.98, 1.02], brightness: [0.98, 1.02]}
```

This is a partial example, not a replacement for the master file. CLI overrides are applied to the in-memory configuration; they do not rewrite the YAML.

## Command-line reference

Use `python -m source.core.gen_synthetic --help` for the full argument list.

| Flag | Purpose |
|---|---|
| `--config PATH` | Alternate master YAML |
| `--stage rec\|det\|all` | Override enabled stages |
| `--rec-count N`, `--det-count N` | Override requested training counts only |
| `--run-name NAME` | New run directory name |
| `--workers N` | Serial at 1; multiprocessing above 1 |
| `--unit line\|word` | Text granularity |
| `--punct attach\|split` | Word punctuation policy |
| `--boxes`, `--no-boxes` | DET polygons or page transcripts |
| `--noise-level off\|mild\|medium\|heavy\|custom` | Override both stage noise policies |
| `--layout run\|flat` | Run-local labels or data-root labels |
| `--check-inputs` | Read-only font/corpus preparation report |
| `--preview N` | Contact sheet per selected stage |
| `--font-sheet` | Review all accepted fonts visually |
| `--list-augmentations` | Print supported effects and default parameters |

Prefer `layout: run`: the finished-run checker and exporter expect the manifest and label files inside the run folder. Flat layout exists for compatibility but is not suited to that handoff.

## Output format

A normal recognition run produces:

```text
source/output/rec_mixed_v1/
├── rec/
│   └── images/
│       ├── 0000/
│       │   ├── train_0000000.png
│       │   └── val_0000000.png
│       └── 0001/ ...
├── rec_train.txt
├── rec_val.txt
├── meta_rec.tsv
├── generation_report.txt
└── manifest.json
```

Image directories are sharded by `index // 1000`. Failed jobs can leave gaps in filenames; only successful samples appear in labels and metadata. A split with no successful samples may not have a label file.

### Recognition labels

Each UTF-8 line contains `image_path<TAB>transcript` (one literal tab). Example format:

```text
synthetic/rec_mixed_v1/rec/images/0000/train_0000000.png	বাংলাদেশ
```

The transcript here is illustrative, not the verified label for that specific image. Paths are prefixed to resolve relative to the trainer's data root after export.

### Detection labels

A boxed detection run writes JPEGs under `det/images/`, `det_train.txt`, `det_val.txt` and `det_layout.jsonl`. An illustrative row (coordinates in pixels):

```text
synthetic/det_words_v1/det/images/0000/train_0000000.jpg	[{"transcription":"বাংলাদেশ","points":[[30,20],[160,20],[160,55],[30,55]]}]
```

Without boxes, `det_train_pages.txt` and `det_val_pages.txt` contain the image path followed by a JSON string of the page transcript, with escaped line breaks. This format is not accepted as detector training polygons.

### Metadata, report and manifest

| Artifact | What it records |
|---|---|
| `meta_rec.tsv` | Path, sampled kind, font plan names, font size, width and height |
| `det_layout.jsonl` | Image identifier, text line and box membership/placement metadata |
| `generation_report.txt` | Effective synth configuration, effect settings, actual successes/rejections, distribution and geometry summaries |
| `manifest.json` | Schema/generator version, normalization, unit, punctuation, seed, stages, geometry, label prefix, charset and label SHA-256 hashes; optional dictionary hash |
| `export_checksums.sha256` | Per-file checksums written at verified export destination |

The generator's manifest `samples` field records **requested** counts, not successful counts. Use actual label rows, metadata and the generation report to establish produced counts. Manifest label checksums do not independently verify image bytes or semantic correctness; the exporter checks file copies byte-for-byte.

## Export to PaddleOCR

With a finished run using the default prefix and layout:

```powershell
python -m source.core.check run rec_mixed_v1
python -m source.core.export_to_trainer --run rec_mixed_v1 --trainer-data ../Paddle_OCR/source/data
```

The exporter reads the manifest, checks its schema and label-file SHA-256 values, verifies that each referenced image exists, copies all files into a `.partial` directory, checks each copied file against its source and renames the directory only on success. Existing destinations are refused. It writes `export_checksums.sha256` at the destination.

```text
Synthetic_data/source/output/rec_mixed_v1/
                       │ verified copy
                       ▼
Paddle_OCR/source/data/synthetic/rec_mixed_v1/
                       │ trainer data root resolves label paths
                       ▼
             rec_train.txt + rec_val.txt
```

Use the exported label paths in the trainer's configuration (the exporter prints them). Keep the recognition dictionary, Unicode form, model geometry and max text length synchronized with the trainer. Run the trainer's own data preflight before training. A directory junction can avoid duplicating storage if the trainer is deliberately configured for it, but that is distinct from checksum-verified export.

## Quality checks and tests

### Before generation

`check inputs` reports corpus UTF-8 validity, distinct lines, duplicates, script distribution, approximate reuse, usable/rejected fonts, backgrounds and estimated disk space. `gen_synthetic --check-inputs` additionally prepares the actual split-specific samplers and checks stage configuration, font coverage and shaping availability. The input audit does not modify inputs or deduplicate the generator's corpus.

### After generation

```powershell
python -m source.core.check run rec_mixed_v1
python -m source.core.check run rec_mixed_v1 --deep
```

The checker validates manifest label hashes, image path existence, duplicate paths, normalization, text length, CTC alignability, polygon structure and sampled geometry. Default image opening is systematic sampling (approximately 2,000 per label file); `--deep` opens every image. Recognition train/val transcript overlap and rejected samples are reported as warnings. Exit codes: 0 = no errors (warnings allowed); 1 = errors; 2 = check could not start.

A format check cannot tell whether a font rendered the correct Bengali conjunct, whether a crop is legible or whether a transcript matches its pixels. Use contact sheets and real-font review as well.

### Developer self-tests

| Command | Coverage |
|---|---|
| `python -m source.utils.selftest.selftest_labels` | Unicode forms, character classes, CTC rules |
| `python -m source.core.selftest_synth` | Synthetic fixture fonts/corpus, REC/DET, polygons, punctuation, deterministic output, safety, manifest/export and quotas |
| `python -m source.core.selftest_augmentations` | Effect parameters, image transformations, polygon tracking, aspect guard and augmented generation |
| `python -m source.core.selftest_synth --real-fonts` | Additional polygon tests with local fonts |
| `python -m source.utils.selftest.selftest_shared` | Byte-identical shared label files and import isolation across generator/trainer |

If the trainer is not a sibling checkout, pass `--other PATH`; for local-only checks pass `--allow-missing-other`. The synthetic fixture fonts draw stand-in shapes and do not prove real Bengali shaping quality.

**Source-package verification:** In an isolated source-snapshot verification, the label suite passed 59/59 checks, the generator suite passed 65/65 checks, and the local-only shared suite passed 4/4 checks (cross-project comparison skipped). These ran in an isolated Linux Python 3.13.5 environment with Pillow 12.3.0 and RAQM/HarfBuzz enabled, not the original Windows production environment. The augmentation suite was attempted but did not finish within the execution limit; its final result is not verified. The full production dataset was not regenerated or decoded during this review.

## Performance and reproducibility

The generation workload is primarily CPU-side font inspection, shaping, pixel composition, image encoding and disk I/O. The corpus is loaded into memory, and each worker initializes its own font bank/cache. Multiprocessing uses unordered job completion with chunks of 16; results are sorted by split/index before labels are written. On Windows, process spawning and serialization may increase RAM usage.

| Resource or measurement | Status |
|---|---|
| Recorded output volume | 200,500 recognition metadata rows |
| Configured workers | 4 |
| Recognition storage estimate | ~17 KB/crop (historical estimate embedded in checker) |
| Estimated storage for 200,500 crops | ~3.41 GB, excluding variable overhead/export duplication |
| Detection storage estimate | ~150 KB/page (checker estimate, not measured at scale) |
| Production run wall time / crops per second | Not available |
| Peak RAM / CPU utilization | Not measured |
| Actual dataset disk usage | Not available from metadata |

Use the `run_jobs()` elapsed-time print and actual successful counts to calculate generation throughput; benchmark with fixed inputs, counts and settings across worker counts. The checker recommends free space of roughly twice its image-size estimate. The default corpus cap of 100 million accepted lines is high: lower it when RAM is limited.

### Deterministic generation

Each retry initializes Python and NumPy randomness from a seed derived from:

```text
seed : stage : split : index : attempt
```

Recognition kind has its own per-index seed. This decouples sample randomness from scheduling order. The fixture tests compare output from different worker counts. Reproducing pixels across machines additionally requires matching corpus bytes/order, fonts, background files, effective settings, generator version and relevant library versions. Manifest timestamps naturally differ between runs.

## Limitations and next steps

| Current limitation | Recommended next step |
|---|---|
| Synthetic data does not establish real-document accuracy | Build an independently labeled real test set covering scans, photos and mixed-script documents |
| Metadata reveals 31 crops below the checker's 8 px height threshold | Inspect actual crop/label pairs; add an explicit generation-time minimum-size policy if necessary |
| Corpus-line split is not strict word-level isolation | Audit transcript duplicates and keep a separate held-out corpus/test set |
| Font coverage and shaping checks are heuristic | Inspect real font sheets, especially English/fallback output; strengthen eligibility tests |
| Dictionary hash optional; no per-label dictionary membership filtering in generator | Record dictionary SHA-256 and check all recognition labels against the trainer dictionary |
| Manifest counts are requested rather than actual | Report requested, produced and rejected counts distinctly in future manifest schema |
| Large runs store job results and corpus in memory | Profile RAM and throughput; consider incremental writing only if measurements justify it |
| Detection block layouts are synthetic and relatively simple | Add representative real layouts and evaluate polygon quality/reading order |
| Augmentation policy is not validated against real scan distributions | Compare light/medium/heavy policies with real-document evaluation; avoid excessive degradation of thin strokes |
| No measured production generation speed or memory benchmark supplied | Record reproducible worker-count, elapsed-time and peak-memory benchmarks |

These are engineering recommendations, not implemented future features.

## Troubleshooting

| Symptom | Likely cause / action |
|---|---|
| `No module named source` | Run from the repo root; verify `source/core`, `source/utils` and other expected directories exist |
| No usable Bengali fonts | Use real Unicode fonts, inspect rejection reasons, GSUB and RAQM/HarfBuzz support |
| English text appears as Bengali shapes | Legacy ANSI/Bijoy font or unsuitable fallback; inspect the font sheet and trusted Latin folder |
| No English/Bengali lines in a split | Add enough corpus text in the required script; with a small corpus, the hash validation pool may be empty |
| Many CTC/too-long rejections | Reduce `chars_max`, inspect repeated characters, verify trainer contract |
| Many too-wide rejections | Reduce sampled length or padding assumptions; inspect aspect cap before relaxing it |
| Missing or unreadable backgrounds | Check path and files; generator falls back to procedural backgrounds |
| Memory pressure / worker failures | Try `--workers 1`, lower corpus cap, inspect RAM and disk throughput before increasing workers |
| Run directory already exists | Choose a new run name; generation never overwrites an existing run |
| Checksum differs | Inspect changes to labels; do not silently edit manifest hashes to bypass checks |
| Export path already exists or `.partial` remains | Inspect the destination; remove an interrupted partial copy only after confirming it is safe, or use another run name |
| Train/val overlap warning | Audit repeated words, templates and corpus reuse; establish independent evaluation data |

## Repository structure

```text
Synthetic_data/
├── README.md
└── source/
    ├── config/
    │   └── cfg_synth.yml
    ├── constants/
    │   ├── ocr_constants.py
    │   └── shared_constants.py
    ├── core/
    │   ├── gen_synthetic.py
    │   ├── check.py
    │   ├── export_to_trainer.py
    │   ├── selftest_synth.py
    │   ├── selftest_augmentations.py
    │   └── augmentations/
    │       ├── pipeline.py
    │       ├── geometric.py
    │       ├── photometric.py
    │       └── presets.py
    ├── utils/
    │   ├── common.py
    │   ├── synth_text.py
    │   ├── synth_render.py
    │   ├── fake_fonts.py
    │   ├── text/unicode_text.py
    │   └── selftest/
    │       ├── selftest_labels.py
    │       └── selftest_shared.py
    ├── data/           # user-supplied input assets
    └── output/         # generated runs and previews
```

The tree shows the principal code modules and configured local data/output paths, not every repository file. The code package's paths are shown under `source/` because its imports and root-resolution helper require that repository layout.

### Technology stack

| Component | Technology |
|---|---|
| Runtime and parallel generation | Python, multiprocessing |
| Image rendering and effects | Pillow, RAQM/HarfBuzz, NumPy |
| Font inspection | FontTools |
| Configuration | PyYAML |
| Progress display | tqdm (optional) |
| Output / integrity | PNG, JPEG, UTF-8 TSV, JSON/JSONL, SHA-256 |
| Target training ecosystem | PaddleOCR |

## Contributions

Keep changes scoped and preserve the label contract. When modifying Unicode rules or shared constants, update the trainer's mirrored files as well and run the shared-file test. Changes that alter output for an identical seed/config should be accompanied by a generator version review. Include a small reproducible configuration, relevant check output and actual preview samples when reporting rendering or augmentation issues. Avoid committing large generated datasets, private corpus files or unlicensed fonts.

## References

- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) — target OCR training and label formats.
- [Unicode Standard Annex #15](https://unicode.org/reports/tr15/) — Unicode normalization.
- [Connectionist Temporal Classification](https://www.cs.toronto.edu/~graves/icml_2006.pdf) — sequence alignment without per-character segmentation.
- [Pillow](https://pillow.readthedocs.io/) and [FontTools](https://fonttools.readthedocs.io/) — rendering and font inspection libraries.

## Author, contact and license

**Rizoan Hossain Rishad** — [GitHub profile](https://github.com/RizoanHossainRishad) · [OCR project issues](https://github.com/RizoanHossainRishad/Bengali-OCR/issues).

The supplied source archive does not include a project-level license. Consult the repository's license, if present, before redistribution; no new license is assigned by this README. Corpus, font and background assets have their own usage and redistribution terms.

---

**Project principle:** A synthetic image is useful for OCR only when its visual content, ground-truth encoding and target model constraints agree.
