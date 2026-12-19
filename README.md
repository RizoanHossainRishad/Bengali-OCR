# Bengali + English OCR Training Project

A beginner-friendly guide to understanding, running, and improving the
PaddleOCR fine-tuning project.

> **Project:** `Paddle_OCR`  
> **OCR framework:** PaddleOCR v3.7.0  
> **Target:** Printed Bengali + English documents  
> **Models:** PP-OCRv5 mobile detector + PP-OCRv5 mobile recognizer  
> **Last project status recorded:** 22 November 2026  
> **Primary environment:** Windows, Python 3.12, NVIDIA GPU

## Train recognition with Weights & Biases

The current recognition config reads `rec_mixed_v1` through
`source/data/synthetic/rec_mixed_v1`. That junction points at the generated
dataset in `Synthetic_data`. Keep the generator output and `source/data/rec_dict.txt`
available during training.

Add your W&B key to the ignored `.env` in the project root as `WANDB_API_KEY=your_key`.
Set the dashboard project under `wandb.project` in `source/config/cfg_train.yml`.
W&B records per-step total, CTC, and NRTR losses, learning rate, recognition accuracy,
normalized edit similarity, validation throughput, best accuracy, and the rendered
settings. Checkpoints and the full console log stay in `source/models/<run>/`.

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -m source.service.train --stage rec --run-name rec_mixed_v1
```

An empty key defaults to offline logging under `source/models/<run>/wandb/`.
Set `WANDB_MODE=offline` to select offline logging explicitly, or pass `--no-wandb`
to train with the console and file logs only. The SDK is pinned in `requirements.txt`.

The sections below document the wider OCR pipeline. Separate inference and evaluation tools,
the old reports, and fixture-based tests were archived outside this training checkout.
Examples that use those tools or files require restoring them from the archive.


<details>
<summary><strong>Table of contents</strong> — jump to any section</summary>

1. [Start here: what is this project?](#1-start-here-what-is-this-project)
2. [Current project status](#2-current-project-status)
3. [Learn the OCR pipeline before running commands](#3-learn-the-ocr-pipeline-before-running-commands)
4. [The detector: finding text on a page](#4-the-detector-finding-text-on-a-page)
5. [The recognizer: reading a cropped text line](#5-the-recognizer-reading-a-cropped-text-line)
6. [Why Bengali OCR needs special handling](#6-why-bengali-ocr-needs-special-handling)
7. [How the two repositories exchange data](#7-how-the-two-repositories-exchange-data)
8. [Understanding the training data](#8-understanding-the-training-data)
9. [How model training works](#9-how-model-training-works)
10. [The training configuration](#10-the-training-configuration)
11. [Set up the environment](#11-set-up-the-environment)
12. [The normal workflow, explained step by step](#12-the-normal-workflow-explained-step-by-step)
13. [Useful commands and what each one does](#13-useful-commands-and-what-each-one-does)
14. [How to evaluate OCR quality](#14-how-to-evaluate-ocr-quality)
15. [Page dataset export and label-quality tools](#15-page-dataset-export-and-label-quality-tools)
16. [Inference output format](#16-inference-output-format)
17. [Project folder structure](#17-project-folder-structure)
18. [Important scripts and their responsibilities](#18-important-scripts-and-their-responsibilities)
19. [Known issues and operational risks](#19-known-issues-and-operational-risks)
20. [First full recognition run: safe run sheet](#20-first-full-recognition-run-safe-run-sheet)
21. [What to inspect after training](#21-what-to-inspect-after-training)
22. [Things that can silently cause problems](#22-things-that-can-silently-cause-problems)
23. [Recommended next steps](#23-recommended-next-steps)
24. [Glossary](#24-glossary)
25. [Final mental model](#25-final-mental-model)

</details>

---

## 1. Start here: what is this project?

This project is a workbench for adapting an existing OCR system to read
printed Bengali and English text more accurately.

OCR means **Optical Character Recognition**. It is the process of
converting text inside an image into editable text.

For example, an OCR system receives a scanned page like this:

``` text
[ Image of a printed Bengali textbook page ]
```

and tries to produce text such as:

``` text
বাংলা ভাষা একটি সমৃদ্ধ ভাষা।
This is an English sentence.
```

The goal here is not to build an OCR model completely from zero.
Instead, the project starts with existing PaddleOCR models and
**fine-tunes** them using data that contains Bengali and English text.

Fine-tuning means taking a model that has already learned useful visual
patterns and teaching it to handle a new language or document style.

### What this project is responsible for

This repository handles four main jobs:

1.  **Prepare and validate training data** that has already been
    generated or collected.
2.  **Train or fine-tune** the text detector and text recognizer.
3.  **Export trained checkpoints** into models that can be used for
    prediction.
4.  **Run inference and evaluate results** to understand how well the
    OCR system reads real pages.

### What this project does not do

- It does not generate synthetic training images. That work belongs to
  the separate sibling project named `Synthetic_data`.
- It does not modify the original PaddleOCR source code. PaddleOCR is
  checked out under `source/service/PaddleOCR` and treated as an external
  dependency.
- It does not currently contain a completed, fully trained Bengali
  recognizer.
- It does not currently contain the box-level ground-truth data needed
  to measure or fine-tune the detector.
- It is not the old TTS project that previously used this folder. The
  old TTS README and notebook are separate historical material.

### The two-project arrangement

Think of the two repositories as two teams with different
responsibilities:

``` text
┌─────────────────────────────┐
│       Synthetic_data        │
│                             │
│ Creates training examples   │
│ - text rendered as images   │
│ - fonts and backgrounds     │
│ - blur, noise and variation │
│ - labels and manifest       │
└──────────────┬──────────────┘
               │
               │ Finished dataset folder
               │ + manifest.json
               ▼
┌─────────────────────────────┐
│          Paddle_OCR         │
│                             │
│ Checks the dataset          │
│ Trains detector/recognizer  │
│ Exports trained models      │
│ Runs OCR on page images     │
│ Evaluates the predictions   │
└─────────────────────────────┘
```

The projects do not import Python code from each other. The hand-off is
through finished dataset folders and a few deliberately duplicated
Unicode-related files.

This separation is useful because the image-generation code can change
without changing the training code, and the training code can change
without depending on the generator’s internal implementation.

---

## 2. Current project status

This section is important. A command existing in the repository does not
automatically mean that the complete workflow has been tested.

The labels below distinguish what has actually been run from what is
only planned.

| Label                   | Meaning                                                                                                     |
|:------------------------|:---------------------------------------|
| **Verified: ran**       | The command or behaviour was executed successfully in the recorded environment.                             |
| **Read from source**    | The behaviour was checked in PaddleOCR v3.7.0 source code, but may not have been exercised in this project. |
| **Estimate**            | A calculation based on measured values; not a measured long-run result.                                     |
| **Unverified: not run** | The workflow exists or is documented, but has not yet been executed successfully.                           |
| **Open issue**          | A known limitation or decision that still needs attention.                                                  |

### Status as recorded on 22 November 2026

| Area                          | Current state                                      | What that means                                                                                                                        |
|:------------------------------|:---------------------------------------------------|:------------------------------------------------------------------|
| Python and Paddle environment | Working and pinned                                 | GPU visibility, smoke training and pre-flight checks have been demonstrated.                                                           |
| Synthetic recognition data    | 10,000 lines pass `check_data`                     | The data pipeline is usable for an initial recognition experiment.                                                                     |
| Real page dataset             | 1,051 pages exported and split                     | Full-page images and page transcripts are available, but they are not line-crop labels.                                                |
| Text detector                 | Official pretrained detector loads and finds boxes | It has been visually inspected on development pages. There are no box labels yet for a proper detection score or detector fine-tuning. |
| Text recognizer               | Smoke training only                                | Training runs on the GPU and loss decreases, but a real training run has not been completed.                                           |
| Page-level evaluation         | Tools and self-tests exist                         | Evaluation on actual predictions from a trained recognizer has not yet been run.                                                       |
| Automated checks              | Five trainer-side self-tests (eval, det, api, shared, labels) | The sibling project also has its own shared-file checks.                                                                               |
| Version control / CI          | Git only, no CI                                    | The folder is a Git repository (branch `paddle`) but has no CI; tests are run manually.                                                               |

### What the smoke runs proved — and what they did not prove

A smoke run is a small, short training run used to check that the
training pipeline can execute.

The recorded recognition smoke runs showed that:

- PaddlePaddle could use the GPU.
- The model could load most of the pretrained weights.
- The training loop could process batches.
- The loss decreased during the short run.

For example, one batch-32 smoke run went from a loss of approximately
`192` to `47` over 250 steps.

> [!WARNING]
> The recognition accuracy remained `0.0` in these short runs. The smoke runs **do not demonstrate useful OCR accuracy**; they only demonstrate that the training process can run.

A full recognition training run, checkpoint export, inference on real
pages, and page-level evaluation are still unverified.

### Important data distinction

The current real page dataset contains:

- 1,051 full-page images;
- one full-page transcript per image;
- 924 train rows;
- 55 development rows;
- 72 locked test rows.

A full-page transcript tells us what text should appear on a page. It
does **not** tell the training system exactly where each individual text
line is located.

That distinction matters:

``` text
Full-page image + full-page transcript
              │
              ├── Useful for page-level evaluation
              │
              ├── Useful for building a text corpus
              │
              └── Not automatically a recognition crop + line label
```

Recognition training needs an image crop of one text line and the exact
text inside that crop. Detection training needs an image and polygon
coordinates around each text line.

---

## 3. Learn the OCR pipeline before running commands

An OCR system has to solve two different visual problems:

1.  **Where is the text?**
2.  **What does the text say?**

This project solves those problems with two separate neural networks.

### 3.1 The complete page-to-text flow

``` text
             INPUT
       Scanned page image
                │
                ▼
      ┌───────────────────┐
      │  1. TEXT DETECTOR │
      │                   │
      │ Finds text regions│
      └─────────┬─────────┘
                │
                ▼
      Text-line polygons
      (four corner points)
                │
                ▼
      Crop and straighten
      each detected line
                │
                ▼
      ┌───────────────────┐
      │ 2. TEXT RECOGNIZER│
      │                   │
      │ Reads each crop   │
      └─────────┬─────────┘
                │
                ▼
      Text + confidence
      for each crop
                │
                ▼
      ┌───────────────────┐
      │ 3. READING ORDER  │
      │                   │
      │ Sorts and joins   │
      │ the recognized    │
      │ text regions      │
      └─────────┬─────────┘
                │
                ▼
             OUTPUT
          Page text
```

The detector and recognizer are neural networks. Reading order is
ordinary Python logic written for this project.

### 3.2 Detector versus recognizer

| Question         | Detector                            | Recognizer                                        |
|:-----------------|:------------------------------------|:--------------------------------------------------|
| Main job         | Find text locations                 | Read text from an image crop                      |
| Input            | Whole page image                    | One cropped text line                             |
| Output           | Polygon coordinates around text     | Character string and confidence                   |
| Training example | Page image + polygon labels         | Text-line crop + exact transcript                 |
| Main evaluation  | Precision, recall and H-mean        | Exact accuracy, edit distance, CER/WER            |
| Typical error    | Misses a line or combines two lines | Detects the line but reads characters incorrectly |

A useful way to remember this:

- If the system does not find a line, the recognizer never gets a chance
  to read it.
- If the system finds the correct line but produces the wrong letters,
  the recognizer is the likely source of the error.
- If each line is read correctly but the page is assembled in the wrong
  order, the reading-order logic is responsible.

### 3.3 Why train the detector and recognizer separately?

They learn different tasks from different labels.

A detector learns the visual shape and location of text regions. A
recognizer learns the relationship between pixels and characters.

Training both at once would require a more complicated end-to-end setup
and suitable data for both tasks. This project uses PaddleOCR’s separate
detector and recognizer training stages.

The current plan is to use the pretrained detector first and focus on
recognition training. Detector fine-tuning should be considered only
after real polygon annotations are available and the pretrained detector
has been evaluated adequately.

---

## 4. The detector: finding text on a page

The project uses the **DB (Differentiable Binarization)** detector from
the PP-OCRv5 mobile model family.

### 4.1 What does a detector actually predict?

Imagine a scanned page. The detector examines the image and estimates
which pixels are likely to belong to text.

It produces maps that describe:

- the probability that a pixel belongs to text;
- a threshold map that helps separate text from the background;
- an approximate binary map.

The inference process turns the probability map into connected text
regions and then into polygons.

``` text
Page image
    │
    ▼
PPLCNetV3 backbone
Extracts visual features
    │
    ▼
RSEFPN neck
Combines features at different scales
    │
    ▼
DBHead
Predicts text-related maps
    │
    ▼
Probability map
    │
    ▼
Threshold + connected regions
    │
    ▼
Text polygons
```

### 4.2 The detector’s model components

| Component              | Simple explanation                                                                                   |
|:-----------------------|:--------------------------------|
| **PPLCNetV3 backbone** | A lightweight convolutional network that extracts visual features from the page.                     |
| **RSEFPN neck**        | Combines features from different image scales so that small and large text can be represented.       |
| **DBHead**             | Predicts the maps used to locate text regions.                                                       |
| **DB**                 | Differentiable Binarization; the method used to turn text-probability information into text regions. |

The configuration read from PaddleOCR v3.7.0 uses a PPLCNetV3 backbone,
an RSEFPN neck and a DBHead.

### 4.3 How detector training labels work

The detector needs to know where text is located.

A label contains:

- the image path;
- the text transcription for each region;
- four polygon points describing the region.

The polygon is usually drawn around one complete text line.

During training, PaddleOCR creates target maps from those polygons. It
shrinks the polygon to create a text-region target and builds a
border/threshold target around it.

Regions labelled `###` are treated as don’t-care regions. They are not
used as normal text targets.

Very small boxes are ignored by the configured training process when
their short side is below 8 pixels.

### 4.4 Current detector status

The official pretrained PP-OCRv5 mobile detector has been loaded and
visually inspected on development pages. It produced boxes on the
inspected pages.

That is a useful baseline check, but it is not a proper detector
evaluation.

Why not?

Because the current full-page dataset has transcripts but no manually
verified text-line polygons. Without ground-truth boxes, the project
cannot calculate reliable detector precision, recall or H-mean.

**Current decision:** do not fine-tune the detector until real box
annotations exist and the pretrained detector’s performance has been
judged against them.

### 4.5 Detector settings used by the inference model

The values below were read from the pretrained model’s inference
configuration:

| Setting          |  Value | Meaning                                  |
|:-----------------|-------:|:-----------------------------------------|
| `thresh`         |  `0.3` | Pixel probability threshold              |
| `box_thresh`     |  `0.6` | Minimum box confidence threshold         |
| `unclip_ratio`   |  `1.5` | Expands detected polygons                |
| `max_candidates` | `1000` | Maximum candidate regions                |
| `limit_side_len` |  `960` | Long-side resize limit used by the model |

The inference pipeline exposes options such as `--det-thresh`,
`--det-box-thresh`, `--unclip-ratio` and `--limit-side-len`.

These are detector settings. They do not change how the recognizer reads
Bengali characters.

---

## 5. The recognizer: reading a cropped text line

Once the detector finds a line, the system crops that line from the page
and sends it to the recognizer.

The recognizer used here is **SVTR_LCNet**, from the PP-OCRv5 mobile
recognition configuration. It uses **CTC** for sequence recognition and
an auxiliary **NRTR** head during training.

### 5.1 The recognizer’s input and output

The recognizer does not normally receive a complete page. It receives
one horizontal text-line crop.

``` text
Input crop
┌──────────────────────────────────────────┐
│ বাংলা ভাষা একটি সমৃদ্ধ ভাষা।             │
└──────────────────────────────────────────┘
                    │
                    ▼
              Image features
                    │
                    ▼
          Character probabilities
                    │
                    ▼
             CTC decoding
                    │
                    ▼
          "বাংলা ভাষা একটি..."
```

The training configuration uses a recognition image height of 48 pixels
and a width of up to 320 pixels.

### 5.2 What are the parts of SVTR_LCNet?

| Part          | Simple explanation                                                                     |
|:--------------|:------------------|
| **PPLCNetV3** | Looks at the pixels and extracts visual features.                                      |
| **SVTR neck** | Uses transformer-style visual blocks to understand relationships across the text line. |
| **CTCHead**   | Predicts character probabilities across a sequence of time steps.                      |
| **NRTRHead**  | An auxiliary transformer decoder used to provide an additional training signal.        |

The SVTR component helps the recognizer understand both local patterns
(nearby visual details) and relationships across a longer text line.

### 5.3 CTC explained with a small example

CTC stands for **Connectionist Temporal Classification**. It is a way to
train a model to read a sequence when the exact alignment between image
positions and characters is not given.

The model predicts a character distribution at each time step. Its
output includes a special `blank` symbol.

During decoding:

1.  Repeated neighbouring predictions are merged.
2.  Blank symbols are removed.

For example, a simplified prediction might look like this:

``` text
Raw model output:   ক   ক   blank   ষ   ষ
                       │
Merge neighbours:  ক   blank   ষ
                       │
Remove blank:      ক   ষ
                       ▼
Decoded text:       কষ
```

This example is only to explain the decoding rule. It is not a claim
about a specific Bengali word.

The blank symbol matters. If two identical characters are next to each
other in the final text, CTC needs a blank between their predictions so
that the decoder does not merge them into one character.

### 5.4 Why the 40-time-step training limit matters

This is one of the most important technical constraints in this project.

In the training path of the configured recognizer, the backbone pools
the image feature map to a sequence of **40 time steps**.

A label must fit into those steps. A label needs at least:

``` text
number of code points
+ number of adjacent repeated characters
```

The second part is needed because CTC needs a blank between repeated
neighbouring characters.

This is why the project keeps recognition labels at roughly 30 Unicode
code points or fewer. It leaves some room for repeated characters.

**Important:** Bengali code points are not the same thing as the number
of visible characters. A conjunct can contain several code points while
appearing as one connected glyph. See the Bengali Unicode section below.

PaddleOCR may silently drop labels that cannot fit the configured
training limit. The project’s `check_data` command reports lines that
exceed the limit.

### 5.5 Training width and horizontal squeezing

The recognizer resizes a crop to height 48. If the resized width is
greater than 320 pixels, it is squeezed horizontally to fit the
configured input width.

The input aspect ratio is:

``` text
320 / 48 = 6.67
```

A crop much wider than this can lose horizontal detail when squeezed.
This is particularly important for Bengali because vowel signs, matras
and other marks can be thin and visually close to neighbouring letters.

Approximately 18% of the current synthetic crops were wider than the
320-by-48 aspect ratio and were squeezed.

If real text lines are regularly too wide, the team needs to decide
whether to:

- split long lines into smaller text segments; or
- increase the recognizer input width and reduce the batch size to
  control GPU memory.

That decision should be made before producing a large amount of real
line-crop data.

### 5.6 Training behaviour versus inference behaviour

The source code shows an important difference:

- During training, the configured backbone produces 40 time steps.
- In the evaluation path examined in the source, the sequence length can
  grow with input width.

This means the architecture may accept wider crops during inference. It
does **not** prove that a model trained mostly on short lines will
correctly recognize very long lines.

The actual inference behaviour through the installed PaddleOCR/PaddleX
path has not been verified for this project. Long-line performance must
be measured using real pages.

### 5.7 Recognition metrics

The training log includes:

| Metric          | Meaning                                                      |
|:----------------|:-------------------------------------------------------------|
| `acc`           | Percentage of recognition crops predicted exactly correctly. |
| `norm_edit_dis` | A normalized edit-distance score; 1.0 is perfect.            |
| `CTCLoss`       | Training loss from the CTC head.                             |
| `NRTRLoss`      | Auxiliary training loss from the NRTR head.                  |
| `loss`          | Combined training loss.                                      |

A decreasing loss is a useful sign that optimization is happening. It is
not enough to prove that the recognizer reads real documents correctly.

---

## 6. Why Bengali OCR needs special handling

Bengali text is not simply a Latin alphabet with different-looking
letters. Its writing system has structural properties that affect how
labels must be stored, counted and rendered.

### 6.1 Bengali is an abugida

In an abugida, a consonant normally carries an inherent vowel. Other
vowel signs can attach to the consonant and may appear before, after,
above or below it.

Bengali also uses:

- **Matra:** the headline that connects letters across a word;
- **Hasanta:** `্` (U+09CD), which suppresses the inherent vowel and
  helps form conjuncts;
- **Conjuncts:** combinations of consonants, often joined using the
  hasanta;
- **Nukta:** a mark used in forms such as ড়, ঢ় and য়.

A visible glyph can therefore be made from several Unicode code points.

### 6.2 Code point versus glyph

A **code point** is a Unicode value stored in the text. A **glyph** is
the visible shape drawn on the page.

They are not always one-to-one.

For example:

``` text
ক + ্ + ষ
      │
      ▼
    ক্ষ
```

The displayed conjunct may look like one connected glyph, but the
underlying text contains multiple code points.

Why does this matter?

The recognizer’s label-length limit counts Unicode code points, not the
number of visible glyphs. A line that looks short can still contain many
code points.

The project uses `source/utils/text/unicode_text.py` to count and normalize
Bengali text consistently.

### 6.3 Unicode normalization: why one spelling can have two encodings

Some Bengali letters can be represented in more than one Unicode form.

The project specifically handles the forms used for:

- ড়
- ঢ়
- য়

They can be stored as a precomposed code point or as a base letter plus
nukta.

The two forms may look the same when rendered, but a computer treats
them as different sequences unless they are normalized.

Imagine that the training set contains one form and the validation set
contains the other. The model can produce text that looks correct to a
person but still be marked wrong by an exact string comparison.

To avoid that problem, every label source must use one normalization
choice.

The configuration key is:

``` yaml
labels:
  nukta_form: nfc
```

The available choices are `nfc` and `precomposed`. The current default
is `nfc`.

The same choice must be used by:

- real recognition labels;
- synthetic recognition labels;
- the recognizer dictionary;
- the training configuration;
- the synthetic generator configuration.

The dataset manifest records the normalization choice, and `check_data`
rejects a mismatch.

### 6.4 Which characters should normalization remove?

The normalization utility removes certain invisible or unwanted
formatting characters, converts non-breaking spaces to ordinary spaces,
and applies the selected nukta form.

It does **not** remove:

- the hasanta;
- the zero-width joiner (ZWJ);
- the zero-width non-joiner (ZWNJ).

Those characters can affect how Bengali text is represented and must not
be casually deleted.

### 6.5 Why the project starts from Devanagari weights

At the time of this project setup, there was no official Bengali
PP-OCRv5 recognizer available for this configuration.

The project therefore starts from the Devanagari PP-OCRv5 mobile
recognizer.

This is a reasonable starting point because Bengali and Devanagari are
both abugidas and both use a headline-like writing structure. The
pretrained model can provide useful visual features.

However, the Devanagari dictionary is not the Bengali dictionary. The
output layers have different shapes, so four output-related layers do
not load and are initialized randomly.

This is expected. The remaining compatible pretrained layers load
successfully.

Starting from Devanagari weights is a transfer-learning decision, not
proof that Bengali accuracy will be good without training.

### 6.6 Correct text rendering is also important

Synthetic Bengali images must be rendered with a shaping engine that can
correctly position vowel signs and form conjuncts.

The generator uses Pillow with Raqm and FriBiDi support for shaping.
Without correct shaping, synthetic training images may contain malformed
Bengali text even when their text labels are correct.

That would teach the recognizer the wrong visual patterns.

The FriBiDi DLL setup belongs to the `Synthetic_data` project, not this
training repository.

---

## 7. How the two repositories exchange data

The generator and trainer have a strict boundary.

### 7.1 What crosses the boundary?

The projects exchange only:

1.  Finished synthetic dataset folders exported by `Synthetic_data`.
2.  A corpus text file created by this project and placed in the
    generator’s corpus directory.
3.  Three small source files that must remain identical in both
    repositories.

The shared files are:

``` text
source/utils/text/unicode_text.py
source/constants/shared_constants.py
source/utils/selftest/selftest_labels.py
```

The shared-file self-test checks that the copies have not drifted.

### 7.2 Why does every synthetic run have a manifest?

A synthetic dataset is not just a folder of images. It was created using
particular choices, such as:

- Unicode normalization;
- image geometry;
- label format;
- dictionary information;
- checksums of label files.

The generator writes these details into `manifest.json`.

When the trainer receives the dataset, `check_data` reads the manifest
and checks whether the dataset still matches the trainer’s
configuration.

For example, if the synthetic dataset was created with one nukta
normalization form but the trainer expects another, training should stop
rather than silently mix incompatible labels.

The manifest also helps detect a label file that has been changed after
generation.

### 7.3 Data hand-off diagram

``` text
Synthetic_data
     │
     ├── Generates recognition images
     ├── Generates recognition labels
     ├── Optionally generates detection labels
     └── Writes manifest.json
              │
              ▼
       export_to_trainer.py
              │
              ▼
Paddle_OCR/source/data/synthetic/<run_name>/
              │
              ▼
       check_data.py
              │
       ┌──────┴──────┐
       │             │
    PASS           FAIL
       │             │
       ▼             ▼
  Training       Fix mismatch
```

Do not copy partially generated data into the trainer and assume it is
ready. Use the export process and then run the trainer-side data checks.

---

## 8. Understanding the training data

There are two separate training tasks, so there are two different label
formats.

### 8.1 Recognition data: image crop plus text

A recognition sample contains one image crop and the exact text printed
inside that crop.

The label file format is:

``` text
<image path><TAB><text>
```

Example:

``` text
images/rec_00001.jpg    বাংলা ভাষা
images/rec_00002.jpg    This is English.
```

The separator is a real tab character, not a series of spaces.

Each image should contain one horizontal text line, cropped tightly with
a small margin.

The crop must include the full matra/headline and any marks above or
below the baseline. If the crop cuts off a mark, the model is being
asked to learn from an incomplete image.

Transcribe what is printed, not what you think the author intended. Keep
spelling, case, punctuation and spaces as they appear.

### 8.2 Recognition data rules

| Rule                                                 | Why it matters                                                             |
|:-----------------------------------------------------|:------|
| One text line per crop                               | The recognizer is trained to map one line image to one text sequence.      |
| Keep lines around 30 code points or fewer            | The training path has a fixed 40-step CTC sequence.                        |
| Use one normalization form                           | Visually identical Unicode forms should not become different labels.       |
| Keep image crops horizontal                          | The current configuration is not designed for vertical or curved text.     |
| Include every character you expect the model to read | Characters missing from the dictionary cannot be decoded correctly.        |
| Include enough examples of each character            | A character appearing only a few times is unlikely to be learned reliably. |
| Include mixed Bengali and English examples           | The target is bilingual OCR, not Bengali-only OCR.                         |

Useful coverage includes Bengali consonants, vowel signs, common
conjuncts, Bengali and ASCII digits, danda, punctuation, dates,
currency, English letters and mixed-language lines.

### 8.3 Detection data: page image plus polygon labels

A detection sample contains a page image and the polygon around every
text line.

The label format is:

``` text
<image path><TAB><JSON list of text regions>
```

Example structure:

``` json
{
  "transcription": "বাংলা ভাষা",
  "points": [[20, 30], [240, 30], [240, 70], [20, 70]]
}
```

In the actual label file, the JSON list is written on one line after the
image path.

Each polygon has four points in pixel coordinates. Points should follow
the expected clockwise order, starting near the top-left.

Important annotation rules:

- Draw one box per text line, not one box per word or paragraph.
- Include the full text line, including the matra and descending marks.
- Label every visible text region.
- Use `###` for a region that should be ignored by training.
- Do not leave visible text unlabelled. An unlabelled text region can
  teach the detector that text is background.
- Very small boxes may be ignored by DB training.

### 8.4 Training, validation and test data

These three splits have different jobs.

| Split                | Purpose                                     | Can it influence model decisions? |
|:---------------------|:--------------------------------------------|:----------------------------------|
| **Train**            | Used to update model weights                | Yes                               |
| **Validation / dev** | Used to compare checkpoints and settings    | Yes                               |
| **Test**             | Used only for final, independent evaluation | No — keep it locked until the end |

Validation and test data should contain real images. Synthetic
validation data is useful for checking whether the training pipeline
works, but it does not measure performance on real documents.

Split by document, page or photo session — not by randomly splitting
crops from the same page. Crops from one page share fonts, paper
texture, scanning quality and layout. If similar crops appear in both
train and validation, the validation score can look better than
real-world performance.

### 8.5 Real data versus synthetic data

Synthetic data is useful because it can create many labelled examples
cheaply. It can cover character combinations, fonts, backgrounds and
image distortions.

But synthetic images are still generated images. Real scans contain
imperfections that a generator may not reproduce exactly.

This difference is called the **synthetic-to-real gap**.

A useful training plan is:

``` text
Start with synthetic data
          │
          ▼
Check that training works
          │
          ▼
Collect real labelled line crops
          │
          ▼
Mix real + synthetic training data
          │
          ▼
Choose checkpoints using real validation data
```

The current project has a 10,000-line synthetic recognition run named
`rec10k_v1`.

The trainer can mix several label files. `train_ratios` controls the
fraction sampled from each training file in an epoch.

For example:

``` yaml
rec:
  train_labels:
    - source/data/real/rec_train.txt
    - source/data/synthetic/rec10k_v1/rec_train.txt
  train_ratios:
    - 1.0
    - 0.1
```

If the real file has 4,000 lines and the synthetic file has 40,000
lines, sampling 10% of the synthetic file gives roughly 4,000 synthetic
examples per epoch. That is approximately a 1:1 real-to-synthetic sample
count.

A starting ratio between 1:1 and 3:1 synthetic-to-real has been
suggested for experimentation, but it is **not a measured optimum**.
Compare results using real validation lines.

Do not use synthetic validation files to choose the final checkpoint
once real validation data exists.

### 8.6 Current real page dataset and its split

The project uses the Hugging Face dataset
`swapnil7777/bangla-ocr-dataset` as a page-level dataset.

The export contains 1,051 JPEG pages and their full-page transcripts.

The final split is stored in:

``` text
source/data/hf_pages/split_final.json
```

| Split                 | Source books              | Rows | Use                                          |
|:----------------------|:--------------------------|-----:|:---------------------------------------------|
| Development           | Chemistry and music books |   55 | Development evaluation                       |
| Test — locked         | Physics and ICT textbooks |   72 | Final evaluation only                        |
| Train / corpus source | Remaining 34 books        |  924 | Corpus building and project training support |

The locked test split has a SHA-256 hash stored in `split_final.json`.
Evaluation recomputes the hash and refuses a changed test list.

**Important limitation:** the test set consists of physics and ICT
textbooks. It contains textbook-specific content such as equations,
tables, English terms, figure labels and running headers. Story and
novel pages are not represented in the test set in the same way.
Therefore, a score on this split may not represent literary pages.

Some boundaries in parts of the dataset were not manually checked. Two
excerpts from the same book could still have been assigned to different
splits in those regions.

The dataset card did not list a licence. The project owner’s recorded
decision was to use it for this personal project without redistributing
the data.

### 8.7 Potential additional data sources

The original project notes list these as leads, not verified downloads.
Check the current dataset contents and licence before using them.

| Source                                           | Possible use                                  | What still needs checking                                                                |
|:-------------------------------------------------|:----------------------------------------------|:--------------------|
| BaDLAD                                           | Potentially useful for detection              | Hosting, exact format, whether polygons are line-level, and whether transcriptions exist |
| `MdBayazid01/Bangla_OCR` on Hugging Face         | Possible recognition image/text pairs         | Licence, size and whether images are real scans or rendered text                         |
| `sawradip/BN-synth-OCR`                          | Synthetic OCR examples                        | Contents and licence; synthetic data does not solve the real-image gap                   |
| British Library historical Bengali print         | Possible historical test material             | Historical spelling and typography may not represent modern documents                    |
| Bangla Wikipedia / IndicCorp / OSCAR / Vacaspati | Possible text corpora for synthetic rendering | Dataset-specific terms and redistribution rights                                         |

The original search did not verify a Kaggle dataset of printed Bengali
line crops with transcriptions. Do not assume a dataset is safe to use
commercially just because it is publicly downloadable.

---

## 9. How model training works

Training means repeatedly showing the model labelled examples, measuring
its mistakes and adjusting its internal weights.

### 9.1 Fine-tuning versus training from scratch

| Method                | What happens                                         | Why this project uses it                                       |
|:----------------------|:-----------------------------------------------------|:---------------------------------------------------------------|
| Training from scratch | All model weights start from random values           | Requires more data and training effort                         |
| Fine-tuning           | Start from an existing pretrained model and adapt it | Reuses visual features already learned by the pretrained model |

The recognizer starts from Devanagari PP-OCRv5 mobile weights. Most
compatible layers load. Four output-related layers do not match because
the character dictionary sizes differ, so those layers start with random
weights.

### 9.2 Epoch, batch and step

These words describe how training data is processed.

- **Sample:** one labelled recognition crop.
- **Batch:** a group of samples processed together.
- **Step / iteration:** one optimizer update using a batch.
- **Epoch:** one pass through the selected training samples.

Example:

``` text
10,000 training lines
        │
        ▼
Split into batches
(batch size 32)
        │
        ▼
About 313 batches in one simple pass
        │
        ▼
One epoch
```

The actual number of steps can differ because the project uses
multi-scale batches and the sampler adjusts batch sizes for different
image heights.

### 9.3 Multi-scale batches

The recognizer trains with multiple image heights: 32, 48 and 64 pixels.

The configured batch size refers to the batch at the smallest height.
Taller images use smaller batches to keep memory use under control.

For example, a batch size of 32 can correspond approximately to:

| Image height | Batch size |
|-------------:|-----------:|
|           32 |         32 |
|           48 |         21 |
|           64 |         16 |

This is why the number of samples processed per step is not always the
same.

### 9.4 Optimizer and learning rate

The project uses Adam with:

- beta values `0.9` and `0.999`;
- weight decay `3e-5`;
- a learning-rate warmup period;
- cosine decay after warmup.

The **learning rate** controls how strongly the model weights are
adjusted after each training step.

If it is too high, training can become unstable. If it is too low,
training may progress very slowly.

The current configuration contains the official PP-OCRv5 learning rate
of `0.0005`. That value was designed for a much larger per-card batch
size of 128.

This project is using a smaller batch size on the available workstation.
A lower learning rate, such as `0.0001` with two warmup epochs, has been
proposed as an experiment. It has **not** been tested or approved as the
final setting.

Do not silently assume that either value is optimal. Record the chosen
value and compare experiments on real validation data when available.

### 9.5 Warmup and cosine decay

A learning-rate schedule controls how the learning rate changes over
time.

``` text
Learning rate
     ▲
     │       /─────────\
     │      /           \
     │     /             \
     │____/               \________
     └──────────────────────────────►
       Warmup       Cosine decay
                    Training progress
```

- **Warmup:** starts with a smaller learning rate and gradually
  increases it.
- **Cosine decay:** gradually reduces the learning rate toward the end
  of training.

The schedule helps avoid making large updates too early and then allows
the model to settle into smaller updates later.

### 9.6 Mixed precision (AMP)

The project uses Automatic Mixed Precision, configured as AMP O2.

Mixed precision uses lower-precision floating-point calculations for
much of the model to reduce memory use and improve speed.

The training setup uses loss scaling to protect small gradient values.

If the loss becomes `nan`, one troubleshooting option is to disable AMP
for the recognizer:

``` yaml
rec:
  use_amp: false
```

This is a fallback to test, not a guarantee that AMP is the cause.

### 9.7 Data augmentation

Data augmentation creates controlled variations of training images so
the model does not memorize only one clean appearance.

The recognizer configuration uses augmentations such as:

- blur;
- noise;
- crop and warp;
- colour variation;
- concatenation of additional text samples.

The `RecConAug` operation can join extra samples to make longer training
sequences. The synthetic generator also adds its own image variations.

### 9.8 Checkpoints

A checkpoint is a saved training state.

The project may save:

| Checkpoint      | Meaning                                             |
|:----------------|:----------------------------------------------------|
| `latest`        | Most recent saved training state                    |
| `best_accuracy` | State with the best validation accuracy seen so far |
| `iter_epoch_N`  | Periodic snapshot after an epoch                    |

A checkpoint contains model weights and, depending on the file,
optimizer state and training counters.

The exported inference model is different from a training checkpoint.
Export converts the checkpoint into the format used by the inference
pipeline.

**Current caveat:** `best_accuracy` is currently selected using
synthetic validation data. Until real recognition validation data
exists, it is not a trustworthy indicator of real-page quality.

---

## 10. The training configuration

The main configuration file to edit is:

``` text
source/config/cfg_train.yml
```

The generator has its own configuration:

``` text
Synthetic_data/source/config/cfg_synth.yml
```

Do not confuse the two.

`cfg_train.yml` controls the trainer. It is rendered on top of the
official PP-OCRv5 configuration templates.

### 10.1 Which setting wins?

Configuration precedence is:

``` text
Command-line option
        │ highest priority
        ▼
cfg_train.yml
        │
        ▼
Official model template
        │ lowest priority
        ▼
Final rendered PaddleOCR configuration
```

The final rendered file is saved inside the run folder as
`rendered_config.yml`. Read that file when you need to know exactly what
PaddleOCR received.

### 10.2 Important configuration keys

| Key                                    | What it controls                                          |
|:---------------------------------------|:----------------------------------------------------------|
| `paths.paddleocr_dir`                  | Location of the PaddleOCR checkout                        |
| `paths.data_dir`                       | Base directory used to resolve image paths in label files |
| `paths.output_root`                    | Where training run folders are created                    |
| `paths.reports_root`                   | Where reports are written                                 |
| `paths.pretrained_dir`                 | Where pretrained weights and inference models are stored  |
| `labels.nukta_form`                    | Bengali Unicode normalization choice                      |
| `runtime.gpu`                          | GPU index                                                 |
| `runtime.seed`                         | Random seed                                               |
| `amp.level`                            | Mixed-precision level                                     |
| `rec.template`, `det.template`         | Official structural templates for each model              |
| `rec.train_labels`, `rec.val_labels`   | Recognition training and validation label files           |
| `det.train_labels`, `det.val_labels`   | Detection training and validation label files             |
| `rec.train_ratios`, `det.train_ratios` | Fraction of each training label file sampled per epoch    |
| `rec.dict_path`                        | Recognition character dictionary                          |
| `rec.pretrained`, `det.pretrained`     | Starting pretrained weights                               |
| `epochs`                               | Number of training epochs                                 |
| `batch_size`                           | Per-card batch size                                       |
| `num_workers`                          | Data-loader worker count                                  |
| `lr`                                   | Peak learning rate                                        |
| `warmup_epochs`                        | Learning-rate warmup duration                             |
| `use_amp`                              | Whether mixed precision is enabled                        |
| `eval_every_steps`                     | How often validation runs                                 |
| `save_epoch_step`                      | Periodic checkpoint interval                              |
| `rec.max_text_length`                  | Maximum recognition label length                          |
| `rec.image_height`, `rec.image_width`  | Recognition input geometry                                |
| `rec.train_heights`                    | Multi-scale training heights                              |
| `det.train_crop_size`                  | Detector training crop size                               |
| `det.eval_limit_side_len`              | Detector evaluation resize limit                          |
| `smoke.*`                              | Small settings used by smoke training                     |

### 10.3 A safe rule for configuration changes

Change one meaningful setting at a time and record it.

For example, if you change the learning rate, do not also change the
batch size, augmentation, image width and training data ratio in the
same experiment unless there is a specific reason.

Otherwise, when the result changes, it becomes difficult to understand
which change caused it.

---

## 11. Set up the environment

The commands below are for Windows PowerShell and should be run from the
project root, `Paddle_OCR\`.

### 11.1 Requirements

The recorded setup used:

- Windows 10/11, 64-bit;
- Python 3.12 (3.12.3 was used);
- Git;
- an NVIDIA GPU and a compatible driver;
- internet access for package installation and cloning PaddleOCR.

The recorded workstation had an RTX 3060 Ti with 8 GB VRAM and
approximately 15.9 GB system RAM.

### 11.2 Create the virtual environment

``` powershell
python -m venv .venv
```

A virtual environment keeps this project’s Python packages separate from
other Python projects.

### 11.3 Install the pinned packages

``` powershell
.\.venv\Scripts\python.exe -m pip install --no-deps --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cu126/ -r requirements.txt
```

Why is `--no-deps` important here?

The requirements file pins the packages used by this environment.
Without `--no-deps`, dependency resolution can install
`opencv-python-headless` as well as the intended OpenCV package. Having
two OpenCV packages can cause one to overwrite the other package’s `cv2`
files.

The extra package index is used for the CUDA 12.6 PaddlePaddle GPU
package.

The environment was built and checked, but a complete installation from
this file on a completely blank machine was not verified. The earlier
setup used separate installation steps for PaddlePaddle GPU and
PaddleOCR.

### 11.4 Clone PaddleOCR v3.7.0

``` powershell
git clone --depth 1 --branch v3.7.0 https://github.com/PaddlePaddle/PaddleOCR.git source/service/PaddleOCR
```

The recorded checkout commit was:

``` text
b03f46425e8ff4442b268ce449e3eef758146cd4
```

This folder is an external dependency. **Do not edit PaddleOCR source
files to make project-specific changes.** Put project-specific logic in
this repository’s own scripts and utilities.

### 11.5 Set environment variables

For the current PowerShell window:

``` powershell
$env:PYTHONUTF8 = "1"
$env:PADDLEOCR_DIR = "$PWD\source\service\PaddleOCR"
```

`PYTHONUTF8=1` is important because the project reads and writes Bengali
text.

`PADDLEOCR_DIR` points to the PaddleOCR checkout. It is optional because
the wrapper scripts have a default path, but setting it explicitly makes
the environment easier to understand.

To set these permanently for new terminals, the original notes include:

``` powershell
setx PYTHONUTF8 1
setx PADDLEOCR_DIR "H:\paddleOCR\Paddle_OCR\source\service\PaddleOCR"
```

The `setx` commands were documented but not run in the recorded
verification session. Change the path to match your actual project
location. Open a new terminal after using `setx`.

### 11.6 Run the environment check

`setup_check.sh` is a Bash script. Use Git for Windows Bash, not the WSL
`bash.exe`.

``` powershell
$gitBash = ((Get-Command git).Source -replace '\\cmd\\git\.exe$', '') + "\bin\bash.exe"
$env:PYTHON = "$PWD\.venv\Scripts\python.exe"
& $gitBash source/adapters/paddleocr/setup_check.sh
```

### 11.7 Run the self-tests

``` powershell
.\.venv\Scripts\python.exe -m source.utils.selftest.selftest_eval
.\.venv\Scripts\python.exe -m source.utils.selftest.selftest_det
.\.venv\Scripts\python.exe -m source.utils.selftest.selftest_labels
.\.venv\Scripts\python.exe -m source.utils.selftest.selftest_shared
```

The recorded trainer-side checks were:

| Test              | Recorded checks | What it covers                                            |
|:------------------|----------------:|:----------------------------------------------------------|
| `selftest_eval`   |              68 | Metrics, page evaluation, reading order and split logic   |
| `selftest_det`    |              58 | Detection geometry, detection evaluation and label import |
| `selftest_labels` |              59 | Unicode normalization and label rules                     |
| `selftest_shared` |               8 | Shared files match the sibling project                    |
| `selftest_api`    |             126 | Model-testing API with fake engines (no PaddlePaddle)     |

`selftest_shared` requires the sibling `Synthetic_data` folder.

The self-tests do not require pytest. Their temporary work folders are
normally removed after the test completes.

---

## 12. The normal workflow, explained step by step

This is the recommended order for a recognition training run.

``` text
1. Check machine and environment
              │
              ▼
2. Prepare corpus for Synthetic_data
              │
              ▼
3. Generate synthetic data in Synthetic_data
              │
              ▼
4. Export the finished dataset to Paddle_OCR
              │
              ▼
5. Validate data and build dictionary
              │
              ▼
6. Run pre-flight checks
              │
              ▼
7. Run a smoke test
              │
              ▼
8. Run full recognition training
              │
              ▼
9. Export the best checkpoint
              │
              ▼
10. Run OCR on development pages
              │
              ▼
11. Evaluate page-level results
```

### Step 1 — Check the machine before a long run

``` powershell
.\.venv\Scripts\python.exe -m source.service.preflight
```

The pre-flight check is read-only. It checks items such as:

- available RAM and Windows commit charge;
- free disk space;
- leftover Python processes;
- GPU visibility;
- required environment variables;
- the expected synthetic dataset;
- whether the data checks pass.

It exits with an error if important conditions are not satisfied.

Do not begin a long training run when pre-flight reports a failure.

### Step 2 — Build a corpus file for the synthetic generator

The project can build a text corpus from the train portion of the
full-page dataset.

``` powershell
.\.venv\Scripts\python.exe -m source.service.build_corpus --gt source/data/hf_pages/gt.jsonl --split-file source/data/hf_pages/split_final.json --qa reports/label_qa/run3/label_qa.tsv --out ../Synthetic_data/source/data/corpus/hf_train_lines.txt
```

The corpus is text used by the sibling generator to render synthetic
images.

The command uses train rows only. Development and locked test rows are
excluded.

It also uses the label-QA report. Run the label-QA step first if that
report does not exist.

### Step 3 — Generate and export data in `Synthetic_data`

Follow the sibling project’s README to:

1.  configure the generator;
2.  generate recognition data;
3.  optionally generate detection data when polygon labels are enabled;
4.  validate the generated run;
5.  export the finished run to the trainer.

The trainer expects the exported folder and its `manifest.json`. Do not
assume that a generator output folder is ready for training before the
export and validation steps are complete.

### Step 4 — Validate recognition data and build the dictionary

``` powershell
.\.venv\Scripts\python.exe -m source.service.check_data --stage rec --build-dict
```

This command checks the recognition dataset and builds `rec_dict.txt`.

The dictionary is the list of characters the recognizer can output. It
is built from the training labels and the configured options.

The check also reports problems such as:

- missing images;
- malformed label lines;
- labels that are too long;
- characters that cannot be represented by the dictionary;
- inconsistent Unicode normalization;
- manifest or checksum mismatches.

Read the report before starting training. A model cannot learn a
character that is absent from its output dictionary.

For detection data, the corresponding command is:

``` powershell
.\.venv\Scripts\python.exe -m source.service.check_data --stage det
```

This detection check has not been run in the recorded project status
because detection labels are not yet available.

### Step 5 — Run a smoke test

``` powershell
.\.venv\Scripts\python.exe -m source.service.train --stage rec --smoke
```

A smoke run uses a very small training setup. Its purpose is to catch
configuration, dependency, data-loading and GPU problems quickly.

It is not a quality benchmark.

The recorded smoke configuration used 128 samples, 3 epochs and batch
size 8.

### Step 6 — Run full recognition training

``` powershell
.\.venv\Scripts\python.exe -m source.service.train --stage rec
```

This is the full recognition training command.

**Status: unverified — a full training run has not yet been completed in
the recorded project state.**

Before running it, review:

- the learning rate;
- the training and validation label paths;
- the character dictionary;
- batch size and number of workers;
- available RAM and GPU memory;
- the validation-data limitation.

The training wrapper refuses to start if the selected output folder
already contains checkpoints. Use `--run-name` to create a separate run
folder or `--resume` to continue an interrupted run.

### Step 7 — Export the checkpoint

The export script is a Bash script and should be run with Git for
Windows Bash.

``` powershell
$gitBash = ((Get-Command git).Source -replace '\\cmd\\git\.exe$', '') + "\bin\bash.exe"
$env:PYTHON = "$PWD\.venv\Scripts\python.exe"
& $gitBash ./source/adapters/paddleocr/export_model.sh rec best
```

The command exports the selected recognition checkpoint into the run’s
`inference` folder.

**Status: unverified on a real trained checkpoint.** The export
wrapper’s argument handling was checked, but a real model has not yet
been exported from a completed training run.

### Step 8 — Run inference on page images

Once both an inference detector and recognizer are available:

``` powershell
.\.venv\Scripts\python.exe -m source.service.infer_pipeline --input TEST_IMAGES --output RESULTS --visualize --font BENGALI.ttf
```

Replace `TEST_IMAGES` and `BENGALI.ttf` with actual paths.

The pipeline:

1.  reads each page image;
2.  runs the detector;
3.  crops detected text regions;
4.  runs the recognizer on each crop;
5.  applies reading-order logic;
6.  writes JSON predictions;
7.  optionally saves visualizations.

The pipeline command has not yet been run on predictions from a real
trained recognizer in the recorded project state.

### Step 9 — Evaluate the page predictions

``` powershell
.\.venv\Scripts\python.exe -m source.service.eval_pages --pred RESULTS --gt source/data/hf_pages/gt.jsonl --name run1
```

Use the development split for model decisions. Do not use the locked
test split to choose a checkpoint, change settings or tune the model.

The page evaluator writes a per-page TSV and a summary report.

---

## 13. Useful commands and what each one does

All Python commands should be run from the project root using the
project’s virtual environment.

| Command                               | Purpose                                                      | Current verification                          |
|:--------------------------------------|:-------------------------------------------------------------|:----------------------------------------------|
| `preflight`                           | Check machine, environment and expected data before training | Verified                                      |
| `build_corpus`                        | Create a text corpus from train transcripts                  | Verified                                      |
| `check_data --stage rec --build-dict` | Validate recognition labels and build dictionary             | Verified                                      |
| `check_data --stage det`              | Validate detection labels                                    | Not run; labels unavailable                   |
| `probe_batch_size --stage rec`        | Try short runs at different batch sizes                      | Partly verified; unreliable at 48 and above   |
| `train --stage rec --smoke`           | Run a small recognition training test                        | Verified                                      |
| `train --stage rec`                   | Full recognition training                                    | Not run                                       |
| `train --stage det`                   | Full detector training                                       | Not run                                       |
| `train --stage rec --resume`          | Resume a previous recognition run                            | Not run on a real interrupted run             |
| `export_model.sh rec best`            | Export best recognition checkpoint                           | Not run on a real checkpoint                  |
| `infer_pipeline`                      | Run detector + recognizer on images                          | Not run on a trained model                    |
| `eval_pages`                          | Compare page predictions with full-page transcripts          | Not run on real model predictions             |
| `label_qa`                            | Compare detector box counts with transcript size             | Verified                                      |
| `viz_det`                             | Visually inspect detector boxes                              | Verified on development pages                 |
| `eval_det`                            | Score predicted boxes against box labels                     | Tool tested; no real project labels available |
| `import_ppocrlabel`                   | Convert PPOCRLabel annotations to trainer format             | Self-tested; real export still needs checking |

### 13.1 Batch-size probing: known limitation

The batch-size probe is not reliable at 48 and above.

The recorded results were:

| Batch | Probe result                | Manual run                 |
|------:|:----------------------------|:---------------------------|
|    16 | Passed in both probe runs   | Not separately run by hand |
|    32 | Passed in both probe runs   | Passed                     |
|    48 | Failed once and passed once | Manual run passed          |
|    64 | Failed once                 | Manual run passed          |

A failed probe at 48 or 64 does not prove that the batch size cannot
work. The manual runs at those sizes completed.

Use the probe result for 16 and 32. If considering larger batches, test
them manually and monitor memory.

---

## 14. How to evaluate OCR quality

A model can produce output without producing good output. Evaluation
measures how close the predicted text is to the correct transcript.

This project has separate evaluation approaches for recognition, pages
and detection.

### 14.1 Character Error Rate (CER)

CER measures character-level edit errors.

``` text
CER = number of character edits / number of reference characters
```

An edit can be:

- insertion — an extra character was predicted;
- deletion — a reference character was missed;
- substitution — one character was predicted instead of another.

Example:

``` text
Correct:   বাংলা
Predicted: বাংরা
              │
          one substitution
```

Lower CER is better. A CER of `0` means there are no character edits.

### 14.2 Word Error Rate (WER)

WER applies the same general idea at the word level.

``` text
WER = number of word edits / number of reference words
```

WER is useful for understanding word-level mistakes, but Bengali spacing
and punctuation can affect it.

### 14.3 Page-level evaluation

`source/service/eval_pages.py` compares predicted page text with the
full-page transcript.

It reports:

- page CER;
- page WER;
- CER with spaces ignored;
- micro-averaged results;
- a 95% bootstrap interval over pages;
- per-page results in a TSV;
- skipped-page counts.

Pages with fewer than 20 reference characters are skipped by default.

The evaluator supports a split file so that only `dev`, `train` or
`test` rows are scored. When a split file is supplied, the locked test
hash is checked again.

### 14.4 Why does the evaluator print four text variants?

The page transcripts contain small formatting differences that should be
measured separately rather than silently ignored.

The evaluator prints four variants:

| Variant                            | What it changes                                                |
|:-----------------------------------|:---------------------------------------------------------------|
| `raw`                              | No special punctuation adjustment                              |
| `danda-squashed`                   | Removes a space before `।` and `॥`                             |
| `hyphen-rejoined`                  | Rejoins certain Bengali words split by a line-end ASCII hyphen |
| `danda-squashed + hyphen-rejoined` | Applies both rules                                             |

Both the reference and prediction are normalized using the same rules
before comparison.

Tabs and line breaks are converted to spaces and repeated spaces are
collapsed. Therefore, different line wrapping does not count as an error
in these page-level variants.

A line-end hyphen is treated differently: the evaluator can rejoin it
when a Bengali letter appears on both sides of the line break and the
rule’s conditions are met.

These variants are reported together so that formatting effects remain
visible.

### 14.5 Detection evaluation

Detection is evaluated using:

- precision;
- recall;
- H-mean (harmonic mean of precision and recall).

The evaluator matches predicted polygons to ground-truth polygons using
an IoU threshold of 0.5.

In simple terms:

- **Precision:** Of all boxes predicted by the detector, how many match
  real text boxes?
- **Recall:** Of all real text boxes, how many did the detector find?
- **H-mean:** A combined score that becomes low if either precision or
  recall is low.

The evaluator also reports missed, merged, split, loose and extra boxes.

It needs a detection label file. The current page dataset has no such
labels, so it cannot provide a proper detector score.

### 14.6 Reading-order evaluation

After recognition, the project must put text regions in the correct
order.

The reading-order code:

1.  estimates the orientation of each box;
2.  groups boxes that appear to belong to the same line;
3.  sorts words along each line;
4.  sorts lines from top to bottom;
5.  attaches punctuation according to the configured policy;
6.  joins the result into page text.

The main function is:

``` python
rebuild_page(items, line_tol=0.5, punct="attach", max_gap=3.0)
```

This is not a complete document-layout model. It does not understand
complex multi-column page structure in the way a full layout-analysis
system would.

Synthetic reading-order tests were run on 304 generated pages. The best
recorded setting (`attach`, `line_tol=0.5`, `max_gap=3`) achieved 98.4%
exact lines and 0.990 pair F1 on that synthetic test. Those results
should **not** be interpreted as accuracy on real textbook or book
pages.

### 14.7 How to identify the source of a page error

| What you observe                                          | Likely source                          |
|:----------------------------------------------------------|:---------------------------------------|
| A line is missing from the visualization                  | Detector                               |
| Two separate lines have one large box                     | Detector                               |
| One line is split into several boxes                      | Detector                               |
| The box is correct but letters are wrong                  | Recognizer                             |
| Short lines are correct but long lines are cut off        | Recognizer length/input issue          |
| Every line reads correctly but the page sequence is wrong | Reading-order logic                    |
| Predicted character count is much lower than reference    | Missed boxes or truncated recognition  |
| Character count is similar but CER is high                | Wrong characters or incorrect ordering |

Always inspect the visualized boxes and recognized text before changing
model settings. A single page CER number does not tell you which
component failed.

---

## 15. Page dataset export and label-quality tools

### 15.1 Export the Hugging Face page dataset

The page export tool reads the dataset’s Parquet files using `pyarrow`
and writes the original image bytes into the project workspace.

Example:

``` powershell
.\.venv\Scripts\python.exe -m source.service.export_hf_pages --repo swapnil7777/bangla-ocr-dataset --cache-dir source/data/hf_cache --out source/data/hf_pages
```

The recorded export contained:

- 1,051 JPEG files;
- one full-page transcript per image;
- approximately 359 MiB of exported page data;
- approximately 340 MiB of Parquet cache.

The exporter writes to a temporary folder first and renames it only
after a successful export. It refuses to overwrite an existing output
folder.

### 15.2 Label QA

`label_qa.py` runs the detector over pages and compares the number of
detected boxes with the amount of text in the page transcript.

This can help identify suspicious pages, such as:

- pages with very few detected boxes despite a long transcript;
- pages where the transcript appears truncated;
- pages where the detector finds an unusual number of regions.

This is a **quality-control signal**, not ground-truth detection
evaluation. A box count close to the expected line count does not prove
that the boxes are correctly placed.

### 15.3 Visual detector inspection

Example: inspect development pages only.

``` powershell
.\.venv\Scripts\python.exe -m source.service.viz_det --gt source/data/hf_pages/gt.jsonl --split-file source/data/hf_pages/split_final.json --only dev --max-images 20 --level line --det-model-dir source/models/pretrained/PP-OCRv5_mobile_det_infer --output reports/det_look_dev
```

Use `--only dev` for development inspection. Do not use the locked test
split to tune detector thresholds.

### 15.4 Detection evaluation when box labels exist

``` powershell
.\.venv\Scripts\python.exe -m source.service.eval_det --gt source/data/det_val.txt --pred RESULTS_DET --name det_run1
```

This command requires a real detection label file and predictions at the
same annotation level. Do not compare word-level predictions against
line-level labels.

### 15.5 Import PPOCRLabel annotations

``` powershell
.\.venv\Scripts\python.exe -m source.service.import_ppocrlabel --label source/data/my_pages/Label.txt --image-root source/data/my_pages --out source/data/det_real_train.txt
```

Run validation without `--out` first if you are checking a new
annotation export.

The importer has been self-tested, but the original notes say to verify
it against one real `Label.txt` before trusting a large conversion.

---

## 16. Inference output format

The inference pipeline writes a stable, engine-agnostic JSON structure.

Typical output:

``` text
RESULTS/
├── json/
│   └── images/
│       └── page_001.jpg.json
├── predictions.json
└── viz/
    └── images/
        └── page_001.jpg.png
```

Each recognized item contains:

| Field        | Meaning                                          |
|:-------------|:-------------------------------------------------|
| `box`        | Polygon coordinates for the detected text region |
| `bbox`       | `[x_min, y_min, x_max, y_max]`                   |
| `text`       | Raw recognized text                              |
| `confidence` | Recognition confidence from 0 to 1, or `null`    |

The items are arranged in reading order.

The schema is defined in:

``` text
source/core/tools/schema/ocr_schema.py
```

The pipeline’s `run_pipeline()` function accepts any OCR engine that
returns items in the expected form:

``` python
[
    {
        "box": ...,
        "text": ...,
        "confidence": ...
    }
]
```

This design means another OCR engine can potentially be evaluated using
the same output format and page evaluator.

---

## 17. Project folder structure

The most important rule is that `source/config/cfg_train.yml` is the main trainer
configuration file. The code is grouped **by role**, not in one flat folder:

- `service/` holds the commands you run (one CLI per file).
- `utils/` holds the helper code those commands import.
- `adapters/` holds the code that talks to something outside the training code
  (PaddleOCR's own tools, and the model-testing API).

``` text
Paddle_OCR/
│
├── README.md                      this manual
├── CLAUDE.md                      guidance for Claude Code
├── MIGRATION.md                   old-layout -> new-layout file map (history)
├── requirements.txt               pinned venv (pip freeze, 93 packages)
├── .gitignore / .gitattributes
│
├── source/
│   ├── adapters/                  bridges to things outside the training code
│   │   ├── paddleocr/
│   │   │   ├── export_model.sh        checkpoint -> inference model
│   │   │   └── setup_check.sh         checks the PaddleOCR install
│   │   └── api/                   model-testing FastAPI backend
│   │       ├── main.py                endpoints
│   │       ├── engine.py              model discovery + cached engines (CUSTOM_MODELS / SETTINGS live here)
│   │       ├── processing.py          text normalization of recognizer output
│   │       ├── schemas.py             request/response models
│   │       └── client.py              HTTP client used by the UI
│   │
│   ├── pages/
│   │   └── model_test.py          Streamlit UI for testing models by hand
│   │
│   ├── config/
│   │   ├── cfg_train.yml          the one file you edit
│   │   ├── cfg_rec.yml            structural template (recognizer)
│   │   ├── cfg_det.yml            structural template (detector)
│   │   └── requirements-train.txt old unpinned list (redundant, kept)
│   │
│   ├── constants/
│   │   ├── ocr_constants.py       training limits; re-exports shared_constants
│   │   └── shared_constants.py    label/dictionary constants (shared copy)
│   │
│   ├── core/
│   │   └── tools/schema/
│   │       └── ocr_schema.py      inference JSON schema 1.0
│   │
│   ├── service/                   command-line tools: python -m source.service.<name>
│   │   ├── train.py
│   │   ├── check_data.py
│   │   ├── preflight.py
│   │   ├── probe_batch_size.py
│   │   ├── build_corpus.py
│   │   ├── infer_pipeline.py
│   │   ├── eval_pages.py
│   │   ├── eval_det.py
│   │   ├── viz_det.py
│   │   ├── label_qa.py
│   │   ├── check_reading_order.py
│   │   ├── export_hf_pages.py
│   │   ├── import_ppocrlabel.py
│   │   └── PaddleOCR/             PaddleOCR v3.7.0, trimmed (tracked, never edit)
│   │
│   ├── utils/                     helper code, grouped by topic
│   │   ├── common.py              paths such as ROOT, CONFIG_DIR (keep at this depth)
│   │   ├── text/
│   │   │   ├── unicode_text.py        Bengali normalization (shared copy)
│   │   │   ├── reading_order.py       word/line boxes -> page text
│   │   │   └── text_metrics.py        CER / WER / bootstrap interval
│   │   ├── det/
│   │   │   └── det_labels.py          detection labels + polygon geometry
│   │   ├── viz/
│   │   │   └── ocr_viz.py             draw OCR results on an image
│   │   ├── config/
│   │   │   └── render_config.py       cfg_train.yml + template -> final config
│   │   └── selftest/
│   │       ├── testing.py             test helpers (Checker, work folders)
│   │       └── selftest_{eval,det,api,shared,labels}.py
│   │
│   ├── data/                      datasets (git-ignored)
│   │   ├── hf_pages/                  real page images + gt.jsonl + split_final.json
│   │   ├── hf_cache/                  Hugging Face Parquet cache
│   │   ├── synthetic/<run>/           exported synthetic runs + manifest.json
│   │   └── rec_dict.txt               recognizer dictionary
│   │
│   └── models/                    (git-ignored)
│       ├── pretrained/                initial checkpoints + official inference models
│       │   └── PP-OCRv5_mobile_det_infer/
│       └── <run>/                     e.g. rec/
│           ├── rendered_config.yml
│           ├── train.log
│           ├── latest.* / best_accuracy.*
│           └── inference/
│
├── reports/                       everything else that is produced
│   ├── data_check/  eval_pages/  eval_det/  label_qa/
│   ├── probe_logs/  env_freeze/  migration/
│   ├── api_model_cache/           exported checkpoints for the API (git-ignored)
│   └── selftest/                  self-test work folders (deleted after each run)
│
├── fixtures/                      pre-generated synthetic pages for the self-tests
│   ├── det_word_pages/
│   └── reading_order_pages/
│
├── bangla-fonts/                  Bengali .ttf fonts (git-ignored)
└── .venv/                         Python environment (git-ignored)
```

There are no `__init__.py` files; every folder is a namespace package, so
always run tools as `python -m source.service.<name>` from the project root.

### 17.1 Folder responsibilities

| Folder                       | Responsibility                                                                            |
|:-----------------------------|:------------------------------------------------------------------------------------------|
| `source/service/`            | Training, data validation, evaluation, inference and annotation tools (one CLI per file)  |
| `source/service/PaddleOCR/`  | External PaddleOCR v3.7.0 code, trimmed to what training uses; do not modify              |
| `source/adapters/paddleocr/` | Shell scripts that cross into PaddleOCR's `tools/` (export, setup check)                  |
| `source/adapters/api/`       | FastAPI backend for testing models; the only place the UI's requests reach Paddle         |
| `source/pages/`              | Streamlit test UI; talks to the API only, never imports Paddle                            |
| `source/config/`             | Trainer configuration and official model templates                                        |
| `source/constants/`          | Project constants and the shared label constants                                          |
| `source/core/tools/schema/`  | Inference JSON schema                                                                     |
| `source/utils/`              | Helper code by topic: text, det, viz, config, selftest                                    |
| `source/data/`               | Local datasets, labels, caches and the recognition dictionary                             |
| `source/models/`             | Per-run checkpoints, logs, rendered configs, exports, and the single `pretrained/` folder |
| `reports/`                   | Data checks, evaluation results, visualizations, logs, self-test work folders             |
| `fixtures/`                  | Small pre-generated examples used by self-tests                                           |
| `bangla-fonts/`              | Bengali fonts (git-ignored)                                                               |

Dataset and model folders are intentionally not treated as normal
source-code files; `source/data/` and `source/models/` are git-ignored.
Do not put other loose folders into `source/models/`.

### 17.2 Shared files and project isolation

Three files are byte-identical copies of the same files in `Synthetic_data`:

``` text
source/utils/text/unicode_text.py
source/constants/shared_constants.py
source/utils/selftest/selftest_labels.py
```

Edit both copies in the same step. `selftest_shared` fails when they differ,
and also when any `source.*` import does not resolve inside this project.

---

## 18. Important scripts and their responsibilities

Files are listed by folder. All Python tools run from the project root as
`python -m source.<folder>.<name>`.

### 18.1 `source/service/` — commands you run

| Script                   | What it does                                                                                                 |
|:-------------------------|:-------------------------------------------------------------------------------------------------------------|
| `train.py`               | Renders the final PaddleOCR config from `cfg_train.yml` + template and launches PaddleOCR's `tools/train.py` |
| `check_data.py`          | Validates label files, images, dictionary coverage and synthetic `manifest.json`; builds `rec_dict.txt`      |
| `preflight.py`           | Read-only machine check before a long run (RAM, disk, GPU, leftover Python processes, data)                  |
| `probe_batch_size.py`    | Runs short smoke trainings at several batch sizes to find what fits in GPU memory                            |
| `build_corpus.py`        | Builds a text corpus for `Synthetic_data` from TRAIN transcripts only (drops dev, test and QA-flagged rows)  |
| `infer_pipeline.py`      | Runs detection + recognition + reading order on a folder of images; `run_pipeline()` accepts any engine     |
| `eval_pages.py`          | Page-level CER/WER against full-page transcripts, with split and locked-test hash checks                     |
| `eval_det.py`            | Detection precision, recall and H-mean at IoU 0.5 (no PaddlePaddle needed)                                   |
| `viz_det.py`             | Runs a detector only, draws boxes, saves JSON and statistics                                                 |
| `label_qa.py`            | Compares detector box counts with transcript size and flags suspicious (truncated) transcripts               |
| `check_reading_order.py` | Measures how well `reading_order.py` recovers lines on synthetic pages with a known layout                   |
| `export_hf_pages.py`     | Exports the Hugging Face page dataset (images + transcripts) for `eval_pages.py`                             |
| `import_ppocrlabel.py`   | Validates a PPOCRLabel `Label.txt` and converts it to the project's detection label format                   |

### 18.2 `source/adapters/` — bridges and the model-testing API

| File                        | What it does                                                                                                         |
|:----------------------------|:---------------------------------------------------------------------------------------------------------------------|
| `paddleocr/export_model.sh` | Converts a checkpoint into an inference model (Bash; refuses to overwrite)                                           |
| `paddleocr/setup_check.sh`  | Checks that the PaddleOCR folder and configs are in place                                                            |
| `api/main.py`               | FastAPI app (docs at `/docs`); listens on 127.0.0.1 only, no authentication                                          |
| `api/engine.py`             | Finds models, exports checkpoints on first use, caches engines; `CUSTOM_MODELS` and `SETTINGS` hold your own paths   |
| `api/processing.py`         | Normalizes recognizer text (`nfc`, `precomposed` or `raw`) before it is returned                                     |
| `api/schemas.py`            | Pydantic request/response models of the API                                                                          |
| `api/client.py`             | HTTP client the UI uses to reach the API (needs only `requests`)                                                     |

### 18.3 `source/pages/`, `source/config/`, `source/constants/`, `source/core/`

| File                                | What it does                                                           |
|:------------------------------------|:-----------------------------------------------------------------------|
| `pages/model_test.py`               | Streamlit page: upload an image, see input / boxes / text side by side |
| `config/cfg_train.yml`              | The master trainer config you edit (knobs, paths, labels, ratios)      |
| `config/cfg_rec.yml`, `cfg_det.yml` | Structural templates derived from official PP-OCRv5 configs            |
| `constants/ocr_constants.py`        | Training limits; re-exports the shared constants                       |
| `constants/shared_constants.py`     | Label and dictionary constants (shared copy)                           |
| `core/tools/schema/ocr_schema.py`   | Engine-agnostic inference JSON schema 1.0                              |

### 18.4 `source/utils/` — helper code

| File                      | What it does                                                                    |
|:--------------------------|:--------------------------------------------------------------------------------|
| `common.py`               | Shared paths (`ROOT`, `CONFIG_DIR`, `DEFAULT_PADDLEOCR_DIR`) and small helpers  |
| `text/unicode_text.py`    | Bengali label normalization and character classes (shared copy)                 |
| `text/reading_order.py`   | Turns word/line boxes into page text (`rebuild_page`)                           |
| `text/text_metrics.py`    | CER, WER and a bootstrap confidence interval                                    |
| `det/det_labels.py`       | Detection label format and pure-Python polygon geometry                         |
| `viz/ocr_viz.py`          | Draws OCR results on an image with Pillow                                       |
| `config/render_config.py` | Merges `cfg_train.yml` and a template into the final PaddleOCR config           |

### 18.5 `source/utils/selftest/` — self-tests (not pytest)

| File                 | What it tests                                                                      |
|:---------------------|:-----------------------------------------------------------------------------------|
| `selftest_eval.py`   | Metrics, reading order, `eval_pages`, `export_hf_pages`, splits                    |
| `selftest_det.py`    | `det_labels`, `eval_det`, `import_ppocrlabel`, `viz_det` (no PaddlePaddle)         |
| `selftest_api.py`    | The model-testing API with fake engines: validation, safety rules, CER/WER, client |
| `selftest_labels.py` | Exact values of label constants and `normalize_label` (shared copy)                |
| `selftest_shared.py` | Shared files identical to `Synthetic_data`, no cross-project import                |
| `testing.py`         | Helpers for the tests: pass/fail counter, work folders, fixture install            |

Most Python tools can show their command-line options with:

``` powershell
.\.venv\Scripts\python.exe -m source.service.<tool_name> --help
```

---

## 19. Known issues and operational risks

These are not theoretical details. They are issues recorded during
project setup and testing.

### 19.1 Limited system RAM and Windows commit headroom

The recorded workstation has approximately 15.9 GB RAM. At idle, Windows
commit charge was already around 82–84% in the recorded checks.

A previous failed probe left an orphan Python process tree that held GPU
memory and system commit. The next run failed with:

``` text
WinError 1455: The paging file is too small
```

If a run crashes:

1.  Run `preflight` again.
2.  Check for leftover `python.exe` processes belonging to this
    project’s virtual environment.
3.  Confirm whether they are actually orphaned before ending them.
4.  Reduce `rec.num_workers` if memory remains a problem.
5.  Close memory-heavy applications before retrying.

The pre-flight check lists relevant Python processes but does not kill
them automatically.

### 19.2 Batch-size probe is inconsistent at larger sizes

The probe failed once at batch 48 and once at batch 64, while manual
smoke runs at both sizes completed.

Do not treat the probe’s result at 48 or 64 as a reliable memory limit.
The issue was documented but not investigated further.

### 19.3 cuDNN version warning

Paddle reports a warning that it was compiled with cuDNN 9.9 while the
installed environment has cuDNN 9.5.

Training ran despite this warning. The project has not established
whether the mismatch contributes to occasional probe crashes.

Do not claim that it is harmless or that it is the cause of the crashes
without further testing.

### 19.4 Synthetic-only recognition training

The current recognition dataset is synthetic. It is useful for proving
that the pipeline runs, but the model may learn the generator’s visual
style rather than real scanned-document characteristics.

Real labelled recognition crops are still needed for trustworthy
validation and a real-data training mix.

### 19.5 English and mixed-language coverage is low

The current corpus contains very few English-only and mixed
Bengali-English lines compared with Bengali-only lines.

As recorded in the project notes, 19,716 corpus lines included only 18
English-only lines and 284 mixed lines.

If bilingual OCR is a real requirement, increase English and
mixed-language coverage before judging English performance.

### 19.6 Long recognition lines are not proven

Training labels are kept to roughly 30 code points because of the
40-step training constraint.

Real pages may contain much longer lines. Long-line inference has not
been verified and must be evaluated explicitly.

### 19.7 The detector has no box-level evaluation set

The pretrained detector can be visually inspected on full pages, but the
page dataset does not contain ground-truth polygons.

A reliable detector score and detector fine-tuning require annotated
text-line boxes.

### 19.8 The test set is not representative of every document type

The locked test pages are physics and ICT textbooks. They do not fully
represent novels, stories, forms, newspapers or other document layouts.

A broader test set will be needed before making general claims about
Bengali OCR quality.

### 19.9 Dataset licence is unresolved for redistribution

The page dataset did not list a licence in the recorded notes. The
project owner’s decision was to use it for a personal project without
redistribution.

Any future plan to publish or distribute a trained model or dataset
needs a fresh licence review.

### 19.10 No CI pipeline

The project is now a Git repository (branch `paddle`), so code and
configuration changes have a commit history. There is still no CI: the
self-tests are run manually.

This is an operational risk: a change can break a tool and nobody finds out
until the self-tests are run by hand.

---

## 20. First full recognition run: safe run sheet

This section collects the practical steps for the first real recognition
run.

The commands are intended for Windows PowerShell from the project root.

### Before starting: make the important decisions

Review the following before launching a long run:

| Item                      | Recorded setting / proposal      | Status                                           |
|:--------------------------|:---------------------------------|:-------------------------------------------------|
| Recognition batch size    | 32 at height 32                  | Smoke-tested                                     |
| Other multi-scale batches | 21 at height 48, 16 at height 64 | Derived from sampler configuration               |
| Number of epochs          | 30                               | Configured, full run not completed               |
| Number of workers         | 2                                | Configured                                       |
| Learning rate             | `0.0005` in current config       | Official value; not tuned for this smaller batch |
| Proposed learning rate    | `0.0001` with 2 warmup epochs    | Proposal only; not tested                        |
| Validation data           | Synthetic validation file        | Not suitable for judging real-page quality       |
| Checkpoint selection      | `best_accuracy`                  | Currently based on synthetic validation accuracy |

The learning-rate decision should be made before starting. Do not treat
the proposed value as a verified improvement.

### Step 1 — Set environment variables and run pre-flight

``` powershell
$env:PYTHONUTF8 = "1"
$env:PADDLEOCR_DIR = "$PWD\source\service\PaddleOCR"

.\.venv\Scripts\python.exe -m source.service.preflight
```

Do not continue if pre-flight reports a failure.

The recorded machine had high commit usage even while idle. Close
browsers and other large applications before a long training run.

### Step 2 — Start the run with log files

The following PowerShell example starts the training wrapper in the
background and saves the process ID and output logs.

``` powershell
$stamp = Get-Date -Format "yyyyMMdd_HHmm"
$out = "reports\train_rec_$stamp.log"
$err = "reports\train_rec_$stamp.err.log"

$p = Start-Process `
    -FilePath "$PWD\.venv\Scripts\python.exe" `
    -ArgumentList "-m","source.service.train","--stage","rec" `
    -WorkingDirectory $PWD `
    -RedirectStandardOutput $out `
    -RedirectStandardError $err `
    -WindowStyle Hidden `
    -PassThru

$p.Id | Set-Content "reports\train_rec_$stamp.pid"
"Started PID $($p.Id). Log: $out"
```

**This background-launch command was documented but not run in the
recorded session.**

The default run folder is `source\models\rec\`. If it already contains
checkpoints, the wrapper refuses to overwrite them. Use
`--run-name rec_v2` to create a new run folder.

### Step 3 — Watch the training log

``` powershell
Get-Content .\source\models\rec\train.log -Wait -Tail 20
```

Press `Ctrl+C` to stop watching the log. This does not stop the training
process.

### Step 4 — Monitor system resources

The original project notes recommend stopping or investigating the run
if any of these conditions occur:

| Monitor                  | Warning condition                                                |
|:-------------------------|:-----------------------------------------------------------------|
| Windows committed memory | Above 90% of the commit limit                                    |
| Available RAM            | Below 1 GB                                                       |
| Dedicated GPU memory     | Above approximately 7.5 GB of the 8 GB                           |
| Training loss            | `nan`, `inf`, or no meaningful change for several thousand steps |
| Validation accuracy      | Remains at 0.0 or near 0 after 2–3 epochs                        |
| Python processes         | Unexpected duplicate training processes                          |

These are operational guardrails based on the recorded machine, not
universal hardware limits.

### Step 5 — Stop a failed or unwanted run

The original notes include this example for stopping a process tree
using the saved PID:

``` powershell
$pid_ = [int](Get-Content (Get-ChildItem reports\train_rec_*.pid |
    Sort-Object LastWriteTime |
    Select-Object -Last 1))

taskkill /PID $pid_ /T /F
```

Use this only when you have confirmed that the PID belongs to the run
you intend to stop.

After stopping a run, execute `preflight` again and confirm that no
orphan process from the run remains.

### Step 6 — Resume an interrupted run

``` powershell
.\.venv\Scripts\python.exe -m source.service.train --stage rec --resume
```

The resume option uses the saved `latest` checkpoint. It should continue
the saved training state rather than starting again from the original
pretrained weights.

This workflow has not yet been tested on a real interrupted full
training run in the recorded project status.

### Step 7 — Export the best checkpoint

``` powershell
$gitBash = ((Get-Command git).Source -replace '\\cmd\\git\.exe$', '') + "\bin\bash.exe"
$env:PYTHON = "$PWD\.venv\Scripts\python.exe"

& $gitBash ./source/adapters/paddleocr/export_model.sh rec best
```

The export script refuses to overwrite an existing `inference` folder.

Remember that the current `best_accuracy` selection uses synthetic
validation data. Do not present it as the best real-world Bengali OCR
model until real recognition validation data is available.

### Step 8 — Run a small development-page inference test

The original run sheet uses five development rows: `672`, `680`, `690`,
`770` and `780`.

First verify that they still belong to the development split:

``` powershell
.\.venv\Scripts\python.exe -c "import json; s=json.load(open('source/data/hf_pages/split_final.json', encoding='utf-8'))['rows']; print([s[str(r)] for r in (672,680,690,770,780)])"
```

The recorded command printed `dev` for all five rows.

Then copy the five pages while preserving the `images` subfolder:

``` powershell
$dst = "reports\dev5_infer\input\images"
New-Item -ItemType Directory -Path $dst -Force | Out-Null

foreach ($r in 672,680,690,770,780) {
    Copy-Item ("source\data\hf_pages\images\{0:D5}.jpg" -f $r) $dst
}
```

Run inference using the pretrained detector and the exported recognizer:

``` powershell
.\.venv\Scripts\python.exe -m source.service.infer_pipeline `
    --input reports\dev5_infer\input `
    --output reports\dev5_infer\results `
    --det-model-dir source\models\pretrained\PP-OCRv5_mobile_det_infer `
    --rec-model-dir source\models\rec\inference `
    --visualize `
    --font "..\Synthetic_data\source\data\fonts\Solaiman Lipi.ttf"
```

This inference command is still unverified on a trained recognition
model.

### Step 9 — Evaluate only the development pages

``` powershell
.\.venv\Scripts\python.exe -m source.service.eval_pages `
    --pred reports\dev5_infer\results `
    --gt source\data\hf_pages\gt.jsonl `
    --split-file source\data\hf_pages\split_final.json `
    --only dev `
    --missing skip `
    --name dev5_run1
```

The output should be written under:

``` text
reports/eval_pages/dev5_run1/
```

The report includes page metrics and a `pages.tsv` file.

Do not use the locked test split for this first run or for any tuning
decision.

---

## 21. What to inspect after training

Do not judge the run only by whether the command exits successfully.

Inspect the following evidence.

### 21.1 Training loss

Look at the `CTCLoss`, `NRTRLoss` and total `loss` values in the
training log.

A decreasing loss suggests that the model is learning the training
examples.

Investigate if:

- loss becomes `nan` or `inf`;
- loss becomes unstable;
- loss stays very high for a long time;
- loss stops changing unexpectedly.

The smoke-run loss decrease is only a pipeline check. A real run needs
its own analysis.

### 21.2 Validation accuracy

Look for the `cur metric` output containing `acc` and `norm_edit_dis`.

The metric should eventually move above zero. But the current validation
data is synthetic, so a high score means the model is learning the
synthetic data distribution. It does not prove that it can read real
printed pages.

### 21.3 Visual prediction quality

Open the visualization images.

Check:

- Are all text lines detected?
- Are separate lines incorrectly merged?
- Are lines split into multiple boxes?
- Are matras and lower marks included in the crops?
- Are Bengali conjuncts recognized correctly?
- Are Bengali and English digits handled correctly?
- Are punctuation and spaces reasonable?
- Are long lines cut off?
- Is the page text in the right reading order?

### 21.4 Compare reference and predicted text

Use the per-page TSV to find the pages with the largest CER.

A large difference between `ref_chars` and `hyp_chars` can indicate
missing lines or truncated predictions.

If the number of boxes looks correct but CER is high, the recognizer or
reading-order logic may be responsible.

Do not immediately change the learning rate because one page has a high
CER. First identify which pipeline stage produced the error.

---

## 22. Things that can silently cause problems

These details are easy to miss and can waste a training run.

| Problem                                                  | Why it happens                                                                        | What to do                                                        |
|:---------------------------------------------------------|:-----------------|:------------------------------------------------------------------|
| Recognition lines disappear from training                | Lines exceed the configured label length or contain unsupported dictionary characters | Run `check_data` and inspect dropped-line counts                  |
| Visually identical Bengali text scores as different      | Labels use inconsistent Unicode forms                                                 | Normalize all labels using one `nukta_form`                       |
| Bengali marks look clipped                               | Recognition crops do not include the full matra or lower marks                        | Review crop boundaries before training                            |
| Text becomes horizontally squeezed                       | Crop aspect ratio is wider than the configured input shape                            | Split lines or consider a wider input with a smaller batch        |
| Repeated characters are decoded incorrectly              | CTC needs blank time steps between repeated neighbouring characters                   | Check label length and repeated-character constraints             |
| Pretrained output layers do not load                     | The Bengali dictionary size differs from the Devanagari dictionary                    | Expected; the output layers start from random weights             |
| Tiny detection regions disappear                         | DB training ignores boxes smaller than its configured minimum                         | Review annotation size and the actual text scale                  |
| Synthetic validation looks good but real pages look poor | Synthetic-to-real gap                                                                 | Add real validation crops and choose checkpoints using them       |
| A training run fails with a paging-file error            | System commit or leftover processes consume memory                                    | Re-run pre-flight, inspect processes and reduce workers if needed |
| Detector score cannot be calculated                      | There are no ground-truth detection polygons                                          | Annotate real pages at the same line-box level                    |

A few more source-level details:

- `train_ratios` must be in the range `(0, 1]`. Values above 1.0 do not
  repeat samples.
- The official pretrained output layers are expected not to match the
  Bengali dictionary.
- The 40-step training constraint was found in the configured PP-OCRv5
  mobile and related recognizer source paths.
- The exact long-line behaviour of the installed PaddleOCR/PaddleX
  inference path has not been verified.

---

## 23. Recommended next steps

The project should move forward in an order that reduces uncertainty.

| Priority | Work                                                               | Why it matters                                                               |
|---------:|:-------------------------------------------------------------------|:--------|
|        1 | Decide the first-run learning rate and confirm memory headroom     | Avoid wasting the first full training run                                    |
|        2 | Run the first full recognition training on `rec10k_v1`             | Prove the end-to-end training and checkpoint workflow                        |
|        3 | Export the checkpoint and run inference on a few development pages | Find integration issues between detector, recognizer and reading-order logic |
|        4 | Create a real recognition validation set                           | Measure whether the recognizer works on actual printed Bengali               |
|        5 | Increase English and mixed-language corpus coverage                | Support the bilingual objective                                              |
|        6 | Expand synthetic data after checking corpus coverage and licensing | Improve training variety without relying only on a small corpus              |
|        7 | Mix real and synthetic recognition crops                           | Reduce the synthetic-to-real gap                                             |
|        8 | Evaluate the pretrained detector with real polygon labels          | Decide whether detector fine-tuning is needed                                |
|        9 | Fine-tune the detector only if evaluation shows it is necessary    | Avoid spending annotation and training effort without evidence               |
|       10 | Add CI and repeatable test execution                  | Protect the project and make experiments traceable                           |

### Decisions that still need an owner

The original project notes identify these decisions:

1.  Which learning rate should be used for the first batch-32 run?
2.  Who will prepare real recognition validation crops, and how many?
3.  Where will additional English and mixed-language text come from, and
    what is its licence?
4.  Should the team accept the current RAM limits, increase the page
    file, or add system RAM?
5.  What OCR success criteria should be adopted?
6.  Should `Synthetic_data` also be placed under version control, and should CI run the self-tests?

Possible measurable success criteria include:

- real recognition accuracy on labelled validation crops;
- page CER on the development pages;
- page WER;
- detector H-mean once polygon labels exist;
- performance on long text lines;
- separate results for Bengali-only, English-only and mixed-language
  text.

No final accuracy target has been set in the recorded project status.

---

## 24. Glossary

| Term                  | Plain-English meaning                                                            |
|:----------------------|:------------|
| OCR                   | Converting text in an image into machine-readable text                           |
| Fine-tuning           | Adapting an already trained model to a new task or dataset                       |
| Detector              | Model that finds where text is located                                           |
| Recognizer            | Model that reads text from an image crop                                         |
| Polygon               | A set of points describing the boundary of a text region                         |
| Crop                  | A smaller image cut out from a larger page image                                 |
| Backbone              | The part of a neural network that extracts visual features                       |
| Neck                  | The part that combines or transforms features before the prediction head         |
| Head                  | The part that produces the model’s final predictions                             |
| DB                    | Differentiable Binarization, the detector method used here                       |
| SVTR                  | A visual sequence-recognition architecture used in the recognizer                |
| CTC                   | A training and decoding method for mapping image features to character sequences |
| Blank                 | Special CTC symbol used to separate repeated characters                          |
| NRTR                  | Auxiliary transformer recognition head used during training                      |
| Code point            | A Unicode value representing a character component                               |
| Glyph                 | The visible shape drawn on the page                                              |
| Hasanta               | Bengali mark `্` used in consonant joining and conjunct formation                 |
| Matra                 | Bengali headline                                                                 |
| Nukta                 | Bengali mark used in forms such as ড়, ঢ় and য়                                    |
| NFC                   | Unicode normalization form used by this project as the default setting           |
| Dictionary            | List of characters that the recognizer is allowed to output                      |
| Epoch                 | One pass through the selected training data                                      |
| Batch                 | Group of samples processed together                                              |
| Step / iteration      | One model update                                                                 |
| Learning rate         | Controls the size of weight updates during training                              |
| Warmup                | Gradually increasing the learning rate at the start                              |
| Cosine decay          | Gradually reducing the learning rate according to a cosine schedule              |
| AMP                   | Automatic Mixed Precision, used to reduce memory and computation cost            |
| Checkpoint            | Saved model and training state                                                   |
| Inference             | Using a trained model to make predictions                                        |
| CER                   | Character Error Rate                                                             |
| WER                   | Word Error Rate                                                                  |
| IoU                   | Intersection over Union; overlap measure for predicted and real boxes            |
| Precision             | Fraction of predicted boxes that are correct                                     |
| Recall                | Fraction of real boxes that were found                                           |
| H-mean                | Harmonic mean of precision and recall                                            |
| Manifest              | Metadata file describing how a synthetic dataset was created                     |
| Dev / validation      | Data used to compare settings and checkpoints                                    |
| Test                  | Held-out data used for final evaluation only                                     |
| Smoke run             | Small training run used to test that the pipeline works                          |
| Synthetic-to-real gap | Difference between generated training images and real document images            |

---

## 25. Final mental model

If you remember only one thing about this repository, remember this:

``` text
DATA QUALITY
    │
    ▼
DETECTOR finds the text
    │
    ▼
RECOGNIZER reads each text crop
    │
    ▼
READING ORDER assembles the page
    │
    ▼
EVALUATION tells us how close the result is
```

A good recognizer cannot fix a line that the detector never found. A
good detector cannot fix characters that the recognizer misread. Correct
line predictions can still become incorrect page text if reading order
is wrong.

Therefore, debug the system one stage at a time:

1.  Check the input data and labels.
2.  Inspect the detector boxes.
3.  Inspect the recognition crops and text.
4.  Inspect reading order.
5.  Evaluate the complete page output on development data.
6.  Use the locked test set only for the final evaluation.

That is the safest way to improve the OCR system without confusing a
data problem, a detector problem, a recognition problem and a
page-assembly problem.
