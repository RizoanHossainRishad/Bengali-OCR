# How the synthetic OCR generator works

Follow one sample through the code before changing a setting or a renderer. A **recognition crop** is a small image with a text answer. A **detection page** is a larger image with several text regions and their locations. Both use the same text and drawing helpers, but they produce different labels. For setup and runnable dataset commands, start with the [README](../README.md).

## The shortest reading path

```text
main() reads YAML and CLI flags
  └─ prepare() checks settings, fonts and corpus; builds samplers
      ├─ run_preview() draws a few samples for inspection
      └─ run_generation() builds one job per requested image
          ├─ make_rec() → text crop and its transcription
          └─ make_det() → page and its annotations
              ↓
          write_labels() → stage_report() → write_manifest()

check.py opens the saved files and verifies the result.
```

The CLI entry point and both sample builders are in [gen_synthetic.py](../source/core/gen_synthetic.py). Start with `main()` to see which settings win: it loads the master YAML, copies `synth`, applies explicit CLI overrides and resolves the active stages. For example, `--stage all` enables detection even when the YAML selects recognition only.

| If you want to understand… | Open… | Start at… |
|---|---|---|
| How a line becomes eligible training text | [synth_text.py](../source/utils/synth_text.py) | `Corpus`, `in_val`, `TextSampler` |
| Why two visually similar labels compare differently | [unicode_text.py](../source/utils/text/unicode_text.py) | `normalize_label`, `fits_ctc` |
| Why a font or text sample was rejected | [synth_render.py](../source/utils/synth_render.py) | `inspect_font`, `scan_fonts`, `FontBank.plan` |
| How settings become image effects | [augmentation pipeline](../source/core/augmentations/pipeline.py) | `build_pipeline`, `Pipeline.apply` |
| What the operator can configure | [cfg_synth.yml](../source/config/cfg_synth.yml) | `synth` and its nested `rec` and `det` sections |
| How an output file is checked | [check.py](../source/core/check.py) | `run_run`, `check_label_file` |

## 1. Build the input pools

`prepare()` resolves input paths, scans fonts, loads the corpus and constructs a sampler for each active stage and required split. The CLI builds the samplers before it starts worker processes. A missing English validation pool can therefore produce a clear preparation error before a large run begins.

**Text.** `Corpus` walks the corpus directory in sorted order, reads its `.txt` files, normalizes the lines and groups usable text as Bengali, English or mixed. The configuration can exclude lines with characters outside the supported set. `in_val()` hashes the normalized line to choose its split: repeated copies of the same normalized sentence go into the same pool. The generator can still produce a common word in both splits because two different sentences can contain it. The finished-run checker reports overlapping recognition transcriptions.

**Fonts.** A file extension identifies a candidate. `inspect_font()` reads the character map, checks Bengali shaping information, and asks Pillow to open the font. Legacy Bengali fonts can map English character codes to Bengali-looking glyphs. The dedicated `latin_fonts_dir` tells the scanner where the user has placed trusted Latin fonts. `FontBank.plan()` then looks for fonts that cover the text to be drawn. A font can pass the directory scan and still be unsuitable for a particular word.

**Normalization.** The configured `nukta_form` determines how certain Bengali letters are represented in labels. The Unicode helpers also handle invisible characters and preserve characters that affect shaping. The trainer must interpret the same label in the same way. See the [shared constants](../source/constants/shared_constants.py) and the [generator constants](../source/constants/ocr_constants.py) before changing these rules.

## 2. Decide the language of a sample

There are two supported behaviors. A stage with no `language_percent` uses `text_mix`. Those weights also allow mixed-script content, numerals and generated Bengali graphemes. Recognition chooses a kind once per crop and retries within that kind. Detection normally samples lines independently, so a single page can contain several kinds of text.

When a stage specifies `language_percent`, `assigned_language()` uses the sample index to allocate Bengali or English. `bengali_target()` rounds the cumulative Bengali target to the nearest whole sample. Whenever that target increases, the next sample is Bengali; otherwise it is English. This spreads the languages through the split and gives a predictable requested total.

| Example | What a successful run contains |
|---|---|
| `rec.count: 10` with 70% Bengali | Seven Bengali crops and three English crops |
| `det.count: 5` with 40% Bengali | Two Bengali pages and three English pages. Every drawn line uses its page’s language. |
| `rec.val_count: 5` with 70% Bengali | Four Bengali validation crops and one English crop. Half-sample ties round toward Bengali. |

A failed draw keeps its assigned language on retry. If a job exhausts its retries, the run can finish below its target. `stage_report()` counts the language of successful labels and records any shortfall. This is why the generated report matters even when the YAML looks correct.

## 3. Trace one recognition crop

Imagine the corpus contains `Farhana visited Kishoreganj.` and a training job is assigned English. One possible path through `make_rec()` looks like this:

1. **Choose text.** The stage and split select the sampler. With `unit: line` it can draw a chunk of the sentence; with `unit: word` it can pick a word such as `Kishoreganj`.
2. **Check the label.** Normalize the text and check its length and recognizer alignment limit. The CTC check accounts for adjacent repeated characters, which require extra time steps during recognition.
3. **Find glyphs and measure the crop.** Choose a font plan, draw a grayscale text mask, then measure width and height with padding. For an over-wide multiword line, the generator can remove the last word and measure again. An unusable candidate is retried.
4. **Render the image.** Generate a background or take a background crop, select a foreground color, and paste the text through its mask. Apply the configured image effects.
5. **Write the result.** Save the crop as PNG. Later, `write_labels()` writes its path, a tab, and the final text. The saved label describes the text that survived trimming. `meta_rec.tsv` adds the font and dimensions for inspection.

If a rare name is absent, first check whether its sentence entered the expected corpus pool. Next inspect sampling and trimming, then the rejection counts in `generation_report.txt`. Increasing the number of fonts changes appearance; increasing representative corpus text changes what the sampler can draw.

## 4. Trace one detection page

`make_det()` starts with a page canvas, creates text blocks and uses `_fit_line()` to fit lines into the available width. While drawing each block it tracks the ink bounds, rotates the block if configured, places it on the page, and converts the coordinates into page coordinates.

With `unit: line` one polygon encloses a line. With `unit: word` several polygons can belong to the same line. The layout file preserves the line and block relationships. Small boxes can receive the transcription `###`, which tells the detector training pipeline to ignore that region.

A detection label row contains an image path, a tab, and JSON. This illustrative annotation represents one word:

```json
[{"transcription":"Farhana","points":[[20,30],[118,30],[118,54],[20,54]]}]
```

If the page rotates, all four corners must move with the pixels. `_refresh_boxes()` updates the points and reevaluates small boxes after a geometric effect. When `det.boxes` is false, the page writer saves a transcript as a JSON string instead. A page transcript is useful for reading-order experiments; detector training requires coordinates.

## 5. Follow an augmentation

| Kind | Examples | What must stay aligned |
|---|---|---|
| [Photometric](../source/core/augmentations/photometric.py) | Blur, brightness, JPEG compression, speckle | The image changes appearance; the stored coordinates still refer to the same pixels. |
| [Geometric](../source/core/augmentations/geometric.py) | Rotation, scaling, perspective, crop, elastic deformation | The transform must move any supplied points along with the image. |

`build_pipeline()` reads the selected stage. With `noise_level: custom` it uses enabled rows from that stage’s YAML table. Other levels use the [preset definitions](../source/core/augmentations/presets.py). `Pipeline.apply()` checks the image-level probability, tries eligible geometric effects in order, then tries appearance effects. Each effect has its own probability.

For example, a stage gate of `0.7` and an enabled blur with `prob: 0.45` give blur a `0.7 × 0.45 = 31.5%` chance per image. A recognition transform that exceeds the permitted aspect ratio can have its geometric change discarded. The validator also rejects combinations the label representation cannot safely support, such as elastic distortion on detection pages with boxes.

## 6. Understand a completed run

Each job is identified by stage, split and index. `_rng()` also includes the configured seed and attempt number. CLI workers can finish jobs out of order; `run_jobs()` sorts the collected results before writing labels. Reproducing a comparison requires the same fonts, corpus, configuration, software versions and seed.

| Evidence | What it tells you |
|---|---|
| Label files and images | Which samples were actually saved and what each label says |
| `generation_report.txt` | Requested versus produced samples, retry reasons, enabled effects, and language counts when quotas are active |
| `manifest.json` | Generator version, normalization, seed, selected stages, recognition geometry and hashes of label files |
| `check.py run` | Whether listed labels match their checksums, referenced images exist, and checked content follows the expected format |

The manifest’s `samples` field is populated from requested counts. For the actual dataset size, read the report or count label rows. Image checks default to sampling; `--deep` opens every listed image. Neither a checksum nor a successful format check tells you whether the rendering resembles your real documents. Inspect the preview and representative saved images for that.

In the CLI’s normal `layout: run`, labels sit inside the run folder. The optional [exporter](../source/core/export_to_trainer.py) verifies a completed run, copies it into a temporary destination, checks the copied bytes and renames the verified folder. Export is a separate command for users who need it. The notebook finishes at local validation.

## 7. Work on the notebook or the CLI

The [notebook](../notebook/synthetic_data_pipeline.ipynb) includes readable Python cells for the same processing stages. It builds the configuration in memory, uses one worker, draws a preview, writes the run and shows an example with its saved label. Its first cell controls the main paths, stage, counts and optional percentages. The advanced YAML cell holds the remaining defaults.

The CLI loads modules from `source/`, reads its YAML from disk and supports multiprocessing. A change to a repository function does **not** automatically update the notebook’s copy. For a behavior change shared by both workflows, update the corresponding cells and exercise both entry points with the same small input. Compare labels and stage counts; timestamps in manifests can legitimately differ.

## 8. Make and verify a focused change

| Change | Files and checks to consider |
|---|---|
| Add sentences, names or fonts | Add inputs under `source/data/`. Run `check inputs` and make a preview. |
| Change language allocation | Update the sampler setup, recognition and detection logic, validation and reporting in [gen_synthetic.py](../source/core/gen_synthetic.py). Check quotas against saved labels in each split. |
| Change word boundaries or Unicode handling | Start in [synth_text.py](../source/utils/synth_text.py) or the shared Unicode helpers. Exercise punctuation, mixed scripts and repeated characters. |
| Add an augmentation | Implement the operation, register its parameters and order, update validation and both stage tables as needed. For geometry, test transformed points against visible ink. |
| Change a label format | Review the writer, checker, manifest and any consumer together. Compare shared helper files with the sibling trainer when available. |

Run the relevant self-tests from the repository root:

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
& $py -m source.core.selftest_synth
& $py -m source.core.selftest_augmentations
& $py -m source.utils.selftest.selftest_labels
```

The generator self-test creates small fonts and a temporary corpus under `reports/`. It exercises real file writing, label formats, repeatability, overwrite protection and language quotas. Its stand-in glyphs are useful for checking geometry. Use `--real-fonts` on the generator self-test and inspect actual previews when Bengali shaping or typography matters.

The additional `source.utils.selftest.selftest_shared` check compares mirrored files with the sibling trainer. Ordinary local generation does not require that project. When an intentional change alters output for the same inputs, settings and seed, review `GENERATOR_VERSION` and the compatibility settings written to the manifest before publishing new datasets.
