# Synthetic Bengali and English OCR data

This project draws text and saves the image together with the text that was drawn. Use it to make training data for a PaddleOCR **recognizer**, which reads a cropped word or line. It can also make pages for a **detector**, which locates text on a page. Training happens separately. The default workflow here generates recognition crops and saves them locally.

```text
Sentences + fonts → draw text → apply optional blur, noise or distortion
                              → save image and label → validate the run
```

## Choose how to run it

| | Command line | Jupyter notebook |
|---|---|---|
| Start here | [Generator settings](source/config/cfg_synth.yml) | [Standalone pipeline notebook](notebook/synthetic_data_pipeline.ipynb) |
| Best for | Large runs using multiple worker processes | Studying the code, previewing examples, and running a dataset in one kernel |
| Settings | Edit the YAML or pass a command-line override | Edit the first code cell. The notebook has its own embedded YAML. |
| Current recognition defaults | 20,000 training crops and 500 validation crops | 1,000 training crops and 500 validation crops |
| Output | `source/output/<run-name>/` | `OUTPUT_DIR/<RUN_NAME>/` |

Both workflows need actual fonts and corpus files. The notebook includes the generation code, so you can move it away from the repository if you also point it to your input assets. Changes to the repository YAML apply only to the command-line workflow.

## 1. Set up Python on Windows

Run these PowerShell commands from the repository root. Use Python 3.12 and the [pinned dependencies](requirements.txt). If the project environment already exists, start at the line that sets `$py`.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
$env:PYTHONUTF8 = "1"
& $py -c "from PIL import features; print(features.check('raqm'))"
```

The last command should print `True`. RAQM is the text layout support that Pillow uses to draw Bengali consonant combinations and marks. If it prints `False`, see [the Windows FriBidi setup](#windows-fribidi-setup). For the notebook, select a Jupyter kernel with the same packages and RAQM support. If you need to register the project environment as a kernel:

```powershell
& $py -m pip install ipykernel
& $py -m ipykernel install --user --name synthetic-ocr --display-name "Synthetic OCR"
```

## 2. Supply fonts and sentences

| Folder | What goes there |
|---|---|
| `source/data/corpus/` | UTF-8 `.txt` files, one sentence per line. Subfolders are included. Extend the corpus by adding a file such as `names_and_places.txt`. |
| `source/data/fonts/` | Unicode Bengali `.ttf` or `.otf` fonts with working Bengali shaping. |
| `source/data/fonts_latin/` | Trusted English fonts. The scanner checks printable ASCII coverage, filters excluded names and can skip duplicate files. |
| `source/data/backgrounds/` | Optional photos or scans. The renderer also makes paper-like backgrounds itself. |

For example, add `Farhana visited Kishoreganj.` and `The parcel reached Kishoreganj today.` on separate lines. The sampler can draw different words or chunks from each sentence. Adding a name makes it eligible; search the finished labels to see whether it actually appeared. A larger crop count gives more rendered examples, while a broader corpus supplies more distinct text.

Keep training text separate from held-out evaluation data. In this workspace, `hf_train_lines.txt` is a training input. The `corpus_preview_check/` folder includes development text and is intended for previews. Font license notices can be stored beside the font collection; the renderer opens the font files themselves.

## 3. Check, preview, then generate

This example makes a recognition dataset with 100,000 **requested training crops**. Validation crops are additional. Pick a fresh run name whenever you generate another dataset.

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
& $py -m source.core.check inputs --target 100000
& $py -m source.core.gen_synthetic --stage rec --preview 8
& $py -m source.core.gen_synthetic --stage rec --rec-count 100000 --run-name rec_100k_v1
& $py -m source.core.check run rec_100k_v1
```

1. **Check inputs.** Read the usable font count, corpus breakdown and estimated text reuse. `--target` changes the reuse estimate. The disk estimate uses stage counts in the YAML, so set those to your intended sizes for a matching estimate.
2. **Inspect the preview.** Open `source/output/_preview/rec.png`. Check Bengali marks, English letter shapes, legibility and whether the simulated damage looks like your target documents. A new preview replaces the previous sheet.
3. **Generate.** The generator creates a new run directory. Samples can exhaust their retries; read `generation_report.txt` for actual counts.
4. **Validate.** The checker verifies label checksums, paths and formats. It opens a sample of images by default. Add `--deep` after the run name to open every referenced image.

**Notebook equivalent:** Set `STAGE = "rec"`, `DET_COUNT = 0`, `REC_COUNT = 100_000`, and choose `OUTPUT_DIR` and `RUN_NAME` in the first code cell. Use **Run All**, or stop at the preview to inspect it. The notebook uses one worker. Its final cell validates the saved run and displays a training image with its label.

## 4. Choose language, unit and image effects

To request a specific recognition split, edit the existing `synth.rec` section. This is an excerpt; keep the other settings in the file.

```yaml
synth:
  stages: {rec: true, det: false}
  rec:
    count: 100000
    val_count: 500
    language_percent: {bengali: 70, english: 30}
```

That requests **70,000 Bengali and 30,000 English training crops**, plus 350 Bengali and 150 English validation crops. Use whole percentages that sum to 100. The example is commented out in the shipped config. In the notebook, set `REC_LANGUAGE_PERCENT` to the same mapping. For detection, `det.language_percent` assigns a language to an entire page. Disable detection through `stages`; setting only `det.count: 0` still leaves its validation count and stage enabled.

| Setting under `synth` | What it changes |
|---|---|
| `text_mix` | When a stage has no `language_percent`, sample Bengali, English, mixed text, numerals and random Bengali graphemes by relative weight. |
| `val_percent` | Portion of corpus lines assigned to the validation text pool. `val_count` sets how many validation **images** to draw. |
| `unit: line` or `word` | One line or one word per recognition crop and per detection polygon. In word mode, `punct: attach` keeps punctuation with a word; `split` treats it separately. |
| `rec.augment_prob` / `det.augment_prob` | Chance an image enters the augmentation pipeline. Each enabled effect then has its own probability. Some images can remain clean. |
| `noise_level` | Choose `custom` to use the stage’s augmentation table. Choose `off`, `mild`, `medium` or `heavy` for a preset. |
| `seed` and `workers` | The seed controls repeatable sample choices. The CLI can distribute those jobs across workers. Keep inputs, settings and software versions fixed for comparisons. |

For detection pages use `--stage det`, or `--stage all` for both stages. With `det.boxes: true`, each page has polygon labels. With `--no-boxes` the generator writes page transcripts instead, useful for page reading experiments. The [annotated configuration](source/config/cfg_synth.yml) lists font sizes, crop limits, page dimensions and individual augmentation parameters.

## 5. Read the finished dataset

| Run artifact | How to use it |
|---|---|
| `rec/images/` and `rec_train.txt` | PNG crops and their labels. Each row is an image path, a tab, then the text. `rec_val.txt` uses the same format. |
| `meta_rec.tsv` | Inspect the sample’s kind, fonts, size and crop dimensions. |
| `det/images/` and `det_train.txt` | JPEG pages and JSON lists of text polygons. `det_layout.jsonl` records how the boxes belong to lines and blocks. |
| `det_train_pages.txt` | In transcript-only mode, each path is followed by a tab and a JSON string containing the page text. |
| `manifest.json` and `generation_report.txt` | The manifest records compatibility settings and label checksums. The report includes requested and produced totals, retries, and language shortfalls. |

Only the selected stages produce labels. A split with no successful rows may have no label file. Synthetic validation is useful for checking the pipeline; evaluate OCR quality on representative real images.

**Opening a label locally:** The notebook writes image paths relative to `OUTPUT_DIR`. The CLI defaults to `label_prefix: synthetic` for compatibility with the optional trainer layout. For example, a CLI label starting with `synthetic/rec_100k_v1/rec/images/` refers locally to `source/output/rec_100k_v1/rec/images/`. The checker handles that prefix. For a new local-only CLI run, set `label_prefix: ""` for paths relative to `paths.data_dir` in the default layout.

## Common problems

| Symptom | What to check |
|---|---|
| No usable English lines in a split | Inspect the corpus breakdown. Add varied English sentences, especially when requesting English validation crops from a small validation text pool. |
| A Bengali sample looks broken | Check RAQM in the interpreter actually running the pipeline. Use `--font-sheet` with the generator to inspect the accepted fonts. |
| A run name already exists | Choose a new name. An interrupted run can leave a partial folder; inspect it before removing anything. |
| An edited effect seems to do nothing | Check the correct stage, `noise_level: custom`, the effect’s `enabled` flag, and both probability settings. |
| A crop count is lower than requested | Inspect rejection reasons in the report, including missing glyphs, excessive width or labels too long for the recognizer. |

### Windows FriBidi setup

Use this procedure if the RAQM check above fails in a Windows x64 environment. It installs the DLL into the project venv. Run it from the repository root with a `tar` that can read `.tar.zst` archives.

```powershell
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

Restart the notebook kernel after changing the environment. For implementation details, test commands, and where to change each behavior, read the [code guide](docs/CODE_GUIDE.md).
