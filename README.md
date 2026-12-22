# Bengali and English text recognition with PaddleOCR

Fine-tune a PP-OCRv5 mobile recognizer on cropped Bengali, English, and mixed-script text lines. This repository contains the Windows training launcher, dataset checks, configuration, and checkpoint tooling. The current run starts from a previously trained Bengali–English recognizer on a single RTX 3060 Ti (8 GB).

**Best recorded synthetic validation accuracy: 91.07%** (408 of 448 scored lines, ordinary spaces ignored). The run reached this result in epoch 2 at step 9,500 on December 23, 2026. Real-document accuracy has not been measured for this checkpoint. [Validation curve, examples, and run evidence](docs/recognition-results.md)

## Results at a glance

| Validation crop | Ground truth | Recognizer output |
|---|---|---|
| ![Printed Latin digits](docs/assets/val_0000011.png) | `48085` | `48085` |
| ![Printed Bengali decimal](docs/assets/val_0000012.png) | `৩২.১০৫` | `৩২.১০৫` |
| ![Printed Bengali conjunct](docs/assets/val_0000032.png) | `র্হ` | `ই` |

The recognizer reads both number systems in these examples and misses the short conjunct. The predictions come from the saved step-9,500 checkpoint. In the training log, line accuracy rose from **86.61% at step 500** to **91.07% at step 9,500**. Paddle compares decoded lines after removing ordinary spaces. Its Windows loop skipped the final 52 validation crops, giving 89.6% coverage. [Validation history and scoring method](docs/recognition-results.md)

<details>
<summary>Training loss and synthetic validation accuracy through step 9,500</summary>

![Training loss averaged in 500-step windows](docs/assets/rec-training.png)

![Validation accuracy measured every 500 steps](docs/assets/rec-validation.png)

</details>

A separate CPU evaluation of the same checkpoint read **453 of all 500 synthetic crops correctly (90.60%)**, with **1.59% character error rate** and **6.67% word error rate**. The grapheme category accounted for 16 of the 47 line mismatches. That gives a concrete target for the next error review. [Full-split results by category](docs/recognition-results.md#full-split-cpu-evaluation)

## Contents

| | |
|---|---|
| **Understand the project** | [Results at a glance](#results-at-a-glance) · [Purpose and scope](#purpose-and-scope) · [Project ecosystem](#project-ecosystem) · [Technology stack](#technology-stack) |
| **Run it** | [Quick start](#quick-start) · [Install on Windows](#install-the-windows-environment) · [Supply local inputs](#supply-the-local-inputs) · [Dataset and labels](#dataset-and-label-contract) |
| **Follow the implementation** | [Training pipeline](#recognition-pipeline) · [Dataset validation](docs/recognition-design.md#prepare-and-validate-a-line) · [Model architecture](docs/recognition-design.md#model-architecture) · [Inference pipeline](docs/recognition-design.md#inference-on-a-line-crop) |
| **Operate and assess** | [Configuration](#training-configuration) · [Monitor and resume](#monitor-and-resume) · [Evaluate and export](#evaluate-and-export) · [Performance](#performance) · [Limitations and next experiments](#limitations-and-next-experiments) · [Troubleshooting](#troubleshooting) |
| **Maintain it** | [Repository and contributions](#repository-and-contributions) · [Author, contact and license](#author-contact-and-license) |

## Purpose and scope

A printed Bengali conjunct can occupy one visual cluster while its transcript contains several Unicode code points. A mixed-script line adds a second alphabet, and many lines include digits or punctuation from either script. A usable recognizer must read these sequences while preserving the dictionary mapping learned by its starting checkpoint.

This project takes an already cropped line as input and produces a transcript. The preflight catches unusable labels before training. The launcher fine-tunes an existing bilingual checkpoint and saves the effective configuration. Validation ties each score to the data and weights that produced it. Page segmentation, reading order, and synthetic image generation are separate responsibilities.

## Project ecosystem

```mermaid
---
config:
  htmlLabels: false
---
flowchart TB
    gen["Synthetic_data"] --> ds["`Line crops, labels
    and manifest`"]
    ds --> trainer["`Paddle_OCR
    Validate and fine-tune`"]
    prior["`Previous recognizer
    and ordered dictionary`"] --> trainer
    trainer --> results["`Validation history
    and checkpoints`"]
    results --> exportModel["Exported recognizer"]
    trainer -.-> tracking["Optional W&B metrics"]
    classDef active fill:#165C63,color:#FFF,stroke:#10444A
    class trainer active
```

The two projects exchange files on disk. No generator process needs to run during training. [Sibling project documentation](https://github.com/RizoanHossainRishad/Bengali-OCR/blob/synth_data/README.md)

## Technology stack

| Role | Verified environment |
|---|---|
| Training and checkpoint tooling | Python 3.12.3, PaddlePaddle GPU 3.2.0, bundled PaddleOCR 3.7.0 |
| Recognition and image processing | PP-OCRv5 mobile, OpenCV, NumPy |
| Configuration and experiment records | YAML, local Paddle logs, optional Weights & Biases 0.32.0 |
| Training workstation | Windows 11, RTX 3060 Ti with 8 GB VRAM, CUDA 12.6 runtime |

## Quick start

Run the following in PowerShell from the repository root. For a fresh checkout, first install the environment and supply the local data, dictionary, and starting weights listed below. Use an unused run name for a new experiment.

```powershell
$env:PYTHONUTF8 = '1'
$py = '.\.venv\Scripts\python.exe'
& $py -m source.service.check_data --stage rec --no-image-check
& $py -m source.service.train --stage rec --run-name rec_mixed_v1_best --dry-run
& $py -m source.service.train --stage rec --run-name rec_mixed_v1_best
```

The first command validates the labels, character coverage, sequence limits, split overlap, and manifest. Omit `--no-image-check` to check the referenced images as well. The dry run writes the effective settings to `source/models/<run>/rendered_config.yml`. Check the printed input warnings before launching. The full command starts **recognition only**.

### Install the Windows environment

The recorded setup uses Python 3.12.3 x64, PaddlePaddle GPU 3.2.0 (CUDA 12.6 build), PaddleOCR 3.7.0, and W&B 0.32.0. The trimmed upstream engine is included in this repository. The following setup follows the package pins used by the training environment. A clean-machine installation has not been verified.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-deps --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cu126/ -r requirements.txt
```

Keep `--no-deps` with this [pinned environment](requirements.txt). It uses `opencv-contrib-python` for `cv2`. Installing a second OpenCV wheel can overwrite those files.

### Supply the local inputs

| Required input | Location expected by the current config |
|---|---|
| Recognition dataset | Sibling folder `../Synthetic_data/source/output/rec_mixed_v1/` with `rec_train.txt`, `rec_val.txt`, `manifest.json`, and `rec/images/` |
| Image path mapping | `source/data/synthetic/rec_mixed_v1` points to that same dataset directory |
| Character dictionary | `source/data/rec_dict.txt` from the run that produced the starting weights. Preserve its character order |
| Starting weights | `source/models/rec/best_accuracy.pdparams` from the previous recognition run |

The dataset, dictionary, and model weights are local artifacts excluded from Git. On a new Windows checkout, after placing the sibling dataset, create the image mapping **once** if it is missing:

```powershell
$dataset = (Resolve-Path '..\Synthetic_data\source\output\rec_mixed_v1').Path
New-Item -ItemType Directory -Force -Path '.\source\data\synthetic' | Out-Null
New-Item -ItemType Junction -Path '.\source\data\synthetic\rec_mixed_v1' -Target $dataset
```

## Dataset and label contract

`rec_mixed_v1` contains **200,000 training crops and 500 validation crops**, with Bengali, English, mixed-script, numeric, and Bengali grapheme samples. The generator supplies the finished dataset. This checkout reads the label files directly from the sibling directory and resolves each image path relative to `paths.data_dir`. A UTF-8 row contains the image path, one literal tab, then the transcript. For example, this row is from the validation split:

```text
synthetic/rec_mixed_v1/rec/images/0000/val_0000011.png	48085
```

| Input rule | What to check |
|---|---|
| Text normalization | The manifest and trainer use NFC. Preserve Bengali hasanta, ZWJ, and ZWNJ. The shared normalizer collapses whitespace and removes selected invisible marks. |
| Dictionary | Every target character must be covered. The manifest records 176 distinct dataset characters. It omits the trainer dictionary hash, so verify the dictionary separately when moving a checkpoint. |
| Length | With `max_text_length: 40`, keep encoded labels at 38 code points or fewer for the NRTR head. CTC also requires `length + adjacent identical pairs ≤ 40`. Bengali conjuncts can occupy several code points. |
| Geometry | Validation resizes each crop at its aspect ratio up to 320 pixels wide and pads it to 48 × 320. Training uses three heights. Source PNG dimensions vary. |

Training labels have a median length of 11 code points and a 95th percentile of 23. The median raw crop is 220 px wide, with a median height of 49 px. See the [split distributions, CTC limits, and augmentation example](docs/recognition-design.md#what-is-in-the-dataset).

Use `--deep` with the data checker to decode every image when investigating damaged files. The checker and normalization rules are in [check_data.py](source/service/check_data.py) and [unicode_text.py](source/utils/text/unicode_text.py).

## Recognition pipeline

```mermaid
---
config:
  htmlLabels: false
---
flowchart TB
    data["Crops and labels"] --> check["`Validate labels
    and manifest`"]
    dict["Character dictionary"] --> check
    check --> train["Train on line crops"]
    config["`Master config
    and REC template`"] --> render["Render run config"]
    render --> train
    weights["Previous best weights"] --> train
    train --> evalset["`Validate every
    500 steps`"]
    evalset --> best["`Best accuracy
    checkpoint`"]
    train --> epoch["`Latest and numbered
    epoch checkpoints`"]
    evalset --> logs["`Local logs and
    optional W&B`"]
    classDef saved fill:#165C63,color:#FFF,stroke:#10444A
    class best,epoch saved
```

The training template uses **SVTR_LCNet** with a PPLCNetV3 backbone. Training applies `RecConAug` and `RecAug`, then optimizes CTC and NRTR losses. Validation and inference use the CTC output and the same character dictionary. The recognizer consumes a line crop. Full-page detection, reading order, and a serving API are outside this training workflow. [Recognition template](source/config/cfg_rec.yml) · [Recognition head](source/service/PaddleOCR/ppocr/modeling/heads/rec_multi_head.py)

For the separate feature-extraction and decoding paths, see the [model diagram](docs/recognition-design.md#model-architecture) and [single-crop inference diagram](docs/recognition-design.md#inference-on-a-line-crop).

## Training configuration

Edit [cfg_train.yml](source/config/cfg_train.yml). The launcher applies its `rec` section over the structural template, then applies CLI overrides. The generated `rendered_config.yml` records the settings used by the run.

| Setting | Current recognition run |
|---|---|
| Initialization | `rec.pretrained: source/models/rec/best_accuracy`, fresh optimizer |
| Schedule | 50 epochs, Adam, cosine learning rate, peak `0.0001`, 2 warmup epochs |
| GPU and precision | GPU 0, automatic mixed precision O2, dynamic loss scaling |
| Training batch | Base 48. At heights 32 / 48 / 64 px the sampler uses 48 / 32 / 24 crops per step |
| Validation batch | 64, fixed 48 × 320 input |
| Data loaders | 2 workers each for training and validation |
| Cadence | Log every 10 steps, validate every 500, save a numbered checkpoint every epoch |
| Seed | Trainer 1024. The dataset manifest records generator seed 2024 |

On Windows this dataset yields 5,772 loader batches and **5,771 executed training steps per epoch**. The bundled loop skips the last batch on Windows for both training and validation. Changing the batch size or training heights changes the number of optimizer updates. [Config renderer](source/utils/config/render_config.py) · [Training and evaluation loops](source/service/PaddleOCR/tools/program.py)

## Monitor and resume

From the repo root, watch a run in a second PowerShell terminal:

```powershell
Get-Content '.\source\models\rec_mixed_v1_best\train.log' -Tail 12 -Wait
```

| Run artifact | Use |
|---|---|
| `rendered_config.yml` | Inspect the exact paths, model, and optimizer configuration |
| `train.log` and `train_wrapper.log` | Inspect training steps, validation metrics, startup messages, and errors |
| `best_accuracy.*` | Weights and state at the best recorded validation accuracy |
| `latest.*` and `iter_epoch_<N>.*` | Resume at the last saved epoch or retain a numbered snapshot. Keep the `.pdparams`, `.pdopt`, and `.states` files together |
| `wandb/` | Local W&B run records when logging is enabled |

To continue an **interrupted** run once `latest.*` exists:

```powershell
.\.venv\Scripts\python.exe -m source.service.train --stage rec --run-name rec_mixed_v1_best --resume
```

The bundled checkpoint loader restores the epoch and optimizer state but resets the tracked best accuracy to zero on resume. If you need the exact pre-interruption best weights, keep a separately named copy of `best_accuracy.*` before resuming. For a fresh run initialized from epoch 30 of the previous recognizer, use a new run name and pass `--pretrained source/models/rec/iter_epoch_30`. [Checkpoint loader](source/service/PaddleOCR/ppocr/utils/save_load.py)

W&B logs total, CTC, and NRTR losses, learning rate, recognition metrics, and validation throughput to the configured project `paddle-ocr-rec`. For online logging, set `WANDB_API_KEY` in the shell or the ignored root `.env`. An empty key defaults to offline mode. Pass `--no-wandb` for local file logging only. Model artifacts stay on disk. [Training launcher](source/service/train.py) · [W&B integration](source/service/wandb_train.py)

## Evaluate and export

The training run evaluates the synthetic validation split automatically. To score a saved best checkpoint again or export it for an inference consumer, use the included upstream tools from the repo root. Run these separately from GPU training. The config and its local input paths must resolve on the machine doing the export or evaluation.

```powershell
$py = '.\.venv\Scripts\python.exe'
$tools = '.\source\service\PaddleOCR\tools'
$run = (Resolve-Path '.\source\models\rec_mixed_v1_best').Path
& $py "$tools\eval.py" -c "$run\rendered_config.yml" -o "Global.checkpoints=$run\best_accuracy"
& $py "$tools\export_model.py" -c "$run\rendered_config.yml" -o "Global.checkpoints=$run\best_accuracy" "Global.save_inference_dir=$run\inference"
```

These entry points are included in the checkout. The reported accuracy comes from in-training validation. A standalone export and deployment latency benchmark for this checkpoint have not been verified. [Evaluation tool](source/service/PaddleOCR/tools/eval.py) · [Export tool](source/service/PaddleOCR/tools/export_model.py)

## Performance

From training step 10 to step 9,500, **6 h 56 min 01 s** elapsed on the RTX 3060 Ti. The average logged batch took **2.60 s**, including **2.19 s in the data reader**. Training throughput across those logging windows was **13.31 crops/s**. At the best checkpoint, Paddle reported 625.76 crops/s in batched validation. These figures cover different workloads. [Timing method, memory, and model measurements](docs/recognition-results.md#performance-on-the-training-workstation)

## Limitations and next experiments

| Observed limitation | Suggested next experiment |
|---|---|
| Both training and validation use generated lines. Fonts, paper damage, and segmentation errors on scans may differ. | Score a separately labeled set of real development crops before making a real-document accuracy claim. |
| The built-in score ignores ordinary spaces and its Windows loop omits the last batch. | Compare against a space-sensitive whole-split evaluation when upgrading the engine. Keep the scored row count with every published result. |
| The logged reader accounts for most batch time on this workstation. | Measure loader throughput, host-memory use, and worker counts on the same data before increasing the GPU batch. |
| Short conjuncts can be misread. The mixed and grapheme validation groups are small. | Inspect errors by script, conjunct, and length. Expand those evaluation groups before drawing conclusions about their relative difficulty. |

## Troubleshooting

| Symptom | Action |
|---|---|
| Label files open, but images are missing | Inspect the junction target and resolve a path from a label relative to `source/data`. Moving only the two label files leaves the image references broken. |
| Missing weights or a mismatched recognition head | Restore the checkpoint prefix and original dictionary. Supply an existing local prefix to `--pretrained` if the files are elsewhere. |
| Output folder already contains checkpoints | Choose a new run name for a new experiment. Use `--resume` only to continue that same run. |
| GPU memory exhaustion or Windows worker errors | Inspect the failed process and available GPU memory, RAM, and Windows commit. Reduce `rec.batch_size` for GPU pressure or `rec.num_workers` for worker pressure and recheck on a short run. |
| cuDNN version warning | The measured workstation reported a Paddle build for cuDNN 9.9 and a loaded runtime of 9.5. Training and validation progressed on that machine. Record the loaded versions when diagnosing GPU failures. |

## Repository and contributions

| Path | Responsibility |
|---|---|
| [source/config](source/config) | Master config and structural REC/DET templates |
| [source/service](source/service) | Training, dataset validation, preflight and batch-size probe entry points |
| [source/service/PaddleOCR](source/service/PaddleOCR) | Trimmed PaddleOCR v3.7.0 engine and upstream tools |
| [source/utils](source/utils) and [source/constants](source/constants) | Config rendering, label normalization, shared limits, and self-tests |
| `source/data/` and `source/models/` | Local training inputs and per-run outputs |
| [docs](docs) | Recorded validation results and supporting assets |

Keep project-specific changes in the launcher, helpers, and configs. Keep mirrored label rules in sync with the sibling repository. Run the label checks before submitting changes:

```powershell
.\.venv\Scripts\python.exe -m source.utils.selftest.selftest_labels
.\.venv\Scripts\python.exe -m source.utils.selftest.selftest_shared
```

The second check expects the sibling checkout. Report issues with the relevant config keys, package versions, and a short log excerpt with credentials removed. [Project issues](https://github.com/RizoanHossainRishad/Bengali-OCR/issues)

## Author, contact and license

Rizoan Hossain Rishad maintains this project. Use the repository issue tracker for reproducible bug reports and questions. [GitHub profile](https://github.com/RizoanHossainRishad) · [Project issues](https://github.com/RizoanHossainRishad/Bengali-OCR/issues)

This project uses the [PaddleOCR v3.7.0 engine](https://github.com/PaddlePaddle/PaddleOCR/tree/v3.7.0). Its [Apache 2.0 license](source/service/PaddleOCR/LICENSE) covers the bundled upstream code. This checkout has no top-level license for the project-specific code.
