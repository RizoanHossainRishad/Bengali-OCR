# Data contract and recognizer design

[Project and quick start](../README.md) · [Checkpoint measurements](recognition-results.md)

## What is in the dataset?

The counts below come from joining every UTF-8 label row to `meta_rec.tsv` by image path in the finished `rec_mixed_v1` run. The category is the generator's sampling category. For example, a numeric crop can contain either Bengali or Latin digits. The final column follows the Windows trainer's fixed validation order.

| Generator category | Train | Validation | Scored during training |
|---|---:|---:|---:|
| Bengali | 80,350 | 204 | 183 |
| English | 49,649 | 143 | 132 |
| Mixed script | 29,883 | 60 | 52 |
| Numeric | 30,054 | 65 | 58 |
| Graphemes | 10,064 | 28 | 23 |
| **Total** | **200,000** | **500** | **448** |

Raw dimensions are in pixels before the trainer resizes a crop. Each cell shows **minimum / median / 95th percentile / maximum** across its split. Width and height are summarized independently.

| Measured quantity | Training | Validation |
|---|---:|---:|
| Label length, Unicode code points | 1 / 11 / 23 / 30 | 1 / 11 / 23 / 30 |
| Required CTC steps | 1 / 11 / 24 / 34 | 1 / 11 / 23 / 31 |
| Width | 4 / 220 / 511 / 1,152 | 28 / 223.5 / 470.1 / 788 |
| Height | 3 / 49 / 88 / 165 | 12 / 48 / 87 / 124 |
| Width ÷ height | 0.13 / 4.72 / 7.81 / 8.33 | 0.44 / 4.60 / 7.81 / 8.31 |

Training labels contain 176 distinct characters, compared with 137 in validation. Coverage of a character in the dictionary does not establish how well the model recognizes it. The dataset has relatively few mixed-script and grapheme validation examples, and the recorded splits contain synthetic line crops only. The sibling project owns corpus selection, shaping, fonts, and rendering. [Generator documentation](https://github.com/RizoanHossainRishad/Bengali-OCR/blob/synth_data/README.md)

## Prepare and validate a line

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    diagramPadding: 16
    nodeSpacing: 24
    rankSpacing: 32
---
flowchart TB
    export["Generator output"] --> labels["UTF-8 split labels"]
    export --> images["Line crops"]
    export --> manifest["Run manifest"]
    labels --> checks["`Check normalization,
    dictionary and length`"]
    manifest --> identity["`Check split hashes
    and normalization`"]
    images --> paths["`Resolve crop paths
    under data_dir`"]
    checks --> usable["`Usable lines and
    validation report`"]
    identity --> usable
    paths --> usable
```

NFC gives equivalent spellings the same code-point sequence. For example, NFC maps Bengali `U+09DC` to `U+09A1 U+09BC`. The shared normalizer keeps the hasanta and joiners because they can change the rendered cluster. The input labels already follow the agreed normalization; the training preflight checks them. Each dictionary index corresponds to a classifier output learned by the previous model. Reordering two entries can silently relabel its outputs even when the number of classes still matches. [Normalizer](../source/utils/text/unicode_text.py) · [Data checker](../source/service/check_data.py)

The label `book` has four code points but requires at least five CTC positions: the repeated `o` needs a separating blank. The training backbone supplies 40 positions. NRTR encoding independently needs space for start and end tokens and rejects encoded lengths of 39 or more with this config. Both checks apply. [Label encoders](../source/service/PaddleOCR/ppocr/data/imaug/label_ops.py)

## Model architecture

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    diagramPadding: 16
---
flowchart TB
    crop["BGR line crop batch"] --> backbone["PPLCNetV3, scale 0.95"]
    backbone --> features["Text-line feature map"]
    features --> neck["`Two SVTR blocks
    and sequence reshape`"]
    neck --> ctc["`CTC character scores
    per position`"]
    features --> proj["`Flatten and project
    to 384 dimensions`"]
    proj --> nrtr["`NRTR decoder
    with target tokens`"]
    ctc --> loss["CTC loss + NRTR loss"]
    nrtr --> loss
    ctc --> decode["`CTC decoding for
    evaluation and inference`"]
```

| Component | Behavior in this configuration |
|---|---|
| PPLCNetV3 | Extracts visual features from strokes at successive spatial scales. During training it pools to height 1 and width 40. Evaluation uses a separate fixed pooling kernel. |
| SVTR and sequence representation | The CTC branch mixes information across positions so nearby strokes can inform a character decision. Its sequence encoder returns features arranged as batch × width positions × channels. |
| CTC head | Predicts a dictionary symbol or blank at each position. Training needs a line transcript and does not require a character box for every glyph. |
| NRTR head | A separate Transformer decoder reads the shared image features and target sequence during training. It supplies a second supervision signal. |
| Combined objective | `MultiLoss` adds CTC and NRTR losses with default coefficients of 1 each. In evaluation mode the head returns the CTC output before running NRTR. |
| Initialization and precision | The launcher loads the previous recognizer weights with the same output mapping. A new fine-tune starts a fresh Adam optimizer. O2 mixed precision and dynamic loss scaling are enabled on the recorded 8 GB GPU. There is no FP32-versus-O2 accuracy or speed comparison for this run. |

The selected architecture and dimensions come from the mobile PP-OCRv5 recognition template and the compatible starting checkpoint. This run does not compare model families. [Backbone](../source/service/PaddleOCR/ppocr/modeling/backbones/rec_lcnetv3.py) · [Sequence encoder](../source/service/PaddleOCR/ppocr/modeling/necks/rnn.py) · [Multi-head recognizer](../source/service/PaddleOCR/ppocr/modeling/heads/rec_multi_head.py) · [Loss implementation](../source/service/PaddleOCR/ppocr/losses/rec_multi_loss.py)

## Training images and augmentation

Training changes crop height across batches. At width 320, batches of 48 × 32 px, 32 × 48 px, and 24 × 64 px have the same total input pixels. This exposes the recognizer to different text scales with a predictable input budget. Training may concatenate up to two additional crops and their labels when the configured length and aspect-ratio checks permit it. `RecAug` can then apply geometric distortion, crop, blur, noise, or color changes. Validation uses deterministic resizing and padding. Very wide lines are compressed to fit the width cap. [Image transforms](../source/service/PaddleOCR/ppocr/data/imaug/rec_img_aug.py) · [Multi-scale sampler](../source/service/PaddleOCR/ppocr/data/multi_scale_sampler.py)

| Original synthetic crop | Same crop after one training transform |
|---|---|
| ![Original Bengali decimal crop](assets/val_0000012.png) | ![Same crop after RecAug](assets/rec-augmentation.png) |

This illustration passes the original BGR image through the bundled `RecAug()` with Python and NumPy seeded to 2024. It demonstrates the training transform on a known example. The actual validation loader receives the original image.

## Configuration choices and trade-offs

| Recorded choice | What the implementation establishes | Evidence limit |
|---|---|---|
| Use the previous bilingual checkpoint | The run log records successful initialization from `source/models/rec/best_accuracy`. Keeping its dictionary preserves output IDs. | No scratch-training baseline was collected on this split. |
| Train with variable heights | The sampler changes the batch with height to keep width × height × batch constant. The run fits its configured base batch of 48 on an 8 GB card. | Constant input pixels do not guarantee identical peak memory for every batch. |
| Keep two loader workers | The master config cites limited host RAM and Windows commit as the reason. The recorded reader timings show where time is spent. | There is no controlled worker-count comparison for this run. |
| Warm up for two epochs, then use cosine decay | Adam reaches a configured peak learning rate of `0.0001`. The run's checkpoint and curve provide a repeatable baseline. | No learning-rate sweep identified an optimum. |

## Inference on a line crop

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    diagramPadding: 16
---
flowchart TB
    img["One line crop"] --> norm["`Decode BGR, resize,
    normalize and pad`"]
    norm --> rec["PP-OCRv5 features"]
    rec --> head["CTC scores along the line"]
    head --> ids["Top class per position"]
    ids --> text["`Collapse repeats, drop blanks,
    and map IDs to text`"]
```

For example, the sequence `b o blank o k` decodes to `book`. The blank preserves the repeated letter. The CTC decoder also returns a confidence score. A page image first needs an external crop or layout stage. The training repo's exporter accepts a saved recognition checkpoint; no end-to-end page service is included. [CTC decoder](../source/service/PaddleOCR/ppocr/postprocess/rec_postprocess.py) · [Export instructions](../README.md#evaluate-and-export)
