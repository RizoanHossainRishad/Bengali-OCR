# Recognition results for `rec_mixed_v1_best`

**Best synthetic validation accuracy through step 9,500: 91.07%** (408/448). This snapshot covers 19 evaluations from December 22–23, 2026, during the first two epochs of a planned 50-epoch fine-tune. The checkpoint at step 9,500 had normalized edit similarity **0.98721**. [Run commands and configuration](../README.md#training-configuration)

## Validation history

![Line chart of all 19 validation checks. Accuracy rises from 86.61 percent at step 500 to 91.07 percent at step 9500, with several intermediate dips.](assets/rec-validation.png)

| Training step | Epoch | Correct / scored | Accuracy | Normalized edit similarity |
|---:|---:|---:|---:|---:|
| 500 | 1 | 388 / 448 | 86.61% | 0.98040 |
| 3,000 | 1 | 401 / 448 | 89.51% | 0.98497 |
| 6,000 | 2 | 405 / 448 | 90.40% | 0.98777 |
| 9,500 | 2 | 408 / 448 | 91.07% | 0.98721 |

The [full measurement table](assets/rec-validation.csv) contains the raw `acc`, `norm_edit_dis`, and `fps` from each `cur metric` log line, paired with the preceding training step. Use the maximum `acc` for checkpoint selection. The best accuracy and best edit similarity can occur at different steps.

![Mean logged training loss in 500-step windows. It falls from 4.38 in the first window to 3.04 in the last.](assets/rec-training.png)

Each point on the training plot averages 50 consecutive log entries, one every 10 steps. Training accuracy on augmented crops averaged 70.83% in the first window and 79.02% in the last. These are averages of smoothed training logs. The validation plot above shows individual evaluations on a fixed split. The local W&B metadata confirms the Windows 11, single-GPU environment; the measurements in both plots come from `train.log`. [Training curve data](assets/rec-training.csv)

### What the score covers

- The validation split contains 500 synthetic line crops. On Windows the bundled loop scores seven full batches of 64 and skips the last 52 crops. The eval loader uses a fixed order. Its config has `drop_last: false`, but the shared evaluation loop explicitly stops at `len(valid_dataloader) - 1` on Windows. With eight batches it processes indices 0–6. The same last-batch rule applies even if the final batch is full. The code does not record the original reason for the Windows branch. [Evaluation loop](../source/service/PaddleOCR/tools/program.py)
- `RecMetric` removes ordinary spaces from the decoded prediction and label before comparing them. The metric constructor defaults to `ignore_space=True`, and the run config accepts that default. This makes the score insensitive to word spacing. An exact match after this transformation counts as one correct line. The config preserves case and punctuation. A spacing-only error can therefore receive full credit. [Metric implementation](../source/service/PaddleOCR/ppocr/metrics/rec_metric.py)
- At step 9,500, **40 scored lines differed** after that comparison. The trainer logs aggregate accuracy and normalized edit similarity. The separate full-split CPU check below adds error rates and a category breakdown. Real-page quality remains **not measured**. The checkpoint was selected on this same validation set.

## Full-split CPU evaluation

A second evaluation used the same step-9,500 weights and all 500 labeled crops, in file order, with CPU FP32 and a batch size of one. On the first 448 it reproduced the trainer's **408 correct**. On the remaining 52 it scored **45 correct**, giving **90.60%** across the full split. Both line-accuracy figures ignore ordinary spaces. The best-checkpoint selection above uses the Windows trainer's score.

| Generator category | Correct / total | Line accuracy | CER | WER |
|---|---:|---:|---:|---:|
| All crops | 453 / 500 | 90.60% | 1.59% | 6.67% |
| Bengali | 183 / 204 | 89.71% | 1.45% | 6.23% |
| English | 138 / 143 | 96.50% | 0.39% | 2.52% |
| Mixed script | 56 / 60 | 93.33% | 0.76% | 4.62% |
| Numeric | 64 / 65 | 98.46% | 0.34% | 2.88% |
| Graphemes | 12 / 28 | 42.86% | 11.43% | 39.68% |

CER counts total insertions, deletions, and substitutions over the reference Unicode code points, including spaces. WER uses whitespace-separated words. Both are corpus totals. Here that gives **92 edits / 5,782 reference code points** and **68 edits / 1,019 reference words**. A predicted spacing error can therefore affect CER or WER even when the trainer awards a line match.

The grapheme category contributed **16 of 47 line mismatches** and **44 of 92 character edits**. Its 28 crops are enough to identify examples for review but too few to rank fonts or all Bengali conjuncts reliably. The table uses generator categories, so Bengali digits in a numeric crop count toward the numeric row. [Machine-readable counts](assets/rec-cpu-scores.csv)

## Checkpoint examples

These are original crops from the validation split. The displayed predictions were obtained separately with the step-9,500 weights, single-crop CPU FP32 inference, the configured BGR resize/padding, and CTC decoding. They illustrate individual outputs and are excluded from the calculation of any additional benchmark.

| Validation crop | Reference | Decoded prediction |
|---|---|---|
| ![Synthetic Latin digits 48085](assets/val_0000011.png) | `48085` | `48085` |
| ![Synthetic Bengali decimal number](assets/val_0000012.png) | `৩২.১০৫` | `৩২.১০৫` |
| ![Synthetic Bengali conjunct misread by the recognizer](assets/val_0000032.png) | `র্হ` | `ই` |

The third crop shows a complete substitution of a short Bengali conjunct. Its reference has three code points (`U+09B0 U+09CD U+09B9`). One example establishes the failure on that crop only.

## Performance on the training workstation

| Measured at step 9,500 | Value |
|---|---:|
| Hardware | NVIDIA GeForce RTX 3060 Ti, 8 GB |
| Training throughput in that logging interval | 20.45 crops/s |
| Average reader time / total batch time | 1.157 s / 1.486 s |
| Peak Paddle memory reserved / allocated through that step | 3,501 MB / 3,284 MB |
| Validation throughput reported by Paddle | 625.76 crops/s |
| Saved recognizer weights | 34,977,355 bytes (33.36 MiB) |

Training throughput varies with loader time and image scale. Validation FPS is the bundled evaluator's timed batch throughput. It excludes data loading and cannot be used as an end-to-end page latency measurement. Total 50-epoch duration was **not measured** at this snapshot.

### Run-wide timing and model size

| Measurement | Recorded value and scope |
|---|---|
| Elapsed training time | 6 h 56 min 52 s from the trainer's GPU initialization log to step 9,500. The first numbered checkpoint was saved after 4 h 7 min 30 s. |
| Mean step time | 2.60 s per logged batch averaged over 950 reporting windows. Wall-clock time from step 10 to step 9,500 gives 2.63 s per step including validation and checkpoint overhead. |
| Data-reader share | 2.19 s per batch on average, about 84% of logged batch time. These counters do not distinguish disk reads from augmentation or worker waits. |
| Average training throughput | 13.31 crops/s across logging windows, computed as the sum of reported average batch sizes divided by the sum of average batch times. |
| Parameter count | 15,364,898 parameter elements in the configured training network, including both heads. Of these, 15,294,674 had gradients enabled. Counted directly with `model.parameters()` after sizing heads from the run dictionary. Exported graph parameter count: **Not measured**. |
| Environment | Windows 11, Python 3.12.3, PaddlePaddle GPU 3.2.0, CUDA 12.6 runtime, RTX 3060 Ti 8 GB. The CPU check used an AMD Ryzen 5 5600. |
| Single-crop CPU latency | Median **934 ms**, 95th percentile **1,008 ms** on the Ryzen 5 5600. Timed resize/normalize, FP32 forward pass, and CTC decoding. The first 10 crops were excluded, leaving 490 measurements. Image-file I/O and model loading were excluded. oneDNN was disabled and the training job was active on the same workstation. |
| Deployment | Exported-model latency and end-to-end page throughput: **Not measured**. |

## Verify the snapshot

Start with the [dataset setup and evaluation commands](../README.md#quick-start). Use the same ordered labels, dictionary, checkpoint, validation batch size of 64, and Windows evaluation loop. The live `best_accuracy.pdparams` may advance. Match its hash before comparing predictions against this snapshot.

| File used | SHA-256 |
|---|---|
| Dataset `rec_train.txt` | `6c39f1b7c34735d2b358483cbe44373f86cd0cb014676ed58e2935d35c77c5f7` |
| Dataset `rec_val.txt` | `2ee3f735bc0ef5db21731800244dc0ebb813527e4b41fa8329b71a6115a829f6` |
| Trainer `source/data/rec_dict.txt` | `2d73474b75b850212e265c88c12cfb50c31f24a2b5c72bbf1c2a1529023aaab4` |
| Starting weights `source/models/rec/best_accuracy.pdparams` | `270e897e1ba619f743bbc296b5c6a45c388615bee1eff59cfba76a82300c947df` |
| Step-9,500 `best_accuracy.pdparams` | `29564bda1b956f2cacb86c22114ea1b47acd7392def452643e6b522ebb45633f` |

From the repository root, inspect the metrics and fingerprint the weights:

```powershell
$run = '.\source\models\rec_mixed_v1_best'
Select-String -Path "$run\train.log" -Pattern 'cur metric,|best metric,'
Get-FileHash "$run\best_accuracy.pdparams" -Algorithm SHA256
```

<details>
<summary>Reproduce the full-split CPU scoring table</summary>

Run the Python below with the project virtual environment, from the repository root. It checks the checkpoint fingerprint, uses the trainer's dictionary, and bypasses the Windows last-batch rule by visiting each validation label explicitly.

```python
import csv
import hashlib
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import paddle
import yaml
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path("source/service/PaddleOCR").resolve()))
from ppocr.data.imaug.rec_img_aug import RecResizeImg
from ppocr.modeling.architectures import build_model
from ppocr.postprocess import build_post_process

run = Path("source/models/rec_mixed_v1_best")
weights = run / "best_accuracy.pdparams"
assert hashlib.sha256(weights.read_bytes()).hexdigest() == (
    "29564bda1b956f2cacb86c22114ea1b47acd7392def452643e6b522ebb45633f"
)
cfg = yaml.safe_load((run / "rendered_config.yml").read_text(encoding="utf-8"))
paddle.set_device("cpu")
paddle.set_flags({"FLAGS_use_mkldnn": False})
decode = build_post_process(cfg["PostProcess"], cfg["Global"])
classes = len(decode.character)
cfg["Architecture"]["Head"]["out_channels_list"] = {
    "CTCLabelDecode": classes,
    "SARLabelDecode": classes + 2,
    "NRTRLabelDecode": classes + 3,
}
model = build_model(cfg["Architecture"])
print("Parameter elements:", sum(math.prod(p.shape) for p in model.parameters()))
state = paddle.load(str(weights))
model.set_state_dict({
    key: value.astype("float32") if value.dtype == paddle.float16 else value
    for key, value in state.items()
})
model.eval()
resize = RecResizeImg(image_shape=[3, 48, 320])
dataset = cfg["Eval"]["dataset"]
labels = Path(dataset["label_file_list"][0])
with (labels.parent / "meta_rec.tsv").open(encoding="utf-8") as metadata:
    kinds = {r["path"]: r["kind"] for r in csv.DictReader(metadata, delimiter="\t")
             if "/val_" in r["path"]}

totals = defaultdict(lambda: dict(lines=0, correct=0, char_errors=0, chars=0,
                                  word_errors=0, words=0))
with paddle.no_grad():
    for line in labels.read_text(encoding="utf-8").splitlines():
        path, reference = line.split("\t", 1)
        image = cv2.imread(str(Path(dataset["data_dir"]) / path))
        batch = resize({"image": image})["image"][None]
        prediction = decode(model(paddle.to_tensor(batch)))[0][0]
        for group in ("all", kinds[path]):
            t = totals[group]
            t["lines"] += 1
            t["correct"] += prediction.replace(" ", "") == reference.replace(" ", "")
            t["char_errors"] += Levenshtein.distance(reference, prediction)
            t["chars"] += len(reference)
            t["word_errors"] += Levenshtein.distance(reference.split(), prediction.split())
            t["words"] += len(reference.split())

for group, t in totals.items():
    print(group, t["correct"], t["lines"],
          "CER", t["char_errors"] / t["chars"], "WER", t["word_errors"] / t["words"])
```

</details>
