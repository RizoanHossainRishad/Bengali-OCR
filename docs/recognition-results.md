# Recognition results for `rec_mixed_v1_best`

**Best synthetic validation accuracy was 97.54%** (437/448). The selected step-70,500 checkpoint in epoch 13 had normalized edit similarity **0.99734**. This report covers all 164 evaluations from December 22–24, 2026. The run was stopped after 14 of 50 configured epochs. Its final logged step was 82,320 in epoch 15 at 17:10:42 Dhaka time on December 24. [Run commands and configuration](../README.md#training-configuration)

## Validation history

![Line chart of all 164 validation checks, marking the peak of 97.54 percent at step 70,500 and ending at 97.32 percent at step 82,000.](assets/rec-validation.png)

| Training step | Epoch | Correct / scored | Accuracy | Normalized edit similarity |
|---:|---:|---:|---:|---:|
| 500 | 1 | 388 / 448 | 86.61% | 0.98040 |
| 3,000 | 1 | 401 / 448 | 89.51% | 0.98497 |
| 6,000 | 2 | 405 / 448 | 90.40% | 0.98777 |
| 9,500 | 2 | 408 / 448 | 91.07% | 0.98721 |
| 25,000 | 5 | 418 / 448 | 93.30% | 0.99342 |
| 52,000 | 10 | 434 / 448 | 96.88% | 0.99676 |
| **70,500** | **13** | **437 / 448** | **97.54%** | **0.99734** |
| 80,500 | 14 | 434 / 448 | 96.88% | 0.99539 |
| 82,000 | 15 | 436 / 448 | 97.32% | 0.99730 |

The [full measurement table](assets/rec-validation.csv) contains the raw `acc`, `norm_edit_dis`, and `fps` from each `cur metric` log line, paired with the preceding training step. Use the maximum `acc` for checkpoint selection. The best accuracy and best edit similarity can occur at different steps.

![Mean logged training loss in 500-step windows, from 4.38 in the first window to 1.75 in the last complete window.](assets/rec-training.png)

Each point on the training plot averages 50 consecutive log entries, one every 10 steps. Logged training accuracy on augmented crops averaged 70.83% in the first window and 88.48% in the last complete window. The plots end at step 82,000. The remaining 320 logged steps form a partial training window, with no additional validation check. Both plots use measurements from `train.log`. [Training curve data](assets/rec-training.csv)

### What the score covers

- The validation split contains 500 synthetic line crops. On Windows the bundled loop scores seven full batches of 64 and skips the last 52 crops. The eval loader uses a fixed order. Its config has `drop_last: false`, but the shared evaluation loop explicitly stops at `len(valid_dataloader) - 1` on Windows. With eight batches it processes indices 0–6. The same last-batch rule applies even if the final batch is full. The code does not record the original reason for the Windows branch. [Evaluation loop](../source/service/PaddleOCR/tools/program.py)
- `RecMetric` removes ordinary spaces from the decoded prediction and label before comparing them. The metric constructor defaults to `ignore_space=True`, and the run config accepts that default. This makes the score insensitive to word spacing. An exact match after this transformation counts as one correct line. The config preserves case and punctuation. A spacing-only error can therefore receive full credit. [Metric implementation](../source/service/PaddleOCR/ppocr/metrics/rec_metric.py)
- At step 70,500, **11 scored lines differed** after that comparison. The trainer logs aggregate accuracy and normalized edit similarity. The full-split CPU check below adds error rates and a category breakdown. Checkpoint selection used this same validation set. Real-page quality remains unmeasured.

## Full-split CPU evaluation

A second evaluation used the same step-70,500 weights and all 500 labeled crops, in file order, with CPU FP32 and a batch size of one. It scored **436 of the first 448** crops and **49 of the remaining 52**, giving **97.00%** across the full split. The Windows GPU trainer scored 437 of the first 448 and supplies the score used for checkpoint selection. Both line-accuracy figures ignore ordinary spaces.

| Generator category | Correct / total | Line accuracy | CER | WER |
|---|---:|---:|---:|---:|
| All crops | 485 / 500 | 97.00% | 0.43% | 1.96% |
| Bengali | 197 / 204 | 96.57% | 0.41% | 1.75% |
| English | 141 / 143 | 98.60% | 0.19% | 1.44% |
| Mixed script | 59 / 60 | 98.33% | 0.09% | 0.58% |
| Numeric | 65 / 65 | 100.00% | 0.00% | 0.00% |
| Graphemes | 23 / 28 | 82.14% | 3.12% | 12.70% |

CER counts total insertions, deletions, and substitutions over the reference Unicode code points, including spaces. WER uses whitespace-separated words. Both are corpus totals. Here that gives **25 edits / 5,782 reference code points** and **20 edits / 1,019 reference words**. A predicted spacing error can therefore affect CER or WER even when the trainer awards a line match.

The grapheme category contributed **5 of 15 line mismatches** and **12 of 25 character edits**. Its 28 crops help identify examples for review. The table uses generator categories, so Bengali digits in a numeric crop count toward the numeric row. [Machine-readable counts](assets/rec-cpu-scores.csv)

## Checkpoint examples

These original validation crops show predictions from the step-70,500 weights using single-crop CPU FP32 inference, the configured BGR resize and padding, and CTC decoding.

| Validation crop | Reference | Decoded prediction |
|---|---|---|
| ![Synthetic Latin digits 48085](assets/val_0000011.png) | `48085` | `48085` |
| ![Synthetic Bengali decimal number](assets/val_0000012.png) | `৩২.১০৫` | `৩২.১০৫` |
| ![Synthetic Bengali conjunct](assets/val_0000032.png) | `র্হ` | `র্হ` |

The step-9,500 checkpoint read the third crop as `ই`. The step-70,500 checkpoint returned all three code points of its reference (`U+09B0 U+09CD U+09B9`).

## Performance on the training workstation

| Measured at step 70,500 | Value |
|---|---:|
| Hardware | NVIDIA GeForce RTX 3060 Ti, 8 GB |
| Training throughput in that logging interval | 23.34 crops/s |
| Average reader time / total batch time | 1.182 s / 1.508 s |
| Peak Paddle memory reserved / allocated through that step | 3,530 MB / 3,284 MB |
| Validation throughput reported by Paddle | 632.30 crops/s |
| Saved recognizer weights | 34,977,355 bytes (33.36 MiB) |

Training throughput varies with loader time and image scale. Validation FPS measures the evaluator's batched recognition and excludes data loading.

### Run-wide timing and model size

| Measurement | Recorded value and scope |
|---|---|
| Elapsed training time | 44 h 49 min 46 s from step 10 to the final logged step, 82,320. |
| Mean step time | 1.94 s per logged batch over 8,232 reporting windows. Wall-clock time gives 1.96 s per step including validation and checkpoint overhead. |
| Data-reader share | 1.58 s per batch on average, about 81% of logged batch time. These counters include disk reads, augmentation, and worker waits. |
| Average training throughput | 17.84 crops/s across logging windows, computed as the sum of reported average batch sizes divided by the sum of average batch times. |
| Parameter count | 15,364,898 parameter elements in the configured training network, including both heads. Of these, 15,294,674 had gradients enabled. Counted directly with `model.parameters()` after sizing heads from the run dictionary. Exported graph parameter count: **Not measured**. |
| Environment | Windows 11, Python 3.12.3, PaddlePaddle GPU 3.2.0, CUDA 12.6 runtime, RTX 3060 Ti 8 GB. The CPU check used an AMD Ryzen 5 5600. |
| Deployment | Exported-model latency and end-to-end page throughput remain unmeasured. |

## Verify the recorded run

Start with the [dataset setup and evaluation commands](../README.md#quick-start). To compare against the reported trainer accuracy, use the same ordered labels, dictionary, best checkpoint, validation batch size of 64, and Windows evaluation loop. The last epoch checkpoint is separate from the selected weights. It holds the resumable state from the end of epoch 14 at step 80,794.

| File used | SHA-256 |
|---|---|
| Dataset `rec_train.txt` | `6c39f1b7c34735d2b358483cbe44373f86cd0cb014676ed58e2935d35c77c5f7` |
| Dataset `rec_val.txt` | `2ee3f735bc0ef5db21731800244dc0ebb813527e4b41fa8329b71a6115a829f6` |
| Trainer `source/data/rec_dict.txt` | `2d73474b75b850212e265c88c12cfb50c31f24a2b5c72bbf1c2a1529023aaab4` |
| Starting weights `source/models/rec/best_accuracy.pdparams` | `270e897e1ba619f743bbc296b5c6a45c388615bee1eff59cfba76a82300c947df` |
| Step-70,500 `best_accuracy.pdparams` | `4c94db462cce075ea5159a8c9e76d272e122f16dbd91005556cbc6871df5c21d` |
| Epoch 14 `iter_epoch_14.pdparams` and `latest.pdparams` | `a562937fcbac4a85b27e68667aafc5e550dff22d9f21262fccb78e4b987885696` |

From the repository root, inspect the metrics and fingerprint the weights:

```powershell
$run = '.\source\models\rec_mixed_v1_best'
Select-String -Path "$run\train.log" -Pattern 'cur metric,|best metric,'
Get-FileHash "$run\best_accuracy.pdparams" -Algorithm SHA256
```

<details>
<summary>Reproduce the full-split CPU scoring table</summary>

Run the Python below with the project virtual environment, from the repository root. The CPU check used `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`. The script checks the checkpoint fingerprint, uses the trainer's dictionary, and visits each validation label explicitly.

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
    "4c94db462cce075ea5159a8c9e76d272e122f16dbd91005556cbc6871df5c21d"
)
cfg = yaml.safe_load((run / "rendered_config.yml").read_text(encoding="utf-8"))
paddle.set_device("cpu")
paddle.set_flags({"FLAGS_use_mkldnn": False})
cv2.setNumThreads(1)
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
