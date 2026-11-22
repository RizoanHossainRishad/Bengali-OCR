Both branches are pushed to `https://github.com/RizoanHossainRishad/Bengali-OCR.git`.

## What I pushed

| Branch | Source folder | Commit | Files | Tracked content |
|---|---|---|---|---|
| `paddle` | `Paddle_OCR` | `11e03f4` | 83 | the code, `README_ocr_training.md`, `MIGRATION.md`, `requirements.txt`, `fixtures/` (2.3 MB, the test pages the selftests need) |
| `synth_data` | `Synthetic_data` | `20d47f2` | 20 | the code, `README.md`, both requirements files, the notebook |

- **Layout:** each branch holds one project's folder contents at its root, and the two branches have no common history. The remote was empty, so I created the branches fresh, and there is no `main` yet.
- **Identity:** commits use your global git identity, Rizoan Hossain Rishad. The commit messages end with the Claude co-author line. After the push, `git status` is clean in both folders.

## `.gitignore` and related files

- **Both repos now keep out:**
  - the venvs
  - all datasets, corpus, fonts and generated output
  - model weights (`*.pdparams`, `*.pdopt`, `*.pdiparams`, `*.states`)
  - `.env`, `.vscode/` and logs
- **`Paddle_OCR` additionally ignores:**
  - `bangla-fonts/`: it has its own nested `.git`, and the fonts' licences are not ours to redistribute.
  - `source/core/PaddleOCR/`: the checkout has its own `.git` and is never edited. Clones must re-clone it; README section 1.3 has the command.
  - `source/models/`, `reports/`, `pretrained/` and the unrelated TTS notebook `source/constants/train.ipynb`.
- **`.gitattributes` is new in both:** `*.sh` files are always stored with LF line endings, so the shell scripts don't break after a Windows clone.
- **Secrets scan:** I scanned the tracked text for keys, tokens and personal paths and found none. The largest file is 288 KB.
- **`CLAUDE.md` is ignored in both repos.** Your existing Paddle_OCR `.gitignore` already listed it, and I matched Synthetic_data to it. If you want it on GitHub, delete that line in both `.gitignore` files and commit.

## What a fresh clone needs

Only what the READMEs already describe. The clone needs:
- the venv, built from `requirements.txt`
- the PaddleOCR checkout
- fonts, corpus and datasets you collect yourself

These are not in the repo, which is what keeps it small and avoids shipping licensed material.

## Not done

I made no `main` branch and opened no pull requests. If you want `main` to hold a README that points at the two branches, I can create it. I pushed nothing outside these two branches.