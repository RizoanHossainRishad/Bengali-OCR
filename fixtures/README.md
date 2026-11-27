# Fixtures for the self-tests

Pre-generated synthetic detection pages, made once by the `Synthetic_data` project with its **stand-in fonts** (one rectangle per
character), so they test layout, labels and polygons, not real Bengali glyphs. They exist so that this project's self-tests
(`selftest_eval`, `selftest_det`) never import a data generator.

| Folder | Content | Used by |
|---|---|---|
| `det_word_pages/` | run `dt`: 30 word-level det pages (`unit: word`, `punct: attach`), `det_train.txt`, `det_layout.jsonl`, images, manifest | `selftest_det` (copied to `<work>/data/synthetic/dt`) |
| `reading_order_pages/det_layout.jsonl` | 60 word-level pages, layout only | `selftest_eval` (reading-order accuracy) and `python -m source.service.check_reading_order --layout fixtures/reading_order_pages/det_layout.jsonl` |

Regenerating: from `Synthetic_data`, with the stand-in fonts and the corpus of `source/utils/fake_fonts.py` and its `make_master`, generate
`det` with `unit: word`, `punct: attach`, `count: 30` (run name `dt`) and `count: 60` (run name `ro_attach`), `val_count: 0`, `seed: 2024`,
1 or 2 workers. The pages are deterministic for a given Pillow/FreeType version; the tests compare behaviour, not hashes.
The label paths inside `det_word_pages/det_train.txt` start with `synthetic/dt/`, which is why the folder is installed under that name.
