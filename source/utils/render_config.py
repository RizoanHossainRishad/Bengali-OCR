"""Render a complete PaddleOCR config from cfg_train.yml and a structural template.

Why in Python: `-o key=value` cannot edit items inside the `transforms` lists (image shapes, crop sizes),
so train.py renders the final YAML here and passes it with `-c`.
"""
import copy
import random
from pathlib import Path

import yaml

from source.utils.common import CONFIG_DIR, abs_path, load_yaml


class ConfigError(Exception):
    """Raised for a problem the user has to fix (bad value, missing file)."""


# --------------------------------------------------------------------------- helpers
def find_op(transforms, name):
    """Return the parameter dict of transform `name` in a PaddleOCR transforms list (None if absent)."""
    for item in transforms:
        if name in item:
            if item[name] is None:
                item[name] = {}
            return item[name]
    return None


def require_op(transforms, name):
    op = find_op(transforms, name)
    if op is None:
        raise ConfigError(f"template has no '{name}' transform; template and train.py are out of sync")
    return op


def pick(cli_value, cfg_value):
    return cfg_value if cli_value is None else cli_value


def resolve_pretrained(value):
    """URL stays as is; a local path is made absolute and must exist; 'none'/null disables it."""
    if value is None or str(value).strip().lower() in ("", "none", "null"):
        return None
    value = str(value)
    if value.startswith(("http://", "https://")):
        return value
    p = abs_path(value)
    base = p.with_suffix("") if p.suffix == ".pdparams" else p
    if not Path(str(base) + ".pdparams").exists():
        raise ConfigError(f"pretrained weights not found: {base}.pdparams")
    return str(base)


def read_lines(files):
    lines = []
    for f in files:
        with open(f, "r", encoding="utf-8") as fh:
            lines.extend(l for l in fh.read().split("\n") if l.strip())
    return lines


def make_subset(files, n, seed, dst):
    """Write a reproducible random subset of the label lines to `dst`; return the line count."""
    lines = read_lines(files)
    if not lines:
        raise ConfigError(f"label files are empty: {[str(f) for f in files]}")
    rng = random.Random(seed)
    chosen = rng.sample(lines, min(n, len(lines)))
    dst.write_text("\n".join(chosen) + "\n", encoding="utf-8")
    return len(chosen)


# --------------------------------------------------------------------------- rendering
def set_common_global(g, master, stage_cfg, args, out_dir, pretrained):
    """Global keys shared by det and rec."""
    g["use_gpu"] = True
    g["seed"] = master["runtime"]["seed"]
    g["save_model_dir"] = str(out_dir)
    g["save_res_path"] = str(out_dir / "predicts.txt")
    g["pretrained_model"] = pretrained
    g["checkpoints"] = None
    g["save_epoch_step"] = int(stage_cfg["save_epoch_step"])
    g["print_batch_step"] = int(stage_cfg["print_every_steps"])

    use_amp = stage_cfg["use_amp"] if args.amp is None else args.amp
    g["use_amp"] = bool(use_amp)
    g["amp_level"] = master["amp"]["level"]
    if use_amp:
        g["scale_loss"] = float(master["amp"]["scale_loss"])
        g["use_dynamic_loss_scaling"] = bool(master["amp"]["dynamic_loss_scaling"])

    # [start_step, every_N_steps]; eval_batch_epoch (if set) replaces the step interval.
    g["eval_batch_step"] = [int(stage_cfg["eval_start_step"]), int(stage_cfg["eval_every_steps"])]
    if stage_cfg.get("eval_every_epochs"):
        g["eval_batch_epoch"] = int(stage_cfg["eval_every_epochs"])


def render(stage, master, args, out_dir):
    """Build the full PaddleOCR config dict for `stage`. Returns (config, info dict for printing)."""
    stage_cfg = copy.deepcopy(master[stage])
    # bare file names are looked up in source/config/; absolute or other relative paths work too
    tpl = Path(stage_cfg["template"])
    template = load_yaml(tpl if tpl.is_absolute() or tpl.parent != Path(".") else CONFIG_DIR / tpl)
    g = template["Global"]
    data_dir = str(abs_path(master["paths"]["data_dir"]))
    train_files = [abs_path(p) for p in stage_cfg["train_labels"]]
    val_files = [abs_path(p) for p in stage_cfg["val_labels"]]

    ratios = stage_cfg.get("train_ratios")
    if ratios is None:
        ratios = [1.0] * len(train_files)
    ratios = [float(v) for v in ratios]
    if len(ratios) != len(train_files):
        raise ConfigError(f"{stage}.train_ratios has {len(ratios)} values but train_labels has {len(train_files)} files")
    if any(not 0.0 < v <= 1.0 for v in ratios):
        raise ConfigError(f"{stage}.train_ratios values must be within (0, 1] (PaddleOCR samples a fraction of each "
                          f"file and cannot repeat lines); got {ratios}")

    epochs = int(pick(args.epochs, stage_cfg["epochs"]))
    batch = int(pick(args.batch_size, stage_cfg["batch_size"]))
    workers = int(stage_cfg["num_workers"])
    eval_workers = int(stage_cfg["eval_num_workers"])
    sm = master["smoke"]

    if args.smoke:
        epochs = int(sm["epochs"])
        batch = int(pick(args.batch_size, sm["batch_size"]))
        workers = min(workers, 2)
        eval_workers = min(eval_workers, 1)
        stage_cfg["eval_every_steps"] = int(sm["eval_every_steps"])
        stage_cfg["eval_start_step"] = 0
        stage_cfg["eval_every_epochs"] = None
        stage_cfg["save_epoch_step"] = 1000  # no extra snapshots during a smoke run
        n_train = int(pick(args.smoke_samples, sm["train_samples"]))
        out_dir.mkdir(parents=True, exist_ok=True)
        if not all(f.exists() for f in train_files + val_files):
            missing = [str(f) for f in train_files + val_files if not f.exists()]
            raise ConfigError(f"label files not found (needed even for --smoke): {missing}")
        tr = out_dir / "smoke_train.txt"
        va = out_dir / "smoke_val.txt"
        n_tr = make_subset(train_files, n_train, master["runtime"]["seed"], tr)
        n_va = make_subset(val_files, int(sm["val_samples"]), master["runtime"]["seed"], va)
        train_files, val_files = [tr], [va]
        ratios = [1.0]
        if n_tr < batch:
            print(f"WARNING: smoke subset has {n_tr} lines, fewer than batch size {batch}; "
                  "PaddleOCR drops the last partial batch, so nothing may train.")

    pretrained = resolve_pretrained(pick(args.pretrained, stage_cfg["pretrained"]))
    set_common_global(g, master, stage_cfg, args, out_dir, pretrained)
    g["epoch_num"] = epochs

    if args.resume:
        ckpt = out_dir / "latest"
        if not Path(str(ckpt) + ".pdparams").exists():
            raise ConfigError(f"--resume requested but {ckpt}.pdparams does not exist")
        g["checkpoints"] = str(ckpt)
        g["pretrained_model"] = None  # checkpoints take precedence in PaddleOCR; made explicit

    train, evalc = template["Train"], template["Eval"]
    train["dataset"]["data_dir"] = data_dir
    train["dataset"]["label_file_list"] = [str(f) for f in train_files]
    train["dataset"]["ratio_list"] = ratios
    evalc["dataset"]["data_dir"] = data_dir
    evalc["dataset"]["label_file_list"] = [str(f) for f in val_files]
    train["loader"]["num_workers"] = workers
    evalc["loader"]["num_workers"] = eval_workers

    opt_lr = template["Optimizer"]["lr"]
    opt_lr["learning_rate"] = float(stage_cfg["lr"])
    opt_lr["warmup_epoch"] = int(stage_cfg["warmup_epochs"])

    if stage == "det":
        info = render_det(template, stage_cfg, batch, epochs)
    else:
        info = render_rec(template, stage_cfg, batch, epochs, g)
    info.update(epochs=epochs, batch=batch, pretrained=pretrained, amp=g["use_amp"],
                resume=bool(args.resume), train_files=[str(f) for f in train_files])
    return template, info


def render_det(cfg, sc, batch, epochs):
    crop = int(sc["train_crop_size"])
    if crop % 32:
        raise ConfigError("det.train_crop_size must be a multiple of 32")
    tr = cfg["Train"]
    tr["loader"]["batch_size_per_card"] = batch
    require_op(tr["dataset"]["transforms"], "EastRandomCropData")["size"] = [crop, crop]
    # total_epoch is an anchor (&epoch_num) in the official file; both copies must follow epoch_num.
    require_op(tr["dataset"]["transforms"], "MakeBorderMap")["total_epoch"] = epochs
    require_op(tr["dataset"]["transforms"], "MakeShrinkMap")["total_epoch"] = epochs
    if sc["eval_limit_type"] not in ("min", "max"):
        raise ConfigError("det.eval_limit_type must be 'min' or 'max'")
    resize = require_op(cfg["Eval"]["dataset"]["transforms"], "DetResizeForTest")
    resize["limit_side_len"] = int(sc["eval_limit_side_len"])
    resize["limit_type"] = sc["eval_limit_type"]
    cfg["Global"]["d2s_train_image_shape"] = [3, crop, crop]
    return {"detail": f"crop {crop}x{crop}, eval {sc['eval_limit_type']} side {sc['eval_limit_side_len']}"}


def render_rec(cfg, sc, batch, epochs, g):
    h, w = int(sc["image_height"]), int(sc["image_width"])
    heights = sorted(int(x) for x in sc["train_heights"])
    mtl = int(sc["max_text_length"])
    if w % 8:
        raise ConfigError("rec.image_width must be a multiple of 8 (sampler divided_factor)")
    if any(x % 16 for x in heights):
        raise ConfigError("rec.train_heights must all be multiples of 16 (sampler divided_factor)")
    dict_path = abs_path(sc["dict_path"])
    g["character_dict_path"] = str(dict_path)
    g["use_space_char"] = bool(sc["use_space_char"])
    # Global keys override per-transform keys inside PaddleOCR (create_operators), so Global is the source of truth.
    g["max_text_length"] = mtl
    g["d2s_train_image_shape"] = [3, h, w]

    for entry in cfg["Architecture"]["Head"]["head_list"]:
        if "NRTRHead" in entry:
            entry["NRTRHead"]["max_text_length"] = mtl
            break
    else:
        raise ConfigError("template has no NRTRHead; template and train.py are out of sync")

    tr = cfg["Train"]
    ds_tf = tr["dataset"]["transforms"]
    rec_con = require_op(ds_tf, "RecConAug")
    rec_con["image_shape"] = [h, w, 3]
    rec_con["max_text_length"] = mtl
    tr["sampler"]["scales"] = [[w, hh] for hh in heights]
    tr["sampler"]["first_bs"] = batch          # batch size at the first (smallest) scale
    tr["loader"]["batch_size_per_card"] = batch
    ev = cfg["Eval"]
    require_op(ev["dataset"]["transforms"], "RecResizeImg")["image_shape"] = [3, h, w]
    ev["loader"]["batch_size_per_card"] = int(sc["eval_batch_size"])
    return {"detail": (f"image {h}x{w}, train heights {heights}, max_text_length {mtl}, "
                       f"batches per scale {[max(1, int(batch * heights[0] / hh)) for hh in heights]}, "
                       f"dict {dict_path.name}")}
