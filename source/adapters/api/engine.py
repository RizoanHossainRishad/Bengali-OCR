"""Model registry and cached inference engines for the model-testing API. No FastAPI code in here.

HOW MODELS REACH THE API
  1. CUSTOM_MODELS below (edit this file, restart the API): you type the paths yourself, one ModelSpec per model.
  2. Automatic: exported models in source/models/<run>/inference/, the official ones in source/models/pretrained/*/,
     and every root listed in OCR_EXTRA_MODEL_ROOTS (a folder holding <name>/inference/).
A client of the API only ever sends an id from GET /models (custom:<name>, run:<name>, pretrained:<name>, extra:<name>),
never a path, so the paths typed below stay on the server.

TWO WAYS TO DESCRIBE A MODEL IN A ModelSpec (set exactly one)
  inference_dir          an already exported folder (inference.yml, inference.json or .pdmodel, inference.pdiparams)
  checkpoint_pdparams    a training checkpoint. It is exported ONCE, on first use, into the cache folder with the project's
                         own export tool (PaddleOCR tools/export_model.py), using the config and dictionary you give here.
                         The export is repeated when the checkpoint, config or dictionary file changes.
"""
import hashlib
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import yaml

from source.service.infer_pipeline import PaddleEngine
from source.utils.common import DEFAULT_PADDLEOCR_DIR, abs_path, load_master, output_root, pretrained_dir

log = logging.getLogger("ocr_api")


# ===================================================================================================================
# INPUT FIELDS. Paths may be absolute or relative to the project root (H:\paddleOCR\Paddle_OCR). Leave a field None to
# let the engine pick the default named in the comment.
# ===================================================================================================================
@dataclass(frozen=True)
class ModelSpec:
    name: str                                   # id in the API/UI becomes "custom:<name>"; letters, digits, _ . - only
    kind: str                                   # "det" (text detector) or "rec" (text recognizer)

    # --- source A: an exported inference model --------------------------------------------------------------------
    inference_dir: Optional[str] = None         # folder with inference.yml + inference.json/.pdmodel + inference.pdiparams

    # --- source B: a training checkpoint (exported on first use) --------------------------------------------------
    checkpoint_pdparams: Optional[str] = None   # model weights, e.g. source/models/rec/best_accuracy.pdparams (suffix optional)
    checkpoint_pdopt: Optional[str] = None      # optimizer state. NOT used for inference or export (only for resuming training);
                                                #   if given it must exist and sit next to the .pdparams with the same name
    config_path: Optional[str] = None           # training config of that run; default: rendered_config.yml, else config.yml,
                                                #   in the checkpoint's folder
    dict_path: Optional[str] = None             # character dictionary (rec only), e.g. source/data/rec_dict.txt; default: the
                                                #   path stored in the config (Global.character_dict_path)
    model_name: Optional[str] = None            # PaddleOCR model name; default: Global.model_name of the config / inference.yml


@dataclass(frozen=True)
class EngineSettings:
    paddleocr_dir: Optional[str] = None         # folder holding tools/export_model.py; default: PADDLEOCR_DIR env variable,
                                                #   then paths.paddleocr_dir of cfg_train.yml (source/service/PaddleOCR)
    export_cache_dir: str = "reports/api_model_cache"  # where checkpoints are exported to (git-ignored; old exports are kept)
    export_timeout_s: int = 600                 # give up on one export after this many seconds
    export_on_gpu: bool = True                 # False: export on the CPU (slower, but cannot disturb a training run on the GPU)
    viz_font: Optional[str] = None              # TTF/TTC with Bengali glyphs for the picture; default: OCR_VIZ_FONT env,
                                                #   then Windows Nirmala / Kalpurush
    extra_model_roots: Tuple[str, ...] = ()     # more roots holding <name>/inference/ (added to OCR_EXTRA_MODEL_ROOTS)


SETTINGS = EngineSettings()

# A model whose files are missing appears in the API with the reason it is unavailable.
CUSTOM_MODELS = [
    ModelSpec(
        name="rec_mixed_v1_epoch_14",
        kind="rec",
        checkpoint_pdparams="source/models/rec_mixed_v1_best/iter_epoch_14.pdparams",
        config_path="source/models/rec_mixed_v1_best/rendered_config.yml",
        dict_path="source/data/rec_dict.txt",
    ),
    ModelSpec(
        name="rec_mixed_v1_best",
        kind="rec",
        checkpoint_pdparams="source/models/rec_mixed_v1_best/best_accuracy.pdparams",
        config_path="source/models/rec_mixed_v1_best/rendered_config.yml",
        dict_path="source/data/rec_dict.txt",
    ),
    # ModelSpec(name="det_mine", kind="det",
    #           checkpoint_pdparams="source/models/det/best_accuracy.pdparams",
    #           config_path="source/models/det/rendered_config.yml"),
    # ModelSpec(name="rec_exported", kind="rec", inference_dir="source/models/rec/inference"),
]
# ===================================================================================================================

MAX_CACHED_ENGINES = 2  # each one holds a detector + recognizer (GPU memory); the oldest is dropped first
CKPT_SUFFIXES = (".pdparams", ".pdopt", ".states")
NAME_PATTERN = re.compile(r"[A-Za-z0-9_.-]{1,64}")
# Tried in this order when no viz font is configured. Both ship with Windows and have Bengali glyphs.
FONT_CANDIDATES = (r"C:\Windows\Fonts\Nirmala.ttc", r"C:\Windows\Fonts\kalpurush.ttf")


class ExportError(Exception):
    """A checkpoint could not be turned into an inference model. str(e) is safe to show to a user."""


@dataclass(frozen=True)
class ExportPlan:
    config: Path
    checkpoint: Path          # prefix, without .pdparams
    dict_path: Optional[Path]


@dataclass(frozen=True)
class ModelEntry:
    id: str
    kind: str                 # "det" | "rec"
    model_name: str
    source: str               # "custom" | "run" | "pretrained" | "extra"
    folder: Path              # the inference folder (for a checkpoint spec: where its export goes)
    available: bool = True
    problem: Optional[str] = None
    export: Optional[ExportPlan] = None   # set for checkpoint specs: the folder is created on first use

    @property
    def label(self):
        """Short name for display."""
        if self.source == "custom":
            return self.id.split(":", 1)[1]
        if self.source in ("run", "extra"):
            return self.folder.parent.name
        return self.folder.name


def find_viz_font():
    """Font for drawing recognized text on the returned picture, or None (boxes and index numbers only)."""
    candidates = [os.environ.get("OCR_VIZ_FONT", ""), SETTINGS.viz_font or ""] + list(FONT_CANDIDATES)
    return next((str(abs_path(p)) for p in candidates if p and abs_path(p).is_file()), None)


# ---------------------------------------------------------------------------------------------- discovery
def _read_entry(folder, entry_id, source):
    yml = Path(folder) / "inference.yml"
    if not yml.is_file():
        return None
    try:
        with open(yml, encoding="utf-8") as f:
            name = (yaml.safe_load(f) or {}).get("Global", {}).get("model_name", "")
    except (OSError, yaml.YAMLError):
        return None
    kind = "det" if "det" in name.lower() else "rec" if "rec" in name.lower() else None
    return ModelEntry(entry_id, kind, name, source, Path(folder)) if kind else None


def _prefix(path):
    """Checkpoint path -> prefix without .pdparams / .pdopt / .states, so either spelling works."""
    p = abs_path(path)
    return p.with_suffix("") if p.suffix in CKPT_SUFFIXES else p


def _load_config(path):
    try:
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as e:
        return None, f"cannot read config {path}: {type(e).__name__}"
    if not isinstance(cfg, dict) or "Architecture" not in cfg or "Global" not in cfg:
        return None, f"{path} is not a PaddleOCR training config (no Global / Architecture section)"
    return cfg, None


def _stamp(path):
    st = Path(path).stat()
    return f"{Path(path).resolve()}|{st.st_size}|{st.st_mtime_ns}"


def _override_safe(path):
    """Paths reach PaddleOCR as `-o Key=value`, which is parsed as YAML: keep out what would change the value."""
    s = str(path)
    return not any(c in s for c in ('=', '#', '"', "'")) and ": " not in s


def _spec_entry(spec, cache_root, seen):
    entry_id = f"custom:{spec.name}"
    problems = []
    if not NAME_PATTERN.fullmatch(spec.name or ""):
        problems.append("name must be 1-64 characters: letters, digits, _ . -")
    elif spec.name in seen:
        problems.append(f"another spec already uses the name {spec.name!r}")
    seen.add(spec.name)
    if spec.kind not in ("det", "rec"):
        problems.append(f"kind must be 'det' or 'rec', not {spec.kind!r}")
    has_inf, has_ckpt = bool(spec.inference_dir), bool(spec.checkpoint_pdparams)
    if has_inf == has_ckpt:
        problems.append("set exactly one of inference_dir or checkpoint_pdparams")
    kind = spec.kind if spec.kind in ("det", "rec") else "rec"
    model_name, folder, plan = spec.model_name or "", Path(spec.name or "unnamed"), None

    if has_inf and not has_ckpt:
        for field in ("checkpoint_pdopt", "config_path", "dict_path"):
            if getattr(spec, field):
                problems.append(f"{field} only applies to checkpoint_pdparams (an exported model carries its own config and dictionary)")
        folder = abs_path(spec.inference_dir)
        found = _read_entry(folder, entry_id, "custom")
        if found is None:
            problems.append(f"{folder}: no readable inference.yml of a detection or recognition model")
        else:
            model_name = spec.model_name or found.model_name
            if spec.kind in ("det", "rec") and found.kind != spec.kind:
                problems.append(f"inference_dir holds a {found.kind} model but kind is {spec.kind!r}")
        if found is not None and not (folder / "inference.pdiparams").is_file():
            problems.append(f"{folder / 'inference.pdiparams'} is missing")
    elif has_ckpt and not has_inf:
        prefix = _prefix(spec.checkpoint_pdparams)
        pdparams = Path(str(prefix) + ".pdparams")  # append, never replace: a name like "model.v2" keeps its dot
        if not pdparams.is_file():
            problems.append(f"checkpoint not found: {pdparams}")
        if spec.checkpoint_pdopt:
            opt_prefix = _prefix(spec.checkpoint_pdopt)
            pdopt = Path(str(opt_prefix) + ".pdopt")
            if not pdopt.is_file():
                problems.append(f"checkpoint_pdopt not found: {pdopt}")
            elif opt_prefix != prefix:
                problems.append(f"checkpoint_pdopt ({opt_prefix.name}) does not belong to checkpoint_pdparams ({prefix.name}): "
                                "same folder and same name are expected")
        if spec.config_path:
            config = abs_path(spec.config_path)
        else:
            config = next((p for p in (prefix.parent / "rendered_config.yml", prefix.parent / "config.yml") if p.is_file()),
                          prefix.parent / "rendered_config.yml")
        cfg, cfg_problem = (None, f"config not found: {config}") if not config.is_file() else _load_config(config)
        if cfg_problem:
            problems.append(cfg_problem)
        dict_path = abs_path(spec.dict_path) if spec.dict_path else None
        if cfg is not None:
            model_name = spec.model_name or str(cfg["Global"].get("model_name") or "")
            if not model_name:
                problems.append("no model name: set model_name here or Global.model_name in the config")
            cfg_kind = (cfg.get("Architecture") or {}).get("model_type")
            if spec.kind in ("det", "rec") and cfg_kind and cfg_kind != spec.kind:
                problems.append(f"the config describes a {cfg_kind} model but kind is {spec.kind!r}")
            if spec.kind == "rec":
                dict_in_cfg = cfg["Global"].get("character_dict_path")
                used = dict_path or (abs_path(dict_in_cfg) if dict_in_cfg else None)
                if used is None:
                    problems.append("no character dictionary: set dict_path here or Global.character_dict_path in the config")
                elif not used.is_file():
                    problems.append(f"character dictionary not found: {used}"
                                    + ("" if dict_path else " (the path stored in the config; set dict_path to override it)"))
            elif dict_path is not None:
                problems.append("dict_path only applies to recognition models (kind 'rec')")
        elif dict_path is not None and not dict_path.is_file():
            problems.append(f"character dictionary not found: {dict_path}")
        for p in (pdparams, config, dict_path):
            if p is not None and not _override_safe(p):
                problems.append(f"the path {p} contains = # or quote characters, which cannot be passed to the export tool")
        if not problems:
            try:
                stamps = [_stamp(pdparams), _stamp(config), _stamp(dict_path) if dict_path else "-", model_name]
                key = hashlib.sha256("\n".join(stamps).encode("utf-8")).hexdigest()[:12]
                folder = cache_root / f"{spec.name}-{key}"
                plan = ExportPlan(config, prefix, dict_path)
            except OSError as e:
                problems.append(f"cannot read a file: {e}")
    problem = "; ".join(problems) if problems else None
    return ModelEntry(entry_id, kind, model_name, "custom", folder, available=problem is None, problem=problem, export=plan)


def discover_models(master=None):
    """Return {id: ModelEntry}: custom specs first (also the broken ones, with `problem`), then exported models found on disk."""
    master = master or load_master()
    found = {}

    def add(entry):
        if entry is not None:
            found[entry.id] = entry

    cache_root, seen = abs_path(SETTINGS.export_cache_dir), set()
    for spec in CUSTOM_MODELS:
        add(_spec_entry(spec, cache_root, seen))
    out = output_root(master)
    if out.is_dir():
        for run in sorted(p for p in out.iterdir() if p.is_dir()):
            add(_read_entry(run / "inference", f"run:{run.name}", "run"))
    pre = pretrained_dir(master)
    if pre.is_dir():
        for d in sorted(p for p in pre.iterdir() if p.is_dir()):
            add(_read_entry(d, f"pretrained:{d.name}", "pretrained"))
    roots = [r for r in os.environ.get("OCR_EXTRA_MODEL_ROOTS", "").split(os.pathsep) if r] + list(SETTINGS.extra_model_roots)
    for root in roots:
        root = abs_path(root)
        if root.is_dir():
            for d in sorted(p for p in root.iterdir() if p.is_dir()):
                add(_read_entry(d / "inference", f"extra:{d.name}", "extra"))
    return found


# ---------------------------------------------------------------------------------------------- export
def _paddleocr_dir():
    master = load_master()
    raw = os.environ.get("PADDLEOCR_DIR") or SETTINGS.paddleocr_dir or master["paths"].get("paddleocr_dir") or DEFAULT_PADDLEOCR_DIR
    d = abs_path(raw)
    if not (d / "tools" / "export_model.py").is_file():
        raise ExportError(f"{d / 'tools' / 'export_model.py'} not found; set PADDLEOCR_DIR or EngineSettings.paddleocr_dir")
    return d


def _run_export(cmd, cwd, env, timeout):
    """Run the export tool. Returns (exit code, last lines of its output). Separate function so tests can replace it."""
    try:
        done = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return -1, f"timed out after {timeout} s"
    return done.returncode, "\n".join((done.stdout + done.stderr).strip().splitlines()[-12:])


def _remove_inside(path, root):
    """Delete a folder this module created, and only if it sits directly under the cache root."""
    path, root = Path(path).resolve(), Path(root).resolve()
    if path.parent != root or not path.name.endswith(".partial"):
        raise ValueError(f"refusing to delete {path}")
    shutil.rmtree(path, ignore_errors=True)


def ensure_exported(entry):
    """Make sure a checkpoint spec has its inference folder; export it now if not. Other entries: nothing to do."""
    if entry.export is None:
        return
    if not entry.available:
        raise ExportError(entry.problem or "model is not available")
    final = entry.folder
    if (final / "inference.yml").is_file():
        return
    cache_root = final.parent
    cache_root.mkdir(parents=True, exist_ok=True)
    partial = final.with_name(final.name + ".partial")
    if partial.exists():
        _remove_inside(partial, cache_root)  # left by a crashed export
    plan = entry.export
    cmd = [sys.executable, "tools/export_model.py", "-c", str(plan.config),
           "-o", f"Global.pretrained_model={plan.checkpoint}", "Global.checkpoints=null",
           f"Global.save_inference_dir={partial}", f"Global.use_gpu={'true' if SETTINGS.export_on_gpu else 'false'}"]
    if plan.dict_path is not None:
        cmd.append(f"Global.character_dict_path={plan.dict_path}")
    log.info("exporting %s (first use of this checkpoint/config/dictionary)", entry.id)
    code, tail = _run_export(cmd, _paddleocr_dir(), {**os.environ, "PYTHONUTF8": "1"}, SETTINGS.export_timeout_s)
    has_files = all((partial / n).is_file() for n in ("inference.yml", "inference.pdiparams")) and \
        any((partial / n).is_file() for n in ("inference.json", "inference.pdmodel"))
    if code != 0 or not has_files:
        if partial.exists():
            _remove_inside(partial, cache_root)
        raise ExportError(f"export of {entry.id} failed (exit code {code}): {tail}")
    os.replace(partial, final)


# ---------------------------------------------------------------------------------------------- engines
class LineRecognizer:
    """Recognition only (no detector): one cropped text line in, (text, score) out."""

    def __init__(self, rec_dir, rec_name, device, input_shape=None):
        try:
            from paddleocr import TextRecognition
        except ImportError as e:
            raise SystemExit("the 'paddleocr' package is not installed") from e
        extra = {} if input_shape is None else {"input_shape": list(input_shape)}  # (C, H, W): every line is resized to it
        self.model = TextRecognition(model_name=rec_name, model_dir=str(rec_dir), device=device, **extra)

    def __call__(self, image_path):
        for result in self.model.predict(input=str(image_path), batch_size=1):
            data = result.json
            data = data.get("res", data)
            return str(data["rec_text"]), float(data["rec_score"])
        return "", None


class EngineHub:
    """Builds engines on first use and keeps the last few. Paddle predictors are not thread-safe, so every
    call into one goes through `lock` (the endpoints are plain `def`, FastAPI runs them in a thread pool).
    Checkpoint specs are exported inside the same lock, before their engine is built."""

    def __init__(self):
        self.lock = threading.Lock()
        self._engines = OrderedDict()

    def _get(self, key, build):
        # call with self.lock held
        if key in self._engines:
            self._engines.move_to_end(key)
            return self._engines[key]
        engine = build()
        self._engines[key] = engine
        while len(self._engines) > MAX_CACHED_ENGINES:
            self._engines.popitem(last=False)
        return engine

    def page_engine(self, det, rec, device, det_params):
        """det + rec pipeline. The recognizer score threshold is NOT part of the key: the caller filters by score.
        The key holds the folders, so a re-exported checkpoint (new folder name) gets a fresh engine."""
        ensure_exported(det)
        ensure_exported(rec)
        key = ("page", str(det.folder), str(rec.folder), device, tuple(sorted(det_params.items())))
        return self._get(key, lambda: PaddleEngine(det.folder, rec.folder, det.model_name, rec.model_name,
                                                   device, det_params, 0.0))

    def line_engine(self, rec, device, input_shape=None):
        ensure_exported(rec)
        shape = None if input_shape is None else tuple(input_shape)
        return self._get(("line", str(rec.folder), device, shape),
                         lambda: LineRecognizer(rec.folder, rec.model_name, device, shape))


HUB = EngineHub()
