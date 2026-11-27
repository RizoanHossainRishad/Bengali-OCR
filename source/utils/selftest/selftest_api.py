"""Self-test of the model-testing API (source/adapters/api): endpoints, validation, safety rules, client helpers.

No PaddlePaddle is used: the inference engines are replaced by fakes, so what is tested is everything AROUND the
models. Model folders are stand-ins (a bare inference.yml) built under reports/selftest/<run>/ and removed afterwards
unless --keep. The real models are checked by hand with the Streamlit page (source/pages/model_test.py).

  discovery   ids and kinds are read from inference.yml; unreadable and non-det/rec folders are skipped
  /ocr        reading order, image size, score filter, detector settings (defaults from cfg_train.yml and overrides),
              the returned picture, the temp upload file is deleted, even when the engine fails
  /recognize  text, score, CER and WER measured back exactly; both texts are normalized the same way
  text        processing.py: nfc / precomposed / raw forms on /ocr and /recognize, default from cfg_train.yml, ZWJ kept
  params      fixed detector / recognizer input size, recognizer batch size, drop_empty_lines: validation and hand-over
  safety      unknown / wrong-kind / path-like model ids, empty and non-image uploads, size and pixel caps, bad device,
              engine crash (500 with a message, no traceback) and a missing paddleocr package (503); the engine lock is
              free again after every failure
  custom      ModelSpec in engine.py: checkpoint (.pdparams, optional .pdopt), config, dictionary and exported-folder specs;
              export on first use only (the export tool is replaced by a fake), re-export when the dictionary changes,
              every kind of bad input is reported with its reason, a crashed export leaves nothing behind
  client      form encoding and error-text helpers of source/adapters/api/client.py

    python -m source.utils.selftest.selftest_api [--keep]
"""
import argparse
import base64
import glob
import io
import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import yaml
from fastapi.testclient import TestClient
from PIL import Image, ImageChops

from source.adapters.api import client, engine, main
from source.adapters.api.engine import ModelSpec
from source.utils.viz.ocr_viz import draw_items
from source.utils.selftest.testing import Checker, make_workdir, remove_workdir

DET, REC = "extra:detrun", "extra:recrun"


def png_bytes(size=(120, 60), mode="RGB", color="white"):
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return buf.getvalue()


def write_model(root, run, model_name):
    folder = root / run / "inference"
    folder.mkdir(parents=True)
    (folder / "inference.yml").write_text(f"Global:\n  model_name: {model_name}\n", encoding="utf-8")


def temp_upload_files():
    return set(glob.glob(os.path.join(tempfile.gettempdir(), "ocr_api_*")))


class FakePage:
    """Stands in for PaddleEngine: remembers what it was given and returns three lines in scrambled order."""

    def __init__(self, items=None, error=None):
        self.items, self.error, self.seen_path, self.path_existed = items, error, None, None

    def __call__(self, path):
        self.seen_path = path
        self.path_existed = path.is_file() and Image.open(path).size
        if self.error:
            raise self.error
        return self.items


def box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def run(work):
    ck = Checker()
    engine.CUSTOM_MODELS = []  # the shipped example spec must not leak into these tests
    os.environ["OCR_EXTRA_MODEL_ROOTS"] = str(work)
    write_model(work, "detrun", "PP-OCRv5_mobile_det")
    write_model(work, "recrun", "PP-OCRv5_mobile_rec")
    write_model(work, "clsrun", "PP-LCNet_x0_25_textline_ori")  # neither det nor rec: must be skipped
    (work / "brokenrun" / "inference").mkdir(parents=True)
    (work / "brokenrun" / "inference" / "inference.yml").write_text("Global: [unclosed", encoding="utf-8")
    api = TestClient(main.app, raise_server_exceptions=False)
    before_tmp = temp_upload_files()

    print("discovery")
    h = api.get("/health")
    ck.check(h.status_code == 200 and h.json()["status"] == "ok" and isinstance(h.json()["paddleocr_installed"], bool),
             "/health answers ok", str(h.json()))
    m = api.get("/models").json()
    det_ids, rec_ids = [x["id"] for x in m["det"]], [x["id"] for x in m["rec"]]
    ck.check(DET in det_ids and REC in rec_ids, "stand-in det and rec models are listed under their kind", f"{det_ids} {rec_ids}")
    ck.check(not any("clsrun" in i or "brokenrun" in i for i in det_ids + rec_ids),
             "a model that is neither det nor rec and a folder with an unreadable inference.yml are skipped")
    one = next(x for x in m["rec"] if x["id"] == REC)
    ck.check(one["model_name"] == "PP-OCRv5_mobile_rec" and one["source"] == "extra" and one["folder"] == "recrun",
             "model_name comes from inference.yml", str(one))

    print("/ocr")
    lines = [{"box": box(10, 100, 60, 130), "text": "third", "confidence": 0.95},
             {"box": box(10, 10, 60, 40), "text": "first", "confidence": 0.5},
             {"box": box(10, 55, 60, 85), "text": "second", "confidence": 0.9}]
    fake = FakePage(lines)
    seen = {}
    main.HUB.page_engine = lambda det, rec, device, det_params: (seen.update(det=det.id, rec=rec.id, device=device, params=dict(det_params)) or fake)
    r = api.post("/ocr", files={"file": ("page.png", png_bytes((200, 160)))}, data={"det_model": DET, "rec_model": REC, "device": "cpu"})
    body = r.json()
    ck.check(r.status_code == 200, "/ocr answers 200", r.text[:120])
    ck.check([i["text"] for i in body["items"]] == ["first", "second", "third"], "items come back in reading order")
    ck.check((body["image"], body["image_width"], body["image_height"], body["schema_version"]) == ("page.png", 200, 160, "1.0"),
             "image name, size and schema version are reported")
    ck.check(seen["det"] == DET and seen["rec"] == REC and seen["device"] == "cpu", "the requested models and device reach the engine")
    sd = main.MASTER["det"]
    ck.check(seen["params"] == {"text_det_limit_side_len": int(sd["eval_limit_side_len"]), "text_det_limit_type": sd["eval_limit_type"]},
             "detector defaults are the validation settings of cfg_train.yml", str(seen["params"]))
    ck.check(fake.path_existed == (200, 160) and not fake.seen_path.exists(),
             "the engine got the upload as a readable temp image, and the file is gone afterwards")
    pic = Image.open(io.BytesIO(base64.b64decode(body["visualization_png_base64"])))
    ck.check(pic.format == "PNG" and pic.size == (200, 160), "the returned picture is a PNG of the same size")
    boxes_only = draw_items(Image.open(io.BytesIO(png_bytes((200, 160)))), body["items"], draw_text=False,
                            index_size=main.viz_index_size((200, 160)), index_badge=True)
    ck.check(ImageChops.difference(pic.convert("RGB"), boxes_only).getbbox() is None,
             "by default the picture holds numbered boxes only, no recognized text")
    plain = draw_items(Image.open(io.BytesIO(png_bytes((200, 160)))), body["items"], draw_text=False)
    ck.check(ImageChops.difference(plain, boxes_only).getbbox() is not None, "the number badges are drawn differently from the old small numbers")
    if main.find_viz_font():
        with_text = api.post("/ocr", files={"file": ("p.png", png_bytes((200, 160)))},
                             data={"det_model": DET, "rec_model": REC, "draw_text": "true"}).json()["visualization_png_base64"]
        pic_text = Image.open(io.BytesIO(base64.b64decode(with_text))).convert("RGB")
        ck.check(ImageChops.difference(pic_text, pic.convert("RGB")).getbbox() is not None, "draw_text=true adds the recognized text to the picture")
    ck.check((main.viz_index_size((200, 160)), main.viz_index_size((1800, 1350)), main.viz_index_size((4000, 3000))) == (14, 45, 72),
             "the box numbers grow with the image width: 14 px minimum, 72 px maximum")

    r = api.post("/ocr", files={"file": ("p.png", png_bytes())},
                 data={"det_model": DET, "rec_model": REC, "visualize": "false", "rec_score_thresh": "0.8", "limit_side_len": "960",
                       "limit_type": "max", "det_thresh": "0.2", "det_box_thresh": "0.5", "unclip_ratio": "2.0"})
    body = r.json()
    ck.check(body["visualization_png_base64"] is None, "visualize=false returns no picture")
    ck.check([i["text"] for i in body["items"]] == ["second", "third"], "lines below rec_score_thresh are dropped (0.5 < 0.8)")
    ck.check(seen["params"] == {"text_det_limit_side_len": 960, "text_det_limit_type": "max", "text_det_thresh": 0.2,
                                "text_det_box_thresh": 0.5, "text_det_unclip_ratio": 2.0}, "detector overrides are passed through", str(seen["params"]))
    ck.check(api.post("/ocr", files={"file": ("p.png", png_bytes())}, data={"det_model": DET, "rec_model": REC, "limit_side_len": "5"}).status_code == 422
             and api.post("/ocr", files={"file": ("p.png", png_bytes())}, data={"det_model": DET, "rec_model": REC, "det_thresh": "1.5"}).status_code == 422,
             "out-of-range detector settings are rejected (422)")
    ck.check(api.post("/ocr", files={"file": ("../../evil.png", png_bytes())}, data={"det_model": DET, "rec_model": REC}).json()["image"] == "evil.png",
             "a path in the upload name is cut down to its file name")

    print("/recognize")
    real_line_engine = main.HUB.line_engine
    line = {"v": ("abxd", 0.91234)}
    line_seen = {}
    main.HUB.line_engine = lambda rec, device, input_shape=None: (line_seen.update(shape=input_shape) or (lambda path: line["v"]))
    r = api.post("/recognize", files={"file": ("c.png", png_bytes())}, data={"rec_model": REC, "expected": "abcd"})
    b = r.json()
    ck.check(r.status_code == 200 and b["text"] == "abxd" and b["confidence"] == 0.9123, "text and rounded score are returned", str(b))
    ck.check(b["cer"] == 0.25 and b["wer"] == 1.0, "CER 1/4 and WER 1/1 are measured exactly", f'{b["cer"]} {b["wer"]}')
    line["v"] = ("ab xd", 0.5)
    b = api.post("/recognize", files={"file": ("c.png", png_bytes())}, data={"rec_model": REC, "expected": "ab cd"}).json()
    ck.check(b["wer"] == 0.5 and b["cer"] == 0.2, "WER 1/2 and CER 1/5 on two words", f'{b["cer"]} {b["wer"]}')
    line["v"] = ("\u09a1\u09bc", 0.9)  # base letter + nukta
    b = api.post("/recognize", files={"file": ("c.png", png_bytes())}, data={"rec_model": REC, "expected": "\u09dc"}).json()  # precomposed
    ck.check(b["cer"] == 0.0, "the same Bengali letter in two Unicode forms counts as equal", str(b))
    b = api.post("/recognize", files={"file": ("c.png", png_bytes())}, data={"rec_model": REC}).json()
    ck.check(b["cer"] is None and b["wer"] is None and b["expected"] is None, "without an expected text there is no CER / WER")
    b = api.post("/recognize", files={"file": ("c.png", png_bytes())}, data={"rec_model": REC, "expected": "   "}).json()
    ck.check(b["cer"] is None, "a blank expected text is treated as none")

    print("text processing (processing.py)")
    pre, dec = "য়", "য়"  # য় as one code point / as base + nukta
    default_form = main.MASTER["labels"]["nukta_form"]
    ck.check(api.get("/health").json()["default_text_form"] == default_form, "/health reports the default text form (labels.nukta_form)")

    def rec_text(raw, form=None):
        line["v"] = (raw, 0.9)
        data = {"rec_model": REC} if form is None else {"rec_model": REC, "text_form": form}
        return api.post("/recognize", files={"file": ("c.png", png_bytes())}, data=data).json()

    b = rec_text(pre)
    ck.check(b["text"] == (dec if default_form == "nfc" else pre) and b["text_form"] == default_form,
             "without text_form the project default is applied to the recognized text", str(b))
    ck.check(rec_text(pre, "nfc")["text"] == dec, "nfc: a precomposed য় (U+09DF) comes back as base + nukta")
    ck.check(rec_text(dec, "precomposed")["text"] == pre, "precomposed: base + nukta comes back as one code point U+09DF")
    ck.check(rec_text(dec, "nfc")["text"] == dec and rec_text(pre, "precomposed")["text"] == pre, "a text already in the asked form is unchanged")
    b = rec_text(pre, "raw")
    ck.check(b["text"] == pre and b["text_form"] == "raw", "raw: exactly what the recognizer produced, nothing changed", str(b))
    ck.check(rec_text("a​  b\n", "nfc")["text"] == "a b" and rec_text("a​  b\n", "raw")["text"] == "a​  b\n",
             "nfc and precomposed drop invisible marks and collapse spaces; raw keeps them")
    joined = "র্‍য"  # ra + hasanta + ZWJ + ya: the joiner changes shaping and must stay
    ck.check(rec_text(joined, "nfc")["text"] == joined, "ZWJ and the hasanta are never touched")
    ck.check(rec_text(pre, "precomposed")["cer"] is None and rec_text(pre, "nfc")["text_form"] == "nfc", "text_form is echoed back")
    line["v"] = (pre, 0.9)
    b = api.post("/recognize", files={"file": ("c.png", png_bytes())}, data={"rec_model": REC, "expected": dec, "text_form": "raw"}).json()
    ck.check(b["cer"] == 0.0, "CER compares normalized texts whatever text_form was asked for (raw output still scores 0.0)", str(b))
    for bad in ("NFC", "nfd", "decomposed", "nfc; drop"):  # an empty value counts as "not sent" (FastAPI) = the default
        ck.check(api.post("/recognize", files={"file": ("c.png", png_bytes())}, data={"rec_model": REC, "text_form": bad}).status_code == 422,
                 f"unknown text_form refused: {bad!r}")

    page_lines = [{"box": box(10, 10, 60, 40), "text": pre + "​", "confidence": 0.9}]
    main.HUB.page_engine = lambda det, rec, device, det_params: FakePage(page_lines)
    page = lambda form=None: api.post("/ocr", files={"file": ("p.png", png_bytes())}, data={
        "det_model": DET, "rec_model": REC, **({} if form is None else {"text_form": form})}).json()
    ck.check(page("nfc")["items"][0]["text"] == dec and page("precomposed")["items"][0]["text"] == pre
             and page("raw")["items"][0]["text"] == pre + "​", "/ocr processes every item's text the same way")
    ck.check(page("nfc")["text_form"] == "nfc" and page()["text_form"] == default_form, "/ocr reports the text form it applied")
    ck.check(api.post("/ocr", files={"file": ("p.png", png_bytes())}, data={"det_model": DET, "rec_model": REC, "text_form": "nfd"}).status_code == 422,
             "/ocr refuses an unknown text_form")
    from source.adapters.api import processing
    ck.check(processing.resolve_form(None, main.MASTER) == default_form and processing.resolve_form("raw", main.MASTER) == "raw",
             "resolve_form: default when none, else the requested form")
    for call in (lambda: processing.resolve_form("nfd", main.MASTER), lambda: processing.process_text("x", "nfd")):
        try:
            call()
            ck.check(False, "processing refuses an unknown form")
        except ValueError:
            ck.check(True, "processing refuses an unknown form")
    print("inference parameters")
    pe = {}
    main.HUB.page_engine = lambda det, rec, device, det_params: (pe.update(params=dict(det_params)) or FakePage(page_lines))
    post = lambda **extra: api.post("/ocr", files={"file": ("p.png", png_bytes())}, data={"det_model": DET, "rec_model": REC, **extra})
    r = post(det_input_height="640", det_input_width="960", rec_input_height="48", rec_input_width="320", rec_batch_size="8")
    ck.check(r.status_code == 200 and pe["params"]["text_det_input_shape"] == (3, 640, 960)
             and pe["params"]["text_rec_input_shape"] == (3, 48, 320) and pe["params"]["text_recognition_batch_size"] == 8,
             "fixed detector size, fixed recognizer size and recognizer batch size reach the engine", str(pe.get("params")))
    ck.check(r.json()["settings"]["text_recognition_batch_size"] == 8 and r.json()["settings"]["rec_score_thresh"] == 0.0,
             "the response echoes the values used")
    post()
    ck.check(not any(k in pe["params"] for k in ("text_det_input_shape", "text_rec_input_shape", "text_recognition_batch_size")),
             "options that were not sent are not passed on (the model's own behaviour stays)")
    for label, extra in (("half a detector size", {"det_input_height": "640"}), ("half a recognizer size", {"rec_input_width": "320"}),
                         ("detector size not a multiple of 32", {"det_input_height": "100", "det_input_width": "100"}),
                         ("detector size too small", {"det_input_height": "8", "det_input_width": "64"}),
                         ("recognizer height too large", {"rec_input_height": "999", "rec_input_width": "320"}),
                         ("batch size 0", {"rec_batch_size": "0"}), ("batch size 500", {"rec_batch_size": "500"})):
        ck.check(post(**extra).status_code == 422, f"refused (422): {label}")
    ck.check([i["text"] for i in post(text_form="raw", drop_empty_lines="true").json()["items"]] == [pre + "​"],
             "drop_empty_lines keeps a line that has text")
    page_lines[:] = [{"box": box(10, 10, 60, 40), "text": "​", "confidence": 0.9}, {"box": box(10, 60, 60, 90), "text": "ok", "confidence": 0.9}]
    ck.check(len(post().json()["items"]) == 2 and [i["text"] for i in post(drop_empty_lines="true").json()["items"]] == ["ok"],
             "drop_empty_lines removes lines that are empty after processing (default: kept)")
    line["v"] = ("abxd", 0.9)
    api.post("/recognize", files={"file": ("c.png", png_bytes())}, data={"rec_model": REC, "rec_input_height": "32", "rec_input_width": "160"})
    ck.check(line_seen["shape"] == (3, 32, 160), "/recognize passes a fixed recognizer size to the engine", str(line_seen))
    api.post("/recognize", files={"file": ("c.png", png_bytes())}, data={"rec_model": REC})
    ck.check(line_seen["shape"] is None, "/recognize without a size passes none")
    ck.check(api.post("/recognize", files={"file": ("c.png", png_bytes())}, data={"rec_model": REC, "rec_input_height": "32"}).status_code == 422,
             "/recognize refuses half a recognizer size")
    main.HUB.page_engine = lambda det, rec, device, det_params: fake  # back to the three-line fake of the /ocr section
    line["v"] = ("abxd", 0.91234)

    print("safety")
    ok = {"file": ("p.png", png_bytes())}
    r = api.post("/ocr", files=ok, data={"det_model": "run:nope", "rec_model": REC})
    ck.check(r.status_code == 404 and "export_model.sh" in r.json()["detail"], "unknown model id -> 404 with a hint", r.text[:100])
    ck.check(api.post("/recognize", files=ok, data={"rec_model": DET}).status_code == 422, "a det model used as rec -> 422")
    ck.check(api.post("/ocr", files=ok, data={"det_model": REC, "rec_model": REC}).status_code == 422, "a rec model used as det -> 422")
    for evil in (r"C:\Windows", "../../secret", str(work / "recrun" / "inference")):
        ck.check(api.post("/recognize", files=ok, data={"rec_model": evil}).status_code == 404, f"a path as model id is refused: {evil}")
    ck.check(api.post("/recognize", files={"file": ("x.png", b"")}, data={"rec_model": REC}).status_code == 400, "empty upload -> 400")
    ck.check(api.post("/recognize", files={"file": ("x.png", b"not an image at all")}, data={"rec_model": REC}).status_code == 415, "non-image upload -> 415")
    ck.check(api.post("/recognize", files={"file": ("x.png", b"\x00" * (main.MAX_UPLOAD_MB * 1024 * 1024 + 1))}, data={"rec_model": REC}).status_code == 413,
             f"upload over {main.MAX_UPLOAD_MB} MB -> 413")
    side = int((main.MAX_PIXELS * 1.1) ** 0.5)
    ck.check(api.post("/recognize", files={"file": ("big.png", png_bytes((side, side), "1", 1))}, data={"rec_model": REC}).status_code == 422,
             f"image over {main.MAX_PIXELS // 1_000_000} megapixels -> 422 (checked before decoding)")
    for dev in ("../../etc", "cuda", "gpu:x", "cpu; rm"):
        ck.check(api.post("/recognize", files=ok, data={"rec_model": REC, "device": dev}).status_code == 422, f"bad device refused: {dev!r}")
    for dev in ("cpu", "gpu", "gpu:0", "gpu:1"):
        ck.check(api.post("/recognize", files=ok, data={"rec_model": REC, "device": dev}).status_code == 200, f"valid device accepted: {dev}")

    crash = FakePage(error=RuntimeError("boom in engine"))
    main.HUB.page_engine = lambda det, rec, device, det_params: crash
    r = api.post("/ocr", files=ok, data={"det_model": DET, "rec_model": REC})
    ck.check(r.status_code == 500 and "boom in engine" in r.json()["detail"] and "Traceback" not in r.text,
             "an engine crash -> 500 with the message and no traceback", r.text[:100])
    ck.check(not crash.seen_path.exists(), "the temp upload is deleted even when the engine crashes")
    gone = FakePage(error=SystemExit("the 'paddleocr' package is not installed"))
    main.HUB.page_engine = lambda det, rec, device, det_params: gone
    ck.check(api.post("/ocr", files=ok, data={"det_model": DET, "rec_model": REC}).status_code == 503, "missing paddleocr package -> 503")
    main.HUB.page_engine = lambda det, rec, device, det_params: FakePage(lines)
    ck.check(api.post("/ocr", files=ok, data={"det_model": DET, "rec_model": REC}).status_code == 200, "the next request works after failures")
    ck.check(main.HUB.lock.acquire(blocking=False) and (main.HUB.lock.release() or True), "the engine lock is free after failures")
    ck.check(temp_upload_files() == before_tmp, "no ocr_api_* temp file is left behind by any request")

    print("custom models (ModelSpec)")
    main.HUB.line_engine = real_line_engine  # the real one: it exports first, and a failed export never reaches Paddle
    engine.SETTINGS = replace(engine.SETTINGS, export_cache_dir=str(work / "cache"))
    ckdir = work / "ck"
    ckdir.mkdir()
    for n in ("m.pdparams", "m.pdopt", "other.pdopt"):
        (ckdir / n).write_bytes(b"x")
    dic = work / "dict.txt"
    dic.write_text("a\nb\n", encoding="utf-8")
    cfg = ckdir / "rendered_config.yml"
    cfg.write_text(yaml.safe_dump({"Global": {"model_name": "PP-OCRv5_mobile_rec", "character_dict_path": str(dic)},
                                   "Architecture": {"model_type": "rec"}}), encoding="utf-8")
    calls = []

    def fake_export(cmd, cwd, env, timeout):
        calls.append(cmd)
        out = Path(next(a.split("=", 1)[1] for a in cmd if a.startswith("Global.save_inference_dir=")))
        out.mkdir(parents=True)
        for n in ("inference.yml", "inference.pdiparams", "inference.json"):
            (out / n).write_text("x")
        return 0, ""

    engine._run_export = fake_export

    def entry_for(spec):
        engine.CUSTOM_MODELS = [spec]
        return engine.discover_models()[f"custom:{spec.name}"]

    full = ModelSpec(name="good", kind="rec", checkpoint_pdparams=str(ckdir / "m.pdparams"), checkpoint_pdopt=str(ckdir / "m.pdopt"),
                     config_path=str(cfg), dict_path=str(dic))
    e = entry_for(full)
    ck.check(e.available and e.problem is None and e.kind == "rec" and e.source == "custom" and e.label == "good"
             and e.model_name == "PP-OCRv5_mobile_rec", "a complete checkpoint spec is available; model name comes from the config", str(e.problem))
    ck.check(not calls and not e.folder.exists(), "listing models does not export anything")
    engine.ensure_exported(e)
    cmd = " ".join(calls[0]) if calls else ""
    ck.check(len(calls) == 1 and f"-c {cfg}" in cmd and f"Global.pretrained_model={ckdir / 'm'}" in cmd and "Global.checkpoints=null" in cmd
             and f"Global.character_dict_path={dic}" in cmd and "Global.use_gpu=false" in cmd,
             "first use exports once with the given config, checkpoint prefix and dictionary (CPU)", cmd[:160])
    ck.check("pdopt" not in cmd, "the .pdopt file is not passed to the export (it is not needed for inference)")
    ck.check((e.folder / "inference.yml").is_file() and not e.folder.with_name(e.folder.name + ".partial").exists(),
             "the export lands in the cache folder and no .partial folder remains")
    engine.ensure_exported(e)
    ck.check(len(calls) == 1, "a second use is a cache hit: no second export")
    ck.check(entry_for(replace(full, checkpoint_pdparams=str(ckdir / "m"))).folder == e.folder, "the checkpoint path works with or without .pdparams")
    dic.write_text("a\nb\nc\n", encoding="utf-8")
    e2 = entry_for(full)
    engine.ensure_exported(e2)
    ck.check(e2.folder != e.folder and len(calls) == 2, "a changed dictionary file gives a new cache folder and a new export")
    e3 = entry_for(ModelSpec(name="dflt", kind="rec", checkpoint_pdparams=str(ckdir / "m.pdparams")))
    engine.ensure_exported(e3)
    ck.check(e3.available and "character_dict_path" not in " ".join(calls[-1]),
             "config and dictionary default to the ones stored with the checkpoint (no override is passed)", str(e3.problem))
    e4 = entry_for(ModelSpec(name="crashed", kind="rec", checkpoint_pdparams=str(ckdir / "m.pdparams")))
    stale = e4.folder.with_name(e4.folder.name + ".partial")
    stale.mkdir(parents=True)
    (stale / "junk").write_text("x")
    engine.ensure_exported(e4)
    ck.check((e4.folder / "inference.yml").is_file() and not stale.exists(), "a .partial folder left by a crashed export is cleared first")
    try:
        engine._remove_inside(work, work / "cache")
        ck.check(False, "the cleanup refuses folders outside the cache")
    except ValueError:
        ck.check(True, "the cleanup refuses folders outside the cache")

    exported = work / "recrun" / "inference"
    ck.check("inference.pdiparams is missing" in (entry_for(ModelSpec(name="nopd", kind="rec", inference_dir=str(exported))).problem or ""),
             "an exported folder without its inference.pdiparams is reported as incomplete")
    (exported / "inference.pdiparams").write_bytes(b"x")  # now the stand-in folder is complete
    n_calls = len(calls)
    e5 = entry_for(ModelSpec(name="exp", kind="rec", inference_dir=str(exported)))
    engine.ensure_exported(e5)
    ck.check(e5.available and e5.export is None and e5.kind == "rec" and len(calls) == n_calls,
             "an exported-folder spec is available and needs no export")

    def problem_of(**kw):
        kw.setdefault("kind", "rec")
        kw.setdefault("name", "bad")
        entry = entry_for(ModelSpec(**kw))
        return (not entry.available) and (entry.problem or "")

    base = dict(checkpoint_pdparams=str(ckdir / "m.pdparams"), config_path=str(cfg), dict_path=str(dic))
    (work / "d#ict.txt").write_text("a\n", encoding="utf-8")
    cases = [
        ("missing .pdparams", dict(base, checkpoint_pdparams=str(ckdir / "nope.pdparams")), "checkpoint not found"),
        ("missing .pdopt", dict(base, checkpoint_pdopt=str(ckdir / "nope.pdopt")), "checkpoint_pdopt not found"),
        ("a .pdopt of another checkpoint", dict(base, checkpoint_pdopt=str(ckdir / "other.pdopt")), "does not belong"),
        ("missing config", dict(base, config_path=str(ckdir / "nope.yml")), "config not found"),
        ("missing dictionary", dict(base, dict_path=str(work / "nope.txt")), "character dictionary not found"),
        ("kind det with a rec config", dict(base, kind="det", dict_path=None), "describes a rec model"),
        ("a dictionary for a det model", dict(base, kind="det"), "only applies to recognition"),
        ("both sources", dict(base, inference_dir=str(exported)), "exactly one"),
        ("no source", dict(), "exactly one"),
        ("a bad name", dict(base, name="bad name!"), "name must be"),
        ("a bad kind", dict(base, kind="cls"), "kind must be"),
        ("dict_path with an exported folder", dict(inference_dir=str(exported), dict_path=str(dic)), "only applies to checkpoint_pdparams"),
        ("an exported folder of the other kind", dict(inference_dir=str(work / "detrun" / "inference")), "holds a det model"),
        ("an exported folder without inference.yml", dict(inference_dir=str(work / "nowhere")), "no readable inference.yml"),
        ("a path with '#' in it", dict(base, dict_path=str(work / "d#ict.txt")), "cannot be passed"),
    ]
    for label, kw, needle in cases:
        msg = problem_of(**kw)
        ck.check(bool(msg) and needle in msg, f"unusable spec is reported with its reason: {label}", msg or "no problem reported")
    (ckdir / "noname.yml").write_text(yaml.safe_dump({"Global": {"character_dict_path": str(dic)}, "Architecture": {"model_type": "rec"}}),
                                      encoding="utf-8")
    ck.check("no model name" in problem_of(**dict(base, config_path=str(ckdir / "noname.yml"))),
             "a config without Global.model_name needs model_name in the spec")
    engine.CUSTOM_MODELS = [ModelSpec(name="same", kind="rec", inference_dir=str(exported)),
                            ModelSpec(name="same", kind="rec", inference_dir=str(exported))]
    ck.check("already uses the name" in (engine.discover_models()["custom:same"].problem or ""), "a duplicate spec name is reported")

    engine.CUSTOM_MODELS = [full, ModelSpec(name="missing", kind="rec", checkpoint_pdparams=str(ckdir / "nope.pdparams"))]
    listed = {m["id"]: m for m in api.get("/models").json()["rec"]}
    ck.check(listed["custom:good"]["available"] and listed["custom:good"]["source"] == "custom"
             and not listed["custom:missing"]["available"] and "checkpoint not found" in listed["custom:missing"]["problem"],
             "/models lists a usable and a broken custom model, the broken one with its reason")
    r = api.post("/recognize", files=ok, data={"rec_model": "custom:missing"})
    ck.check(r.status_code == 422 and "cannot be used" in r.json()["detail"] and "checkpoint not found" in r.json()["detail"],
             "choosing a broken custom model -> 422 with the reason", r.text[:120])

    def failing_export(cmd, cwd, env, timeout):
        out = Path(next(a.split("=", 1)[1] for a in cmd if a.startswith("Global.save_inference_dir=")))
        out.mkdir(parents=True)
        (out / "half").write_text("x")
        return 1, "boom tail of the export log"

    engine._run_export = failing_export
    (ckdir / "m2.pdparams").write_bytes(b"x")
    engine.CUSTOM_MODELS = [ModelSpec(name="fails", kind="rec", checkpoint_pdparams=str(ckdir / "m2.pdparams"),
                                      config_path=str(cfg), dict_path=str(dic))]
    ve = engine.discover_models()["custom:fails"]
    try:
        engine.ensure_exported(ve)
        ck.check(False, "a failing export raises ExportError")
    except engine.ExportError as err:
        ck.check("boom tail of the export log" in str(err) and "exit code 1" in str(err),
                 "a failing export raises ExportError with the tail of its log", str(err)[:90])
    ck.check(not ve.folder.exists() and not ve.folder.with_name(ve.folder.name + ".partial").exists(),
             "a failed export leaves no folder behind")
    r = api.post("/recognize", files=ok, data={"rec_model": "custom:fails"})
    ck.check(r.status_code == 500 and "model export failed" in r.json()["detail"] and "Traceback" not in r.text,
             "a failing export -> 500 'model export failed'", r.text[:110])
    ck.check(main.HUB.lock.acquire(blocking=False) and (main.HUB.lock.release() or True), "the engine lock is free after a failed export")
    font = work / "font.ttf"
    font.write_bytes(b"x")
    engine.SETTINGS = replace(engine.SETTINGS, viz_font=str(font))
    saved_env_font = os.environ.pop("OCR_VIZ_FONT", None)
    ck.check(engine.find_viz_font() == str(font), "EngineSettings.viz_font selects the picture font")
    if saved_env_font is not None:
        os.environ["OCR_VIZ_FONT"] = saved_env_font

    print("client helpers")
    ck.check(client._form(a=None, b=True, c=False, d=0.5, e="x") == {"b": "true", "c": "false", "d": "0.5", "e": "x"},
             "form encoding drops None and writes booleans in lower case")
    ck.check(client._origin("http://127.0.0.1:8000/health") == "http://127.0.0.1:8000" and client._origin("nonsense") == "nonsense",
             "error messages name the API address, not the endpoint")
    fake_resp = SimpleNamespace(json=lambda: {"detail": [{"loc": ["body", "device"], "msg": "bad"}]}, text="")
    ck.check(client._detail(fake_resp) == "device: bad", "validation errors are shown as 'field: message'", client._detail(fake_resp))
    try:
        client.health("http://127.0.0.1:9")
        ck.check(False, "an unreachable API raises ApiError")
    except client.ApiError as e:
        ck.check("cannot reach the API at http://127.0.0.1:9" in str(e), "an unreachable API raises ApiError with the start command", str(e)[:80])
    return ck


def main_cli():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", action="store_true", help="keep the work folder in reports/selftest/")
    args = ap.parse_args()
    work = make_workdir("api")
    saved = (main.HUB.page_engine, main.HUB.line_engine, os.environ.get("OCR_EXTRA_MODEL_ROOTS"))
    saved_engine = (engine.CUSTOM_MODELS, engine.SETTINGS, engine._run_export)
    try:
        ck = run(work)
    finally:
        main.HUB.page_engine, main.HUB.line_engine = saved[0], saved[1]
        engine.CUSTOM_MODELS, engine.SETTINGS, engine._run_export = saved_engine
        if saved[2] is None:
            os.environ.pop("OCR_EXTRA_MODEL_ROOTS", None)
        else:
            os.environ["OCR_EXTRA_MODEL_ROOTS"] = saved[2]
        if not args.keep:
            remove_workdir(work)
    print(f"\n{ck.total - len(ck.failures)} of {ck.total} checks passed")
    for f in ck.failures:
        print("  FAILED:", f)
    return 1 if ck.failures else 0


if __name__ == "__main__":
    sys.exit(main_cli())
