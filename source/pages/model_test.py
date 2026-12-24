"""Streamlit page for testing the OCR models by hand: upload a page or a cropped line, see what the models read.

Needs the model API running (it holds the models; this page never imports Paddle):
    .venv\\Scripts\\python.exe -m source.adapters.api.main
    .venv\\Scripts\\python.exe -m streamlit run source/pages/model_test.py        (from the project root)

API address: the sidebar field, preset from the OCR_API_URL environment variable.
Do NOT upload pages from the locked test split (split_final.json, "test" rows): they must never be run through a model.
"""
import json
import os
import sys
from pathlib import Path

import streamlit as st

# `streamlit run source/pages/model_test.py` puts only this folder on sys.path; the project root is two levels up.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from source.adapters.api import client  # noqa: E402  (needs the path line above)

IMAGE_TYPES = ["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"]

st.set_page_config(page_title="OCR model test", page_icon=None, layout="wide")


@st.cache_data(ttl=10, show_spinner=False)
def api_state(url):
    """Health and model list, or the error text. Never raises, so a down API does not crash the page."""
    try:
        return {"ok": True, "health": client.health(url), "models": client.list_models(url)}
    except client.ApiError as e:
        return {"ok": False, "error": str(e)}


def model_picker(label, models, key):
    """Selectbox over the API's model ids; returns the chosen id or None when nothing is available."""
    models = [m for m in models if m.get("available", True)]
    if not models:
        st.warning(f"No {label.lower()} model is usable. Export one (export_model.sh) or declare it in "
                   "source/adapters/api/engine.py (CUSTOM_MODELS), then restart the API.")
        return None
    ids = [m["id"] for m in models]
    names = {m["id"]: f'{m["id"]}  ({m["model_name"]})' for m in models}
    return st.selectbox(label, ids, format_func=names.get, key=key)


def show_error(e):
    st.error(str(e))


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Models")
    api_url = st.text_input("API address", os.environ.get("OCR_API_URL", client.DEFAULT_API_URL)).strip()
    if st.button("Refresh model list"):
        api_state.clear()
    state = api_state(api_url)

    if not state["ok"]:
        st.error(state["error"])
        st.stop()
    info = state["health"]
    if not info["paddleocr_installed"]:
        st.error("The API runs without the paddleocr package: inference will fail.")
    det_model = model_picker("Detection model", state["models"]["det"], "det_model")
    rec_model = model_picker("Recognition model", state["models"]["rec"], "rec_model")
    broken = [m for kind in ("det", "rec") for m in state["models"][kind] if not m.get("available", True)]
    if broken:
        with st.expander(f"Models that cannot be used ({len(broken)})"):
            for m in broken:
                st.markdown(f"**{m['id']}** ({m['kind']})")
                st.caption(m["problem"])
    devices = ["gpu:0", "cpu"]
    device = st.selectbox("Device", devices, index=devices.index(info["default_device"])
                          if info["default_device"] in devices else 0,
                          help="cpu is slower but leaves the GPU free for training")
    # Every value below is sent to the API with the request; "use the default" = send nothing. Detector and recognizer
    # fields only reach the page tab where noted. Changing a fixed input size or the batch size loads a fresh engine.
    with st.expander("Detection parameters (full page)", expanded=True):
        det_override = st.checkbox("Override detector settings", help="Off = the same settings validation uses in cfg_train.yml")
        det_opts = {}
        if det_override:
            det_opts["limit_side_len"] = st.number_input("Limit side length (px)", 32, 4096, 736, 32,
                                                         help="The page is resized so its side is this long (see Limit type)")
            det_opts["limit_type"] = st.selectbox("Limit type", ["min", "max"],
                                                  help="min: shortest side is at least that long; max: longest side is at most")
            det_opts["det_thresh"] = st.slider("Pixel threshold", 0.0, 1.0, 0.3, 0.05,
                                               help="Probability map cut-off: pixels above it count as text")
            det_opts["det_box_thresh"] = st.slider("Box score threshold", 0.0, 1.0, 0.6, 0.05,
                                                   help="Boxes whose mean score is below this are dropped")
            det_opts["unclip_ratio"] = st.slider("Box expansion (unclip) ratio", 0.1, 5.0, 1.5, 0.1,
                                                 help="How much each detected box is grown; larger boxes cover more of the line")
        if st.checkbox("Fixed detector input size", help="Resize EVERY page to exactly this size (distorts the aspect "
                       "ratio). Off = the size follows Limit side length."):
            det_opts["det_input_height"] = st.number_input("Detector input height (px)", 32, 4096, 736, 32)
            det_opts["det_input_width"] = st.number_input("Detector input width (px)", 32, 4096, 736, 32)

    with st.expander("Recognition parameters", expanded=True):
        rec_score_thresh = st.slider("Drop lines below this recognition score", 0.0, 1.0, 0.0, 0.05,
                                     help="0 keeps every detected line (full page only)")
        rec_opts = {}
        if st.checkbox("Fixed recognizer input size", help="Resize EVERY line crop to exactly this size, whatever its "
                       "length. Off = height 48 and a width that follows the line (the training setting)."):
            rec_opts["rec_input_height"] = st.number_input("Recognizer input height (px)", 16, 160, 48, 8)
            rec_opts["rec_input_width"] = st.number_input("Recognizer input width (px)", 16, 2048, 320, 16)
        page_rec_opts = dict(rec_opts)
        if st.checkbox("Set recognizer batch size", help="Line crops recognized per batch (full page only). Changes "
                       "speed and memory use, not the text."):
            page_rec_opts["rec_batch_size"] = st.number_input("Recognizer batch size", 1, 64, 6, 1)

    with st.expander("Text processing", expanded=True):
        default_form = info.get("default_text_form")  # absent when the API is an older version
        forms = ["project default", "nfc", "precomposed", "raw"]
        form_choice = st.selectbox(
            "Text form", forms, help="How the recognized Bengali text is encoded. nfc: ড় ঢ় য় = base letter + nukta (U+09BC), "
            "what the model is trained on. precomposed: single code points U+09DC U+09DD U+09DF. raw: exactly what the "
            "recognizer produced, nothing changed. 'project default' = labels.nukta_form in cfg_train.yml"
            + (f" (now: {default_form})." if default_form else "."))
        text_form = None if form_choice == forms[0] else form_choice
        drop_empty = st.checkbox("Drop lines that are empty after processing", help="Full page only")

    st.divider()
    st.caption("Do not use pages from the locked test split here: those must never be run through a model.")
    if not info["viz_font"]:
        st.caption("No Bengali font found for the picture: boxes and numbers only. Set OCR_VIZ_FONT on the API.")

st.title("OCR model test")
tab_page, tab_line = st.tabs(["Full page (detect + recognize)", "Single line (recognize only)"])

# ---------------------------------------------------------------- full page
with tab_page:
    page_file = st.file_uploader("Page image", type=IMAGE_TYPES, key="page_upload")
    run_page = st.button("Run OCR", type="primary", disabled=not (page_file and det_model and rec_model), key="run_page")
    if run_page:
        data = page_file.getvalue()
        with st.spinner("Running. The first call after starting the API, or after a checkpoint or dictionary changed, "
                        "loads (and for a checkpoint exports) the models: up to about a minute."):
            try:
                result = client.ocr_page(api_url, data, page_file.name, det_model, rec_model, device=device,
                                         rec_score_thresh=rec_score_thresh, text_form=text_form,
                                         drop_empty_lines=drop_empty, **page_rec_opts, **det_opts)
                st.session_state["page"] = {"name": page_file.name, "bytes": data, "result": result}
            except client.ApiError as e:
                st.session_state.pop("page", None)
                show_error(e)

    saved = st.session_state.get("page")
    if saved:
        result, items = saved["result"], saved["result"]["items"]
        scores = [i["confidence"] for i in items if i["confidence"] is not None]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Lines found", len(items))
        c2.metric("Mean score", f"{sum(scores) / len(scores):.3f}" if scores else "n/a")
        c3.metric("Time", f'{result["timing_ms"]:.0f} ms')
        c4.metric("Image", f'{result["image_width"]} x {result["image_height"]}')
        col_in, col_out, col_text = st.columns(3)
        col_in.subheader("Input image")
        col_in.image(saved["bytes"], width="stretch")
        col_out.subheader("Output image")
        if result["picture_png"]:
            col_out.image(result["picture_png"], width="stretch",
                          caption="Detected lines, numbered in reading order. The text is in the next column.")
        col_text.subheader("Output text")
        if items:
            numbered = col_text.toggle("Line numbers", value=True, key="numbered",
                                       help="The numbers match the numbers on the output image")
            lines = [f"{n}  {i['text']}" if numbered else i["text"] for n, i in enumerate(items)]
            col_text.text_area("Recognized text", "\n".join(lines), height=min(700, max(220, 34 * len(items))),
                               label_visibility="collapsed")
            with st.expander("Per line: score and box"):
                st.dataframe([{"#": n, "text": i["text"], "score": i["confidence"], "bbox": i["bbox"]}
                              for n, i in enumerate(items)], width="stretch", hide_index=True)
        else:
            col_text.info("No text lines were found. Try lowering the pixel/box thresholds under "
                          "'Override detector settings', or check that the image really contains text.")
        record = {k: v for k, v in result.items() if k != "picture_png"}
        st.download_button("Download result (JSON)", json.dumps(record, ensure_ascii=False, indent=2),
                           file_name=f'{Path(saved["name"]).stem}.json', mime="application/json")

# ---------------------------------------------------------------- single line
with tab_line:
    st.caption("A tightly cropped image of ONE text line, like the recognizer's training crops. "
               "Type what it should say to get the character (CER) and word (WER) error rates.")
    line_file = st.file_uploader("Line image", type=IMAGE_TYPES, key="line_upload")
    expected = st.text_input("Expected text (optional)", key="expected_text")
    run_line = st.button("Recognize", type="primary", disabled=not (line_file and rec_model), key="run_line")
    if run_line:
        data = line_file.getvalue()
        with st.spinner("Running (the first call can take up to about a minute, see the Full page tab)..."):
            try:
                result = client.recognize_line(api_url, data, line_file.name, rec_model, device=device,
                                               expected=expected, text_form=text_form, **rec_opts)
                st.session_state["line"] = {"bytes": data, "result": result}
            except client.ApiError as e:
                st.session_state.pop("line", None)
                show_error(e)

    saved = st.session_state.get("line")
    if saved:
        result = saved["result"]
        left, right = st.columns([1, 2])
        left.image(saved["bytes"], width="stretch")
        right.text_area("Recognized text", result["text"], height=90, disabled=True)
        m1, m2, m3, m4 = right.columns(4)
        m1.metric("Score", "n/a" if result["confidence"] is None else f'{result["confidence"]:.3f}')
        m2.metric("Time", f'{result["timing_ms"]:.0f} ms')
        m3.metric("CER", "n/a" if result["cer"] is None else f'{result["cer"]:.1%}')
        m4.metric("WER", "n/a" if result["wer"] is None else f'{result["wer"]:.1%}')
        if result["expected"] is not None:
            right.caption("Both texts go through the project's label normalization before they are compared.")
