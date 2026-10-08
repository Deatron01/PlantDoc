"""Plant-leaf disease classifier - Streamlit demo app.

Upload a photo or use the camera -> top-3 predictions with confidence, a short disease/care note
and a low-confidence warning. Runs the exported TFLite (or ONNX) model via src/infer.py.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.infer import Classifier, load_image  # noqa: E402

APP_DIR = Path(__file__).resolve().parent
EXAMPLES_DIR = APP_DIR / "examples"

TEXT = {
    "hu": {
        "title": "🌿 Levélbetegség-felismerő",
        "subtitle": "Tölts fel egy fotót egy növény leveléről, vagy készíts képet a kamerával. A modell 14 növényfaj "
                    "38 állapotát (egészséges / beteg) ismeri.",
        "upload": "📁 Feltöltés", "camera": "📷 Kamera", "examples": "🖼️ Példaképek",
        "upload_label": "Válassz egy levélfotót (JPG / PNG / HEIC)", "camera_label": "Fotózd le a levelet",
        "example_label": "Válassz egy példaképet", "no_examples": "Nincsenek példaképek az app/examples mappában.",
        "input": "Bemeneti kép", "model_input": "Amit a modell lát", "result": "Eredmény", "top3": "Top-3 becslés",
        "healthy": "Egészségesnek tűnik", "diseased": "Betegség gyanúja", "about": "A betegségről", "care": "Teendők",
        "low_conf": "⚠️ **Bizonytalan becslés.** A modell nem elég magabiztos ({conf:.0%}, különbség a második "
                    "tipphez: {margin:.0%}). Készíts új képet: egyetlen levél, közelről, egyenletes fényben, "
                    "lehetőleg semleges háttér előtt – és kezeld fenntartással az eredményt.",
        "disclaimer": "Oktatási célú demó. A modell laborkörülmények között készült fotókon (PlantVillage) tanult, "
                      "terepi fotókon pontatlanabb lehet. Nem helyettesíti a növényvédelmi szakember véleményét.",
        "settings": "Beállítások", "language": "Nyelv", "threshold": "Bizonytalansági küszöb (top-1 valószínűség)",
        "model": "Modell", "latency": "Következtetési idő", "wait": "Válassz vagy készíts egy képet a kezdéshez.",
        "classes": "Ismert osztályok", "runtime": "futtató", "input_size": "bemenet", "n_classes": "osztály", "not_leaf": "Tipp: a modell mindig a 38 osztály egyikét adja vissza – "
                                                    "nem levelet ábrázoló képre is. Ilyenkor a figyelmeztetés segít.",
    },
    "en": {
        "title": "🌿 Leaf disease classifier",
        "subtitle": "Upload a photo of a plant leaf or take one with the camera. The model knows 38 conditions "
                    "(healthy / diseased) of 14 plant species.",
        "upload": "📁 Upload", "camera": "📷 Camera", "examples": "🖼️ Examples",
        "upload_label": "Choose a leaf photo (JPG / PNG / HEIC)", "camera_label": "Take a photo of the leaf",
        "example_label": "Pick an example image", "no_examples": "No example images in app/examples.",
        "input": "Input image", "model_input": "What the model sees", "result": "Result", "top3": "Top-3 predictions",
        "healthy": "Looks healthy", "diseased": "Disease suspected", "about": "About the disease", "care": "What to do",
        "low_conf": "⚠️ **Low confidence.** The model is not sure ({conf:.0%}, margin to the second guess: "
                    "{margin:.0%}). Retake the photo: one leaf, close up, even light, plain background if possible "
                    "- and treat the result with caution.",
        "disclaimer": "Educational demo. The model was trained on lab-style photos (PlantVillage) and is less accurate "
                      "on field photos. It does not replace advice from a plant-protection professional.",
        "settings": "Settings", "language": "Language", "threshold": "Low-confidence threshold (top-1 probability)",
        "model": "Model", "latency": "Inference time", "wait": "Choose or take a picture to start.",
        "classes": "Known classes", "runtime": "runtime", "input_size": "input", "n_classes": "classes", "not_leaf": "Note: the model always answers with one of the 38 classes - even "
                                                "for images that are not leaves. The warning helps in that case.",
    },
}


@st.cache_resource(show_spinner=False)
def get_classifier() -> Classifier:
    return Classifier()


@st.cache_data(show_spinner=False)
def get_info() -> dict:
    return json.loads((APP_DIR / "disease_info.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def get_model_card() -> dict:
    path = ROOT / "models" / f"model_card{os.environ.get('PLANTDOC_SUFFIX', '')}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main() -> None:
    st.set_page_config(page_title="PlantDoc - leaf disease classifier", page_icon="🌿", layout="wide")
    card = get_model_card()
    with st.sidebar:
        lang = "hu" if st.radio("Nyelv / Language", ["Magyar", "English"], horizontal=True) == "Magyar" else "en"
        t = TEXT[lang]
        st.header(t["settings"])
        threshold = st.slider(t["threshold"], 0.30, 0.95, float(card.get("low_confidence_threshold", 0.60)), 0.05)
        margin_thr = float(card.get("low_margin_threshold", 0.15))
    try:
        clf = get_classifier()
    except FileNotFoundError as exc:
        st.error(f"{exc}")
        st.stop()
    info = get_info()
    with st.sidebar:
        st.header(t["model"])
        arch = {"mobilenetv2": "MobileNetV2", "mobilenetv3s": "MobileNetV3-Small", "cnn": "Custom CNN"}.get(card.get("architecture"), "?")
        st.markdown(f"- **{arch}** ({clf.model_path.name}, {clf.model_path.stat().st_size / 1e6:.1f} MB)\n"
                    f"- {t['runtime']}: `{clf.backend}`\n- {t['input_size']}: {clf.img_size}×{clf.img_size} RGB\n"
                    f"- {len(clf.class_names)} {t['n_classes']}")
        with st.expander(t["classes"]):
            st.write(" · ".join(info[c][lang]["name"] for c in clf.class_names))
        st.caption(t["not_leaf"])

    st.title(t["title"])
    st.write(t["subtitle"])
    tab_upload, tab_camera, tab_examples = st.tabs([t["upload"], t["camera"], t["examples"]])
    source = None
    with tab_upload:
        up = st.file_uploader(t["upload_label"], type=["jpg", "jpeg", "png", "webp", "bmp", "heic"])
        if up is not None:
            source = up
    with tab_camera:
        if st.toggle(t["camera"], value=False, key="camera_on"):
            cam = st.camera_input(t["camera_label"])
            if cam is not None:
                source = cam
    with tab_examples:
        examples = sorted(p for p in EXAMPLES_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if examples:
            choice = st.selectbox(t["example_label"], ["-"] + [p.name for p in examples])
            if choice != "-" and source is None:
                source = EXAMPLES_DIR / choice
        else:
            st.info(t["no_examples"])

    if source is None:
        st.info(t["wait"])
        st.caption(t["disclaimer"])
        return

    image = Image.open(source)
    x = load_image(image, clf.img_size)
    t0 = time.perf_counter()
    probs = clf.predict_array(x[None])[0]
    latency_ms = (time.perf_counter() - t0) * 1000
    order = probs.argsort()[::-1][:3]
    top = [(clf.class_names[i], float(probs[i])) for i in order]
    best, conf = top[0]
    margin = conf - top[1][1]

    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.subheader(t["input"])
        st.image(image, use_container_width=True)
        st.caption(f"{t['model_input']}: {clf.img_size}×{clf.img_size} px · {t['latency']}: {latency_ms:.0f} ms")
    with right:
        st.subheader(t["result"])
        entry = info[best][lang]
        healthy = best.endswith("___healthy")
        (st.success if healthy else st.error)(f"**{entry['name']}** · {conf:.1%}  \n{t['healthy'] if healthy else t['diseased']}")
        if conf < threshold or margin < margin_thr:
            st.warning(t["low_conf"].format(conf=conf, margin=margin))
        st.markdown(f"**{t['top3']}**")
        for label, p in top:
            st.progress(min(1.0, p), text=f"{info[label][lang]['name']} — {p:.1%}")
        st.markdown(f"**{t['about']}**  \n{entry['info']}")
        st.markdown(f"**{t['care']}**  \n{entry['care']}")
    st.caption(t["disclaimer"])


if __name__ == "__main__":
    main()
