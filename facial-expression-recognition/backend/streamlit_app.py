import os

import streamlit as st

from utils.preprocess import preprocess_for_model
from utils.predict import load_model_once, predict_emotion


def _default_model_path() -> str:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_dir, "model", "fer_model.h5")


def _default_label_map_path() -> str:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_dir, "model", "label_map.json")


@st.cache_resource(show_spinner=False)
def _load_resources(model_path: str, label_map_path: str):
    return load_model_once(model_path, label_map_path)


def main() -> None:
    st.set_page_config(page_title="Facial Expression Recognition", layout="centered")
    st.title("Facial Expression Recognition (CNN)")

    model_path = os.environ.get("MODEL_PATH", _default_model_path())
    label_map_path = os.environ.get("LABEL_MAP_PATH", _default_label_map_path())

    with st.sidebar:
        st.subheader("Model files")
        st.code(f"MODEL_PATH={model_path}\nLABEL_MAP_PATH={label_map_path}")

    if not os.path.isfile(label_map_path):
        st.error(
            f"Missing label map file at `{label_map_path}`. "
            "Make sure `backend/model/label_map.json` is committed to the repo."
        )
        st.stop()

    if not os.path.isfile(model_path):
        st.error(
            f"Missing model file at `{model_path}`.\n\n"
            "Streamlit Cloud can only load files that are in the repo (or downloaded at runtime). "
            "Commit your trained `fer_model.h5` into `facial-expression-recognition/backend/model/` "
            "or modify the app to download it from a public URL."
        )
        st.stop()

    try:
        _load_resources(model_path, label_map_path)
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        st.stop()

    st.write("Upload an image (or take a photo). The app will detect the largest face and classify emotion.")

    col1, col2 = st.columns(2)
    with col1:
        uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])
    with col2:
        camera = st.camera_input("Camera")

    image_bytes = None
    if camera is not None:
        image_bytes = camera.getvalue()
    elif uploaded is not None:
        image_bytes = uploaded.getvalue()

    if not image_bytes:
        st.info("Provide an image to run prediction.")
        return

    tensor, ok, face_box = preprocess_for_model(image_bytes)
    if not ok or tensor is None:
        st.warning("No face detected. Try another image with a clearer face.")
        return

    try:
        emotion, confidence, all_probs, ordered_names = predict_emotion(
            tensor, model_path, label_map_path
        )
    except Exception as e:
        st.error(f"Inference failed: {e}")
        return

    st.subheader("Prediction")
    st.metric("Emotion", emotion, delta=None)
    st.caption(f"Confidence: {confidence:.3f}")

    st.subheader("Probabilities")
    chart_data = {name: all_probs.get(name, 0.0) for name in ordered_names}
    st.bar_chart(chart_data)

    if face_box is not None:
        x, y, w, h = face_box
        st.caption(f"Detected face box (x={x}, y={y}, w={w}, h={h})")


if __name__ == "__main__":
    main()

