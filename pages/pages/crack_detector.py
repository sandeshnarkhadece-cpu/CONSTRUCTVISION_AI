import streamlit as st
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Crack Detector | ConstructVision AI", layout="wide")

st.title("Concrete Crack Detection (YOLOv8)")
st.caption(
    "Preliminary AI-assisted triage using the custom baseline model "
    "(Epoch 25 · mAP@50: 80.83% · Recall: 73.63%). Not a certified structural diagnosis."
)

MODEL_PATH = Path("models/best.pt")

@st.cache_resource
def load_model(path: str):
    return YOLO(path)

if not MODEL_PATH.exists():
    st.error(f"Model file not found at `{MODEL_PATH}`. Place `best.pt` inside the `models/` folder.")
    st.stop()

model = load_model(str(MODEL_PATH))

conf_threshold = st.sidebar.slider(
    "Confidence threshold",
    min_value=0.10,
    max_value=0.95,
    value=0.25,
    step=0.05,
    help="Lower this value to catch more subtle cracks (higher recall); raise it to reduce false alarms.",
)

uploaded_file = st.file_uploader(
    "Upload a concrete surface image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    results = model.predict(image, conf=conf_threshold)
    result = results[0]

    # result.plot() returns a BGR numpy array; convert to RGB for Streamlit
    annotated_rgb = result.plot()[:, :, ::-1]
    num_detections = len(result.boxes)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)
    with col2:
        st.subheader(f"Detected Cracks ({num_detections})")
        st.image(annotated_rgb, use_container_width=True)

    if num_detections > 0:
        st.subheader("Detection Details")
        rows = []
        for idx, box in enumerate(result.boxes, start=1):
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = model.names.get(cls_id, f"class_{cls_id}")
            rows.append({"#": idx, "Class": label, "Confidence": f"{conf * 100:.1f}%"})
        st.dataframe(rows, use_container_width=True)
    else:
        st.info("No cracks detected above the current confidence threshold. Try lowering the slider on the left.")