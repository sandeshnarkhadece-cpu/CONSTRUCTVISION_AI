import streamlit as st
import pandas as pd
from datetime import datetime
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

st.set_page_config(
    page_title="Concrete Crack Detection & Load Verification",
    layout="wide",
)

@st.cache_resource
def load_model(path: str):
    return YOLO(path)

st.title("Image-Based Concrete Crack Detection and Analytical Load Verification")
st.caption("Preliminary Building Inspection Prototype — Academic Capstone Project")

tab1, tab2, tab3 = st.tabs([
    "1. Crack Detection",
    "2. Load Verification",
    "3. Inspection Log",
])

# --- TAB 1: CRACK DETECTION ---
with tab1:
    # Top control bar in one compact row
    ctrl_col1, ctrl_col2 = st.columns([2, 1])
    with ctrl_col1:
        uploaded_file = st.file_uploader(
            "Upload a concrete wall, beam, or column photo",
            type=["jpg", "jpeg", "png"],
        )
    with ctrl_col2:
        conf_threshold = st.slider(
            "Confidence threshold",
            min_value=0.10,
            max_value=0.95,
            value=0.40,
            step=0.05,
            help="Higher values filter out weak false positives.",
        )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        model_path = Path("models/best.pt")

        if model_path.exists():
            model = load_model(str(model_path))
            results = model.predict(image, conf=conf_threshold, imgsz=640)
            result = results[0]
            annotated_rgb = result.plot()[:, :, ::-1]
            num_detections = len(result.boxes)

            # Fixed compact width so both images fit in one desktop view
            img_width = 480
            col1, col2 = st.columns(2)
            with col1:
                st.image(image, caption="Uploaded Photo", width=img_width)
            with col2:
                st.image(
                    annotated_rgb,
                    caption=f"Detected Cracks: {num_detections}",
                    width=img_width,
                )

            if num_detections > 0:
                rows = []
                for idx, box in enumerate(result.boxes, start=1):
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    label = model.names.get(cls_id, f"class_{cls_id}")
                    rows.append({"#": idx, "Class": label, "Confidence": f"{conf * 100:.1f}%"})
                st.dataframe(rows, use_container_width=True, height=140)
            else:
                st.info("No cracks detected above the current confidence threshold. Try lowering the slider.")
        else:
            st.error("Model file not found at models/best.pt")
    else:
        st.write("Upload an image above to run crack detection.")
# --- TAB 2: LOAD VERIFICATION ---
with tab2:
    st.subheader("Preliminary Analytical Load Verification (Simply Supported Beam)")
    col1, col2 = st.columns(2)
    with col1:
        span_m = st.number_input("Span Length L (m)", min_value=0.5, value=4.0, step=0.5)
        udl_knm = st.number_input("Uniformly Distributed Load w (kN/m)", min_value=0.1, value=10.0, step=1.0)
    with col2:
        # Basic textbook formulas for a simply supported beam with UDL
        max_moment = (udl_knm * (span_m ** 2)) / 8.0
        max_shear = (udl_knm * span_m) / 2.0
        st.metric("Max Bending Moment (wL²/8)", f"{max_moment:.2f} kN·m")
        st.metric("Max Shear Force (wL/2)", f"{max_shear:.2f} kN")
    st.caption("Student 2: Replace or expand with your verified RCC frame formulas and STAAD.Pro % error comparison table.")

# --- TAB 3: INSPECTION LOG ---
with tab3:
    st.subheader("Inspection Log & CSV Export")
    if "log" not in st.session_state:
        st.session_state.log = pd.DataFrame(
            columns=["Timestamp", "Element", "Crack Status", "Max Moment (kN·m)", "Notes"]
        )

    with st.form("add_log_form"):
        element = st.text_input("Structural Element", placeholder="e.g., Beam B1 - Ground Floor")
        crack_status = st.selectbox("Crack Status", ["No Crack", "Crack Detected", "Needs Review"])
        notes = st.text_input("Inspector Notes", placeholder="e.g., Hairline crack near mid-span")
        submitted = st.form_submit_button("Add to Log")
        if submitted and element:
            new_row = {
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "Element": element,
                "Crack Status": crack_status,
                "Max Moment (kN·m)": round((udl_knm * (span_m ** 2)) / 8.0, 2),
                "Notes": notes,
            }
            st.session_state.log = pd.concat(
                [st.session_state.log, pd.DataFrame([new_row])], ignore_index=True
            )
            st.success("Entry added.")

    st.dataframe(st.session_state.log, use_container_width=True)
    csv_data = st.session_state.log.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Inspection Log (CSV)",
        data=csv_data,
        file_name="inspection_log.csv",
        mime="text/csv",
    )