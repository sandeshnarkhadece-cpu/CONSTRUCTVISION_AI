# Image-Based Concrete Crack Detection and Analytical Load Verification for Building Inspection

A streamlined, single-command **Streamlit** web application for preliminary building inspection. It combines image-based concrete crack detection, analytical structural load verification against hand calculations / STAAD.Pro, and dated inspection logging—built as a 3-person civil engineering capstone project (target completion: **March 12, 2027**).

## Project Scope (3 Core Tabs)

1. **Crack Detection:** Upload a concrete photograph to detect surface cracks with bounding boxes and confidence scores using a lightweight trained model (YOLO / Roboflow), evaluated with measured Precision, Recall, mAP, and real-world campus photos.
2. **Load Verification:** Enter basic structural frame or beam parameters and loads to compute preliminary screening values, compared directly against verified hand calculations / STAAD.Pro benchmarks (% error reported).
3. **Inspection Log:** Record each inspected photo, detected defect status, load verification result, and timestamp into a downloadable CSV report for human engineering review.

## Repository Structure

```text
CONSTRUCTVISION_AI/
├── .streamlit/          # Streamlit theme and UI configuration
├── assets/              # Logos and static media
├── data/                # Sample images, campus test photos, and exported CSV logs
├── docs/                # Project report draft and documentation
├── models/              # Trained crack-detection model weights (.pt)
├── modules/             # Load verification and crack-detection helper logic
├── pages/               # Streamlit app tabs
├── utils/               # Shared helper functions
├── main.py              # Single application entry point
├── requirements.txt     # Python dependencies
└── README.md