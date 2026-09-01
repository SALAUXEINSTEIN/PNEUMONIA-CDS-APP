"""
app.py

Clinical Decision Support (CDS) application for pneumonia detection from
chest X-rays, implementing the three-tier architecture described in
Section 3.7.1 of the dissertation:

```
1. Deep Learning Backend  -> load_model() + preprocessing.py
2. Grad-CAM Explanation   -> gradcam.py
3. Streamlit Front-End    -> everything in this file
```

Run locally with:
streamlit run app.py

Deploy on Streamlit Community Cloud by pushing this folder to a GitHub repo
and pointing Streamlit Cloud at app.py (see README.md for full steps).
"""

import os

import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow import keras

from preprocessing import load_image_from_bytes, prepare_for_model
from gradcam import make_gradcam_heatmap, overlay_gradcam

# ---------------------------------------------------------------------------

# Configuration

# ---------------------------------------------------------------------------

# Point this at your trained model.

#

# Supports either:

# - a .h5 file:

# "model/mobilenetv2_pneumonia.h5"

#

# - a TensorFlow SavedModel directory:

# "model/mobilenetv2_pneumonia_savedmodel"

APP_DIR = os.path.dirname(**file**)

MODEL_PATH = os.environ.get(
"PNEUMONIA_MODEL_PATH",
os.path.join(
APP_DIR,
"model",
"mobilenetv2_phase2_best.h5",
),
)

DECISION_THRESHOLD = 0.5

# ---------------------------------------------------------------------------

# Streamlit page configuration

# ---------------------------------------------------------------------------

st.set_page_config(
page_title="Pneumonia CDS — Chest X-Ray Analysis",
page_icon="🫁",
layout="wide",
)

# ---------------------------------------------------------------------------

# 1. Deep Learning Backend

# ---------------------------------------------------------------------------

# Load the trained model once and cache it across Streamlit reruns.

@st.cache_resource(show_spinner="Loading model...")
def load_model(model_path: str) -> keras.Model:

```
if not os.path.exists(model_path):
    raise FileNotFoundError(
        f"Model not found at '{model_path}'. "
        f"Set the PNEUMONIA_MODEL_PATH environment variable, "
        f"or place your trained model at that path."
    )

model = keras.models.load_model(
    model_path,
    compile=False,
)

return model
```

def run_inference(
model: keras.Model,
model_input: np.ndarray,
):
"""
Run model inference and return:
label,
pneumonia probability,
predicted-class confidence.
"""

```
prob_pneumonia = float(
    model.predict(
        model_input,
        verbose=0,
    )[0, 0]
)

label = (
    "PNEUMONIA"
    if prob_pneumonia >= DECISION_THRESHOLD
    else "NORMAL"
)

confidence = (
    prob_pneumonia
    if label == "PNEUMONIA"
    else (1 - prob_pneumonia)
)

return label, prob_pneumonia, confidence
```

# ---------------------------------------------------------------------------

# Sidebar — Model information, disclaimer and limitations

# ---------------------------------------------------------------------------

with st.sidebar:

```
st.header("About this tool")

st.markdown(
    """
```

This application is a **research prototype** built as part of a dissertation
project investigating deep-learning-based clinical decision support for
pneumonia screening from chest X-rays.

**Model:** MobileNetV2 (transfer learning), fine-tuned on the Kermany et al.
(2018) Labeled Chest X-Ray Images dataset (Mendeley Data V2).

**Explainability:** predictions are accompanied by a Grad-CAM heatmap
highlighting the image regions that most influenced the model's decision.
"""
)

```
st.divider()

st.subheader("⚠️ Clinical Disclaimer")

st.warning(
    "This tool is **not a certified medical device** and must **not be "
    "used as the sole basis for any diagnostic or treatment decision. "
    "It is intended for research and educational demonstration only. "
    "All outputs should be reviewed by a qualified radiologist or "
    "clinician, and any clinical decision must incorporate full patient "
    "history, symptoms, and other diagnostic modalities."
)

st.divider()

st.subheader("Known limitations")

st.markdown(
    """
```

* Trained on a **pediatric** cohort from a single institution (Guangzhou
  Women and Children's Medical Center) — performance may not generalise to
  adult populations or other imaging equipment/protocols.

* Binary classification only (Normal vs. Pneumonia); does not distinguish
  bacterial vs. viral pneumonia or detect other pathologies.

* Class imbalance in the training data (more pneumonia than normal images)
  may bias the model toward over-predicting pneumonia.

* Image quality, positioning, and artefacts not represented in the training
  set may reduce reliability.
  """
  )

# ---------------------------------------------------------------------------

# Main panel

# ---------------------------------------------------------------------------

st.title(
"🫁 Pneumonia Detection — Chest X-Ray Clinical Decision Support"
)

st.caption(
"Upload a chest X-ray image to receive a model prediction and a "
"Grad-CAM explanation of which regions drove that prediction."
)

# ---------------------------------------------------------------------------

# Load model

# ---------------------------------------------------------------------------

try:

```
model = load_model(MODEL_PATH)
```

except FileNotFoundError as e:

```
st.error(str(e))
st.stop()
```

# ---------------------------------------------------------------------------

# Image upload

# ---------------------------------------------------------------------------

uploaded_file = st.file_uploader(
"Upload a chest X-ray image (JPG or PNG)",
type=["jpg", "jpeg", "png"],
accept_multiple_files=False,
)

# ---------------------------------------------------------------------------

# Prediction and Grad-CAM

# ---------------------------------------------------------------------------

if uploaded_file is not None:

```
# Load uploaded image
image = load_image_from_bytes(uploaded_file)

# Prepare image for model
display_array, model_input = prepare_for_model(image)

# Run inference and Grad-CAM
with st.spinner(
    "Running inference and generating explanation..."
):

    label, prob_pneumonia, confidence = run_inference(
        model,
        model_input,
    )

    heatmap, _ = make_gradcam_heatmap(
        model_input,
        model,
    )

    overlay = overlay_gradcam(
        display_array,
        heatmap,
    )

# -----------------------------------------------------------------------
# Display original image and Grad-CAM
# -----------------------------------------------------------------------

col1, col2 = st.columns(2)

with col1:

    st.subheader("Original Image")

    st.image(
        display_array,
        use_container_width=True,
    )

with col2:

    st.subheader("Grad-CAM Explanation")

    st.image(
        overlay,
        use_container_width=True,
    )

    st.caption(
        "Warmer colours (red/yellow) indicate regions that most "
        "influenced the prediction."
    )

# -----------------------------------------------------------------------
# Prediction result
# -----------------------------------------------------------------------

st.divider()

st.subheader("Prediction")

pred_col1, pred_col2 = st.columns([1, 2])

with pred_col1:

    if label == "PNEUMONIA":

        st.error(f"**{label}**")

    else:

        st.success(f"**{label}**")

with pred_col2:

    st.metric(
        "P(Pneumonia)",
        f"{prob_pneumonia:.1%}",
    )

    st.progress(prob_pneumonia)

    st.caption(
        f"Model confidence in the predicted class: "
        f"{confidence:.1%} "
        f"(decision threshold = {DECISION_THRESHOLD:.2f})"
    )

# -----------------------------------------------------------------------
# Clinical reminder
# -----------------------------------------------------------------------

st.info(
    "🔎 Remember: this prediction is a decision-support aid, not a "
    "diagnosis. Please correlate with clinical findings and refer to "
    "a qualified clinician."
)
```

else:

```
st.info(
    "👆 Upload a chest X-ray image to get started."
)
```

# ---------------------------------------------------------------------------

# Training information

# ---------------------------------------------------------------------------

st.divider()

with st.expander("ℹ️ How this model was trained"):

```
st.markdown(
    """
```

This model was trained using a two-phase transfer-learning strategy on
MobileNetV2 pre-trained on ImageNet:

1. **Phase 1 — Feature extraction:** the MobileNetV2 base was frozen and
   only a new classification head (Global Average Pooling → Dropout(0.3) →
   Dense(1, sigmoid)) was trained for 10 epochs (Adam, lr = 0.001).

2. **Phase 2 — Fine-tuning:** the last 30 layers of the base model were
   unfrozen and fine-tuned jointly with the head for up to 20 epochs
   (Adam, lr = 0.0001), with early stopping and learning-rate reduction on
   plateau.

Training used class-weighted binary cross-entropy loss to address the
class imbalance between Normal and Pneumonia cases, plus data augmentation
(rotation, zoom, shift, shear, brightness, horizontal flip) applied only to
the training set.
"""
)

````

### Before you push it

There are **three things I want you to check** in your GitHub repository:

```text
pneumonia-cds-app/
│
├── app.py
├── preprocessing.py
├── gradcam.py
├── requirements.txt
│
└── model/
    └── mobilenetv2_phase2_best.h5
````

The important part is that this path:

```python
os.path.join(
    APP_DIR,
    "model",
    "mobilenetv2_phase2_best.h5",
)
```

must correspond to the actual location of your model in GitHub.

Also make sure your `requirements.txt` contains compatible packages. From the logs you showed earlier, Streamlit is currently installing **TensorFlow 2.21.0, Python 3.11, NumPy 2.1.3 and Streamlit 1.62.0**, so after fixing `app.py`, the next thing I'd check is your `requirements.txt` and `gradcam.py`.

**Do not clear the Streamlit cache yet.** First push this corrected `app.py`. If the next deployment produces an error, send me the complete new traceback and we can fix the next issue.
