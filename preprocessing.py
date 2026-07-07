"""
preprocessing.py

Shared image pre-processing pipeline for the Pneumonia Clinical Decision
Support (CDS) application.

This module deliberately mirrors, line-for-line, the pre-processing pipeline
used during model training (Chapter 3, Section 3.4.2): resize to 224x224,
force RGB, and apply MobileNetV2's ImageNet mean/std normalisation via
`preprocess_input`. Any drift between training-time and inference-time
pre-processing silently degrades model accuracy, so this function is the
single source of truth used by both the training notebook and this app.
"""

import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

IMG_SIZE = (224, 224)


def load_image_from_bytes(file_bytes: bytes) -> Image.Image:
    """Load an uploaded file's raw bytes into a PIL Image, forcing RGB
    (this also handles single-channel/grayscale CXR files by replicating
    the channel, exactly as color_mode='rgb' did in ImageDataGenerator)."""
    image = Image.open(file_bytes).convert("RGB")
    return image


def prepare_for_model(image: Image.Image):
    """
    Resize + normalise a PIL image for MobileNetV2 inference.

    Returns:
        display_array: uint8 HxWx3 array (224x224), for showing to the user
                        and for overlaying the Grad-CAM heatmap on.
        model_input:   float32 (1, 224, 224, 3) batch, preprocessed and
                        ready to feed into model.predict(...).
    """
    resized = image.resize(IMG_SIZE, resample=Image.BILINEAR)
    display_array = np.array(resized).astype("uint8")

    batch = np.expand_dims(display_array.astype("float32"), axis=0)
    model_input = preprocess_input(batch)

    return display_array, model_input
