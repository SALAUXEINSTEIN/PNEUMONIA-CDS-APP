"""
gradcam.py

Grad-CAM (Selvaraju et al., 2017) explanation module, as described in
Section 3.6.1 of the dissertation. This is the same algorithm used in the
training notebook, packaged here as a standalone module so the Streamlit
front-end (Section 3.7.1) can call it on every inference request to produce
a real-time heatmap overlay alongside the classification prediction.

Steps:
    1. Locate the model's final convolutional layer (default: MobileNetV2's
       "Conv_1", producing a 7x7x1280 activation map).
    2. Forward pass, recording that layer's activations.
    3. Take the gradient of the predicted class score w.r.t. those activations.
    4. Global-average-pool the gradients -> per-channel importance weights.
    5. Weighted sum of the feature maps -> a single 7x7 localisation map.
    6. ReLU, then bilinear-upsample to the original image size.
    7. Colour-map (JET) and alpha-blend onto the original image.
"""

import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras

DEFAULT_CONV_LAYER_NAME = "Conv_1"


def _find_conv_layer(model: keras.Model, conv_layer_name: str = DEFAULT_CONV_LAYER_NAME):
    """
    Locate `conv_layer_name` even if it lives inside a nested submodel
    (e.g. the MobileNetV2 base model nested inside the outer classification
    model, as produced by the training notebook's `build_model()`).

    Returns:
        conv_layer: the Keras layer object whose `.output` tensor we need.
    """
    # First, check top-level layers.
    try:
        return model.get_layer(conv_layer_name)
    except ValueError:
        pass

    # Otherwise search nested submodels (functional sub-models count as layers).
    for layer in model.layers:
        if hasattr(layer, "layers"):  # it's itself a Model/submodel
            try:
                return layer.get_layer(conv_layer_name)
            except ValueError:
                continue

    raise ValueError(
        f"Could not find a layer named '{conv_layer_name}' anywhere in the model "
        f"(checked top-level layers and one level of nested submodels)."
    )


def make_gradcam_heatmap(model_input: np.ndarray, model: keras.Model,
                          conv_layer_name: str = DEFAULT_CONV_LAYER_NAME):
    """
    Args:
        model_input: preprocessed batch of shape (1, 224, 224, 3), as produced
                     by preprocessing.prepare_for_model().
        model:       the loaded trained Keras model (sigmoid output, 1 unit).
        conv_layer_name: name of the target conv layer for Grad-CAM.

    Returns:
        heatmap: (7, 7) float32 array in [0, 1].
        prob:    float, the model's raw sigmoid output (P(pneumonia)).
    """
    conv_layer = _find_conv_layer(model, conv_layer_name)

    try:
        grad_model = keras.Model(inputs=model.inputs, outputs=[conv_layer.output, model.output])
    except ValueError:
        # The target conv layer is inside a nested submodel (e.g. MobileNetV2 base).
        # Use the outer graph tensor for the nested submodel's final output, which
        # is connected to the top-level model inputs.
        parent_model = None
        outer_parent_output = None
        for layer in model.layers:
            if hasattr(layer, "layers") and conv_layer in layer.layers:
                parent_model = layer
                outer_parent_output = layer._inbound_nodes[0].output_tensors[0]
                break
        if parent_model is None or outer_parent_output is None:
            raise ValueError(
                "Could not build a Grad-CAM model. The target convolutional layer "
                "is not connected to the loaded model's inputs."
            )
        grad_model = keras.Model(inputs=model.inputs, outputs=[outer_parent_output, model.output])

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(model_input)
        class_channel = predictions[:, 0]  # single sigmoid unit -> P(pneumonia)

    grads = tape.gradient(class_channel, conv_outputs)          # (1, 7, 7, C)
    if grads is None:
        raise ValueError(
            "Could not compute gradients for Grad-CAM. Ensure the target conv layer "
            "is connected to the model inputs and the model output."
        )
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))         # (C,)

    conv_outputs = conv_outputs[0]                               # (7, 7, C)
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]       # (7, 7, 1)
    heatmap = tf.squeeze(heatmap)                                # (7, 7)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)

    prob = float(predictions.numpy()[0, 0])
    return heatmap.numpy(), prob


def overlay_gradcam(original_rgb_uint8: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """
    Blend the Grad-CAM heatmap onto the original (display-resolution) image.

    Args:
        original_rgb_uint8: HxWx3 uint8 RGB image (not preprocessed/normalised).
        heatmap:            small (e.g. 7x7) float array in [0, 1] from make_gradcam_heatmap.
        alpha:              blend strength of the heatmap overlay.

    Returns:
        HxWx3 uint8 RGB image with the heatmap overlaid.
    """
    h, w = original_rgb_uint8.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = np.uint8(original_rgb_uint8 * (1 - alpha) + heatmap_color * alpha)
    return overlay
