"""
utils.py
========
EcoVision AI - Smart Waste Classification & Recycling Assistant

This module contains reusable, well-documented utility functions for:
    - Loading the trained MobileNetV2 waste classification model
    - Preprocessing images for inference (resize, normalize)
    - Running predictions and extracting top-K results
    - Formatting confidence scores for display

Design principles followed:
    - Single Responsibility: each function does exactly one thing
    - Type hints for clarity and IDE support
    - Docstrings (Google style) for every public function
    - Defensive programming with explicit exception handling
    - No duplicated logic between the notebook and the Streamlit app
      (both should import from this module)

Author: EcoVision AI Team
"""

from __future__ import annotations

import os
import logging
from typing import List, Tuple, Dict, Optional

import numpy as np
from PIL import Image

try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "TensorFlow is required for utils.py. Install it via "
        "'pip install -r requirements.txt'."
    ) from exc


# ------------------------------------------------------------------
# Module-level configuration
# ------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Fixed order must match the class order used during training
# (alphabetical, matching TrashNet's standard folder structure)
CLASS_NAMES: List[str] = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

IMAGE_SIZE: Tuple[int, int] = (224, 224)  # Required input size for MobileNetV2
DEFAULT_MODEL_PATH: str = os.path.join("model", "waste_classifier.keras")


# ------------------------------------------------------------------
# Model loading
# ------------------------------------------------------------------

def load_waste_classifier(model_path: str = DEFAULT_MODEL_PATH) -> tf.keras.Model:
    """Load the trained waste classification model from disk.

    Args:
        model_path: Path to the saved .keras model file.

    Returns:
        A loaded tf.keras.Model ready for inference.

    Raises:
        FileNotFoundError: If the model file does not exist at the given path.
        RuntimeError: If the model fails to load for any other reason.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found at '{model_path}'. "
            "Please train the model using the Jupyter notebook first "
            "(notebooks/EcoVision_AI.ipynb)."
        )

    try:
        model = load_model(model_path)
        logger.info("Model loaded successfully from %s", model_path)
        return model
    except Exception as exc:  # noqa: BLE001 - we deliberately want to catch all load errors
        raise RuntimeError(f"Failed to load model from '{model_path}': {exc}") from exc


# ------------------------------------------------------------------
# Image preprocessing
# ------------------------------------------------------------------

def preprocess_image(
    image: Image.Image,
    target_size: Tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    """Preprocess a PIL image for model inference.

    Steps performed:
        1. Convert to RGB (handles grayscale / RGBA / CMYK uploads safely).
        2. Resize to the target size expected by MobileNetV2 (224x224).
        3. Convert to a NumPy array and normalize pixel values to [0, 1].
        4. Add a batch dimension so the array has shape (1, H, W, 3).

    Args:
        image: A PIL Image object (as returned by Streamlit's file_uploader
            after being opened with PIL, or loaded from disk).
        target_size: The (height, width) the model expects.

    Returns:
        A NumPy array of shape (1, target_h, target_w, 3) and dtype float32,
        ready to be passed to `model.predict()`.

    Raises:
        ValueError: If the input image is None or cannot be processed.
    """
    if image is None:
        raise ValueError("No image provided for preprocessing.")

    try:
        rgb_image = image.convert("RGB")
        resized_image = rgb_image.resize(target_size)
        image_array = np.asarray(resized_image, dtype=np.float32) / 255.0
        batched_array = np.expand_dims(image_array, axis=0)
        return batched_array
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Failed to preprocess image: {exc}") from exc


# ------------------------------------------------------------------
# Prediction
# ------------------------------------------------------------------

def predict_waste_category(
    model: tf.keras.Model,
    image: Image.Image,
    class_names: Optional[List[str]] = None,
    top_k: int = 3,
) -> Dict[str, object]:
    """Predict the waste category of an uploaded image.

    Args:
        model: A loaded tf.keras.Model (see `load_waste_classifier`).
        image: A PIL Image to classify.
        class_names: Ordered list of class labels matching the model's
            output layer. Defaults to `CLASS_NAMES`.
        top_k: Number of top predictions to return (default 3).

    Returns:
        A dictionary with keys:
            - "predicted_class": str, the single best predicted label
            - "confidence": float, confidence of the top prediction (0-100)
            - "top_k": List[Tuple[str, float]], top-k (label, confidence%) pairs
            - "raw_probabilities": np.ndarray of all class probabilities

    Raises:
        ValueError: If prediction fails due to bad input or shape mismatch.
    """
    if class_names is None:
        class_names = CLASS_NAMES

    try:
        processed = preprocess_image(image)
        probabilities = model.predict(processed, verbose=0)[0]

        # Pair each class with its probability, then sort descending
        paired = list(zip(class_names, probabilities))
        paired.sort(key=lambda pair: pair[1], reverse=True)

        top_predictions = [(label, float(prob) * 100.0) for label, prob in paired[:top_k]]
        best_label, best_prob = top_predictions[0]

        return {
            "predicted_class": best_label,
            "confidence": best_prob,
            "top_k": top_predictions,
            "raw_probabilities": probabilities,
        }
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Prediction failed: {exc}") from exc


# ------------------------------------------------------------------
# Formatting helpers
# ------------------------------------------------------------------

def format_confidence(confidence: float) -> str:
    """Format a confidence score for clean UI display.

    Args:
        confidence: Confidence value as a percentage (0-100).

    Returns:
        A human-readable string, e.g. "92.4%".
    """
    return f"{confidence:.1f}%"


def get_model_summary_info(model: tf.keras.Model) -> Dict[str, object]:
    """Extract high-level metadata about the model for display in the app.

    Args:
        model: A loaded tf.keras.Model.

    Returns:
        A dictionary containing the model name, TensorFlow version,
        input shape, and number of output classes.
    """
    try:
        input_shape = model.input_shape
        output_shape = model.output_shape
        num_classes = output_shape[-1] if output_shape else len(CLASS_NAMES)

        return {
            "model_name": getattr(model, "name", "waste_classifier"),
            "tensorflow_version": tf.__version__,
            "base_architecture": "MobileNetV2 (Transfer Learning)",
            "input_shape": input_shape,
            "num_classes": num_classes,
            "class_names": CLASS_NAMES,
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not fully extract model summary info: %s", exc)
        return {
            "model_name": "waste_classifier",
            "tensorflow_version": tf.__version__,
            "base_architecture": "MobileNetV2 (Transfer Learning)",
            "input_shape": (None, *IMAGE_SIZE, 3),
            "num_classes": len(CLASS_NAMES),
            "class_names": CLASS_NAMES,
        }
