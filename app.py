"""
app.py
======
EcoVision AI - Smart Waste Classification & Recycling Assistant

A modern, multi-page Streamlit web application that:
    - Lets users upload a waste image (single, batch, or via camera)
    - Classifies it using a MobileNetV2 transfer-learning model
    - Displays confidence scores and top-3 predictions with interactive charts
    - Provides a full smart recycling recommendation
    - Generates a downloadable PDF report (single or combined batch report)
    - Tracks a session prediction history with an analytics dashboard
    - Shows model information for transparency

Run with:
    streamlit run app.py

Author: EcoVision AI Team
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from utils import (
    load_waste_classifier,
    predict_waste_category,
    format_confidence,
    get_model_summary_info,
    CLASS_NAMES,
    IMAGE_SIZE,
)
from recommendations import get_recommendation, generate_pdf_report


# ------------------------------------------------------------------
# Page Configuration
# ------------------------------------------------------------------

st.set_page_config(
    page_title="EcoVision AI | Waste Classifier",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Confidence threshold below which we warn the user the image may be unclear
LOW_CONFIDENCE_THRESHOLD = 60.0


# ------------------------------------------------------------------
# Custom CSS for a clean, modern look
# ------------------------------------------------------------------
# NOTE: Every custom "card" below sets an EXPLICIT text color instead of
# relying on Streamlit's inherited theme color. Previously these cards had
# a fixed light background but no explicit `color`, so under Streamlit's
# dark theme the inherited (near-white) text became nearly invisible on
# the light card background — a contrast/accessibility bug. All cards now
# force readable, theme-independent colors.

CUSTOM_CSS = """
<style>
    .main-header {
        font-size: 2.6rem;
        font-weight: 700;
        color: #1B5E20;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        text-align: center;
        color: #4E7B4E;
        font-size: 1.1rem;
        margin-bottom: 1.5rem;
    }
    .info-card {
        background-color: #F1F8E9;
        color: #1B2E1B;
        border-left: 6px solid #4CAF50;
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
    }
    .info-card b, .info-card strong {
        color: #1B5E20;
    }
    .metric-card {
        background-color: #FFFFFF;
        color: #1A1A1A;
        border: 1px solid #E0E0E0;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 2px 6px rgba(0,0,0,0.05);
    }
    .metric-card b {
        color: #1A1A1A;
    }
    .recyclable-yes {
        color: #2E7D32;
        font-weight: 700;
    }
    .recyclable-no {
        color: #C62828;
        font-weight: 700;
    }
    .low-confidence-badge {
        background-color: #FFF3E0;
        color: #E65100;
        border: 1px solid #FFB74D;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        text-align: center;
        margin-bottom: 0.8rem;
    }
    .history-chip {
        background-color: #E8F5E9;
        color: #1B5E20;
        border-radius: 8px;
        padding: 0.4rem 0.8rem;
        margin-bottom: 0.4rem;
        font-size: 0.9rem;
    }
    .footer-note {
        text-align: center;
        color: #9E9E9E;
        font-size: 0.85rem;
        margin-top: 2rem;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------
# Session State Initialization
# ------------------------------------------------------------------

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None
if "uploaded_image" not in st.session_state:
    st.session_state.uploaded_image = None
if "history" not in st.session_state:
    # Each entry: {timestamp, predicted_class, confidence, top_k, image}
    st.session_state.history = []


def _add_to_history(image: Image.Image, result: dict) -> None:
    """Append a prediction to the session history for the dashboard/log."""
    st.session_state.history.append(
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "predicted_class": result["predicted_class"],
            "confidence": result["confidence"],
            "top_k": result["top_k"],
            "image": image,
        }
    )


# ------------------------------------------------------------------
# Cached Model Loading
# ------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading EcoVision AI model...")
def get_model():
    """Load and cache the trained waste classification model.

    Using st.cache_resource ensures the (potentially large) TensorFlow
    model is loaded only once per session, not on every rerun.
    """
    model_path = os.path.join("model", "waste_classifier.keras")
    return load_waste_classifier(model_path)


# ------------------------------------------------------------------
# Sidebar Navigation
# ------------------------------------------------------------------

st.sidebar.markdown("## 🌍 EcoVision AI")
st.sidebar.markdown("Smart Waste Classification & Recycling Assistant")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    [
        "🏠 Home",
        "📤 Upload & Predict",
        "📊 Prediction History",
        "ℹ️ Model Information",
    ],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    **Categories detected:**
    - 📦 Cardboard
    - 🍾 Glass
    - 🥫 Metal
    - 📄 Paper
    - 🧴 Plastic
    - 🗑️ Trash
    """
)
st.sidebar.markdown("---")
if st.session_state.history:
    st.sidebar.markdown(f"**Session predictions:** {len(st.session_state.history)}")
    if st.sidebar.button("🗑️ Clear History"):
        st.session_state.history = []
        st.rerun()
st.sidebar.markdown("---")
st.sidebar.caption("Built with TensorFlow, MobileNetV2 & Streamlit")


# ------------------------------------------------------------------
# HOME PAGE
# ------------------------------------------------------------------

def render_home_page() -> None:
    """Render the Home page with project overview and how it works."""
    st.markdown('<div class="main-header">🌍 EcoVision AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Smart Waste Classification & Recycling Assistant</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            '<div class="metric-card"><h3>♻️</h3><b>6 Waste Categories</b><br>'
            "Cardboard, Glass, Metal, Paper, Plastic, Trash</div>",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            '<div class="metric-card"><h3>🧠</h3><b>MobileNetV2</b><br>'
            "Transfer Learning on TrashNet Dataset</div>",
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            '<div class="metric-card"><h3>📷</h3><b>Multi-Input</b><br>'
            "Upload, batch, or live camera capture</div>",
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            '<div class="metric-card"><h3>📄</h3><b>PDF Reports</b><br>'
            "Single or combined batch reports</div>",
            unsafe_allow_html=True,
        )

    st.markdown("### 📖 Project Overview")
    st.markdown(
        """
        <div class="info-card">
        Improper waste segregation is one of the biggest obstacles to effective recycling.
        <b>EcoVision AI</b> uses deep learning to automatically identify waste categories from
        a photo and acts as an intelligent sustainability assistant — recommending the correct
        disposal bin, preparation steps, recycling process, and environmental impact for
        every prediction.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 🛠️ Technology Stack")
    tech_cols = st.columns(4)
    stack_items = [
        ("TensorFlow / Keras", "Deep learning framework"),
        ("MobileNetV2", "Pretrained CNN backbone"),
        ("Streamlit", "Interactive web application"),
        ("ReportLab", "PDF report generation"),
    ]
    for col, (name, desc) in zip(tech_cols, stack_items):
        with col:
            st.markdown(f"**{name}**")
            st.caption(desc)

    st.markdown("### 🔍 How the AI Works")
    st.markdown(
        """
        1. **Upload, snap, or batch-import** photos of waste items.
        2. Each image is **resized and normalized** to 224×224 pixels.
        3. A **MobileNetV2-based neural network**, fine-tuned on the TrashNet dataset,
           extracts visual features and predicts the waste category.
        4. The app displays the **predicted class, confidence score, and top-3 alternatives**
           with an interactive chart, and flags **low-confidence predictions** for review.
        5. A **smart recycling assistant** provides disposal guidance, recycling process
           details, and environmental impact notes.
        6. Every prediction is logged to your **session history**, viewable on the
           **Prediction History** dashboard with aggregate charts.
        7. You can **download a PDF report** — for one image or a whole batch.
        """
    )

    st.info("👉 Head to **Upload & Predict** in the sidebar to try it out!")


# ------------------------------------------------------------------
# SHARED PREDICTION HELPERS
# ------------------------------------------------------------------

def render_prediction_bar_chart(top_k_predictions) -> None:
    """Render an interactive horizontal bar chart of top-k prediction confidences."""
    df = pd.DataFrame(top_k_predictions, columns=["Category", "Confidence (%)"])
    df = df.sort_values("Confidence (%)", ascending=True)
    fig = px.bar(
        df,
        x="Confidence (%)",
        y="Category",
        orientation="h",
        color="Confidence (%)",
        color_continuous_scale=["#A5D6A7", "#2E7D32"],
        text="Confidence (%)",
        range_x=[0, 100],
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(
        showlegend=False,
        coloraxis_showscale=False,
        margin=dict(l=10, r=10, t=10, b=10),
        height=260,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#1A1A1A"),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_recycling_guide(predicted_class: str) -> None:
    """Render the full smart recycling recommendation for a predicted class."""
    try:
        rec = get_recommendation(predicted_class)
    except KeyError as exc:
        st.error(str(exc))
        return

    st.markdown(f"## ♻️ Smart Recycling Guide: {rec['display_name']}")

    col1, col2, col3 = st.columns(3)
    with col1:
        recyclable_class = "recyclable-yes" if rec["recyclable"] else "recyclable-no"
        recyclable_text = "Yes ✅" if rec["recyclable"] else "No ❌"
        st.markdown(
            f'<div class="metric-card">Recyclable<br>'
            f'<span class="{recyclable_class}">{recyclable_text}</span></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="metric-card">Recommended Bin<br><b>{rec["bin"]}</b></div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f'<div class="metric-card">Decomposition Time<br><b>{rec["decomposition_time"]}</b></div>',
            unsafe_allow_html=True,
        )

    st.markdown("#### 🧽 Preparation Before Disposal")
    for step in rec["preparation"]:
        st.markdown(f"- {step}")

    st.markdown("#### ⚙️ Recycling Process")
    st.write(rec["recycling_process"])

    st.markdown("#### 🏭 Products That Can Be Made After Recycling")
    for product in rec["recycled_products"]:
        st.markdown(f"- {product}")

    st.markdown("#### 🌎 Environmental Impact")
    st.warning(rec["environmental_impact"])

    st.markdown("#### 💡 Sustainability Tips")
    for tip in rec["sustainability_tips"]:
        st.markdown(f"- {tip}")


def run_prediction(image: Image.Image) -> Optional[dict]:
    """Run the model on a single image, returning the result dict or None on failure."""
    try:
        model = get_model()
        result = predict_waste_category(model, image, CLASS_NAMES, top_k=3)
        return result
    except FileNotFoundError:
        st.error(
            "⚠️ Trained model not found at `model/waste_classifier.keras`. "
            "Please train the model first using the Jupyter notebook "
            "(`notebooks/EcoVision_AI.ipynb`)."
        )
        return None
    except Exception as exc:  # noqa: BLE001
        st.error(f"Prediction failed: {exc}")
        return None


def render_single_result(image: Image.Image, result: dict, key_prefix: str = "single") -> None:
    """Render the prediction summary block (confidence, chart, low-confidence flag)."""
    if result["confidence"] < LOW_CONFIDENCE_THRESHOLD:
        st.markdown(
            '<div class="low-confidence-badge">⚠️ Low confidence — try a clearer, '
            "well-lit photo of a single item for a more reliable result.</div>",
            unsafe_allow_html=True,
        )

    st.markdown("### 🎯 Prediction Result")
    st.markdown(f"**Predicted Category:** `{result['predicted_class'].capitalize()}`")
    st.markdown(f"**Confidence:** {format_confidence(result['confidence'])}")
    st.progress(min(int(result["confidence"]), 100))

    st.markdown("#### Top 3 Predictions")
    for label, conf in result["top_k"]:
        st.markdown(f"- **{label.capitalize()}**: {format_confidence(conf)}")

    render_prediction_bar_chart(result["top_k"])


# ------------------------------------------------------------------
# UPLOAD & PREDICT PAGE
# ------------------------------------------------------------------

def render_upload_page() -> None:
    """Render the Upload & Predict page — single image, camera, or batch mode."""
    st.markdown('<div class="main-header">📤 Upload & Predict</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Upload, snap, or batch-classify waste images instantly</div>',
        unsafe_allow_html=True,
    )

    input_mode = st.radio(
        "Choose input method",
        ["🖼️ Single Image", "📷 Camera Capture", "🗂️ Batch Upload"],
        horizontal=True,
    )

    # ---------------- Single image ----------------
    if input_mode == "🖼️ Single Image":
        uploaded_file = st.file_uploader(
            "Upload a JPG, PNG, or JPEG image of a waste item",
            type=["jpg", "jpeg", "png"],
        )
        if uploaded_file is not None:
            try:
                image = Image.open(uploaded_file)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not open the uploaded image: {exc}")
                return

            st.session_state.uploaded_image = image
            col_img, col_pred = st.columns([1, 1.3])

            with col_img:
                st.image(image, caption="Uploaded Image", use_container_width=True)

            with col_pred:
                with st.spinner("Analyzing image with EcoVision AI..."):
                    result = run_prediction(image)
                if result is None:
                    return
                st.session_state.prediction_result = result
                _add_to_history(image, result)
                render_single_result(image, result)

            st.markdown("---")
            render_recycling_guide(result["predicted_class"])

            st.markdown("---")
            st.markdown("### 📄 Download Report")
            if st.button("Generate PDF Report", type="primary"):
                with st.spinner("Generating PDF report..."):
                    try:
                        pdf_path = generate_pdf_report(
                            image=image,
                            predicted_class=result["predicted_class"],
                            confidence=result["confidence"],
                        )
                        with open(pdf_path, "rb") as pdf_file:
                            st.download_button(
                                label="⬇️ Download PDF Report",
                                data=pdf_file,
                                file_name=os.path.basename(pdf_path),
                                mime="application/pdf",
                            )
                        st.success(f"Report generated: {pdf_path}")
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Failed to generate PDF report: {exc}")
        else:
            st.info("👆 Upload an image above to get started.")

    # ---------------- Camera capture ----------------
    elif input_mode == "📷 Camera Capture":
        camera_file = st.camera_input("Take a photo of a waste item")
        if camera_file is not None:
            try:
                image = Image.open(camera_file)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not open the captured image: {exc}")
                return

            with st.spinner("Analyzing image with EcoVision AI..."):
                result = run_prediction(image)
            if result is None:
                return
            st.session_state.prediction_result = result
            st.session_state.uploaded_image = image
            _add_to_history(image, result)

            render_single_result(image, result)
            st.markdown("---")
            render_recycling_guide(result["predicted_class"])
        else:
            st.info("👆 Use your camera above to capture a waste item.")

    # ---------------- Batch upload ----------------
    else:
        uploaded_files = st.file_uploader(
            "Upload multiple waste images to classify at once",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            batch_results = []
            st.markdown(f"### 🗂️ Batch Results ({len(uploaded_files)} images)")
            cols = st.columns(3)

            for idx, uploaded_file in enumerate(uploaded_files):
                try:
                    image = Image.open(uploaded_file)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Could not open '{uploaded_file.name}': {exc}")
                    continue

                with st.spinner(f"Classifying {uploaded_file.name}..."):
                    result = run_prediction(image)
                if result is None:
                    continue

                _add_to_history(image, result)
                batch_results.append((uploaded_file.name, image, result))

                with cols[idx % 3]:
                    st.image(image, use_container_width=True)
                    conf_flag = " ⚠️" if result["confidence"] < LOW_CONFIDENCE_THRESHOLD else ""
                    st.markdown(
                        f"**{result['predicted_class'].capitalize()}**{conf_flag}  \n"
                        f"{format_confidence(result['confidence'])} confidence"
                    )

            if batch_results:
                st.markdown("---")
                st.markdown("### 📊 Batch Summary")
                summary_df = pd.DataFrame(
                    [
                        {
                            "File": name,
                            "Predicted Category": res["predicted_class"].capitalize(),
                            "Confidence (%)": round(res["confidence"], 1),
                        }
                        for name, _, res in batch_results
                    ]
                )
                st.dataframe(summary_df, use_container_width=True, hide_index=True)

                category_counts = summary_df["Predicted Category"].value_counts().reset_index()
                category_counts.columns = ["Category", "Count"]
                fig = px.pie(
                    category_counts,
                    names="Category",
                    values="Count",
                    title="Batch Category Distribution",
                    color_discrete_sequence=px.colors.sequential.Greens_r,
                )
                fig.update_layout(font=dict(color="#1A1A1A"))
                st.plotly_chart(fig, use_container_width=True)

                if st.button("📄 Generate Combined PDF Report", type="primary"):
                    with st.spinner("Generating combined PDF report for the batch..."):
                        generated_paths = []
                        errors = []
                        for name, image, res in batch_results:
                            try:
                                path = generate_pdf_report(
                                    image=image,
                                    predicted_class=res["predicted_class"],
                                    confidence=res["confidence"],
                                )
                                generated_paths.append(path)
                            except Exception as exc:  # noqa: BLE001
                                errors.append(f"{name}: {exc}")

                        if generated_paths:
                            st.success(
                                f"Generated {len(generated_paths)} PDF report(s) in the "
                                "`reports/` folder:"
                            )
                            for path in generated_paths:
                                with open(path, "rb") as pdf_file:
                                    st.download_button(
                                        label=f"⬇️ Download {os.path.basename(path)}",
                                        data=pdf_file,
                                        file_name=os.path.basename(path),
                                        mime="application/pdf",
                                        key=f"dl_{os.path.basename(path)}",
                                    )
                        if errors:
                            st.error("Some reports failed to generate:\n" + "\n".join(errors))
        else:
            st.info("👆 Upload two or more images above to classify them as a batch.")


# ------------------------------------------------------------------
# PREDICTION HISTORY / ANALYTICS DASHBOARD PAGE
# ------------------------------------------------------------------

def render_history_page() -> None:
    """Render a session-level analytics dashboard over all past predictions."""
    st.markdown('<div class="main-header">📊 Prediction History</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Track and analyze everything classified this session</div>',
        unsafe_allow_html=True,
    )

    history = st.session_state.history
    if not history:
        st.info("No predictions yet this session. Head to **Upload & Predict** to classify an image.")
        return

    hist_df = pd.DataFrame(
        [
            {
                "Timestamp": h["timestamp"],
                "Category": h["predicted_class"].capitalize(),
                "Confidence (%)": round(h["confidence"], 1),
            }
            for h in history
        ]
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f'<div class="metric-card">Total Predictions<br><b>{len(hist_df)}</b></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="metric-card">Average Confidence<br>'
            f'<b>{hist_df["Confidence (%)"].mean():.1f}%</b></div>',
            unsafe_allow_html=True,
        )
    with col3:
        most_common = hist_df["Category"].mode().iloc[0]
        st.markdown(
            f'<div class="metric-card">Most Common Category<br><b>{most_common}</b></div>',
            unsafe_allow_html=True,
        )

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.markdown("#### Category Distribution")
        dist = hist_df["Category"].value_counts().reset_index()
        dist.columns = ["Category", "Count"]
        fig_pie = px.pie(
            dist,
            names="Category",
            values="Count",
            color_discrete_sequence=px.colors.sequential.Greens_r,
        )
        fig_pie.update_layout(font=dict(color="#1A1A1A"))
        st.plotly_chart(fig_pie, use_container_width=True)

    with chart_col2:
        st.markdown("#### Confidence Over Time")
        fig_line = go.Figure()
        fig_line.add_trace(
            go.Scatter(
                x=list(range(1, len(hist_df) + 1)),
                y=hist_df["Confidence (%)"],
                mode="lines+markers",
                line=dict(color="#2E7D32"),
                marker=dict(color="#4CAF50"),
            )
        )
        fig_line.update_layout(
            xaxis_title="Prediction #",
            yaxis_title="Confidence (%)",
            yaxis_range=[0, 100],
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#1A1A1A"),
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_line, use_container_width=True)

    st.markdown("#### 📋 Full Log")
    st.dataframe(hist_df.iloc[::-1], use_container_width=True, hide_index=True)

    csv_data = hist_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download History as CSV",
        data=csv_data,
        file_name=f"ecovision_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )


# ------------------------------------------------------------------
# MODEL INFORMATION PAGE
# ------------------------------------------------------------------

def render_model_info_page() -> None:
    """Render the Model Information page with architecture & metrics."""
    st.markdown('<div class="main-header">ℹ️ Model Information</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Transparency into the AI powering EcoVision</div>',
        unsafe_allow_html=True,
    )

    try:
        model = get_model()
        info = get_model_summary_info(model)
    except FileNotFoundError:
        st.error(
            "⚠️ Trained model not found at `model/waste_classifier.keras`. "
            "Please train the model first using the Jupyter notebook."
        )
        return
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load model information: {exc}")
        return

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 🧠 Architecture")
        st.markdown(f"- **Model Name:** `{info['model_name']}`")
        st.markdown(f"- **Base Architecture:** {info['base_architecture']}")
        st.markdown(f"- **TensorFlow Version:** {info['tensorflow_version']}")
        st.markdown(f"- **Input Shape:** {info['input_shape']}")
        st.markdown(f"- **Number of Classes:** {info['num_classes']}")

    with col2:
        st.markdown("#### 📊 Training Performance")
        st.caption(
            "Populate these values after training in the notebook "
            "(see the final evaluation cell in `EcoVision_AI.ipynb`)."
        )
        metrics_placeholder = {
            "Training Accuracy": "See notebook output",
            "Validation Accuracy": "See notebook output",
            "Test Accuracy": "See notebook output",
        }
        st.table(pd.DataFrame(metrics_placeholder.items(), columns=["Metric", "Value"]))

    st.markdown("#### 🏷️ Class Labels")
    st.write(", ".join(name.capitalize() for name in info["class_names"]))

    st.markdown("#### 🖼️ Expected Input")
    st.markdown(f"- Image Size: **{IMAGE_SIZE[0]} x {IMAGE_SIZE[1]}** pixels")
    st.markdown("- Color Mode: **RGB**")
    st.markdown("- Normalization: Pixel values scaled to **[0, 1]**")


# ------------------------------------------------------------------
# Router
# ------------------------------------------------------------------

if page == "🏠 Home":
    render_home_page()
elif page == "📤 Upload & Predict":
    render_upload_page()
elif page == "📊 Prediction History":
    render_history_page()
elif page == "ℹ️ Model Information":
    render_model_info_page()

st.markdown(
    '<div class="footer-note">EcoVision AI &copy; 2026 — Built for a greener tomorrow 🌱</div>',
    unsafe_allow_html=True,
)