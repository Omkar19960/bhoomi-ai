import base64
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.backend_status import get_backend_health, get_model_status
from config.settings import get_settings


def _base64_to_bytes(value: str) -> bytes:
    return base64.b64decode(value)


def _format_model_status(status: dict, model_key: str) -> str:
    model = status["models"][model_key]
    model_name = model.get("name", model_key)
    if not model["available"]:
        return f"{model_name}: model file unavailable"
    if model.get("error"):
        return f"{model_name}: {model['error']}"
    if model["loaded"]:
        return f"{model_name}: loaded successfully"
    return f"{model_name}: model file present; not loaded yet"


st.set_page_config(
    page_title="BHOOMI AI | Crop Intelligence",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --bhoomi-green: #174b35;
        --bhoomi-green-light: #e8f1eb;
        --bhoomi-ink: #20332a;
        --bhoomi-muted: #68766e;
        --bhoomi-surface: #ffffff;
    }
    .stApp {
        background: #f5f7f4;
        color: var(--bhoomi-ink);
    }
    [data-testid="stSidebar"] {
        background: var(--bhoomi-green);
    }
    [data-testid="stSidebar"] * {
        color: #ffffff;
    }
    .hero {
        padding: 2rem 2.2rem;
        border-radius: 1.2rem;
        color: #ffffff;
        background: linear-gradient(120deg, #174b35, #34764f);
        margin-bottom: 1.5rem;
    }
    .hero p {
        color: #e3eee6;
        margin-bottom: 0;
        font-size: 1.05rem;
    }
    .eyebrow {
        color: #d3e6d8;
        text-transform: uppercase;
        letter-spacing: .12em;
        font-size: .75rem;
        font-weight: 700;
    }
    .status-card {
        background: var(--bhoomi-surface);
        border: 1px solid #e1e8e2;
        border-radius: 1rem;
        padding: 1.15rem;
        min-height: 150px;
    }
    .status-card h3 {
        color: var(--bhoomi-green);
        margin-top: 0;
    }
    .muted {
        color: var(--bhoomi-muted);
    }
    @media (max-width: 700px) {
        .hero { padding: 1.4rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 🌱 BHOOMI AI")
    st.caption("From Crop Images to Explainable AI Decisions.")
    page = st.radio(
        "Workspace",
        [
            "Overview",
            "Crop health",
            "AI Advisory",
            "Reports",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Crop Health · Advisory · Reports")

settings = get_settings()

if page == "Overview":
    backend_health, health_error = get_backend_health(settings.api_base_url)
    crop_health_status, model_status_error = get_model_status(settings.api_base_url)

    st.markdown(
        """
        <section class="hero">
          <div class="eyebrow">Agricultural technology · Platform foundation</div>
          <h1>BHOOMI AI</h1>
          <p>From Crop Images to Explainable AI Decisions.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("A clearer view of crop health")
    st.write(
        "BHOOMI AI brings together image-based crop-health workflows, "
        "knowledge-based advisory guidance, and downloadable reports. "
        "Live inference depends on the active backend environment."
    )

    first, second, third = st.columns(3)
    with first:
        st.markdown(
            """
            <div class="status-card">
              <h3>Crop health</h3>
              <p class="muted">Image validation, model-specific preprocessing, prediction APIs, and saved models are present.</p>
              <strong>Availability follows the active backend status</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with second:
        st.markdown(
            """
            <div class="status-card">
              <h3>Explainable AI</h3>
              <p class="muted">Grad-CAM uses CNN conv2d_2 and the nested EfficientNet top_activation layer.</p>
              <strong>Requires the active TensorFlow backend</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with third:
        st.markdown(
            """
            <div class="status-card">
              <h3>Farm advisory</h3>
              <p class="muted">Knowledge-based advisory and report workflows are implemented.</p>
              <strong>Available with a real prediction</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.subheader("Current platform status")
    left, right = st.columns([1.2, 1])
    with left:
        cnn_status = (
            _format_model_status(crop_health_status, "cnn")
            if crop_health_status is not None
            else "CNN: status unavailable"
        )
        efficientnet_status = (
            _format_model_status(crop_health_status, "efficientnet")
            if crop_health_status is not None
            else "EfficientNetB0: status unavailable"
        )
        st.markdown(
            f"""
            - **Backend:** FastAPI system, crop-health, advisory, and report routes
            - **CNN:** `cnn_improved.keras` — {cnn_status}
            - **EfficientNetB0:** `efficientnetb0_model.keras` — {efficientnet_status}
            - **Advisory:** Knowledge-based guidance supports all 18 class names
            - **Reports:** SQLite history and PDF/CSV generation are implemented
            - **Grad-CAM:** CNN `conv2d_2` and EfficientNetB0 `top_activation` targets
            """
        )
    with right:
        if health_error is not None:
            st.error(f"Backend health could not be verified: {health_error}")
        else:
            st.success(f"Backend health: {backend_health['status']}")

        if model_status_error is not None:
            st.warning(f"Model status could not be verified: {model_status_error}")
        elif not crop_health_status["tensorflow_available"]:
            st.warning("Model runtime: TensorFlow is unavailable in the backend process.")
        else:
            st.info(
                "Model runtime: TensorFlow "
                f"{crop_health_status.get('tensorflow_version', 'available')}."
            )
else:
    module_name = page.split(" · ", maxsplit=1)[0]
    if page == "Crop health":
        st.title("Crop Health")
        st.caption("Plant disease prediction and model explanation")

        backend_health, health_error = get_backend_health(settings.api_base_url)
        crop_health_status, model_status_error = get_model_status(
            settings.api_base_url
        )
        if health_error is not None:
            st.warning(f"Backend health could not be verified: {health_error}")
        else:
            st.success(f"Backend health: {backend_health['status']}")

        if model_status_error is not None:
            st.warning(f"Model status could not be verified: {model_status_error}")
        elif not crop_health_status["tensorflow_available"]:
            st.warning("Model runtime is unavailable: TensorFlow is not available.")
        else:
            st.info(
                "Model runtime: TensorFlow "
                f"{crop_health_status.get('tensorflow_version', 'available')}."
            )
            st.caption(_format_model_status(crop_health_status, "cnn"))
            st.caption(_format_model_status(crop_health_status, "efficientnet"))

        if "upload_key" not in st.session_state:
            st.session_state["upload_key"] = 0

        uploaded = st.file_uploader(
            "Upload a leaf image",
            type=["jpg", "jpeg", "png"],
            key=f"crop_upload_{st.session_state['upload_key']}",
        )

        model_option = st.selectbox(
            "Model",
            ["EfficientNetB0", "Custom CNN"],
            index=0,
            help="EfficientNetB0 is the default; notebook metrics are not independently verified.",
        )
        model_key = "efficientnet" if model_option == "EfficientNetB0" else "cnn"

        if uploaded is not None:
            st.image(uploaded, caption="Uploaded leaf image", use_container_width=True)

            predict_col, reset_col = st.columns(2)
            run_prediction = predict_col.button("Predict disease", type="primary")
            reset_upload = reset_col.button("Upload another image")

            if reset_upload:
                st.session_state["upload_key"] += 1
                st.rerun()

            if run_prediction:
                try:
                    response = requests.post(
                        f"{settings.api_base_url}/api/v1/crop-health/predict",
                        files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                        data={"model": model_key},
                        timeout=30,
                    )
                    if response.status_code != 200:
                        detail = response.json().get("detail", "Prediction request failed.")
                        st.error(str(detail))
                    else:
                        result = response.json()
                        st.session_state["latest_prediction"] = result
                        confidence = float(result["confidence"]) * 100

                        metric_one, metric_two, metric_three = st.columns(3)
                        metric_one.metric("Crop", result["crop"])
                        metric_two.metric("Disease", result["disease"])
                        metric_three.metric("Confidence", f"{confidence:.2f}%")

                        status_label = "Healthy" if result["healthy"] else "Disease detected"
                        st.success(status_label)
                        st.caption(f"Model used: {result['model']}")

                        probability_rows = result["probabilities"]
                        chart_data = pd.DataFrame(
                            {
                                "Class": [row["disease"] for row in probability_rows],
                                "Probability": [float(row["probability"]) for row in probability_rows],
                            }
                        )
                        st.subheader("Class probabilities")
                        st.bar_chart(chart_data.set_index("Class"))
                        st.subheader("Top 3 predictions")
                        st.dataframe(
                            pd.DataFrame(
                                {
                                    "Rank": [1, 2, 3],
                                    "Class": [
                                        row["disease"] for row in result["top_predictions"]
                                    ],
                                    "Confidence": [
                                        f"{float(row['probability']) * 100:.2f}%"
                                        for row in result["top_predictions"]
                                    ],
                                }
                            ),
                            hide_index=True,
                            use_container_width=True,
                        )

                        explain_response = requests.post(
                            f"{settings.api_base_url}/api/v1/explain",
                            files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                            data={"model": model_key},
                            timeout=60,
                        )
                        if explain_response.status_code == 200:
                            explanation = explain_response.json()
                            st.session_state["latest_explanation"] = explanation
                            st.subheader("Grad-CAM explanation")
                            original_col, overlay_col = st.columns(2)
                            original_col.image(
                                uploaded,
                                caption="Original image",
                                use_container_width=True,
                            )
                            overlay_col.image(
                                _base64_to_bytes(explanation["overlay_base64"]),
                                caption=f"Grad-CAM overlay ({explanation['gradcam_layer']})",
                                use_container_width=True,
                            )
                        else:
                            detail = explain_response.json().get(
                                "detail",
                                "Grad-CAM could not be generated.",
                            )
                            st.info(str(detail))
                except requests.RequestException as exc:
                    st.error(
                        "Unable to reach the BHOOMI AI backend. "
                        "Start FastAPI on port 8000 and try again."
                    )
        else:
            st.info("Upload a JPG, JPEG, or PNG leaf image to begin.")
    else:
        if page == "AI Advisory":
            st.title("AI Advisory")
            st.caption("Knowledge-based crop care guidance")
            prediction = st.session_state.get("latest_prediction")
            if prediction is None:
                st.info("Generate a Crop Health prediction first. Advisory results are not created independently.")
            else:
                try:
                    response = requests.post(
                        f"{get_settings().api_base_url}/api/v1/advisory/generate",
                        json={"prediction_id": prediction["prediction_id"]},
                        timeout=30,
                    )
                    if response.status_code != 200:
                        st.error(response.json().get("detail", "Advisory generation failed."))
                    else:
                        advisory = response.json()
                        one, two, three = st.columns(3)
                        one.metric("Crop", advisory["crop"])
                        two.metric("Detected condition", advisory["disease"])
                        three.metric("Confidence", f"{float(advisory['confidence']) * 100:.2f}%")

                        st.warning(advisory["disclaimer"])
                        st.subheader("Disease overview")
                        st.write(advisory["overview"])

                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.subheader("Symptoms")
                            for item in advisory["symptoms"]:
                                st.write(f"- {item}")
                            st.subheader("Possible causes")
                            for item in advisory["causes"]:
                                st.write(f"- {item}")
                            st.subheader("Environmental conditions")
                            for item in advisory["environment"]:
                                st.write(f"- {item}")
                        with col_b:
                            st.subheader("Prevention")
                            for item in advisory["prevention"]:
                                st.write(f"- {item}")
                            st.subheader("Crop management")
                            for item in advisory["management"]:
                                st.write(f"- {item}")
                            st.subheader("Monitoring checklist")
                            for item in advisory["monitoring"]:
                                st.checkbox(item, key=f"advisory_{item}")

                        st.subheader("Expert assistance")
                        st.info(advisory["expert_help"])
                except requests.RequestException:
                    st.error("Unable to reach the advisory service. Start FastAPI and try again.")

        elif page == "Reports":
            st.title("Reports")
            st.caption("Download and review generated crop-health reports")

            try:
                history_response = requests.get(
                    f"{get_settings().api_base_url}/api/v1/reports",
                    timeout=30,
                )
                if history_response.status_code == 200:
                    history = history_response.json()
                    st.metric("Total generated reports", history["total"])
                    if history["reports"]:
                        st.subheader("Recent reports")
                        st.dataframe(pd.DataFrame(history["reports"]), use_container_width=True)
                    else:
                        st.info("No reports have been generated yet.")
                else:
                    st.error("Report history could not be retrieved.")

                prediction = st.session_state.get("latest_prediction")
                explanation = st.session_state.get("latest_explanation")
                if prediction is None:
                    st.info("Generate a Crop Health prediction before creating a report.")
                else:
                    if st.button("Generate PDF and CSV report", type="primary"):
                        payload = {
                            "prediction_id": prediction["prediction_id"],
                            "include_pdf": True,
                            "include_csv": True,
                        }
                        if explanation:
                            payload["original_image_base64"] = explanation["original_image_base64"]
                            payload["gradcam_base64"] = explanation["overlay_base64"]
                        generate_response = requests.post(
                            f"{get_settings().api_base_url}/api/v1/reports/generate",
                            json=payload,
                            timeout=60,
                        )
                        if generate_response.status_code == 200:
                            generated = generate_response.json()
                            st.success(f"Report generated: {generated['report_id']}")
                            download_col, csv_col = st.columns(2)
                            if generated["pdf_download_url"]:
                                pdf = requests.get(
                                    f"{get_settings().api_base_url}{generated['pdf_download_url']}",
                                    timeout=30,
                                )
                                if pdf.status_code == 200:
                                    download_col.download_button(
                                        "Download PDF",
                                        data=pdf.content,
                                        file_name=f"{generated['report_id']}.pdf",
                                        mime="application/pdf",
                                    )
                            if generated["csv_download_url"]:
                                csv = requests.get(
                                    f"{get_settings().api_base_url}{generated['csv_download_url']}",
                                    timeout=30,
                                )
                                if csv.status_code == 200:
                                    csv_col.download_button(
                                        "Download CSV",
                                        data=csv.content,
                                        file_name=f"{generated['report_id']}.csv",
                                        mime="text/csv",
                                    )
                            st.rerun()
                        else:
                            st.error(generate_response.json().get("detail", "Report generation failed."))
            except requests.RequestException:
                st.error("Unable to reach the reports service. Start FastAPI and try again.")