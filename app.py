import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="EmotionLens AI — CNN Facial Emotion Detector",
    page_icon="🧠",
    layout="wide",
)

# --- Custom Dark Glassmorphism Styling ---
st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top left, #131c31 0%, #0b0f19 55%, #06090f 100%);
            color: #e2e8f0;
        }
        .hero-box {
            padding: 1.5rem 2rem;
            border-radius: 16px;
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(56, 189, 248, 0.25);
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35);
            margin-bottom: 1.5rem;
        }
        .hero-title {
            font-size: 2.1rem;
            font-weight: 800;
            background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
        }
        .hero-sub {
            color: #94a3b8;
            margin-top: 0.4rem;
            font-size: 1rem;
        }
        .result-card {
            padding: 1.25rem;
            border-radius: 14px;
            background: rgba(15, 23, 42, 0.75);
            border: 1px solid rgba(148, 163, 184, 0.2);
            text-align: center;
            margin-bottom: 1rem;
        }
        .bar-row {
            margin-bottom: 0.55rem;
        }
        .bar-label {
            display: flex;
            justify-content: space-between;
            font-size: 0.88rem;
            margin-bottom: 0.2rem;
            color: #cbd5e1;
        }
        .bar-track {
            width: 100%;
            height: 9px;
            background: rgba(255, 255, 255, 0.08);
            border-radius: 999px;
            overflow: hidden;
        }
        .bar-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #38bdf8, #818cf8);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

EMOTION_META = {
    "Angry": ("😠", "#f87171"),
    "Disgust": ("🤢", "#4ade80"),
    "Fear": ("😨", "#c084fc"),
    "Happy": ("😄", "#facc15"),
    "Neutral": ("😐", "#94a3b8"),
    "Sad": ("😢", "#60a5fa"),
    "Surprise": ("😲", "#fb923c"),
}
emotion_labels = list(EMOTION_META.keys())


@st.cache_resource
def load_emotion_model():
    return tf.keras.models.load_model("emotion_model.keras")


@st.cache_resource
def load_face_cascade():
    return cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )


model = load_emotion_model()
face_cascade = load_face_cascade()

# --- Sidebar ---
with st.sidebar:
    st.markdown("### 🧠 Model Info")
    st.metric("Architecture", "Custom CNN")
    st.metric("Dataset", "FER-2013 (7 Classes)")
    st.metric("Val Accuracy", "~64.7%")
    st.divider()
    st.markdown("### ⚙️ Detection Settings")
    min_neighbors = st.slider(
        "Face Detection Strictness",
        min_value=2,
        max_value=8,
        value=4,
        help="Lower this if your face isn't detected in dim lighting.",
    )
    st.divider()
    st.markdown("### 📈 Training Curve")
    try:
        st.image("training_accuracy.png", use_container_width=True)
    except Exception:
        st.caption("Training plot not found.")
    st.divider()
    st.markdown(
        "[GitHub Repository](https://github.com/sayantandey21/emotion-detector-cnn)"
    )

# --- Hero Banner ---
st.markdown(
    """
    <div class="hero-box">
        <p class="hero-title">EmotionLens AI</p>
        <p class="hero-sub">Real-time facial expression analysis powered by a custom Convolutional Neural Network trained on FER-2013.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Input Tabs ---
tab1, tab2 = st.tabs(["📸 Webcam Snapshot", "📁 Upload Photo"])
img_file = None

with tab1:
    cam_file = st.camera_input("Center your face in good lighting and capture a photo")
    if cam_file is not None:
        img_file = cam_file

with tab2:
    up_file = st.file_uploader(
        "Drop a JPG or PNG image with a visible face", type=["jpg", "jpeg", "png"]
    )
    if up_file is not None:
        img_file = up_file

# --- Inference & Display ---
if img_file is not None:
    image = Image.open(img_file).convert("RGB")
    frame = np.array(image)
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=min_neighbors, minSize=(48, 48)
    )

    if len(faces) == 0:
        st.warning(
            "No face detected. Try better front-facing light or lower the **Face Detection Strictness** slider in the sidebar."
        )
        st.image(frame, use_container_width=True)
    else:
        col_img, col_res = st.columns([1.2, 1], gap="large")
        last_preds = None
        last_label = None
        last_conf = 0.0

        for (x, y, w, h) in faces:
            roi_gray = cv2.resize(gray[y : y + h, x : x + w], (48, 48))
            roi = roi_gray.astype("float32") / 255.0
            roi = np.expand_dims(roi, axis=(0, -1))

            preds = model.predict(roi, verbose=0)[0]
            max_idx = int(np.argmax(preds))
            label = emotion_labels[max_idx]
            conf = float(preds[max_idx]) * 100

            emoji, hex_color = EMOTION_META[label]
            bgr_rgb = tuple(int(hex_color.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))

            cv2.rectangle(frame, (x, y), (x + w, y + h), bgr_rgb, 3)
            cv2.putText(
                frame,
                f"{label} {conf:.1f}%",
                (x, max(y - 10, 24)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                bgr_rgb,
                2,
            )

            last_preds, last_label, last_conf = preds, label, conf

        with col_img:
            st.image(frame, caption=f"Detected {len(faces)} face(s)", use_container_width=True)

        with col_res:
            emoji, color = EMOTION_META[last_label]
            st.markdown(
                f"""
                <div class="result-card" style="border-color: {color};">
                    <div style="font-size: 3.4rem;">{emoji}</div>
                    <div style="font-size: 1.8rem; font-weight: 700; color: {color};">{last_label}</div>
                    <div style="color: #94a3b8; font-size: 0.95rem;">Confidence: {last_conf:.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("#### Probability Breakdown")
            sorted_idx = np.argsort(last_preds)[::-1]
            for i in sorted_idx:
                lbl = emotion_labels[i]
                em, _ = EMOTION_META[lbl]
                pct = float(last_preds[i]) * 100
                st.markdown(
                    f"""
                    <div class="bar-row">
                        <div class="bar-label">
                            <span>{em} {lbl}</span>
                            <span>{pct:.1f}%</span>
                        </div>
                        <div class="bar-track">
                            <div class="bar-fill" style="width: {pct:.1f}%;"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )