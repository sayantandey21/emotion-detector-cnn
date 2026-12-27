<div align="center">

# 🧠 EmotionLens AI
### *Real-Time Facial Emotion Recognition Powered by a Custom CNN*

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Haar%20Cascades-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Live%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Git LFS](https://img.shields.io/badge/Git%20LFS-58%20MB%20Model-F05032?style=for-the-badge&logo=git-lfs&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)

<br/>

**[🚀 Launch Live Web App](https://emotion-detection-dey-cnn21.streamlit.app/)** &nbsp;•&nbsp;
**[🐛 Report Issue](https://github.com/sayantandey21/emotion-detector-cnn/issues)** &nbsp;•&nbsp;
**[👤 Author Portfolio](https://github.com/sayantandey21)**

<br/>

*Turn any webcam snapshot or image into instant emotional telemetry — built from scratch with TensorFlow/Keras, OpenCV, and a dark glassmorphism Streamlit UI.*

</div>

---

## 🎯 What It Does

**EmotionLens AI** detects human faces in real time and classifies facial expressions into **7 core emotions** using a custom **Convolutional Neural Network (CNN)** trained from scratch on the **FER-2013** dataset (~64.7% validation accuracy).

It ships in **two modes**:
1. **🌐 Cloud Web App (`app.py`)** — Dark glassmorphism UI with webcam snapshot capture, image upload, color-coded bounding boxes, and live probability breakdown bars.
2. **⚡ Local Live Webcam (`live_webcam.py`)** — Tuned for smooth CPU inference on Windows using DirectShow (`CAP_DSHOW`), 640×480 resolution, and 10-frame skipping.

---

## 🎭 Supported Emotion Classes

| Emoji | Emotion | Color Tag | Description |
| :---: | :--- | :---: | :--- |
| 😠 | **Angry** | `#f87171` | Furrowed brows, tense jaw |
| 🤢 | **Disgust** | `#4ade80` | Wrinkled nose, raised upper lip |
| 😨 | **Fear** | `#c084fc` | Wide eyes, slightly open mouth |
| 😄 | **Happy** | `#facc15` | Raised cheeks, smiling mouth |
| 😐 | **Neutral** | `#94a3b8` | Relaxed facial posture |
| 😢 | **Sad** | `#60a5fa` | Drooped eyelids, downturned lips |
| 😲 | **Surprise** | `#fb923c` | Raised eyebrows, open jaw |

---

## ⚙️ How the Pipeline Works

```text
[ Webcam Frame / Uploaded Image ]
               │
               ▼
   Grayscale Conversion (OpenCV)
               │
               ▼
   Face Detection (Haar Cascade)
   └─ scaleFactor=1.1 | Adjustable minNeighbors
               │
               ▼
   ROI Crop & Preprocessing
   └─ Resize to 48×48 → Normalize [0, 1] → Shape (1, 48, 48, 1)
               │
               ▼
   Custom CNN Inference (emotion_model.keras)
               │
               ▼
 [ Top Emotion Card + 7-Class Probability Bars + Annotated Box ]