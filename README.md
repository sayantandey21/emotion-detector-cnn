<div align="center">

<!-- Animated Typing Header -->
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=34&duration=2800&pause=1000&color=38BDF8&center=true&vCenter=true&width=750&lines=EmotionLens+AI+%F0%9F%A7%A0;Custom+CNN+Facial+Emotion+Detector;Real-Time+Computer+Vision+%2B+Streamlit" alt="Typing SVG" />

<p><b>Decode human facial expressions in real time — powered by a custom Convolutional Neural Network trained from scratch on FER-2013.</b></p>

<!-- Tech & Status Badges -->
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Haar%20Cascades-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Cloud%20Deployed-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Git LFS](https://img.shields.io/badge/Git%20LFS-58%20MB%20Model-F05032?style=for-the-badge&logo=git-lfs&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)

<br/>

[![Live Demo](https://img.shields.io/badge/🚀_Launch_Live_App-0F172A?style=for-the-badge&logo=streamlit&logoColor=38BDF8)](https://emotion-detection-dey-cnn21.streamlit.app)
[![GitHub Stars](https://img.shields.io/github/stars/sayantandey21/emotion-detector-cnn?style=for-the-badge&color=FACC15)](https://github.com/sayantandey21/emotion-detector-cnn/stargazers)
[![Last Commit](https://img.shields.io/github/last-commit/sayantandey21/emotion-detector-cnn?style=for-the-badge&color=818CF8)](https://github.com/sayantandey21/emotion-detector-cnn/commits/main)

</div>

---

## ⚡ Project Highlights

> **One model. Two deployment modes.**  
> Run **EmotionLens AI** right in your browser with a dark glassmorphism UI, or execute it locally at high speed with Windows DirectShow optimization.

| Mode | File | Best For | Key Optimizations |
| :--- | :--- | :--- | :--- |
| **🌐 Cloud Web App** | `app.py` | Public demos, recruiters, mobile & desktop | Dark glassmorphism CSS, webcam snapshot & file upload, probability bars, sidebar controls |
| **⚡ Local Live Feed** | `live_webcam.py` | Real-time continuous webcam inference on CPU | DirectShow (`CAP_DSHOW`), 640×480 resolution, 10-frame skipping, `verbose=0` prediction |

---

## 🎭 7-Class Emotion Telemetry

| Emoji | Class | Accent | Visual Cue |
| :---: | :--- | :---: | :--- |
| 😠 | **Angry** | `#f87171` | Furrowed brows, tense jaw |
| 🤢 | **Disgust** | `#4ade80` | Wrinkled nose, raised upper lip |
| 😨 | **Fear** | `#c084fc` | Wide eyes, parted mouth |
| 😄 | **Happy** | `#facc15` | Raised cheeks, smiling posture |
| 😐 | **Neutral** | `#94a3b8` | Relaxed facial muscles |
| 😢 | **Sad** | `#60a5fa` | Drooped eyelids, downturned lips |
| 😲 | **Surprise** | `#fb923c` | Raised eyebrows, open jaw |

---

## 🧠 Inference Pipeline

```text
 ┌──────────────────────────┐
 │ Webcam Frame / JPG / PNG │
 └────────────┬─────────────┘
              ▼
 ┌──────────────────────────┐
 │  Grayscale Conversion    │  ← OpenCV (cv2.cvtColor)
 └────────────┬─────────────┘
              ▼
 ┌──────────────────────────┐
 │  Haar Cascade Detection  │  ← Adjustable minNeighbors slider
 └────────────┬─────────────┘
              ▼
 ┌──────────────────────────┐
 │  ROI Crop & Normalize    │  ← 48×48 grayscale → [0, 1] → (1, 48, 48, 1)
 └────────────┬─────────────┘
              ▼
 ┌──────────────────────────┐
 │   Custom CNN Inference   │  ← emotion_model.keras (~64.7% val accuracy)
 └────────────┬─────────────┘
              ▼
 ┌──────────────────────────┐
 │  Live Emotion Telemetry  │  ← Color-coded box + confidence card + 7-bar breakdown
 └──────────────────────────┘
