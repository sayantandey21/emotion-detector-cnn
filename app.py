import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Emotion Detector CNN", page_icon="😊", layout="centered")

st.title("😊 Real-Time Facial Emotion Detector")
st.write("Powered by a custom CNN trained on FER-2013 (~64.7% validation accuracy).")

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
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

tab1, tab2 = st.tabs(["📸 Take a Photo (Webcam)", "📁 Upload an Image"])

img_file = None
with tab1:
    cam_file = st.camera_input("Look at the camera and click Take Photo")
    if cam_file is not None:
        img_file = cam_file

with tab2:
    up_file = st.file_uploader("Upload a face image (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if up_file is not None:
        img_file = up_file

if img_file is not None:
    image = Image.open(img_file).convert("RGB")
    frame = np.array(image)
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(48, 48))

    if len(faces) == 0:
        st.warning("No face detected. Try facing the light directly or uploading a clearer photo.")
    else:
        for (x, y, w, h) in faces:
            roi_gray = cv2.resize(gray[y:y+h, x:x+w], (48, 48))
            roi = roi_gray.astype("float32") / 255.0
            roi = np.expand_dims(roi, axis=(0, -1))

            preds = model.predict(roi, verbose=0)[0]
            max_idx = int(np.argmax(preds))
            label = emotion_labels[max_idx]
            conf = float(preds[max_idx]) * 100

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 3)
            cv2.putText(frame, f"{label} ({conf:.1f}%)", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            st.success(f"**Detected Emotion:** {label} ({conf:.1f}% confidence)")
            st.bar_chart({emotion_labels[i]: float(preds[i]) for i in range(len(emotion_labels))})

    st.image(frame, caption="Processed Image", use_container_width=True)