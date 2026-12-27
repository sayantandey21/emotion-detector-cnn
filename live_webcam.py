import cv2
import numpy as np
import tensorflow as tf

# Load the trained CNN model
model = tf.keras.models.load_model("emotion_model.keras")

# Must match alphabetical order of the folders in dataset/train/
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# Load OpenCV's pre-trained face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Open webcam using DirectShow (faster on Windows) at 640x480
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Frame-skipping variables for smoother FPS
frame_count = 0
last_label = "Detecting..."

print("Starting live webcam... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame from webcam.")
        break

    # Convert frame to grayscale for face detection and CNN input
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Faster face detection settings
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=4,
        minSize=(60, 60)
    )

    frame_count += 1

    for (x, y, w, h) in faces:
        # Only run model prediction every 10 frames to prevent lag
        if frame_count % 10 == 0:
            roi_gray = gray[y:y+h, x:x+w]
            roi_gray = cv2.resize(roi_gray, (48, 48))
            roi = roi_gray.astype("float32") / 255.0
            roi = np.expand_dims(roi, axis=0)   # Shape: (1, 48, 48)
            roi = np.expand_dims(roi, axis=-1)  # Shape: (1, 48, 48, 1)

            preds = model.predict(roi, verbose=0)[0]
            max_index = int(np.argmax(preds))
            confidence = preds[max_index] * 100
            last_label = f"{emotion_labels[max_index]} ({confidence:.1f}%)"

        # Draw bounding box and emotion label
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            last_label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow("Live CNN Emotion Detector", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()