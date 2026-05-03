import cv2
import time
import threading
import numpy as np
from ultralytics import YOLO
from tensorflow.keras.models import load_model
from collections import deque
import pyttsx3

def speak_async(text):
    def run():
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=run, daemon=True).start()


yolo = YOLO("yolov8n.pt")
emotion_model = load_model("emotion_model.keras")
eye_model = load_model("eye_state_model.keras")

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
eye_labels = ['Closed', 'Open']


emotion_buffer = deque(maxlen=10)
eye_buffer = deque(maxlen=10)
attention_buffer = deque(maxlen=30)


conf_count = 0
distract_count = 0
eye_closed_count = 0

CONFUSED_THRESHOLD = 4
DISTRACTED_THRESHOLD = 4
EYE_THRESHOLD = 6

total_frames = 0
stable_attention_frames = 0
prev_attention = None
engine=pyttsx3.init()
engine.setProperty('rate', 170)
cap = cv2.VideoCapture(0)

attention_state = "Attentive"

attention_messages={
    "Confused":"You look confused. Shall I explain again?",
    "Distracted":"You seem distracted. Please focus on the screen.",
    "Sleepy":"You look sleepy. You may want to take a short break.",
    "Attentive":"Good job. You are paying attention."
}

VOICE_INTERVAL_SEC=5
last_voice_time=0
last_attention_state = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    total_frames += 1

    results = yolo(frame, stream=True)
    faces = []

    for result in results:
        for box in result.boxes:
            if int(box.cls[0]) == 0:  # person
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                area = (x2 - x1) * (y2 - y1)
                faces.append((area, x1, y1, x2, y2))

    if len(faces) == 0:
        cv2.imshow("Attention System", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        continue

    faces.sort(reverse=True, key=lambda x: x[0])
    _, x1, y1, x2, y2 = faces[0]

    face = frame[y1:y2, x1:x2]
    if face.size == 0:
        continue

    gray_face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)


    face_em = cv2.resize(gray_face, (48, 48))
    face_em = face_em.reshape(1, 48, 48, 1) / 255.0

    emotion_pred = emotion_model.predict(face_em, verbose=0)
    emotion = emotion_labels[np.argmax(emotion_pred)]
    emotion_conf = np.max(emotion_pred)

    emotion_buffer.append(emotion)
    emotion = max(set(emotion_buffer), key=emotion_buffer.count)


    h, w = gray_face.shape
    eye_region = gray_face[int(h * 0.15):int(h * 0.45), :]

    eye_state = "Uncertain"
    eye_conf = 0

    if eye_region.size != 0:
        eye_img = cv2.resize(eye_region, (48, 48))
        eye_img = eye_img.reshape(1, 48, 48, 1) / 255.0

        eye_pred = eye_model.predict(eye_img, verbose=0)[0]

        if len(eye_pred) == 1:  # sigmoid
            open_prob = eye_pred[0]
        else:  # softmax
            open_prob = eye_pred[1]

        eye_conf = open_prob
        if open_prob > 0.7:
            eye_state = "Open"
        elif open_prob < 0.3:
            eye_state = "Closed"
        else:
            eye_state = "Uncertain"

    eye_buffer.append(eye_state)
    eye_state = max(set(eye_buffer), key=eye_buffer.count)


    if emotion in ['Sad', 'Fear']:
        conf_count += 1
        distract_count = max(0, distract_count - 1)

    elif emotion in ['Angry', 'Disgust']:
        distract_count += 1
        conf_count = max(0, conf_count - 1)

    else:
        conf_count = max(0, conf_count - 2)
        distract_count = max(0, distract_count - 2)

    if eye_state == "Closed":
        eye_closed_count += 1
    elif eye_state == "Open":
        eye_closed_count = max(0, eye_closed_count - 2)


    if eye_closed_count >= EYE_THRESHOLD:
        attention_state = "Sleepy"
    elif distract_count >= DISTRACTED_THRESHOLD:
        attention_state = "Distracted"
    elif conf_count >= CONFUSED_THRESHOLD:
        attention_state = "Confused"
    else:
        attention_state = "Attentive"

    attention_buffer.append(attention_state)

    if attention_state == prev_attention:
        stable_attention_frames += 1
    prev_attention = attention_state

    current_time = time.time()

    if attention_state in ["Confused", "Distracted", "Sleepy"]:
        if current_time - last_voice_time >= VOICE_INTERVAL_SEC:
            message = attention_messages.get(attention_state, "")
            if message:
                speak_async(message)
            last_voice_time = current_time
            
    elif attention_state == "Attentive" and prev_attention != "Attentive":
        speak_async("Good job. You are paying attention.")
        last_voice_time = current_time

    if attention_state != last_attention_state:
        last_voice_time = 0
        last_attention_state = attention_state

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    label = f"{emotion} | {eye_state}"
    cv2.putText(frame, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 255, 0), 2)

    cv2.putText(frame, f"Attention: {attention_state}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                3)

    cv2.imshow("Attention System", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

attention_stability = (stable_attention_frames / total_frames) * 100
print(conf_count, distract_count, eye_closed_count, attention_state)
print("\n========== FINAL SYSTEM METRICS ==========")
print(f"Attention Stability Score: {attention_stability:.2f}%")
print("This represents combined model reliability.")
