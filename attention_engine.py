import cv2
import time
import threading
import numpy as np
from ultralytics import YOLO
from tensorflow.keras.models import load_model
from collections import deque
import pyttsx3
import json
import os


engine = pyttsx3.init()
engine.setProperty('rate', 170)

def speak_async(text):
    threading.Thread(target=lambda: (engine.say(text), engine.runAndWait()), daemon=True).start()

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

CONFUSED_THRESHOLD = 3
DISTRACTED_THRESHOLD = 2
EYE_THRESHOLD = 15
SLEEPY_TIME_REQUIRED = 1.5  # seconds
session_was_active = False


# total_frames = 0
# stable_attention_frames = 0
# prev_attention = None
# engine=pyttsx3.init()
# engine.setProperty('rate', 170)

attention_state = "Attentive"

attention_messages={
    "Confused":"You look confused. Shall I explain again?",
    "Distracted":"You seem distracted. Please focus on the screen.",
    "Sleepy":"You look sleepy. You may want to take a short break.",
    "Attentive":"Good job. You are paying attention."
}

# ---------- STUDY SESSION CONTROL ----------
PROJECT_ROOT = r"C:\Users\divya\Desktop\My Projects\ML Projects\emotion_detection_project"
SHARED_DIR = os.path.join(PROJECT_ROOT, "shared")

os.makedirs(SHARED_DIR, exist_ok=True)

ATTENTION_PATH = os.path.join(SHARED_DIR, "attention_state.json")
CONTROL_PATH = os.path.join(SHARED_DIR, "session_control.json")

# 🔴 FORCE reset study session on app start
with open(CONTROL_PATH, "w") as f:
    json.dump({"studying": False}, f)

STUDYING = False
NON_ATTENTIVE_START = None
ALERT_DELAY = 20   # seconds


cap = None
prev_attention = None
stable_attention_frames = 0
total_frames = 0


while True:
    # 1️⃣ Read the study session state from CONTROL_PATH
    try:
        with open(CONTROL_PATH, "r") as f:
            STUDYING = json.load(f).get("studying", False)
    except:
        STUDYING = False

    if not STUDYING:
        time.sleep(1)
        continue  # skip the camera processing until study starts

    # 2️⃣ Start or stop camera based on session
    if STUDYING and cap is None:
        print("📷 Camera started")
        cap = cv2.VideoCapture(0)

    elif not STUDYING and cap is not None:
        print("🛑 Camera stopped")
        cap.release()
        cap = None
        time.sleep(1)
        continue

    if cap is None:
        # session not started, skip the rest of the loop
        time.sleep(0.5)
        continue

    ret, frame = cap.read()
    if not ret:
        break

    # --- Read study session state ---
    try:
        with open(CONTROL_PATH, "r") as f:
            STUDYING = json.load(f).get("studying", False)
    except:
        STUDYING = False

    results = yolo(frame, stream=True, verbose=False)

    faces = []

    for result in results:
        for box in result.boxes:
            if int(box.cls[0]) == 0:  # person
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                area = (x2 - x1) * (y2 - y1)
                faces.append((area, x1, y1, x2, y2))

    if not faces:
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

    emotion_pred = emotion_model.predict(face_em, verbose=0)[0]
    emotion_idx = np.argmax(emotion_pred)
    emotion_conf = emotion_pred[emotion_idx]
    emotion = emotion_labels[emotion_idx]

    if emotion_conf < 0.6:
        emotion = "Neutral"
    
    emotion_buffer.append(emotion)
    emotion = max(set(emotion_buffer), key=emotion_buffer.count)
    # emotion_conf = np.max(emotion_pred)



    h, w = gray_face.shape
    eye_region = gray_face[int(h * 0.25):int(h * 0.45), int(w * 0.15):int(w * 0.85)]
    eye_state = "Uncertain"


    if eye_region.size != 0:
        eye_img = cv2.resize(eye_region, (48, 48))
        eye_img = eye_img.reshape(1, 48, 48, 1) / 255.0
        eye_pred = eye_model.predict(eye_img, verbose=0)[0]
        open_prob = eye_pred[1] if len(eye_pred) > 1 else eye_pred[0]
        if open_prob > 0.7:
            eye_state = "Open"
        elif open_prob < 0.3:
            eye_state = "Closed"


    if eye_state == "Open":
        conf_count = max(0, conf_count - 2)

    if emotion in ["Sad", "Fear"]:
        conf_count += 1
        distract_count = max(0, distract_count - 1)
    elif emotion in ["Angry", "Disgust"]:
        distract_count += 1
        conf_count = max(0, conf_count - 1)
    else:
        conf_count = max(0, conf_count - 3)
        distract_count = max(0, distract_count - 3)

    # ---------- FINAL EYE LOGIC ----------
    if eye_state == "Closed":
        eye_closed_count += 1
    else:
        eye_closed_count = 0

    current_time = time.time()

    # Sleepy logic (time-based)
    if eye_closed_count >= EYE_THRESHOLD:
        attention_state = "Sleepy"

    # Distracted logic
    elif distract_count >= DISTRACTED_THRESHOLD:
        attention_state = "Distracted"

    # Confused logic
    elif conf_count >= CONFUSED_THRESHOLD:
        attention_state = "Confused"

    else:
        attention_state = "Attentive"


    print(
        "Emotion:", emotion,
        "| Eye:", eye_state,
        "| conf:", conf_count,
        "| distract:", distract_count,
        "| eye_closed:", eye_closed_count,
        "| Attention:", attention_state
    )

    # attention_buffer.append(attention_state)

    if attention_state == prev_attention:
        stable_attention_frames += 1
    prev_attention = attention_state



    current_time = time.time()
    # ---------- ALERT & SESSION LOGIC ----------
    if STUDYING:
        session_was_active = True

        if attention_state != "Attentive":
            if NON_ATTENTIVE_START is None:
                NON_ATTENTIVE_START = current_time
            elif current_time - NON_ATTENTIVE_START >= ALERT_DELAY:
                speak_async(attention_messages[attention_state])
                NON_ATTENTIVE_START = current_time
        else:
            NON_ATTENTIVE_START = None

    else:
        if session_was_active:
            speak_async("Good job. You stayed attentive during the session.")
            session_was_active = False
        NON_ATTENTIVE_START = None

    # if eye_closed_count >= EYE_THRESHOLD:
    #     if sleepy_start_time is None:
    #         sleepy_start_time = current_time
    #     elif current_time - sleepy_start_time >= SLEEPY_TIME_REQUIRED:
    #         attention_state = "Sleepy"
    #     else:
    #         attention_state = "Attentive"
    # else:
    #     sleepy_start_time = None

    #     if distract_count >= DISTRACTED_THRESHOLD:
    #         attention_state = "Distracted"
    #     elif conf_count >= CONFUSED_THRESHOLD:
    #         attention_state = "Confused"
    #     else:
    #         attention_state = "Attentive"

    with open(ATTENTION_PATH, "w") as f:
        json.dump({"attention": attention_state, "timestamp": time.time()}, f)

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
try:
    engine.stop()
except:
    pass



