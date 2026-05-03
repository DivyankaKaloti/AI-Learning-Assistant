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

# ---------------- PATHS ----------------
PROJECT_ROOT = r"C:\Users\divya\Desktop\My Projects\ML Projects\emotion_detection_project"
SHARED_DIR = os.path.join(PROJECT_ROOT, "shared")
CONTROL_PATH = os.path.join(SHARED_DIR, "session_control.json")
ATTENTION_PATH = os.path.join(SHARED_DIR, "attention_state.json")

os.makedirs(SHARED_DIR, exist_ok=True)

# ---------------- SAFE TTS ----------------
def speak_async(text):
    def run():
        engine = pyttsx3.init()
        engine.setProperty("rate", 170)
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    threading.Thread(target=run, daemon=True).start()

# ---------------- MODELS ----------------
yolo = YOLO("yolov8n.pt")
emotion_model = load_model("emotion_model.keras")
eye_model = load_model("eye_state_model.keras")

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# ---------------- BUFFERS ----------------
emotion_buffer = deque(maxlen=10)

conf_count = 0
distract_count = 0
eye_closed_count = 0

CONFUSED_THRESHOLD = 3
DISTRACTED_THRESHOLD = 2
EYE_THRESHOLD = 15
ALERT_DELAY = 20

attention_messages = {
    "Confused": "You look confused. Shall I explain again?",
    "Distracted": "You seem distracted. Please focus on the screen.",
    "Sleepy": "You look sleepy. Please take a short break."
}

# ---------------- STATE ----------------
cap = None
NON_ATTENTIVE_START = None
last_attention = "Attentive"

print("🧠 Attention Engine running...")

# ---------------- MAIN LOOP ----------------
while True:
    try:
        with open(CONTROL_PATH, "r") as f:
            STUDYING = json.load(f).get("studying", False)
    except:
        STUDYING = False

    # ---------- CAMERA CONTROL ----------
    if STUDYING and cap is None:
        cap = cv2.VideoCapture(0)
        print("📷 Camera started")

    if not STUDYING and cap is not None:
        cap.release()
        cap = None
        cv2.destroyAllWindows()
        print("🛑 Camera stopped")
        time.sleep(1)
        continue

    if cap is None:
        time.sleep(0.5)
        continue

    ret, frame = cap.read()
    if not ret:
        continue

    # ---------- FACE DETECTION ----------
    results = yolo(frame, stream=True)
    faces = []

    for r in results:
        for box in r.boxes:
            if int(box.cls[0]) == 0:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                faces.append((x2 - x1, x1, y1, x2, y2))

    if not faces:
        continue

    faces.sort(reverse=True)
    _, x1, y1, x2, y2 = faces[0]

    face = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

    # ---------- EMOTION ----------
    em = cv2.resize(gray, (48, 48)).reshape(1, 48, 48, 1) / 255
    ep = emotion_model.predict(em, verbose=0)[0]
    emotion = emotion_labels[np.argmax(ep)]
    emotion_buffer.append(emotion)
    emotion = max(set(emotion_buffer), key=emotion_buffer.count)

    # ---------- EYE ----------
    h, w = gray.shape
    eye = gray[int(h*0.25):int(h*0.45), int(w*0.15):int(w*0.85)]

    if eye.size:
        eye_img = cv2.resize(eye, (48, 48)).reshape(1, 48, 48, 1) / 255
        open_prob = eye_model.predict(eye_img, verbose=0)[0][1]
        eye_closed_count = eye_closed_count + 1 if open_prob < 0.3 else 0

    # ---------- LOGIC ----------
    if emotion in ["Sad", "Fear"]:
        conf_count += 1
    elif emotion in ["Angry", "Disgust"]:
        distract_count += 1
    else:
        conf_count = max(0, conf_count - 1)
        distract_count = max(0, distract_count - 1)

    if eye_closed_count >= EYE_THRESHOLD:
        attention = "Sleepy"
    elif distract_count >= DISTRACTED_THRESHOLD:
        attention = "Distracted"
    elif conf_count >= CONFUSED_THRESHOLD:
        attention = "Confused"
    else:
        attention = "Attentive"

    # ---------- ALERT ----------
    now = time.time()
    if attention != "Attentive":
        if NON_ATTENTIVE_START is None:
            NON_ATTENTIVE_START = now
        elif now - NON_ATTENTIVE_START > ALERT_DELAY and attention != last_attention:
            speak_async(attention_messages[attention])
            NON_ATTENTIVE_START = now
    else:
        NON_ATTENTIVE_START = None

    last_attention = attention

    # ---------- SAVE ----------
    with open(ATTENTION_PATH, "w") as f:
        json.dump({"attention": attention, "timestamp": now}, f)

    cv2.putText(frame, f"Attention: {attention}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    cv2.imshow("Attention System", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

if cap:
    cap.release()
cv2.destroyAllWindows()
