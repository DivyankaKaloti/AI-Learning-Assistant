# AI Voice-Based Learning Assistant

An intelligent learning system that combines **Computer Vision + Voice Interaction** to monitor student attention and improve learning experience in real time.

---

## Project Overview

This project is a **real-time AI learning assistant** that:

* Detects student attention using **emotion + eye state**
* Provides **voice-based interaction**
* Answers questions from study content
* Gives **feedback when user is distracted/confused/sleepy**

It integrates **Deep Learning + NLP + Voice AI + Web Interface** into one system.

---

## Features

* Real-time Attention Detection (Attentive / Confused / Distracted / Sleepy)
* Voice-based question answering
* Text-to-Speech responses
* Topic-based learning system
* Live webcam monitoring
* Interactive Streamlit dashboard

---

## How It Works

### 1. Attention Engine

* YOLO detects face
* CNN models detect:

  * Emotion
  * Eye state
* Combines both to determine attention level

### 2. Web App

* Displays learning content
* Accepts voice/text queries
* Uses semantic similarity (TF-IDF) to answer

---

## Setup Instructions

### 1️⃣ Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/AI-Learning-Assistant.git
cd AI-Learning-Assistant
```

---

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 3️⃣ Download Required Models

Models are removed from this repo due to large file size.

Download them and place in project root:

* `emotion_model.keras`
* `eye_state_model.keras`
* `yolov8n.pt`

---

### 4️⃣ Run the Project

Start attention system:

```bash
python attention_engine.py
```

Start web app:

```bash
streamlit run web_app/main.py
```

---

## Datasets Used

These datasets were used to train the models:

* Emotion Dataset (FER-2013)
  https://www.kaggle.com/datasets/msambare/fer2013

* Eye State Dataset
  https://www.kaggle.com/datasets/serenaraju/eye-dataset

---

## Files Removed from Repository

To keep the repository lightweight, the following files are **not included**:

### Datasets

* Large dataset folders used for training
You can download them from the links above

---

### Trained Models

* `emotion_model.keras`
* `eye_state_model.keras`
* `yolov8n.pt`

These must be downloaded separately and placed in the project

---

### Generated Files (Runtime)

* `attention_state.json`
* `session_control.json`
* `live_frame.jpg`

These files are **automatically created when you run the project**

---

## Project Structure

```
emotion_detection_project/
│
├── web_app/
│   ├── main.py
│   ├── content/
│   │   └── topic.json
│
├── shared/        (auto-generated during runtime)
│
├── attention_engine.py
├── requirements.txt
└── README.md
```

---

## Tech Stack

* Python
* OpenCV
* TensorFlow / Keras
* YOLOv8
* Streamlit
* SpeechRecognition
* Pyttsx3

---
## UI Preview

![UI Screenshot](assets/ui.png)

---

## Future Improvements

* LLM integration (ChatGPT / Grok / LLaMA)
* Adaptive quiz system
* Attention analytics dashboard
* Cloud deployment
* Personalized learning recommendations

---

## Author

**Divyanka Kaloti**

