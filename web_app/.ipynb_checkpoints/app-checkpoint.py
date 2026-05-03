import streamlit as st
import threading
import time
import json

st.set_page_config(page_title="AI Learning Assistant", layout="wide")

st.title("🧠 AI-Powered Learning Assistant")
st.sidebar.header("📘 Select Learning Topic")
with open("content/topic.json", "r", encoding="utf-8") as f:
    learning_content = json.load(f)

topics = [
    "Supervised Learning",
    "Regression",
    "Classification",
    "KNN",
    "Decision Trees"
]

topics = list(learning_content.keys())

selected_topic = st.sidebar.selectbox("Choose a topic:", topics)

st.markdown(f"## 📖 Topic: {selected_topic}")
topic_data = learning_content[selected_topic]

st.markdown(f"## 📖 {topic_data['title']}")
st.write(topic_data["description"])

st.markdown("### 🔹 Key Points")
for point in topic_data["points"]:
    st.write(f"- {point}")

st.markdown("### 📌 Examples")
for ex in topic_data["examples"]:
    st.write(f"• {ex}")

st.markdown("---")
st.subheader("👀 Live Attention Status")

attention_box = st.empty()
attention_box.warning("⚠️ Attention engine not connected yet")

st.subheader("Learning with Real-Time Attention Monitoring")
#cd emotion_detection_project
#streamlit run web_app/app.py
