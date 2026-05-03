import speech_recognition as sr
import asyncio
import edge_tts
import os
import playsound

# ===============================
# EDGE TTS SPEAK FUNCTION
# ===============================
async def speak(text):
    output_file = "response.mp3"
    voice = "en-IN-NeerjaNeural"

    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(output_file)

    playsound.playsound(output_file)
    os.remove(output_file)

# ===============================
# MIC LISTEN FUNCTION
# ===============================
def listen():
    r = sr.Recognizer()
    r.energy_threshold = 300
    r.pause_threshold = 0.8

    with sr.Microphone() as source:
        print("🎤 Listening... Speak now")
        r.adjust_for_ambient_noise(source, duration=1)

        try:
            audio = r.listen(source, timeout=5, phrase_time_limit=6)
            print("✅ Audio captured")
        except sr.WaitTimeoutError:
            print("❌ No speech detected")
            return None

    try:
        text = r.recognize_google(audio)
        print("🗣 You said:", text)
        return text
    except sr.UnknownValueError:
        print("❌ Could not understand audio")
        return None
    except sr.RequestError:
        print("❌ Speech service error")
        return None

# ===============================
# MAIN LOOP
# ===============================
def main():
    print("🎯 Voice Assistant Started")
    print("Say 'exit' to stop\n")

    while True:
        text = listen()

        if text is None:
            continue

        if "exit" in text.lower():
            asyncio.run(speak("Goodbye!"))
            break

        response = f"You said {text}"
        asyncio.run(speak(response))


if __name__ == "__main__":
    main()
