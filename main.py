import sounddevice as sd
from scipy.io.wavfile import write
import whisper
from deep_translator import GoogleTranslator
from gtts import gTTS
from pygame import mixer
import pygame
import os
import time
import numpy as np

# -------------------------------
# Configurations
# -------------------------------
FS = 16000  # Sampling rate
TARGET_LANG = 'en'  # Target language for translation

# -------------------------------
# Load Whisper model
# -------------------------------
print("📝 Loading Whisper model... (this may take a while)")
model = whisper.load_model("medium")  # Good for multilingual

# -------------------------------
# Record audio until user presses Enter
# -------------------------------
def record_audio_manual():
    duration = input("Enter max duration in seconds (or press Enter for unlimited, Ctrl+C to stop): ")
    try:
        duration = int(duration)
    except:
        duration = None  # unlimited until Ctrl+C

    print("\n🎤 Speak now! Press Ctrl+C to stop recording.")

    if duration:
        print(f"⏱ Recording for {duration} seconds...")
        audio = sd.rec(int(duration * FS), samplerate=FS, channels=1, dtype='float32')
        sd.wait()
    else:
        # unlimited recording until Ctrl+C
        audio = []
        try:
            while True:
                chunk = sd.rec(int(FS * 1), samplerate=FS, channels=1, dtype='float32')  # 1 second chunks
                sd.wait()
                audio.append(chunk)
        except KeyboardInterrupt:
            print("\n🛑 Recording stopped manually.")

        audio = np.concatenate(audio, axis=0)

    filename = f"input_{int(time.time())}.wav"
    write(filename, FS, (audio * 32767).astype(np.int16))
    print("🛑 Recording saved.")
    return filename

# -------------------------------
# Transcribe audio
# -------------------------------
def transcribe(audio_file):
    print(f"📝 Transcribing {audio_file} ...")
    result = model.transcribe(audio_file)
    text = result["text"].strip()
    lang = result["language"]
    print("Language detected:", lang)
    print("Original text:", text if text else "(no speech detected)")
    return text, lang

# -------------------------------
# Translate text
# -------------------------------
def translate_text(text, target_lang=TARGET_LANG):
    if not text:
        return ""
    translated = GoogleTranslator(source='auto', target=target_lang).translate(text)
    print("Translated text:", translated)
    return translated

# -------------------------------
# Convert text to speech
# -------------------------------
def text_to_speech(text, lang=TARGET_LANG):
    if not text.strip():
        print("⚠ No speech detected, skipping TTS.")
        return None
    filename = f"output_{int(time.time())}.mp3"
    tts = gTTS(text=text, lang=lang)
    tts.save(filename)
    return filename

# -------------------------------
# Play audio safely
# -------------------------------
def play_audio(file):
    pygame.init()
    mixer.init()
    try:
        mixer.music.load(file)
        mixer.music.play()
        clock = pygame.time.Clock()
        while mixer.music.get_busy():
            clock.tick(10)
        mixer.music.stop()
        mixer.music.unload()
    finally:
        mixer.quit()
        pygame.quit()
        if os.path.exists(file):
            os.remove(file)

# -------------------------------
# Main loop
# -------------------------------
def process_audio():
    print("💬 Speech-to-Speech (Ctrl+C to stop)")
    try:
        while True:
            audio_file = record_audio_manual()
            text, lang = transcribe(audio_file)

            if text and lang != TARGET_LANG:
                translated_text = translate_text(text, target_lang=TARGET_LANG)
            else:
                translated_text = text

            tts_file = text_to_speech(translated_text, lang=TARGET_LANG)

            if tts_file:
                print("▶ Playing output ...")
                play_audio(tts_file)

            if os.path.exists(audio_file):
                os.remove(audio_file)

            print("\n--- Ready for next paragraph ---\n")

    except KeyboardInterrupt:
        print("\n🛑 Stopped by user.")

if __name__ == "__main__":
    process_audio()