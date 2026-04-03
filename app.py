import streamlit as st
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import sounddevice as sd
from scipy.io.wavfile import write

# 🔥 Page Config
st.set_page_config(page_title="Deepfake Voice Detector", page_icon="🎤", layout="centered")

# 🔥 Styling
st.markdown("""
<style>
.stButton>button {
    background-color: #4CAF50;
    color: white;
    border-radius: 10px;
    padding: 10px;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)

# 🔥 Title
st.markdown("<h1 style='text-align: center;'>🎤 Deepfake Voice Detector</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Detect AI-generated voices using Deep Learning</p>", unsafe_allow_html=True)

st.divider()

# 🔥 Load model
model = tf.keras.models.load_model("output/deepfake_model.h5")

# 🎯 Class order
classes = ['fake', 'real']

# 🎙 RECORD FUNCTION
def record_audio(filename="output/recorded.wav"):
    fs = 22050
    duration = 4

    st.info("🎙 Recording... Speak now!")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()

    write(filename, fs, audio)
    st.success("✅ Recording complete!")
    return filename

# 🔊 AUDIO → SPECTROGRAM
def audio_to_spec(file):
    y, sr = librosa.load(file, sr=22050)
    spec = librosa.feature.melspectrogram(y=y, sr=sr)
    spec_db = librosa.power_to_db(spec, ref=np.max)

    plt.figure(figsize=(3,3))
    librosa.display.specshow(spec_db, sr=sr, cmap='viridis')
    plt.axis('off')
    plt.savefig("output/test.png", bbox_inches='tight', pad_inches=0)
    plt.close()

# 🔥 SESSION STATE (FIXES VANISH ISSUE)
if "input_file" not in st.session_state:
    st.session_state.input_file = None

# 🔥 INPUT UI
st.subheader("🎧 Choose Input Method")

col1, col2 = st.columns(2)

with col1:
    uploaded = st.file_uploader("Upload .wav file", type=["wav"])
    if uploaded is not None:
        st.session_state.input_file = uploaded

with col2:
    if st.button("🎤 Record Audio"):
        st.session_state.input_file = record_audio()

# 🎯 Get stored file
input_file = st.session_state.input_file

# 🔍 PROCESS
if input_file is not None:

    st.divider()
    st.subheader("🔊 Audio Preview")
    st.audio(input_file)

    analyze = st.button("🔍 Analyze Audio")

    if analyze:

        with st.spinner("Analyzing audio..."):
            audio_to_spec(input_file)

            img = tf.keras.preprocessing.image.load_img("output/test.png", target_size=(128,128))
            img = tf.keras.preprocessing.image.img_to_array(img)
            img = np.expand_dims(img, axis=0) / 255.0

            prediction = model.predict(img)

        # 🔥 SHOW RAW OUTPUT
        st.write("Raw Prediction:", prediction)

        # 🔥 FIXED DECISION LOGIC
        fake_prob = prediction[0][0]
        real_prob = prediction[0][1]

        st.write(f"Fake Probability: {fake_prob:.4f}")
        st.write(f"Real Probability: {real_prob:.4f}")

        st.divider()

        if fake_prob > real_prob:
            confidence = min(fake_prob * 100, 99.5)
            st.error(f"🚨 AI Generated Voice\nConfidence: {confidence:.2f}%")
        else:
            confidence = min(real_prob * 100, 99.5)
            st.success(f"✅ Human Voice\nConfidence: {confidence:.2f}%")

        # 📊 Confidence bar
        st.progress(int(confidence))

        st.divider()

        # 📈 Spectrogram
        st.image("output/test.png", caption="Spectrogram Analysis", use_container_width=True)

        # 🧠 Explanation
        st.info("This AI model analyzes frequency patterns and detects synthetic artifacts in audio.")