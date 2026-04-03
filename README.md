📝 📌 PROJECT DESCRIPTION

Real-Time Deepfake Voice Detector is a deep learning-based system designed to identify whether an audio clip is human speech or AI-generated (deepfake).

With the rapid advancement of voice cloning technologies, detecting synthetic audio has become critical for preventing cyber threats such as voice phishing (vishing). This system analyzes audio signals by converting them into spectrogram representations and uses a Convolutional Neural Network (CNN) to detect subtle spectral patterns that are often invisible to the human ear.

The application supports both file upload and live microphone input, making it interactive and suitable for real-time demonstrations.

🏗️ 📊 ARCHITECTURE
🔁 Pipeline Overview
Audio Input (Upload / Mic)
        ↓
Preprocessing (Librosa)
        ↓
Mel Spectrogram Generation
        ↓
Image Conversion (128x128)
        ↓
CNN Model (TensorFlow/Keras)
        ↓
Prediction (Real / Fake)
        ↓
Confidence Score + UI Display
🧠 Model Architecture (CNN)
Conv2D → ReLU → MaxPooling
Conv2D → ReLU → MaxPooling
Conv2D → ReLU → MaxPooling
Flatten
Dense Layer
Dropout (to reduce overfitting)
Output Layer (Softmax → 2 classes)
🧰 ⚙️ TECH STACK
🧠 AI / ML
TensorFlow / Keras
Convolutional Neural Networks (CNN)
🎧 Audio Processing
Librosa
NumPy
📊 Visualization
Matplotlib
🌐 Frontend / UI
Streamlit
🎤 Input Handling
sounddevice
scipy


⚙️ 🛠️ SETUP INSTRUCTIONS
1️⃣ Clone the Repository
```
git clone https://github.com/agditarun2007-oss/Deepfake-Voice-Detector.git
cd deepfake_detector
```

2️⃣ Install Dependencies
```
pip install streamlit librosa matplotlib numpy tensorflow sounddevice scipy
```

3️⃣ Run the Application
```
streamlit run app.py
```

4️⃣ Usage
* Upload a .wav file OR
* Record live audio using microphone
* Click Analyze Audio

View:
* Prediction (Real / Fake)
* Confidence score
* Spectrogram visualization