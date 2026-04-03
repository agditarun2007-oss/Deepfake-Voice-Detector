import librosa

y, sr = librosa.load("data/sample.wav", sr=22050)
print("✅ Audio loaded successfully")
