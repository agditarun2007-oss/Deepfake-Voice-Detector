import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

# ✅ Correct based on your training output
classes = ['fake', 'real']

# Load model
model = tf.keras.models.load_model("output/deepfake_model.h5")

def audio_to_spec(file):
    y, sr = librosa.load(file, sr=22050)
    spec = librosa.feature.melspectrogram(y=y, sr=sr)
    spec_db = librosa.power_to_db(spec, ref=np.max)

    plt.figure(figsize=(3,3))
    librosa.display.specshow(spec_db, sr=sr)
    plt.axis('off')
    plt.savefig("output/test.png", bbox_inches='tight', pad_inches=0)
    plt.close()

def predict(file):
    audio_to_spec(file)

    img = tf.keras.preprocessing.image.load_img("output/test.png", target_size=(128,128))
    img = tf.keras.preprocessing.image.img_to_array(img)
    img = np.expand_dims(img, axis=0) / 255.0

    prediction = model.predict(img)

    # 🔥 DEBUG (IMPORTANT - see what model thinks)
    print("Raw Prediction:", prediction)

    predicted_index = np.argmax(prediction)
    predicted_class = classes[predicted_index]
    confidence = prediction[0][predicted_index] * 100

    if predicted_class == 'fake':
        print(f"🚨 AI Generated Voice ({confidence:.2f}%)")
    else:
        print(f"✅ Human Voice ({confidence:.2f}%)")

# Test
predict("data/sample.wav")