import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# Paths
DATA_PATH = "data"
OUTPUT_PATH = "output"

def convert_folder(input_folder, output_folder):
    for file in os.listdir(input_folder):
        if file.endswith(".wav"):
            file_path = os.path.join(input_folder, file)

            try:
                y, sr = librosa.load(file_path, sr=22050)

                spec = librosa.feature.melspectrogram(y=y, sr=sr)
                spec_db = librosa.power_to_db(spec, ref=np.max)

                plt.figure(figsize=(3,3))
                librosa.display.specshow(spec_db, sr=sr, cmap='viridis')
                plt.axis('off')

                output_file = os.path.join(output_folder, file.replace(".wav", ".png"))
                plt.savefig(output_file, bbox_inches='tight', pad_inches=0)
                plt.close()

                print(f"✅ Converted: {file}")

            except Exception as e:
                print(f"❌ Error with {file}: {e}")

# Process real and fake folders
convert_folder(os.path.join(DATA_PATH, "real"), os.path.join(OUTPUT_PATH, "real"))
convert_folder(os.path.join(DATA_PATH, "fake"), os.path.join(OUTPUT_PATH, "fake"))

print("🔥 Dataset generation complete!")