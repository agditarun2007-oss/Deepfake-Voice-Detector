from pydub import AudioSegment
import os

input_folder = "data/fake"
output_folder = "data/fake_split"

os.makedirs(output_folder, exist_ok=True)

for file in os.listdir(input_folder):
    if file.endswith(".wav"):
        audio = AudioSegment.from_wav(os.path.join(input_folder, file))
        length = len(audio)

        # split into 4-second chunks
        for i in range(0, length, 4000):
            chunk = audio[i:i+4000]

            if len(chunk) > 2000:  # skip very small clips
                chunk_name = f"{file[:-4]}_{i}.wav"
                chunk.export(os.path.join(output_folder, chunk_name), format="wav")

print("🔥 Done splitting all audio automatically!")