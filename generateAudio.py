import torch
from TTS.api import TTS
import sys
import os

device = "cpu"
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

try:
    voiceprint = torch.load("D:/Python/TTS/Voice Data/Voice Prints/toph.pth")
    gpt_cond_latent = voiceprint["gpt_cond_latent"]
    speaker_embedding = voiceprint["speaker_embedding"]
except FileNotFoundError:
    sys.exit("Error: Could not find 'toph_voiceprint.pth'")

speaker_wav_path_dummy = "Voice Data/Toph/Toph 6 seconds.wav"

if len(sys.argv) < 3:
    sys.exit("Error: Not enough arguments. Usage: python generateAudio.py \"<text>\" <output_filename>")

text_to_speak = sys.argv[1]
output_path = sys.argv[2]

print(f"Generating audio for: '{text_to_speak}'")

outputs = tts.synthesizer.tts_model.inference(
    text=text_to_speak,
    language="en",
    gpt_cond_latent=gpt_cond_latent,
    speaker_embedding=speaker_embedding,
    temperature=0.7,
    length_penalty=1.0,
    repetition_penalty=5.0,
    top_k=50,
    top_p=0.85,
)
wav = outputs["wav"]

tts.synthesizer.save_wav(wav=wav, path=output_path)
print(f"Audio generation complete. File saved to {output_path}")