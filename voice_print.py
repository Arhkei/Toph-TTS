import torch
from TTS.api import TTS

print("Loading model (this may take a while)...")
device = "cpu"
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

speaker_wav_path = "Voice Data/Toph/Toph 6 seconds.wav"
print(f"Analyzing voiceprint from {speaker_wav_path}...")

# Calculate the voiceprint
gpt_cond_latent, speaker_embedding = tts.synthesizer.tts_model.get_conditioning_latents(audio_path=speaker_wav_path)

voiceprint_data = {
    "gpt_cond_latent": gpt_cond_latent,
    "speaker_embedding": speaker_embedding
}

# Save the voiceprint to a file
torch.save(voiceprint_data, "Voice Data/Voice Prints/toph.pth")

print("\nVoice print created")