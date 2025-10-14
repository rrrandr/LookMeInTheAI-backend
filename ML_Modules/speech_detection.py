import numpy as np
import torch
from silero_vad import load_silero_vad

model = load_silero_vad()


def int2float(sound):
    """Converts int16 numpy array to float32."""
    abs_max = np.abs(sound).max()
    sound = sound.astype('float32')
    if abs_max > 0:
        sound /= abs_max
    return sound


def process_audio_chunk(audio_chunk, rate=16000):
    """Processes a single audio chunk (with exactly 512 samples)."""
    audio_int16 = np.frombuffer(audio_chunk, dtype=np.int16)
    audio_float32 = int2float(audio_int16)
    
    # Pass the audio data to the Silero VAD model
    confidence = model(torch.from_numpy(audio_float32), rate).item()
    return confidence > 0.8


def speech_recognition(audio, rate):
    """Handles incoming audio data and processes it in chunks."""
    chunk_size = 512  # Expected chunk size for 16000 Hz sample rate
    audio_int16 = np.frombuffer(audio, dtype=np.int16)

    # Handle chunks that are larger than 512 samples
    if len(audio_int16) % chunk_size != 0:
        remainder = len(audio_int16) % chunk_size
        audio_int16 = np.pad(audio_int16, (0, chunk_size - remainder), 'constant')

    is_speaking = False
    # Split the audio into chunks of 512 samples
    for i in range(0, len(audio_int16), chunk_size):
        chunk = audio_int16[i:i + chunk_size].tobytes()
        is_speaking = process_audio_chunk(chunk, rate)
        if is_speaking:
            break  # Stop if speech is detected

    return is_speaking 
