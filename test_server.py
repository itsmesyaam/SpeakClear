# /// script
# dependencies = [
#   "fastapi",
#   "httpx",
#   "pytest",
#   "librosa",
#   "numpy",
#   "soundfile",
#   "scipy",
#   "faster-whisper",
#   "python-multipart",
# ]
# ///

"""
test_server.py

Automated test suite using FastAPI's TestClient to verify the functionality of 
the /analyze-speech endpoint, including error handling and scoring metrics.
"""

import io
import os
import tempfile
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

# Import the FastAPI application
from main import app

# Client will be instantiated in context manager to trigger lifespan events

def create_mock_audio(duration=1.0, sr=16000, silent=False):
    """
    Creates an in-memory WAV file containing a simple audio signal or silence.
    """
    if silent:
        y = np.zeros(int(sr * duration), dtype=np.float32)
    else:
        # A mix of high and low frequency tones to simulate speech sound
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        y = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 3000 * t)
        y = y.astype(np.float32)
        
    wav_io = io.BytesIO()
    sf.write(wav_io, y, sr, format='WAV', subtype='PCM_16')
    wav_io.seek(0)
    return wav_io

def test_file_format_validation(client):
    """
    Asserts that non-audio files (like text files) are rejected with a 400 Bad Request.
    """
    print("Testing file format validation...")
    response = client.post(
        "/analyze-speech",
        files={"audio_file": ("test.txt", io.BytesIO(b"dummy text content"), "text/plain")},
        data={"target_text": "Hello world"}
    )
    assert response.status_code == 400
    assert "Unsupported audio format" in response.json()["detail"]
    print("File format validation test passed!")

def test_short_audio_validation(client):
    """
    Asserts that extremely short audio (under 0.5s) is rejected with a 400 Bad Request.
    """
    print("Testing short audio validation...")
    # 0.2 seconds of sound
    audio_data = create_mock_audio(duration=0.2, silent=False)
    response = client.post(
        "/analyze-speech",
        files={"audio_file": ("test.wav", audio_data, "audio/wav")},
        data={"target_text": "Hello world"}
    )
    assert response.status_code == 400
    assert "Audio duration is too short" in response.json()["detail"]
    print("Short audio validation test passed!")

def test_silent_audio_validation(client):
    """
    Asserts that silent audio is rejected with a 400 Bad Request.
    """
    print("Testing silent audio validation...")
    # 1.5 seconds of absolute silence
    audio_data = create_mock_audio(duration=1.5, silent=True)
    response = client.post(
        "/analyze-speech",
        files={"audio_file": ("test.wav", audio_data, "audio/wav")},
        data={"target_text": "Hello world"}
    )
    assert response.status_code == 400
    assert "Audio is silent" in response.json()["detail"]
    print("Silent audio validation test passed!")

def test_successful_analysis_schema(client):
    """
    Asserts that a valid speech audio file returns the correct JSON response structure.
    """
    print("Testing successful speech analysis response schema...")
    # 2.0 seconds of audio signal
    audio_data = create_mock_audio(duration=2.0, silent=False)
    response = client.post(
        "/analyze-speech",
        files={"audio_file": ("test.wav", audio_data, "audio/wav")},
        data={"target_text": "Wednesday vitals at the job"}
    )
    
    assert response.status_code == 200
    json_data = response.json()
    
    # Check that required keys are in response
    assert json_data["success"] is True
    assert "transcription" in json_data
    assert "duration_seconds" in json_data
    assert "speaking_pace_wpm" in json_data
    assert "accent_accuracy" in json_data
    assert "deviations" in json_data
    assert "word_analysis" in json_data
    
    deviations = json_data["deviations"]
    assert "epenthesis" in deviations
    assert "v_w_swap" in deviations
    assert "retroflexion" in deviations
    
    print("Successful speech analysis schema test passed!")

if __name__ == "__main__":
    print("\n--- Running SpeakClear.in Server Test Suite ---")
    with TestClient(app) as client:
        test_file_format_validation(client)
        test_short_audio_validation(client)
        test_silent_audio_validation(client)
        test_successful_analysis_schema(client)
    print("\nAll tests completed successfully!")
