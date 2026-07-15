# /// script
# dependencies = [
#   "fastapi",
#   "uvicorn",
#   "python-multipart",
#   "faster-whisper",
#   "librosa",
#   "soundfile",
#   "numpy",
#   "scipy",
# ]
# ///

"""
main.py

FastAPI server designed to analyze English speech specifically spoken by Keralites 
(Malayalam native speakers) and score it for "SpeakClear.in".
"""

import os
import tempfile
import traceback
import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel
from scipy.signal import butter, lfilter

import diagnostics

# Global Whisper model cache
whisper_model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global whisper_model
    print("Loading faster-whisper model (tiny.en)...")
    # Using tiny.en for fast CPU execution
    whisper_model = WhisperModel("tiny.en", device="cpu", compute_type="int8", cpu_threads=2)
    print("Model loaded successfully!")
    yield
    # Cleanup if needed
    whisper_model = None

app = FastAPI(
    title="SpeakClear.in Malayalam-Accented English Speech Analyzer",
    version="1.0.0",
    lifespan=lifespan
)

# CORS configuration allowing all origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

def check_acoustic_retroflexion(y_word, sr=16000) -> bool:
    """
    Acoustically estimates if alveolar 't' or 'd' is pronounced as a retroflex stop (ഠ/ഡ).
    Applies high-pass filter to locate the burst onset, and calculates the spectral centroid.
    """
    try:
        # Word segment must have enough samples (at least 50 ms)
        if len(y_word) < int(sr * 0.05):
            return False
            
        # 1. High-pass filter above 1000 Hz to isolate plosive friction/burst energy
        b, a = butter(4, 1000 / (sr / 2), btype='high')
        y_hp = lfilter(b, a, y_word)
        
        # 2. Find the burst peak (maximum amplitude in high-pass signal)
        peak_idx = np.argmax(np.abs(y_hp))
        
        # 3. Extract a 30 ms window around the burst (5ms before, 25ms after)
        start_win = max(0, peak_idx - int(sr * 0.005))
        end_win = min(len(y_word), peak_idx + int(sr * 0.025))
        
        burst_slice = y_word[start_win:end_win]
        if len(burst_slice) < int(sr * 0.01):
            return False
            
        # 4. Compute spectral centroid of the burst slice
        import librosa
        centroids = librosa.feature.spectral_centroid(y=burst_slice, sr=sr, n_fft=min(len(burst_slice), 512))
        mean_centroid = np.mean(centroids)
        
        # Alveolar t/d typically has energy concentrated > 4000Hz (up to 8000Hz).
        # Retroflex t/d (ഠ/ഡ) has energy concentrated in lower-mid frequencies (2000Hz - 3800Hz).
        if 1500 <= mean_centroid <= 3800:
            return True
            
        return False
    except Exception:
        # Fallback on any digital signal processing error
        return False

@app.post("/analyze-speech")
async def analyze_speech(
    audio_file: UploadFile = File(...),
    target_text: str = Form(...)
):
    """
    POST endpoint to analyze speech.
    Accepts an audio file and practice target text.
    Transcribes the audio using faster-whisper, calculates pacing,
    and runs Keralite-accented English phonetic diagnostics.
    """
    # 1. Basic File Validation
    filename = audio_file.filename.lower()
    if not (filename.endswith('.wav') or filename.endswith('.mp3') or filename.endswith('.m4a')):
        raise HTTPException(
            status_code=400, 
            detail="Unsupported audio format. Only WAV, MP3, and M4A files are allowed."
        )

    # 2. Save Uploaded File Temporarily
    temp_dir = tempfile.gettempdir()
    suffix = os.path.splitext(audio_file.filename)[1]
    temp_file = tempfile.NamedTemporaryFile(dir=temp_dir, suffix=suffix, delete=False)
    temp_path = temp_file.name
    
    try:
        content = await audio_file.read()
        if len(content) == 0:
            raise HTTPException(status_code=400, detail="Audio file is empty.")
            
        temp_file.write(content)
        temp_file.close()
        
        # 3. Load Audio and Perform Silence/Short Validation
        import librosa
        try:
            y, sr = librosa.load(temp_path, sr=16000)
        except Exception as e:
            raise HTTPException(
                status_code=400, 
                detail=f"Failed to read or decode audio file: {str(e)}"
            )
            
        duration = len(y) / sr
        if duration < 0.5:
            raise HTTPException(
                status_code=400, 
                detail="Audio duration is too short. Minimum duration is 0.5 seconds."
            )
            
        # Calculate RMS energy to detect silent audio
        rms = np.sqrt(np.mean(y**2))
        if rms < 0.002:
            raise HTTPException(
                status_code=400, 
                detail="Audio is silent or contains only background noise."
            )
            
        # 4. Transcribe using faster-whisper
        segments, info = whisper_model.transcribe(y, beam_size=1, word_timestamps=True)
        segments = list(segments)
        
        transcribed_words = []
        full_transcription = []
        
        for segment in segments:
            full_transcription.append(segment.text)
            if segment.words:
                for w in segment.words:
                    transcribed_words.append({
                        "word": w.word.strip(),
                        "start": w.start,
                        "end": w.end,
                        "probability": w.probability
                    })
                    
        user_text = " ".join([w["word"] for w in transcribed_words])
        
        # 5. Run Rule-Based Phonetic Analysis (from diagnostics.py)
        # Create user index lookup for probabilities
        word_probs = {idx: w["probability"] for idx, w in enumerate(transcribed_words)}
        
        epenthesis_devs = diagnostics.detect_vowel_epenthesis(user_text, target_text)
        vw_devs = diagnostics.detect_vw_confusion(user_text, target_text)
        
        # Retroflexion - Dual Detection (Probability-based + Acoustic-based)
        retro_devs_prob = diagnostics.detect_retroflex_consonants(user_text, target_text, word_probs)
        retro_devs = []
        
        # Match probability-based retroflex detections with acoustic check
        alignment, target_word_list, user_word_list = diagnostics.align_words(target_text, user_text)
        
        for dev in retro_devs_prob:
            t_idx = dev["target_index"]
            # Find the corresponding user word segment in our transcribed words
            u_word_meta = None
            for align in alignment:
                if align["target_idx"] == t_idx and align["user_idx"] is not None:
                    u_word_meta = transcribed_words[align["user_idx"]]
                    break
            
            acoustic_confirmed = False
            if u_word_meta:
                start_sample = int(u_word_meta["start"] * sr)
                end_sample = int(u_word_meta["end"] * sr)
                y_word = y[start_sample:end_sample]
                # Run the acoustic check
                acoustic_confirmed = check_acoustic_retroflexion(y_word, sr)
                
            dev["detection_method"] = "confidence_score"
            if acoustic_confirmed:
                dev["detection_method"] = "confidence_score + acoustic_burst_centroid"
                
            retro_devs.append(dev)
            
        # Also run acoustic check on all target alveolar ('t'/'d') words that were successfully matched
        # to catch retroflexion even if Whisper is highly confident (e.g. context overrides)
        for align in alignment:
            t_word = align["target_word"]
            u_idx = align["user_idx"]
            
            if t_word and u_idx is not None and ('t' in t_word or 'd' in t_word):
                # Ensure we haven't already flagged it via probability check
                if not any(d["target_index"] == align["target_idx"] for d in retro_devs):
                    u_word_meta = transcribed_words[u_idx]
                    start_sample = int(u_word_meta["start"] * sr)
                    end_sample = int(u_word_meta["end"] * sr)
                    y_word = y[start_sample:end_sample]
                    
                    if check_acoustic_retroflexion(y_word, sr):
                        retro_devs.append({
                            "word": t_word,
                            "spoken": u_word_meta["word"],
                            "type": "retroflexion",
                            "pattern": f"Alveolar stop ('t'/'d') in '{t_word}' matched acoustically as retroflexed",
                            "target_index": align["target_idx"],
                            "confidence": u_word_meta["probability"],
                            "detection_method": "acoustic_burst_centroid_only"
                        })

        # 6. Calculate Speaking Pace (WPM) & Pacing Score
        pacing = diagnostics.calculate_pacing_score(len(transcribed_words), duration)
        
        # 7. Calculate Accent Accuracy Score (0-100)
        # Base accuracy is word alignment matching ratio
        import difflib
        cleaned_target = [diagnostics.clean_word(w) for w in target_text.split() if diagnostics.clean_word(w)]
        cleaned_user = [diagnostics.clean_word(w) for w in user_text.split() if diagnostics.clean_word(w)]
        
        match_ratio = difflib.SequenceMatcher(None, cleaned_target, cleaned_user).ratio()
        base_score = match_ratio * 100
        
        # Apply penalties for specific deviations
        epenthesis_penalty = len(epenthesis_devs) * 5.0
        vw_penalty = len(vw_devs) * 5.0
        retro_penalty = len(retro_devs) * 4.0
        
        total_penalty = epenthesis_penalty + vw_penalty + retro_penalty
        accent_accuracy = max(0.0, min(100.0, base_score - total_penalty))
        
        # 8. Word-by-Word Analysis Breakdown
        word_analysis = []
        for align in alignment:
            t_word = align["target_word"]
            u_idx = align["user_idx"]
            u_word = align["user_word"]
            
            prob = None
            if u_idx is not None:
                prob = transcribed_words[u_idx]["probability"]
                
            deviation_type = None
            # Check if this word index has a deviation
            if any(d["target_index"] == align["target_idx"] for d in epenthesis_devs):
                deviation_type = "epenthesis"
            elif any(d["target_index"] == align["target_idx"] for d in vw_devs):
                deviation_type = "vw_swap"
            elif any(d["target_index"] == align["target_idx"] for d in retro_devs):
                deviation_type = "retroflexion"
                
            word_analysis.append({
                "target_word": t_word,
                "user_word": u_word,
                "status": align["status"],
                "deviation_detected": deviation_type,
                "probability": prob
            })
            
        return {
            "success": True,
            "transcription": " ".join(full_transcription).strip(),
            "target_text": target_text,
            "duration_seconds": round(duration, 2),
            "speaking_pace_wpm": pacing["wpm"],
            "pacing_score": pacing["score"],
            "pacing_status": pacing["status"],
            "accent_accuracy": round(accent_accuracy, 1),
            "deviations": {
                "epenthesis": epenthesis_devs,
                "v_w_swap": vw_devs,
                "retroflexion": retro_devs
            },
            "word_analysis": word_analysis
        }
        
    except HTTPException as he:
        raise he
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Internal Server Error during speech analysis: {str(e)}"
        )
    finally:
        # Clean up temporary file
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass

if __name__ == "__main__":
    import uvicorn
    print("Starting SpeakClear.in Speech Analyzer Server...")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
