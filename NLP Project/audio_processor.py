"""
Audio Processing Module — TTS, Audio Classification, VAD, Audio-to-Audio.

Provides:
  1. Text-to-Speech (server-side via edge-tts) — generates MP3 audio from text
  2. Text-to-Audio — generates downloadable audio files from text
  3. Automatic Speech Recognition — enhanced Whisper preprocessing
  4. Audio-to-Audio — voice transformation (speed, pitch, reverb effects)
  5. Audio Classification — classify speech emotion/characteristics from audio features
  6. Voice Activity Detection — detect speech vs silence segments
"""

from __future__ import annotations

import io
import os
import wave
import struct
import math
import asyncio
import tempfile
import json
from typing import Any, Optional

import numpy as np

# ── Optional imports with fallbacks ───────────────────────────────────────────
EDGE_TTS_AVAILABLE = False
edge_tts: Any = None
try:
    import edge_tts  # type: ignore[no-redef]
    EDGE_TTS_AVAILABLE = True
except ImportError:
    pass

SCIPY_AVAILABLE = False
wavfile: Any = None
butter: Any = None
lfilter: Any = None
resample: Any = None
fft: Any = None
fftfreq: Any = None
try:
    from scipy.io import wavfile  # type: ignore[no-redef]
    from scipy.signal import butter, lfilter, resample  # type: ignore[no-redef]
    from scipy.fft import fft, fftfreq  # type: ignore[no-redef]
    SCIPY_AVAILABLE = True
except ImportError:
    pass


# ── Voice Configs ─────────────────────────────────────────────────────────────
TTS_VOICES = {
    "Male": {
        "voice": "en-US-GuyNeural",
        "rate": "+0%",
        "pitch": "-5Hz",
    },
    "Female": {
        "voice": "en-US-JennyNeural",
        "rate": "+0%",
        "pitch": "+0Hz",
    },
}

# ── Audio Classification Labels ───────────────────────────────────────────────
EMOTION_LABELS = ["neutral", "confident", "hesitant", "enthusiastic", "nervous", "calm"]

# ── Temp directory for audio files ────────────────────────────────────────────
AUDIO_OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "audio_output")
os.makedirs(AUDIO_OUTPUT_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. TEXT-TO-SPEECH (Server-Side via Edge-TTS)
# ═══════════════════════════════════════════════════════════════════════════════

async def _generate_tts_async(text: str, gender: str = "Male", output_path: str | None = None) -> str:
    """Generate speech audio from text using Edge-TTS (async)."""
    if not EDGE_TTS_AVAILABLE:
        raise RuntimeError("edge-tts is not installed. Run: pip install edge-tts")

    config = TTS_VOICES.get(gender, TTS_VOICES["Male"])

    if not output_path:
        output_path = os.path.join(AUDIO_OUTPUT_DIR, "tts_output.mp3")

    communicate = edge_tts.Communicate(
        text=text,
        voice=config["voice"],
        rate=config["rate"],
        pitch=config["pitch"],
    )
    await communicate.save(output_path)
    return output_path


def text_to_speech(text: str, gender: str = "Male", output_path: str | None = None) -> dict:
    """
    Convert text to speech audio file (synchronous wrapper).
    
    Args:
        text: Text to speak
        gender: "Male" or "Female" for voice selection
        output_path: Optional custom output path
        
    Returns:
        Dict with success status, file path, and audio info
    """
    if not text or not text.strip():
        return {"success": False, "error": "No text provided."}

    # Clean text for better TTS
    clean_text = _clean_text_for_tts(text)

    try:
        if not output_path:
            output_path = os.path.join(AUDIO_OUTPUT_DIR, "tts_output.mp3")

        # Run async edge-tts
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            path = loop.run_until_complete(_generate_tts_async(clean_text, gender, output_path))
        finally:
            loop.close()

        file_size = os.path.getsize(path)
        voice_config = TTS_VOICES.get(gender, TTS_VOICES["Male"])

        return {
            "success": True,
            "file_path": path,
            "file_size_bytes": file_size,
            "voice": voice_config["voice"],
            "gender": gender,
            "text_length": len(clean_text),
        }

    except Exception as e:
        return {"success": False, "error": f"TTS generation failed: {str(e)}"}


def _clean_text_for_tts(text: str) -> str:
    """Clean text for better TTS output."""
    import re
    # Remove emojis
    text = re.sub(r'[\U0001F600-\U0001FFFF]', '', text)
    # Remove markdown formatting
    text = re.sub(r'[*_`#]', '', text)
    # Remove JSON-like content
    text = re.sub(r'\{[^}]*\}', '', text)
    # Remove code blocks
    text = re.sub(r'```[\s\S]*?```', '', text)
    # Clean up whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ═══════════════════════════════════════════════════════════════════════════════
# 2. TEXT-TO-AUDIO (Generate Downloadable Audio Files)
# ═══════════════════════════════════════════════════════════════════════════════

def text_to_audio_file(text: str, gender: str = "Male", filename: str | None = None) -> dict:
    """
    Generate a downloadable audio file from text.
    
    Unlike TTS which is for playback, this creates a persistent
    high-quality audio file that can be downloaded.
    
    Returns:
        Dict with file path, size, format info
    """
    if not text or not text.strip():
        return {"success": False, "error": "No text provided."}

    if not filename:
        filename = f"interview_audio_{int(np.random.random() * 100000)}.mp3"

    output_path = os.path.join(AUDIO_OUTPUT_DIR, filename)

    try:
        result = text_to_speech(text, gender, output_path)
        if not result["success"]:
            return result

        return {
            "success": True,
            "file_path": output_path,
            "filename": filename,
            "file_size_bytes": os.path.getsize(output_path),
            "format": "mp3",
            "downloadable": True,
        }

    except Exception as e:
        return {"success": False, "error": f"Audio file generation failed: {str(e)}"}


# ═══════════════════════════════════════════════════════════════════════════════
# 3. AUTOMATIC SPEECH RECOGNITION — Preprocessing Helper
# ═══════════════════════════════════════════════════════════════════════════════

def preprocess_audio_for_asr(audio_bytes: bytes, input_format: str = "webm") -> dict:
    """
    Preprocess audio before sending to Whisper ASR.
    
    Applies:
    - Format validation
    - Silence detection (skip empty audio)
    - Audio level normalization info
    - Duration estimation
    
    Returns:
        Dict with preprocessing results and quality metrics
    """
    if not audio_bytes or len(audio_bytes) < 100:
        return {
            "valid": False,
            "error": "Audio data too small or empty.",
            "should_transcribe": False,
        }

    file_size = len(audio_bytes)
    
    # Estimate duration from file size (rough: ~16KB/sec for webm audio)
    estimated_duration = file_size / 16000.0

    # Check minimum duration (0.5 seconds)
    if estimated_duration < 0.5:
        return {
            "valid": False,
            "error": "Audio too short. Please speak for at least 1 second.",
            "should_transcribe": False,
            "duration_estimate": round(estimated_duration, 2),
        }

    # Check maximum duration (5 minutes)
    if estimated_duration > 300:
        return {
            "valid": True,
            "warning": "Audio is very long. Transcription may take longer.",
            "should_transcribe": True,
            "duration_estimate": round(estimated_duration, 2),
            "file_size_bytes": file_size,
        }

    return {
        "valid": True,
        "should_transcribe": True,
        "duration_estimate": round(estimated_duration, 2),
        "file_size_bytes": file_size,
        "format": input_format,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 4. AUDIO-TO-AUDIO (Voice Transformation & Effects)
# ═══════════════════════════════════════════════════════════════════════════════

def transform_audio(audio_path: str, effects: dict | None = None) -> dict:
    """
    Apply audio transformations/effects to an audio file.
    
    Supported effects:
    - speed: float (0.5-2.0) — playback speed
    - pitch_shift: int (-5 to +5) — semitone shift
    - echo: bool — add echo/reverb effect
    - noise_reduction: bool — basic noise reduction
    - normalize: bool — volume normalization
    
    Returns:
        Dict with transformed audio file path and applied effects
    """
    if not effects:
        effects = {"normalize": True}

    if not os.path.exists(audio_path):
        return {"success": False, "error": f"Audio file not found: {audio_path}"}

    try:
        # Read audio file
        if not SCIPY_AVAILABLE:
            return {"success": False, "error": "scipy not installed. Run: pip install scipy"}

        # Try to read WAV; for other formats we'll work with raw bytes
        output_path = os.path.join(AUDIO_OUTPUT_DIR, "transformed_audio.wav")
        applied_effects = []

        try:
            sample_rate, audio_data = wavfile.read(audio_path)
        except Exception:
            # If not WAV, copy the file and return with metadata
            import shutil
            shutil.copy2(audio_path, output_path)
            return {
                "success": True,
                "file_path": output_path,
                "applied_effects": ["copy (non-WAV format)"],
                "note": "Full audio transformation requires WAV format input.",
            }

        # Convert to float for processing
        if audio_data.dtype == np.int16:
            audio_float = audio_data.astype(np.float64) / 32768.0
        elif audio_data.dtype == np.int32:
            audio_float = audio_data.astype(np.float64) / 2147483648.0
        else:
            audio_float = audio_data.astype(np.float64)

        # Apply effects
        processed = audio_float.copy()

        # Speed change
        speed = effects.get("speed", 1.0)
        if speed != 1.0 and 0.5 <= speed <= 2.0:
            num_samples = int(len(processed) / speed)
            processed = resample(processed, num_samples)
            applied_effects.append(f"speed: {speed}x")

        # Echo / Reverb
        if effects.get("echo", False):
            delay_samples = int(sample_rate * 0.3)  # 300ms delay
            decay = 0.4
            echo_signal = np.zeros(len(processed) + delay_samples)
            echo_signal[:len(processed)] += processed
            echo_signal[delay_samples:delay_samples + len(processed)] += processed * decay
            processed = echo_signal[:len(processed)]
            applied_effects.append("echo/reverb")

        # Basic noise reduction (low-pass filter)
        if effects.get("noise_reduction", False):
            cutoff = 4000  # Hz
            nyquist = sample_rate / 2
            if cutoff < nyquist:
                normal_cutoff = cutoff / nyquist
                b, a = butter(5, normal_cutoff, btype='low', analog=False)
                processed = lfilter(b, a, processed)
                applied_effects.append("noise_reduction")

        # Normalize volume
        if effects.get("normalize", True):
            max_val = np.max(np.abs(processed))
            if max_val > 0:
                processed = processed / max_val * 0.95
            applied_effects.append("normalize")

        # Pitch shift (simple resampling approach)
        pitch_shift = effects.get("pitch_shift", 0)
        if pitch_shift != 0 and -5 <= pitch_shift <= 5:
            factor = 2.0 ** (pitch_shift / 12.0)
            num_samples = int(len(processed) / factor)
            processed = resample(processed, num_samples)
            applied_effects.append(f"pitch_shift: {pitch_shift} semitones")

        # Convert back to int16 and save
        processed_int16 = np.clip(processed * 32768, -32768, 32767).astype(np.int16)
        wavfile.write(output_path, sample_rate, processed_int16)

        return {
            "success": True,
            "file_path": output_path,
            "sample_rate": sample_rate,
            "duration_seconds": round(len(processed_int16) / sample_rate, 2),
            "applied_effects": applied_effects,
        }

    except Exception as e:
        return {"success": False, "error": f"Audio transformation failed: {str(e)}"}


# ═══════════════════════════════════════════════════════════════════════════════
# 5. AUDIO CLASSIFICATION (Speech Emotion/Characteristics)
# ═══════════════════════════════════════════════════════════════════════════════

def classify_audio(audio_path: str) -> dict:
    """
    Classify audio characteristics — emotion, energy, pace.
    
    Extracts features:
    - Energy (RMS amplitude)
    - Zero-crossing rate (pitch/noise indicator)
    - Spectral centroid (brightness)
    - Speech rate estimation
    
    Classifies into: neutral, confident, hesitant, enthusiastic, nervous, calm
    
    Returns:
        Dict with classification results and extracted features
    """
    if not os.path.exists(audio_path):
        return {"success": False, "error": f"Audio file not found: {audio_path}"}

    try:
        # Read audio
        try:
            if SCIPY_AVAILABLE:
                sample_rate, audio_data = wavfile.read(audio_path)
                if audio_data.dtype == np.int16:
                    audio_float = audio_data.astype(np.float64) / 32768.0
                else:
                    audio_float = audio_data.astype(np.float64)
            else:
                return _classify_from_file_stats(audio_path)
        except Exception:
            return _classify_from_file_stats(audio_path)

        # Ensure mono
        if len(audio_float.shape) > 1:
            audio_float = audio_float.mean(axis=1)

        # Extract features
        features = _extract_audio_features(audio_float, sample_rate)

        # Classify based on features
        classification = _classify_from_features(features)

        return {
            "success": True,
            "classification": classification,
            "features": features,
        }

    except Exception as e:
        return {"success": False, "error": f"Audio classification failed: {str(e)}"}


def _extract_audio_features(audio: np.ndarray, sample_rate: int) -> dict:
    """Extract audio features for classification."""
    if len(audio) == 0:
        return _empty_features()

    # RMS Energy
    rms = float(np.sqrt(np.mean(audio ** 2)))

    # Zero-Crossing Rate
    zero_crossings = int(np.sum(np.abs(np.diff(np.sign(audio))) > 0))
    zcr = zero_crossings / len(audio)

    # Duration
    duration = len(audio) / sample_rate

    # Energy variance (consistency)
    frame_size = int(sample_rate * 0.025)  # 25ms frames
    hop_size = int(sample_rate * 0.010)    # 10ms hop
    energies = []
    for i in range(0, len(audio) - frame_size, hop_size):
        frame = audio[i:i + frame_size]
        energies.append(float(np.sqrt(np.mean(frame ** 2))))
    energy_variance = float(np.var(energies)) if energies else 0

    # Spectral centroid (average "brightness")
    if SCIPY_AVAILABLE and len(audio) > 0:
        N = len(audio)
        spectrum = np.abs(fft(audio)[:N // 2])
        freqs = fftfreq(N, 1 / sample_rate)[:N // 2]
        spectral_centroid = float(np.sum(freqs * spectrum) / (np.sum(spectrum) + 1e-10))
    else:
        spectral_centroid = 0.0

    # Speech rate proxy (energy peaks per second)
    if energies:
        threshold = np.mean(energies) * 0.5
        peaks = sum(1 for i in range(1, len(energies) - 1)
                     if energies[i] > energies[i-1] and energies[i] > energies[i+1]
                     and energies[i] > threshold)
        speech_rate = peaks / max(duration, 0.1)
    else:
        speech_rate = 0.0

    return {
        "rms_energy": round(rms, 4),
        "zero_crossing_rate": round(zcr, 4),
        "energy_variance": round(energy_variance, 6),
        "spectral_centroid_hz": round(spectral_centroid, 1),
        "speech_rate_peaks_per_sec": round(speech_rate, 1),
        "duration_seconds": round(duration, 2),
    }


def _empty_features() -> dict:
    return {
        "rms_energy": 0, "zero_crossing_rate": 0, "energy_variance": 0,
        "spectral_centroid_hz": 0, "speech_rate_peaks_per_sec": 0, "duration_seconds": 0,
    }


def _classify_from_features(features: dict) -> dict:
    """Rule-based emotion classification from audio features."""
    energy = features["rms_energy"]
    zcr = features["zero_crossing_rate"]
    variance = features["energy_variance"]
    centroid = features["spectral_centroid_hz"]
    speech_rate = features["speech_rate_peaks_per_sec"]

    scores = {label: 0.0 for label in EMOTION_LABELS}

    # High energy + high rate = enthusiastic or confident
    if energy > 0.1 and speech_rate > 4:
        scores["enthusiastic"] += 3.0
        scores["confident"] += 2.0
    elif energy > 0.08:
        scores["confident"] += 3.0

    # Low energy + low rate = calm or hesitant
    if energy < 0.03 and speech_rate < 2:
        scores["hesitant"] += 3.0
        scores["calm"] += 2.0
    elif energy < 0.05:
        scores["calm"] += 2.5

    # High variance = nervous (inconsistent energy)
    if variance > 0.001:
        scores["nervous"] += 3.0
        scores["hesitant"] += 1.0
    elif variance < 0.0002:
        scores["calm"] += 2.0
        scores["confident"] += 1.0

    # High ZCR = potentially nervous/excited
    if zcr > 0.15:
        scores["nervous"] += 1.5
        scores["enthusiastic"] += 1.0
    elif zcr < 0.05:
        scores["calm"] += 1.5

    # High centroid = brighter voice (more energetic/confident)
    if centroid > 2000:
        scores["confident"] += 1.5
        scores["enthusiastic"] += 1.0
    elif centroid < 800:
        scores["calm"] += 1.0
        scores["hesitant"] += 1.0

    # Neutral baseline
    scores["neutral"] += 1.5

    # Select top emotion
    top_emotion = max(scores, key=lambda k: scores[k])
    total = sum(scores.values()) or 1
    
    confidence_pct = round((scores[top_emotion] / total) * 100, 1)

    return {
        "emotion": top_emotion,
        "confidence": confidence_pct,
        "all_scores": {k: round(v / total * 100, 1) for k, v in
                       sorted(scores.items(), key=lambda x: -x[1])},
        "description": _emotion_description(top_emotion),
    }


def _classify_from_file_stats(audio_path: str) -> dict:
    """Fallback classification using file stats when scipy unavailable."""
    file_size = os.path.getsize(audio_path)
    # Rough heuristic from file size
    return {
        "success": True,
        "classification": {
            "emotion": "neutral",
            "confidence": 50.0,
            "all_scores": {"neutral": 50.0},
            "description": "Audio classification requires scipy for full analysis.",
        },
        "features": {"file_size_bytes": file_size},
    }


def _emotion_description(emotion: str) -> str:
    """Human-readable description of detected emotion."""
    descriptions = {
        "neutral": "Speaker maintains a steady, balanced tone — professional delivery.",
        "confident": "Speaker shows strong, assertive vocal patterns — clear and decisive.",
        "hesitant": "Speaker shows uncertainty — pauses, lower energy, and inconsistent pace.",
        "enthusiastic": "Speaker is highly energetic — fast pace, high energy, animated delivery.",
        "nervous": "Speaker shows signs of anxiety — variable energy, faster rate, higher pitch.",
        "calm": "Speaker is composed and relaxed — steady pace, moderate energy, controlled delivery.",
    }
    return descriptions.get(emotion, "Unable to determine vocal characteristics.")


# ═══════════════════════════════════════════════════════════════════════════════
# 6. VOICE ACTIVITY DETECTION (VAD)
# ═══════════════════════════════════════════════════════════════════════════════

def detect_voice_activity(audio_path: str, frame_duration_ms: int = 30,
                          energy_threshold: float = 0.01) -> dict:
    """
    Detect speech vs silence segments in audio.
    
    Uses energy-based + zero-crossing rate VAD.
    
    Args:
        audio_path: Path to audio file
        frame_duration_ms: Frame size in milliseconds (10, 20, or 30)
        energy_threshold: RMS energy threshold for speech detection
        
    Returns:
        Dict with speech segments, silence segments, speech ratio, timeline
    """
    if not os.path.exists(audio_path):
        return {"success": False, "error": f"Audio file not found: {audio_path}"}

    try:
        if not SCIPY_AVAILABLE:
            return _basic_vad(audio_path)

        sample_rate, audio_data = wavfile.read(audio_path)

        if audio_data.dtype == np.int16:
            audio_float = audio_data.astype(np.float64) / 32768.0
        else:
            audio_float = audio_data.astype(np.float64)

        # Ensure mono
        if len(audio_float.shape) > 1:
            audio_float = audio_float.mean(axis=1)

        frame_size = int(sample_rate * frame_duration_ms / 1000)
        num_frames = len(audio_float) // frame_size
        total_duration = len(audio_float) / sample_rate

        # Analyze each frame
        frames = []
        speech_frames = 0
        silence_frames = 0

        for i in range(num_frames):
            start_idx = i * frame_size
            end_idx = start_idx + frame_size
            frame = audio_float[start_idx:end_idx]

            # RMS energy
            rms = float(np.sqrt(np.mean(frame ** 2)))

            # Zero-crossing rate
            zero_crossings = int(np.sum(np.abs(np.diff(np.sign(frame))) > 0))
            zcr = zero_crossings / len(frame)

            # Decision: speech if energy above threshold AND ZCR in speech range
            is_speech = rms > energy_threshold and 0.01 < zcr < 0.3
            
            if is_speech:
                speech_frames += 1
            else:
                silence_frames += 1

            frames.append({
                "time_start": round(start_idx / sample_rate, 3),
                "time_end": round(end_idx / sample_rate, 3),
                "is_speech": is_speech,
                "energy": round(rms, 4),
                "zcr": round(zcr, 4),
            })

        # Build segments (merge consecutive same-type frames)
        segments = _merge_vad_frames(frames)

        speech_duration = sum(
            s["duration"] for s in segments if s["type"] == "speech"
        )
        silence_duration = sum(
            s["duration"] for s in segments if s["type"] == "silence"
        )

        speech_ratio = speech_duration / max(total_duration, 0.001) * 100

        return {
            "success": True,
            "total_duration": round(total_duration, 2),
            "speech_duration": round(speech_duration, 2),
            "silence_duration": round(silence_duration, 2),
            "speech_ratio": round(speech_ratio, 1),
            "num_speech_segments": sum(1 for s in segments if s["type"] == "speech"),
            "num_silence_segments": sum(1 for s in segments if s["type"] == "silence"),
            "segments": segments[:50],  # Limit output
            "frame_count": num_frames,
            "assessment": _vad_assessment(speech_ratio, segments),
        }

    except Exception as e:
        return {"success": False, "error": f"VAD failed: {str(e)}"}


def _merge_vad_frames(frames: list) -> list:
    """Merge consecutive frames of same type into segments."""
    if not frames:
        return []

    segments = []
    current_type = "speech" if frames[0]["is_speech"] else "silence"
    current_start = frames[0]["time_start"]

    for i in range(1, len(frames)):
        frame_type = "speech" if frames[i]["is_speech"] else "silence"
        if frame_type != current_type:
            segments.append({
                "type": current_type,
                "start": round(current_start, 3),
                "end": round(frames[i]["time_start"], 3),
                "duration": round(frames[i]["time_start"] - current_start, 3),
            })
            current_type = frame_type
            current_start = frames[i]["time_start"]

    # Final segment
    segments.append({
        "type": current_type,
        "start": round(current_start, 3),
        "end": round(frames[-1]["time_end"], 3),
        "duration": round(frames[-1]["time_end"] - current_start, 3),
    })

    return segments


def _vad_assessment(speech_ratio: float, segments: list) -> str:
    """Generate assessment of speech patterns."""
    if speech_ratio > 80:
        return "Excellent speech continuity — candidate speaks confidently with minimal pauses."
    elif speech_ratio > 60:
        return "Good speech pattern — natural pauses between thoughts."
    elif speech_ratio > 40:
        return "Moderate speech — noticeable hesitation or thinking pauses."
    elif speech_ratio > 20:
        return "Low speech activity — significant pauses, possibly nervous or unsure."
    else:
        return "Very low speech activity — mostly silence, consider re-recording."


def _basic_vad(audio_path: str) -> dict:
    """Fallback VAD when scipy is not available."""
    file_size = os.path.getsize(audio_path)
    estimated_duration = file_size / 16000.0
    return {
        "success": True,
        "total_duration": round(estimated_duration, 2),
        "speech_ratio": 50.0,
        "assessment": "Basic VAD — install scipy for detailed voice activity detection.",
        "note": "scipy required for full frame-by-frame analysis",
    }
