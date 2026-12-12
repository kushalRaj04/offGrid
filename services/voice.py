from __future__ import annotations

import io
import os
import re
import threading
import time
import wave
from pathlib import Path
from typing import Any

import av
import numpy as np

# Enforce offline HuggingFace behavior before importing faster-whisper
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from faster_whisper import WhisperModel
from piper_tts import PiperVoice
from piper_tts.config import SynthesisConfig


def clean_text_for_speech(text: str) -> str:
    """Strip Markdown and LaTeX syntax so local TTS speaks clean natural prose."""
    cleaned = str(text or "")
    cleaned = re.sub(r"```[\s\S]*?```", " Code block omitted. ", cleaned)
    # Normalize common LaTeX math before stripping delimiters
    cleaned = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1 over \2", cleaned)
    cleaned = re.sub(r"\\sqrt\{([^{}]+)\}", r"square root of \1", cleaned)
    cleaned = (
        cleaned.replace("\\times", " times ")
        .replace("\\cdot", " times ")
        .replace("\\div", " divided by ")
        .replace("\\pm", " plus or minus ")
        .replace("\\approx", " approximately ")
        .replace("\\neq", " not equal to ")
        .replace("\\leq", " less than or equal to ")
        .replace("\\geq", " greater than or equal to ")
        .replace("\\pi", " pi ")
        .replace("\\infty", " infinity ")
    )
    cleaned = re.sub(r"\$\$([\s\S]*?)\$\$", r" \1 ", cleaned)
    cleaned = re.sub(r"(?<!\d)\$([^$\n]+?)\$", r" \1 ", cleaned)
    cleaned = re.sub(r"\\[\[\]()]", " ", cleaned)
    cleaned = re.sub(r"\\(?:text|mathrm|mathbf)\{([^{}]+)\}", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"^\|?[\s:-]+\|[\s|:-]*$", " ", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.replace("|", ", ")
    cleaned = re.sub(r"^#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*[-*+]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*>\s?", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"(\*\*|__|\*|_|~~)", "", cleaned)
    cleaned = re.sub(r"\[Source\s*\d+\]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > 4000:
        cut = cleaned[:4000]
        last_stop = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "), cut.rfind(" "))
        if last_stop > 2000:
            cleaned = cut[: last_stop + 1].strip()
        else:
            cleaned = cut.strip()
    return cleaned


def decode_audio_to_float32(raw_bytes: bytes, target_rate: int = 16000) -> tuple[np.ndarray, float]:
    """Decode browser-recorded audio (WebM/Opus, WAV, OGG, MP3) via PyAV to 16 kHz mono float32."""
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_rate)
    chunks: list[np.ndarray] = []

    with av.open(io.BytesIO(raw_bytes), mode="r") as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError("Uploaded file contains no audio stream.")
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))

    if not chunks:
        return np.zeros((0,), dtype=np.float32), 0.0

    audio = np.concatenate(chunks).astype(np.float32)
    duration_s = float(len(audio)) / float(target_rate)
    return audio, duration_s


class LocalVoiceService:
    """Thread-safe local Whisper STT and multi-voice Piper TTS manager."""

    def __init__(self, stt_model_dir: Path, tts_model_path: Path):
        self.stt_model_dir = Path(stt_model_dir)
        self.tts_model_path = Path(tts_model_path)
        self.tts_dir = self.tts_model_path.parent
        self._stt_lock = threading.Lock()
        self._tts_lock = threading.Lock()
        self._stt_model: WhisperModel | None = None
        self._tts_voices: dict[str, PiperVoice] = {}

    def list_tts_voices(self) -> list[dict[str, Any]]:
        voices: list[dict[str, Any]] = []
        if self.tts_dir.is_dir():
            for onnx_path in sorted(self.tts_dir.glob("*.onnx")):
                voices.append(
                    {
                        "id": onnx_path.stem,
                        "name": onnx_path.stem.replace("_", " ").replace("-", " · "),
                        "path": str(onnx_path),
                        "default": onnx_path.resolve() == self.tts_model_path.resolve(),
                    }
                )
        if not voices and self.tts_model_path.is_file():
            voices.append(
                {
                    "id": self.tts_model_path.stem,
                    "name": self.tts_model_path.stem,
                    "path": str(self.tts_model_path),
                    "default": True,
                }
            )
        return voices

    def _resolve_tts_path(self, voice_id: str | None = None) -> Path:
        if voice_id:
            candidate = self.tts_dir / f"{Path(voice_id).name}.onnx"
            if candidate.is_file():
                return candidate
        return self.tts_model_path

    def get_status(self) -> dict[str, Any]:
        stt_ready = (self.stt_model_dir / "model.bin").is_file()
        voices = self.list_tts_voices()
        tts_ready = self.tts_model_path.is_file() or len(voices) > 0
        return {
            "stt": {
                "available": stt_ready,
                "loaded": self._stt_model is not None,
                "model": self.stt_model_dir.name if stt_ready else None,
                "engine": "faster-whisper (int8 CPU)",
                "path": str(self.stt_model_dir),
            },
            "tts": {
                "available": tts_ready,
                "loaded": len(self._tts_voices) > 0,
                "model": self.tts_model_path.stem if self.tts_model_path.is_file() else (voices[0]["id"] if voices else None),
                "voices": voices,
                "engine": "piper-tts (ONNX CPU)",
                "path": str(self.tts_model_path),
            },
        }

    def _get_stt_model(self) -> WhisperModel:
        if self._stt_model is not None:
            return self._stt_model
        with self._stt_lock:
            if self._stt_model is None:
                if not (self.stt_model_dir / "model.bin").is_file():
                    raise FileNotFoundError(
                        f"Local STT model not found at {self.stt_model_dir}."
                    )
                self._stt_model = WhisperModel(
                    str(self.stt_model_dir),
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=min(4, os.cpu_count() or 4),
                    local_files_only=True,
                )
        return self._stt_model

    def _get_tts_voice(self, voice_id: str | None = None) -> PiperVoice:
        target_path = self._resolve_tts_path(voice_id)
        key = str(target_path.resolve())
        if key in self._tts_voices:
            return self._tts_voices[key]
        with self._tts_lock:
            if key not in self._tts_voices:
                if not target_path.is_file():
                    raise FileNotFoundError(
                        f"Local TTS voice not found at {target_path}."
                    )
                self._tts_voices[key] = PiperVoice.load(str(target_path))
        return self._tts_voices[key]

    def transcribe(self, raw_audio_bytes: bytes, language: str | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        audio, duration_s = decode_audio_to_float32(raw_audio_bytes)
        if len(audio) < 800:  # < 50ms
            return {
                "text": "",
                "language": language or "en",
                "duration_s": round(duration_s, 2),
                "inference_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        model = self._get_stt_model()
        lang_arg = None if not language or language == "auto" else language
        with self._stt_lock:
            segments, info = model.transcribe(
                audio,
                language=lang_arg,
                beam_size=1,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 400},
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "text": text,
            "language": getattr(info, "language", "en") or "en",
            "duration_s": round(duration_s, 2),
            "inference_ms": round(elapsed_ms, 1),
        }

    def synthesize(
        self,
        text: str,
        speed: float = 1.0,
        voice_id: str | None = None,
    ) -> tuple[bytes, float]:
        t0 = time.perf_counter()
        spoken = clean_text_for_speech(text)
        if not spoken:
            raise ValueError("No speakable text provided.")

        # Clamp speech speed safely; Piper uses length_scale (inverse of speed)
        clamped_speed = max(0.65, min(1.6, float(speed)))
        syn_config = SynthesisConfig(length_scale=1.0 / clamped_speed)

        voice = self._get_tts_voice(voice_id=voice_id)
        buf = io.BytesIO()
        with self._tts_lock:
            with wave.open(buf, "wb") as wav_file:
                voice.synthesize_wav(spoken, wav_file, syn_config=syn_config)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return buf.getvalue(), round(elapsed_ms, 1)
