"""
NeuroAid — Audio Preprocessing Pipeline

Handles:
1. Noise reduction via spectral subtraction
2. Voice Activity Detection (VAD) — extract speech segments only
3. Resampling to 16kHz
4. Silence padding to fixed length (30s = 480,000 samples at 16kHz)
5. Mel spectrogram generation for the CNN spectral path
"""

import numpy as np
import torch
import torchaudio
from pathlib import Path
from typing import Optional, Tuple

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Constants from params.yaml
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_DURATION_SEC = 30
DEFAULT_N_SAMPLES = DEFAULT_SAMPLE_RATE * DEFAULT_DURATION_SEC  # 480,000


class AudioPreprocessor:
    """
    Full audio preprocessing pipeline.

    Pipeline:
        Raw audio → Resample to 16kHz → Noise reduction → VAD →
        Pad/truncate to 30s → Output (for Wav2Vec 2.0 + CNN spectral)
    """

    def __init__(
        self,
        target_sr: int = DEFAULT_SAMPLE_RATE,
        max_duration_sec: int = DEFAULT_DURATION_SEC,
        vad_aggressiveness: int = 2,
    ):
        self.target_sr = target_sr
        self.max_duration_sec = max_duration_sec
        self.target_samples = target_sr * max_duration_sec
        self.vad_aggressiveness = vad_aggressiveness

    def load_audio(self, audio_path: str | Path) -> Tuple[torch.Tensor, int]:
        """
        Load an audio file and resample to target sample rate.

        Args:
            audio_path: Path to audio file (WAV, FLAC, OGG, MP3).

        Returns:
            Tuple of (waveform tensor [1, N], sample_rate).
        """
        audio_path = str(audio_path)

        try:
            waveform, sr = torchaudio.load(audio_path)
        except Exception as e:
            raise ValueError(f"Cannot load audio file {audio_path}: {e}")

        # Convert stereo to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample if needed
        if sr != self.target_sr:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sr,
                new_freq=self.target_sr,
            )
            waveform = resampler(waveform)
            logger.debug(f"Resampled {sr}Hz → {self.target_sr}Hz")

        return waveform, self.target_sr

    def reduce_noise(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Apply spectral subtraction noise reduction.

        Args:
            waveform: Audio tensor of shape (1, N).

        Returns:
            Denoised waveform.
        """
        try:
            import noisereduce as nr

            audio_np = waveform.squeeze(0).numpy()
            reduced = nr.reduce_noise(
                y=audio_np,
                sr=self.target_sr,
                prop_decrease=0.75,
                n_fft=2048,
                stationary=True,
            )
            return torch.from_numpy(reduced).unsqueeze(0)
        except ImportError:
            logger.warning("noisereduce not installed — skipping noise reduction")
            return waveform

    def voice_activity_detection(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extract speech segments using WebRTC VAD.

        Args:
            waveform: Audio tensor of shape (1, N) at 16kHz.

        Returns:
            Waveform with only speech segments (silence removed).
        """
        try:
            import webrtcvad

            vad = webrtcvad.Vad(self.vad_aggressiveness)

            audio_np = waveform.squeeze(0).numpy()

            # Convert to 16-bit PCM for WebRTC VAD
            audio_int16 = (audio_np * 32768).astype(np.int16)

            # Process in 30ms frames (VAD requirement)
            frame_duration_ms = 30
            frame_size = int(self.target_sr * frame_duration_ms / 1000)
            num_frames = len(audio_int16) // frame_size

            speech_frames = []
            for i in range(num_frames):
                start = i * frame_size
                end = start + frame_size
                frame = audio_int16[start:end].tobytes()

                try:
                    if vad.is_speech(frame, self.target_sr):
                        speech_frames.append(audio_np[start:end])
                except Exception:
                    # If frame is too short or invalid, skip
                    continue

            if speech_frames:
                speech = np.concatenate(speech_frames)
                logger.debug(f"VAD: kept {len(speech)}/{len(audio_np)} samples "
                            f"({len(speech)/len(audio_np)*100:.1f}% speech)")
                return torch.from_numpy(speech).unsqueeze(0)
            else:
                logger.warning("VAD found no speech — using full audio")
                return waveform

        except ImportError:
            logger.warning("webrtcvad not installed — skipping VAD")
            return waveform

    def pad_or_truncate(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Pad with silence or truncate to fixed length (30s).

        Args:
            waveform: Audio tensor of shape (1, N).

        Returns:
            Audio tensor of shape (1, target_samples).
        """
        n_samples = waveform.shape[1]

        if n_samples >= self.target_samples:
            # Truncate (center crop)
            start = (n_samples - self.target_samples) // 2
            return waveform[:, start : start + self.target_samples]
        else:
            # Pad with silence
            pad_amount = self.target_samples - n_samples
            return torch.nn.functional.pad(waveform, (0, pad_amount), mode="constant", value=0)

    def process(self, audio_path: str | Path) -> torch.Tensor:
        """
        Full preprocessing pipeline.

        Args:
            audio_path: Path to audio file.

        Returns:
            Preprocessed waveform tensor of shape (1, 480000) — 30s at 16kHz.
        """
        # Load and resample
        waveform, sr = self.load_audio(audio_path)

        # Noise reduction
        waveform = self.reduce_noise(waveform)

        # VAD — extract speech only
        waveform = self.voice_activity_detection(waveform)

        # Pad or truncate to fixed length
        waveform = self.pad_or_truncate(waveform)

        return waveform


def extract_acoustic_features(waveform: torch.Tensor, sr: int = DEFAULT_SAMPLE_RATE) -> dict:
    """
    Extract traditional acoustic biomarker features alongside deep embeddings.

    These features are clinically interpretable and used for:
    - Parkinson's: jitter, shimmer, HNR, pitch variability
    - Depression: mean pitch, speech rate, pause rate

    Args:
        waveform: Audio tensor of shape (1, N) or (N,).
        sr: Sample rate.

    Returns:
        Dictionary of acoustic features.
    """
    try:
        import librosa
    except ImportError:
        logger.warning("librosa not installed — cannot extract acoustic features")
        return {}

    # Convert to numpy
    if isinstance(waveform, torch.Tensor):
        audio = waveform.squeeze().numpy()
    else:
        audio = waveform

    features = {}

    # --- Pitch (F0) features ---
    try:
        f0, voiced_flag, voiced_probs = librosa.pyin(
            audio, fmin=50, fmax=500, sr=sr
        )
        f0_voiced = f0[~np.isnan(f0)]

        if len(f0_voiced) > 0:
            features["f0_mean"] = float(np.mean(f0_voiced))
            features["f0_std"] = float(np.std(f0_voiced))
            features["f0_range"] = float(np.ptp(f0_voiced))
            features["f0_median"] = float(np.median(f0_voiced))
            # Monotonicity — low std = monotone = PD/depression marker
            features["pitch_variability"] = float(np.std(f0_voiced) / (np.mean(f0_voiced) + 1e-8))
    except Exception:
        pass

    # --- Energy / Loudness ---
    rms = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]
    features["rms_mean"] = float(np.mean(rms))
    features["rms_std"] = float(np.std(rms))

    # --- Speech rate (approximate via onset detection) ---
    try:
        onsets = librosa.onset.onset_detect(y=audio, sr=sr, units="time")
        duration = len(audio) / sr
        features["speech_rate"] = float(len(onsets) / duration) if duration > 0 else 0.0
    except Exception:
        features["speech_rate"] = 0.0

    # --- Pause analysis ---
    # Silence = RMS below threshold
    silence_threshold = np.percentile(rms, 25) * 0.5
    is_silence = rms < silence_threshold
    silence_ratio = float(np.mean(is_silence))
    features["silence_ratio"] = silence_ratio

    # Percentage Silence Duration (PSD) — predictor of Aβ status (AUC=0.845)
    hop_duration = 512 / sr
    silence_segments = np.diff(np.where(np.diff(is_silence.astype(int)))[0]) * hop_duration
    if len(silence_segments) > 0:
        features["mean_pause_duration"] = float(np.mean(silence_segments))
        features["pause_rate"] = float(len(silence_segments) / (len(audio) / sr))
    else:
        features["mean_pause_duration"] = 0.0
        features["pause_rate"] = 0.0

    # --- Spectral features ---
    spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    features["spectral_centroid_mean"] = float(np.mean(spectral_centroid))

    zcr = librosa.feature.zero_crossing_rate(audio)[0]
    features["zcr_mean"] = float(np.mean(zcr))

    # --- Harmonic-to-Noise Ratio (approximate) ---
    try:
        harmonic = librosa.effects.harmonic(audio)
        noise = audio - harmonic
        hnr = 10 * np.log10(
            (np.sum(harmonic**2) + 1e-10) / (np.sum(noise**2) + 1e-10)
        )
        features["hnr"] = float(hnr)
    except Exception:
        features["hnr"] = 0.0

    return features
