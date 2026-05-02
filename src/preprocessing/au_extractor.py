"""
NeuroAid — Action Unit (AU) Extraction

Extracts facial Action Unit intensities from video frames using:
  - Primary: py-feat (pure Python, GPU-accelerated)
  - Fallback: MediaPipe face mesh landmarks (approximate AU estimation)

Output per frame: 17 AU intensities (0.0–5.0 scale)

Key AUs for neurological analysis:
  AU4  — Brow lowerer (depression, emotional flattening)
  AU6  — Cheek raiser (reduced spontaneous smiling in PD)
  AU9  — Nose wrinkler (correlated with neck rigidity r=-0.36)
  AU12 — Lip corner puller (reduced variance in PD hypomimia)
  AU17 — Chin raiser (correlated with upper limb rigidity r=-0.4)
  AU45 — Blink (reduced blink rate in PD)
"""

import numpy as np
from pathlib import Path
from typing import Optional

from src.utils.logger import get_logger

logger = get_logger(__name__)

# The 17 AUs we track (FACS coding)
TRACKED_AUS = [
    "AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09",
    "AU10", "AU12", "AU14", "AU15", "AU17", "AU20", "AU23",
    "AU25", "AU26", "AU45",
]

# Clinically most relevant AUs for NeuroAid
CLINICAL_AUS = {
    "AU04": "Brow Lowerer — depression, emotional flattening",
    "AU06": "Cheek Raiser — reduced spontaneous smiling (PD)",
    "AU09": "Nose Wrinkler — correlated with neck rigidity",
    "AU12": "Lip Corner Puller — PD hypomimia marker",
    "AU17": "Chin Raiser — correlated with upper limb rigidity",
    "AU45": "Blink — reduced blink rate in PD",
}


class AUExtractor:
    """
    Extracts Action Unit intensities from facial images/videos.
    Uses py-feat as the primary backend.
    """

    def __init__(self, device: str = "cuda"):
        self.device = device
        self._detector = None
        self._backend = None
        self._init_detector()

    def _init_detector(self):
        """Initialize AU detection model."""
        try:
            from feat import Detector
            self._detector = Detector(
                face_model="retinaface",
                landmark_model="mobilefacenet",
                au_model="xgb",
                emotion_model="resmasknet",
                device=self.device,
            )
            self._backend = "pyfeat"
            logger.info("AU extractor initialized: py-feat (RetinaFace + XGBoost AUs)")
        except (ImportError, Exception) as e:
            logger.warning(f"py-feat initialization failed: {e}")
            logger.info("Falling back to landmark-based approximate AU estimation")
            self._backend = "landmarks"

    def extract_from_frames(
        self,
        frames: np.ndarray,
        batch_size: int = 32,
    ) -> np.ndarray:
        """
        Extract AU intensities from a sequence of frames.

        Args:
            frames: Array of shape (T, H, W, C) — BGR or RGB images.
            batch_size: Batch size for processing.

        Returns:
            AU intensity matrix of shape (T, 17) — values 0.0–5.0.
        """
        if self._backend == "pyfeat":
            return self._extract_pyfeat(frames, batch_size)
        else:
            return self._extract_approximate(frames)

    def _extract_pyfeat(self, frames: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """Extract AUs using py-feat Detector."""
        from feat import Detector
        import tempfile
        import os

        T = frames.shape[0]
        au_sequence = np.zeros((T, len(TRACKED_AUS)), dtype=np.float32)

        # py-feat works with image paths or numpy arrays
        for start in range(0, T, batch_size):
            end = min(start + batch_size, T)
            batch = frames[start:end]

            try:
                # Process batch of frames
                results = self._detector.detect_image(batch)

                if results is not None and len(results) > 0:
                    # Extract AU columns
                    au_cols = [col for col in results.columns if col.startswith("AU") and "_" not in col]

                    for i, (_, row) in enumerate(results.iterrows()):
                        if start + i < T:
                            for j, au_name in enumerate(TRACKED_AUS):
                                if au_name in au_cols or au_name.lower() in [c.lower() for c in au_cols]:
                                    matching_col = next(
                                        (c for c in au_cols if c.upper() == au_name),
                                        None,
                                    )
                                    if matching_col:
                                        au_sequence[start + i, j] = float(row[matching_col])

            except Exception as e:
                logger.warning(f"AU extraction failed for batch {start}-{end}: {e}")
                continue

        # Scale to 0-5 range if needed (py-feat outputs 0-1 for some models)
        if au_sequence.max() <= 1.0:
            au_sequence *= 5.0

        return au_sequence

    def _extract_approximate(self, frames: np.ndarray) -> np.ndarray:
        """
        Approximate AU extraction using facial landmarks.
        Less accurate than py-feat but works without additional dependencies.
        """
        import mediapipe as mp

        T = frames.shape[0]
        au_sequence = np.zeros((T, len(TRACKED_AUS)), dtype=np.float32)

        mp_face_mesh = mp.solutions.face_mesh
        face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            min_detection_confidence=0.5,
        )

        for t in range(T):
            frame_rgb = frames[t]
            if frame_rgb.shape[2] == 3 and frame_rgb.dtype == np.uint8:
                # Ensure RGB
                pass
            else:
                frame_rgb = (frame_rgb * 255).astype(np.uint8)

            results = face_mesh.process(frame_rgb)

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0]

                # Approximate AU intensities from landmark distances
                au_sequence[t] = self._landmarks_to_approximate_aus(landmarks)

        face_mesh.close()
        return au_sequence

    def _landmarks_to_approximate_aus(self, landmarks) -> np.ndarray:
        """
        Compute approximate AU intensities from MediaPipe face mesh landmarks.
        This is a simplified approximation — py-feat is preferred for accuracy.
        """
        aus = np.zeros(len(TRACKED_AUS), dtype=np.float32)

        # Extract key landmark coordinates
        pts = np.array([(lm.x, lm.y, lm.z) for lm in landmarks.landmark])

        # AU1 (Inner Brow Raise) — distance between inner brow and eye
        inner_brow_dist = np.linalg.norm(pts[70] - pts[159])
        aus[0] = min(5.0, inner_brow_dist * 20)

        # AU4 (Brow Lowerer) — brow depression
        brow_center = (pts[70] + pts[300]) / 2
        nose_bridge = pts[6]
        aus[2] = min(5.0, max(0, (nose_bridge[1] - brow_center[1]) * 15))

        # AU6 (Cheek Raiser) — cheek elevation
        cheek_dist = np.linalg.norm(pts[117] - pts[50])
        aus[4] = min(5.0, cheek_dist * 15)

        # AU12 (Lip Corner Puller / Smile) — mouth width relative to rest
        mouth_width = np.linalg.norm(pts[61] - pts[291])
        aus[8] = min(5.0, mouth_width * 10)

        # AU17 (Chin Raiser) — chin protrusion
        chin_dist = np.linalg.norm(pts[152] - pts[17])
        aus[11] = min(5.0, chin_dist * 12)

        # AU45 (Blink) — eye aperture
        eye_aperture = np.linalg.norm(pts[159] - pts[145])
        aus[16] = min(5.0, max(0, (0.03 - eye_aperture) * 100))

        return aus


def compute_au_dynamics(au_sequence: np.ndarray) -> dict:
    """
    Compute AU dynamics features — the primary predictive features
    for hypomimia detection.

    A healthy face has high, natural AU variance.
    A PD-affected face shows restricted, low-variance AU dynamics.

    Args:
        au_sequence: AU intensities of shape (T, 17).

    Returns:
        Dictionary of AU dynamics features.
    """
    # First-order derivatives (frame-to-frame change)
    au_derivatives = np.diff(au_sequence, axis=0)

    features = {}
    for i, au_name in enumerate(TRACKED_AUS):
        au_values = au_sequence[:, i]
        au_deriv = au_derivatives[:, i]

        features[f"{au_name}_mean"] = float(np.mean(au_values))
        features[f"{au_name}_std"] = float(np.std(au_values))
        features[f"{au_name}_range"] = float(np.ptp(au_values))
        features[f"{au_name}_deriv_mean"] = float(np.mean(np.abs(au_deriv)))
        features[f"{au_name}_deriv_std"] = float(np.std(au_deriv))

    # Global dynamics
    features["total_au_variance"] = float(np.mean(np.var(au_sequence, axis=0)))
    features["total_deriv_variance"] = float(np.mean(np.var(au_derivatives, axis=0)))
    features["expressiveness_index"] = float(np.mean(np.std(au_sequence, axis=0)))

    return features
