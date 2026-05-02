"""
NeuroAid — Video Preprocessing Pipeline

Handles:
1. Frame extraction at 15fps from webcam recordings
2. Face detection and cropping (MediaPipe / OpenCV DNN)
3. Face alignment using detected landmarks
4. Output: sequences of (T, H, W, C) tensors ready for the vision encoder
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Default sequence length: 10 seconds at 15fps = 150 frames
DEFAULT_FPS = 15
DEFAULT_SEQUENCE_LENGTH = 150
DEFAULT_FACE_SIZE = 224


class FaceDetector:
    """Face detection using MediaPipe (primary) or OpenCV DNN (fallback)."""

    def __init__(self, min_confidence: float = 0.5):
        self.min_confidence = min_confidence
        self._detector = None
        self._backend = None
        self._init_detector()

    def _init_detector(self):
        """Initialize face detector — try MediaPipe first, fallback to OpenCV."""
        try:
            import mediapipe as mp
            self._mp_face_detection = mp.solutions.face_detection
            self._detector = self._mp_face_detection.FaceDetection(
                model_selection=1,  # Full-range model (better for varied distances)
                min_detection_confidence=self.min_confidence,
            )
            self._backend = "mediapipe"
            logger.info("Face detector initialized: MediaPipe")
        except ImportError:
            # Fallback to OpenCV DNN
            self._backend = "opencv"
            model_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._detector = cv2.CascadeClassifier(model_path)
            logger.info("Face detector initialized: OpenCV Haar Cascade (fallback)")

    def detect(self, frame: np.ndarray) -> Optional[tuple[int, int, int, int]]:
        """
        Detect the largest face in a frame.

        Args:
            frame: BGR image (H, W, 3).

        Returns:
            Bounding box (x, y, w, h) or None if no face found.
        """
        if self._backend == "mediapipe":
            return self._detect_mediapipe(frame)
        else:
            return self._detect_opencv(frame)

    def _detect_mediapipe(self, frame: np.ndarray) -> Optional[tuple[int, int, int, int]]:
        """Detect face using MediaPipe."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._detector.process(rgb)

        if not results.detections:
            return None

        # Get the detection with highest confidence
        best = max(results.detections, key=lambda d: d.score[0])
        bbox = best.location_data.relative_bounding_box

        h, w = frame.shape[:2]
        x = max(0, int(bbox.xmin * w))
        y = max(0, int(bbox.ymin * h))
        bw = min(int(bbox.width * w), w - x)
        bh = min(int(bbox.height * h), h - y)

        return (x, y, bw, bh)

    def _detect_opencv(self, frame: np.ndarray) -> Optional[tuple[int, int, int, int]]:
        """Detect face using OpenCV Haar Cascade."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._detector.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))

        if len(faces) == 0:
            return None

        # Return the largest face
        areas = [w * h for (x, y, w, h) in faces]
        best_idx = np.argmax(areas)
        return tuple(faces[best_idx])


class VideoPreprocessor:
    """
    Extracts face-cropped frame sequences from video files.

    Pipeline:
        Video → Extract at 15fps → Detect face → Crop & resize → Normalize
    """

    def __init__(
        self,
        target_fps: int = DEFAULT_FPS,
        sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
        face_size: int = DEFAULT_FACE_SIZE,
        min_face_confidence: float = 0.5,
    ):
        self.target_fps = target_fps
        self.sequence_length = sequence_length
        self.face_size = face_size
        self.face_detector = FaceDetector(min_confidence=min_face_confidence)

        # Padding margin around detected face (fraction of face size)
        self.padding_ratio = 0.2

    def extract_frames(self, video_path: str | Path) -> list[np.ndarray]:
        """
        Extract frames from a video at the target FPS.

        Args:
            video_path: Path to video file (MP4, AVI, WebM).

        Returns:
            List of BGR frames (numpy arrays).
        """
        video_path = str(video_path)
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        source_fps = cap.get(cv2.CAP_PROP_FPS)
        if source_fps <= 0:
            source_fps = 30  # Default assumption

        # Frame sampling interval
        frame_interval = max(1, int(round(source_fps / self.target_fps)))

        frames = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_interval == 0:
                frames.append(frame)

            frame_idx += 1

        cap.release()
        logger.info(f"Extracted {len(frames)} frames from {Path(video_path).name} "
                     f"(source: {source_fps:.0f}fps, target: {self.target_fps}fps)")
        return frames

    def crop_face(
        self,
        frame: np.ndarray,
        bbox: Optional[tuple[int, int, int, int]] = None,
    ) -> Optional[np.ndarray]:
        """
        Crop and resize a face region from a frame.

        Args:
            frame: BGR image.
            bbox: Optional pre-computed bounding box (x, y, w, h).

        Returns:
            Cropped and resized face image, or None if no face found.
        """
        if bbox is None:
            bbox = self.face_detector.detect(frame)

        if bbox is None:
            return None

        x, y, w, h = bbox
        img_h, img_w = frame.shape[:2]

        # Add padding around the face
        pad_w = int(w * self.padding_ratio)
        pad_h = int(h * self.padding_ratio)

        x1 = max(0, x - pad_w)
        y1 = max(0, y - pad_h)
        x2 = min(img_w, x + w + pad_w)
        y2 = min(img_h, y + h + pad_h)

        face_crop = frame[y1:y2, x1:x2]

        if face_crop.size == 0:
            return None

        # Resize to target size
        face_resized = cv2.resize(face_crop, (self.face_size, self.face_size))
        return face_resized

    def process_video(
        self,
        video_path: str | Path,
    ) -> Optional[np.ndarray]:
        """
        Full video preprocessing pipeline.

        Args:
            video_path: Path to video file.

        Returns:
            Numpy array of shape (T, H, W, C) where T = sequence_length,
            or None if insufficient frames with detected faces.
        """
        frames = self.extract_frames(video_path)

        if not frames:
            logger.warning(f"No frames extracted from {video_path}")
            return None

        # Detect and crop faces
        face_frames = []
        last_bbox = None

        for frame in frames:
            bbox = self.face_detector.detect(frame)

            if bbox is not None:
                last_bbox = bbox

            # Use last known bbox for missed detections (temporal smoothing)
            effective_bbox = bbox if bbox is not None else last_bbox
            face = self.crop_face(frame, effective_bbox)

            if face is not None:
                face_frames.append(face)

        if len(face_frames) < 10:
            logger.warning(f"Only {len(face_frames)} face frames — too few for analysis")
            return None

        # Pad or truncate to sequence_length
        if len(face_frames) >= self.sequence_length:
            # Uniform sampling to get exactly sequence_length frames
            indices = np.linspace(0, len(face_frames) - 1, self.sequence_length, dtype=int)
            face_frames = [face_frames[i] for i in indices]
        else:
            # Pad by repeating the last frame
            while len(face_frames) < self.sequence_length:
                face_frames.append(face_frames[-1])

        # Stack into (T, H, W, C) array
        sequence = np.stack(face_frames, axis=0)

        logger.info(f"Processed video → sequence shape: {sequence.shape}")
        return sequence

    def process_video_to_tensor(self, video_path: str | Path) -> Optional["torch.Tensor"]:
        """
        Process video and return as a PyTorch tensor.

        Returns:
            Tensor of shape (C, T, H, W) — PyTorch video format.
        """
        import torch

        sequence = self.process_video(video_path)
        if sequence is None:
            return None

        # Convert BGR to RGB, then to float [0, 1]
        sequence = sequence[..., ::-1].copy()  # BGR → RGB
        tensor = torch.from_numpy(sequence).float() / 255.0

        # Rearrange: (T, H, W, C) → (C, T, H, W)
        tensor = tensor.permute(3, 0, 1, 2)

        # Normalize with ImageNet stats
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)
        tensor = (tensor - mean) / std

        return tensor
