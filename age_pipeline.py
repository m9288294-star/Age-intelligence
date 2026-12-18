import io
import math
import os
import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP")
YUNET_MODEL = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"
FACE_DETECTORS = ("yunet", "haar")
VIEWS = ("single", "flip")


class InvalidImage(ValueError):
    """The upload cannot be decoded safely."""


class FaceNotUsable(ValueError):
    """The image does not contain exactly one usable detected face."""


def decode_image(contents: bytes) -> np.ndarray:
    if not contents:
        raise InvalidImage("Empty image file uploaded.")
    try:
        with Image.open(io.BytesIO(contents), formats=IMAGE_FORMATS) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise InvalidImage("The image is too large in pixel dimensions. Resize it and try again.")
            if getattr(source, "is_animated", False):
                raise InvalidImage("Upload a still image, not an animation.")
            upright = ImageOps.exif_transpose(source)
            return np.asarray(upright.convert("RGB"), dtype=np.uint8)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise InvalidImage("Upload a valid JPG, PNG or WebP image.") from exc


class YuNetDetector:
    """CPU face detection with an aspect-preserving input and original-image boxes."""

    LARGE_SIDE = 640
    SMALL_SIDE = 320

    def __init__(self):
        if not YUNET_MODEL.is_file():
            raise RuntimeError(f"Bundled YuNet weights not found: {YUNET_MODEL}")
        side = self.LARGE_SIDE
        self.detector = cv2.FaceDetectorYN_create(str(YUNET_MODEL), "", (side, side), 0.80, 0.30, 500)
        self.lock = threading.Lock()

    def detect(self, rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
        # Avoid excessive enlargement of close-up face chips. If no box is
        # found, try the other size without lowering the detection threshold.
        small_first = max(rgb.shape[:2]) <= self.SMALL_SIDE
        sizes = (self.SMALL_SIDE, self.LARGE_SIDE) if small_first else (self.LARGE_SIDE, self.SMALL_SIDE)
        for side in sizes:
            boxes = self._detect_at_size(rgb, side)
            if boxes:
                return boxes
        return []

    def _detect_at_size(self, rgb: np.ndarray, side: int) -> list[tuple[int, int, int, int]]:
        height, width = rgb.shape[:2]
        scale = side / max(height, width)
        rw, rh = max(1, round(width * scale)), max(1, round(height * scale))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(rgb, (rw, rh), interpolation=interpolation)
        left, top = (side - rw) // 2, (side - rh) // 2
        canvas = np.full((side, side, 3), 114, dtype=np.uint8)
        canvas[top:top + rh, left:left + rw] = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
        with self.lock:
            self.detector.setInputSize((side, side))
            _, faces = self.detector.detect(canvas)
        return map_boxes(faces, width, height, rw, rh, left, top)


def map_boxes(faces, width: int, height: int, rw: int, rh: int, left: int, top: int):
    if faces is None:
        return []
    boxes = []
    sx, sy = width / rw, height / rh
    for x, y, w, h in faces[:, :4]:
        if not (left <= x + w / 2 < left + rw and top <= y + h / 2 < top + rh):
            continue
        x1 = max(0, min(width, round((x - left) * sx)))
        y1 = max(0, min(height, round((y - top) * sy)))
        x2 = max(0, min(width, round((x + w - left) * sx)))
        y2 = max(0, min(height, round((y + h - top) * sy)))
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2 - x1, y2 - y1))
    return boxes


class HaarDetector:
    def __init__(self):
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(str(cascade_path))
        if self.cascade.empty():
            raise RuntimeError(f"Could not load the OpenCV face detector: {cascade_path}")
        self.lock = threading.Lock()

    def detect(self, rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
        height, width = rgb.shape[:2]
        scale = min(1.0, 1280 / max(height, width))
        if scale < 1:
            preview = cv2.resize(rgb, (max(1, round(width * scale)), max(1, round(height * scale))),
                                 interpolation=cv2.INTER_AREA)
        else:
            preview = rgb
        gray = cv2.equalizeHist(cv2.cvtColor(preview, cv2.COLOR_RGB2GRAY))
        with self.lock:
            boxes = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        sx = width / gray.shape[1]
        sy = height / gray.shape[0]
        return [(round(x * sx), round(y * sy), round(w * sx), round(h * sy)) for x, y, w, h in boxes]


def make_detector(name: str):
    if name == "yunet":
        return YuNetDetector()
    if name == "haar":
        return HaarDetector()
    raise ValueError("AGE_FACE_DETECTOR must be yunet or haar.")


def crop_face(rgb: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    if not boxes:
        raise FaceNotUsable("No clear face detected. Try a brighter, front-facing portrait with a larger face.")
    if len(boxes) != 1:
        raise FaceNotUsable("More than one face detected. Upload a portrait containing only one person.")

    height, width = rgb.shape[:2]
    x, y, face_width, face_height = boxes[0]
    side = min(max(face_width, face_height) * 1.35, height, width)
    side = math.ceil(side)
    left = max(0, min(round(x + face_width / 2 - side / 2), width - side))
    top = max(0, min(round(y + face_height / 2 - side / 2), height - side))
    return rgb[top:top + side, left:left + side]


class AgeEstimator:
    def __init__(self, model, tf, mode: str = "face", detector=None):
        self.model = model
        self.tf = tf
        self.candidate = None
        self.fusion = None
        self.candidate_lock = threading.Lock()
        self.runtime = "tensorflow" if tf is not None else "numpy"
        self.mode = mode
        self.detector_name = os.getenv("AGE_FACE_DETECTOR", "yunet").strip().lower() if mode == "face" else None
        self.views = os.getenv("AGE_VIEWS", "single").strip().lower()
        if self.views not in VIEWS:
            raise ValueError("AGE_VIEWS must be single or flip.")
        shape = model.input_shape
        if isinstance(shape, list):
            if len(shape) != 1:
                raise RuntimeError("Expected exactly one image input.")
            shape = shape[0]
        if len(shape) != 4 or shape[-1] != 3:
            raise RuntimeError(f"Expected an RGB input in NHWC format, got {shape}.")
        self.input_size = (int(shape[1] or 128), int(shape[2] or 128))
        self.batch_size = shape[0]
        if self.batch_size not in (None, 1):
            raise RuntimeError(f"Expected a dynamic batch or a fixed batch of one, got {shape}.")
        self.detector = detector
        if self.detector is None and self.detector_name is not None:
            self.detector = make_detector(self.detector_name)
        self.input_range = os.getenv("AGE_INPUT_RANGE", "zero_one").strip().lower()
        if self.input_range not in {"zero_one", "minus_one_one", "raw"}:
            raise ValueError("AGE_INPUT_RANGE must be zero_one, minus_one_one or raw.")
        self.output_multiplier = float(os.getenv("AGE_OUTPUT_MULTIPLIER", "1"))
        self.output_offset = float(os.getenv("AGE_OUTPUT_OFFSET", "0"))
        if not math.isfinite(self.output_multiplier) or self.output_multiplier <= 0 or not math.isfinite(self.output_offset):
            raise ValueError("Output multiplier must be positive and both output settings must be finite.")

    @classmethod
    def load(cls, path: Path, mode: str, detector=None):
        runtime = os.getenv("AGE_RUNTIME", "numpy").strip().lower()
        if runtime == "numpy":
            from age_cnn import NumpyAgeModel

            model = NumpyAgeModel(path)
            tf = None
        elif runtime == "tensorflow":
            if os.getenv("KERAS_BACKEND", "tensorflow") != "tensorflow":
                raise RuntimeError("AGE_RUNTIME=tensorflow requires KERAS_BACKEND=tensorflow (or unset).")
            import tensorflow as tf

            model = tf.keras.models.load_model(str(path), compile=False, safe_mode=True)
        else:
            raise ValueError("AGE_RUNTIME must be numpy or tensorflow.")
        estimator = cls(model, tf, mode, detector)
        ensemble_setting = os.getenv("AGE_ENSEMBLE", "on").strip().lower()
        if ensemble_setting not in {"on", "off"}:
            raise ValueError("AGE_ENSEMBLE must be on or off.")
        bundled = Path(__file__).resolve().parent / "age-trained.keras"
        if ensemble_setting == "on" and mode == "face" and path.resolve() == bundled.resolve():
            from age_and_gender import AgeAndGender

            estimator.candidate = AgeAndGender()
            if os.getenv("AGE_FUSION", "on") == "on":
                estimator.fusion = np.load(bundled.parent / "models" / "fusion.npy", allow_pickle=False)
            estimator.checked_age(float(estimator.candidate.age(np.zeros((128, 128, 3), dtype=np.uint8))["value"]))
        probe = np.zeros((*estimator.input_size, 3), dtype=np.uint8)
        estimator.predict_views(probe)
        return estimator

    def estimate(self, rgb: np.ndarray, mode: str | None = None) -> float:
        mode = self.mode if mode is None else mode
        if mode == "face":
            if self.detector is None:
                raise RuntimeError("Face detection is not configured.")
            rgb = crop_face(rgb, self.detector.detect(rgb))
        elif mode != "full":
            raise ValueError("Image mode must be face or full.")

        ages = self.predict_views(rgb, include_flip=self.views == "flip")
        age = self.checked_age(float(ages.mean()))
        if self.candidate is not None and mode == "face":
            with self.candidate_lock:
                alternative = self.checked_age(float(self.candidate.age(np.ascontiguousarray(rgb))["value"]))
                correction = 0.0
                if self.fusion is not None:
                    from fusion import distribution, features
                    probabilities = distribution(self.candidate, rgb)
                    correction = float(features(age, alternative, probabilities) @ self.fusion)
            age = self.checked_age(0.6 * age + 0.4 * alternative + correction)
        return age

    def predict_views(self, rgb: np.ndarray, include_flip: bool = False) -> np.ndarray:
        if self.tf is None:
            height, width = self.input_size
            image = cv2.resize(rgb.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
        else:
            image = np.asarray(self.tf.image.resize(rgb, self.input_size, method="bilinear"), dtype=np.float32)
        if self.input_range == "zero_one":
            image = image / 255.0
        elif self.input_range == "minus_one_one":
            image = image / 127.5 - 1.0
        if not include_flip:
            return self.predict_batch(image[None])
        batch = np.stack((image, image[:, ::-1, :]))
        if self.batch_size == 1:
            return np.concatenate([self.predict_batch(view[None]) for view in batch])
        return self.predict_batch(batch)

    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        raw = self.model(batch, training=False)
        if isinstance(raw, (list, tuple)) and len(raw) == 1:
            raw = raw[0]
        if isinstance(raw, (list, tuple, dict)):
            raise RuntimeError("Expected one scalar regression output per image.")
        result = np.asarray(raw)
        if result.ndim == 0 or result.shape[0] != len(batch) or result.size != len(batch) or not np.isfinite(result).all():
            raise RuntimeError("Expected one finite scalar regression output per image.")
        return result.reshape(-1).astype(np.float64) * self.output_multiplier + self.output_offset

    @staticmethod
    def checked_age(age: float) -> float:
        if not 0 <= age <= 116:
            raise RuntimeError("Age output is outside 0–116 years. Check the model and target scaling.")
        return age
