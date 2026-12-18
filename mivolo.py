import hashlib
import threading
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from age_pipeline import AgeEstimator, FaceNotUsable, make_detector

MODEL = Path(__file__).resolve().parent / "models" / "mivolo-v2.onnx"
SHA256 = "2db5e05be33b3f120518a86f29a4a65eb0a01c2967219b8787a7dead9b796951"


TUNED = MODEL.with_name("mivolo-tuned.onnx")
TUNED_HASH = "5ea625b275aee70f52fafe0f03cd2d61e1c484364c04d72139af1364a08b9934"


class MiVOLO:
    runtime = "onnxruntime"
    mode = "face"
    detector_name = "yunet"
    input_size = (384, 384)
    input_range = "imagenet"
    views = "single"
    candidate = None

    def __init__(self, path=MODEL):
        with path.open("rb") as source:
            expected = TUNED_HASH if path.name == TUNED.name else SHA256
            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError("MiVOLO checksum mismatch")
        self.detector = make_detector(self.detector_name)
        self.lock = threading.Lock()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.predict(np.zeros((128, 128, 3), np.uint8))

    @staticmethod
    def prepare(face):
        height, width = face.shape[:2]
        scale = 384 / max(height, width)
        rows, cols = max(1, round(height * scale)), max(1, round(width * scale))
        top, left = (384 - rows) // 2, (384 - cols) // 2
        crops = np.zeros((2, 384, 384, 3), np.float32)
        crops[0, top:top+rows, left:left+cols] = cv2.resize(face, (cols, rows))
        crops /= 255
        crops -= (0.485, 0.456, 0.406)
        crops /= (0.229, 0.224, 0.225)
        return np.ascontiguousarray(crops.transpose(0, 3, 1, 2)).reshape(1, 6, 384, 384)

    def predict(self, face):
        tensor = self.prepare(face)
        with self.lock:
            output = self.session.run(["age"], {"faces_bodies": tensor})[0]
        return AgeEstimator.checked_age(float(output.item()))

    def estimate(self, rgb):
        boxes = self.detector.detect(rgb)
        if not boxes:
            raise FaceNotUsable("No clear face detected. Move closer and face the camera.")
        if len(boxes) != 1:
            raise FaceNotUsable("More than one face detected. Use a single portrait.")
        left, top, width, height = boxes[0]
        return self.predict(rgb[top:top+height, left:left+width])
