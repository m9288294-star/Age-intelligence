import io
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import app as api
from age_pipeline import AgeEstimator, FaceNotUsable, HaarDetector, InvalidImage, YuNetDetector, crop_face, decode_image, map_boxes


def image_bytes(size=(80, 60), fmt="PNG", **kwargs):
    buffer = io.BytesIO()
    Image.new("RGB", size, (255, 0, 0)).save(buffer, format=fmt, **kwargs)
    return buffer.getvalue()


class ImageTests(unittest.TestCase):
    def test_exif_rotates_jpeg_and_keeps_rgb(self):
        exif = Image.Exif()
        exif[274] = 6
        rgb = decode_image(image_bytes(size=(64, 32), fmt="JPEG", exif=exif))
        self.assertEqual(rgb.shape, (64, 32, 3))
        self.assertGreater(rgb[0, 0, 0], 245)
        self.assertLess(rgb[0, 0, 2], 10)

    def test_invalid_bytes(self):
        with self.assertRaises(InvalidImage):
            decode_image(b"bad image")

    def test_crop_stays_square_at_edge(self):
        rgb = np.arange(80 * 120 * 3, dtype=np.uint8).reshape((80, 120, 3))
        np.testing.assert_array_equal(crop_face(rgb, [(0, 0, 40, 40)]), rgb[:54, :54])

    def test_none_or_multiple_detections_are_not_guessed(self):
        rgb = decode_image(image_bytes())
        self.assertEqual(HaarDetector().detect(rgb), [])
        self.assertEqual(YuNetDetector().detect(rgb), [])
        for boxes in ([], [(0, 0, 40, 40), (40, 0, 40, 40)]):
            with self.subTest(boxes=boxes), self.assertRaises(FaceNotUsable):
                crop_face(rgb, boxes)

    def test_yunet_checks_alternate_scale_only_if_needed(self):
        detector = YuNetDetector()
        box = (10, 10, 40, 40)
        small = np.zeros((200, 200, 3), dtype=np.uint8)
        large = np.zeros((800, 800, 3), dtype=np.uint8)
        with patch.object(detector, "_detect_at_size", side_effect=[[], [box], [box]]) as detect:
            self.assertEqual(detector.detect(small), [box])
            self.assertEqual(detector.detect(large), [box])
            self.assertEqual([call.args[1] for call in detect.call_args_list], [320, 640, 640])

    def test_yunet_boxes_are_mapped_from_letterbox_to_original(self):
        boxes = np.asarray([[20, 90, 100, 100], [20, 10, 20, 20], [10, 20, 40, 90]], dtype=np.float32)
        self.assertEqual(map_boxes(boxes, 200, 100, 400, 200, 0, 100), [(10, 0, 50, 45)])


class DemoModel:
    input_shape = (None, 16, 24, 3)

    def __call__(self, batch, training=False):
        return np.asarray([[np.mean(batch[0, :, :, 0]) * 42.0]])


def stub_resize(image, size, method):
    return cv2.resize(image.astype(np.float32), (size[1], size[0]), interpolation=cv2.INTER_LINEAR)


TF_STUB = SimpleNamespace(image=SimpleNamespace(resize=stub_resize), expand_dims=np.expand_dims)


class ApiTests(unittest.TestCase):
    def setUp(self):
        settings = patch.dict(os.environ, {
            "AGE_INPUT_RANGE": "zero_one", "AGE_OUTPUT_MULTIPLIER": "1", "AGE_OUTPUT_OFFSET": "0",
            "AGE_FACE_DETECTOR": "yunet", "AGE_VIEWS": "single",
        })
        settings.start()
        self.addCleanup(settings.stop)

    def test_no_model_and_static_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "missing.keras"
            with patch.object(api, "MODEL_PATH", model_path), TestClient(api.app) as client:
                health = client.get("/health").json()
                self.assertFalse(health["model_loaded"])
                self.assertEqual(health["model_status"], "missing")
                for url in ("/", "/static/script.js", "/static/style.css"):
                    self.assertEqual(client.get(url).status_code, 200)
                self.assertEqual(client.post("/predict", files={"file": ("portrait.png", b"bad", "image/png")}).status_code, 503)

    def test_model_load_error_keeps_ui_online(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "broken.keras"
            model_path.touch()
            with patch.object(api, "MODEL_PATH", model_path), patch.object(
                AgeEstimator, "load", side_effect=ValueError("Bad model")
            ), self.assertLogs(api.LOG, level="ERROR"), TestClient(api.app) as client:
                health = client.get("/health").json()
                self.assertFalse(health["model_loaded"])
                self.assertEqual(health["model_status"], "load_error")
                self.assertEqual(client.get("/").status_code, 200)
                response = client.post("/predict", files={"file": ("portrait.png", b"bad", "image/png")})
                self.assertEqual(response.status_code, 503)
                self.assertNotIn("Bad model", response.json()["detail"])

    @unittest.skipUnless(find_spec("h5py"), "h5py is not installed")
    def test_trained_model_health_and_inference(self):
        model_path = Path(__file__).resolve().parents[1] / "age-trained.keras"
        with patch.dict(os.environ, {"AGE_RUNTIME": "numpy"}), patch.object(api, "MODEL_PATH", model_path), patch.object(
            api, "IMAGE_MODE", "full"
        ), TestClient(api.app) as client:
            health = client.get("/health").json()
            self.assertEqual(health["model_status"], "ready")
            self.assertEqual(health["runtime"], "numpy")
            self.assertEqual(health["model_file"], "age-trained.keras")
            response = client.post("/predict", files={"file": ("fixture.png", image_bytes(), "image/png")})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertTrue(0 <= response.json()["age"] <= 116)

    @unittest.skipUnless(find_spec("tensorflow"), "TensorFlow is not installed")
    def test_supplied_model_health_and_inference(self):
        model_path = Path(__file__).resolve().parents[1] / "moddel.keras"
        with patch.dict(os.environ, {"AGE_RUNTIME": "tensorflow"}), patch.object(api, "MODEL_PATH", model_path), patch.object(
            api, "IMAGE_MODE", "full"
        ), TestClient(api.app) as client:
            health = client.get("/health").json()
            self.assertEqual(health["model_status"], "ready")
            self.assertEqual(health["input_size"], [128, 128])
            self.assertEqual(health["input_range"], "zero_one")
            response = client.post("/predict", files={"file": ("fixture.png", image_bytes(), "image/png")})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertTrue(0 <= response.json()["age"] <= 116)

    def test_predict_endpoint_in_both_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "fixture.keras"
            model_path.touch()

            def load_stub(path, mode):
                return AgeEstimator(DemoModel(), TF_STUB, mode)

            with patch.object(AgeEstimator, "load", side_effect=load_stub), patch.object(api, "MODEL_PATH", model_path):
                self.check_prediction_modes()

    def check_prediction_modes(self):
        photo = {"file": ("test.png", image_bytes(), "image/png")}
        with patch.object(api, "IMAGE_MODE", "full"), TestClient(api.app) as client:
            self.assertEqual(client.get("/health").json()["input_size"], [16, 24])
            result = client.post("/predict", files=photo)
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json()["age"], 42.0)
            self.assertEqual(result.json()["predicted_age"], 42)
            self.assertIsNone(result.json()["confidence"])
            self.assertEqual(result.json()["image_mode"], "full")
            self.assertEqual(client.post("/predict", files={"file": ("bad.png", b"bad", "image/png")}).status_code, 400)
            with patch.object(api, "MAX_UPLOAD_BYTES", 4):
                self.assertEqual(client.post("/predict", files=photo).status_code, 413)

        with patch.object(api, "IMAGE_MODE", "face"), TestClient(api.app) as client:
            blank = client.post("/predict", files=photo)
            self.assertEqual(blank.status_code, 422)
            self.assertIn("No clear face", blank.json()["detail"])
            with patch.object(YuNetDetector, "detect", return_value=[(10, 10, 40, 40)]):
                found = client.post("/predict", files=photo)
            self.assertEqual(found.status_code, 200)
            self.assertEqual(found.json()["image_mode"], "face")
            self.assertEqual(found.json()["face_detector"], "yunet")
            self.assertEqual(found.json()["views"], "single")
            with patch.object(YuNetDetector, "detect", return_value=[(0, 0, 40, 40), (40, 0, 40, 40)]):
                group = client.post("/predict", files=photo)
            self.assertEqual(group.status_code, 422)
            self.assertIn("More than one face", group.json()["detail"])

    @unittest.skipUnless(find_spec("tensorflow"), "TensorFlow is not installed")
    def test_keras_model_round_trip(self):
        import tensorflow as tf

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "fixture.keras"
            model = tf.keras.Sequential([
                tf.keras.layers.Input((16, 24, 3)),
                tf.keras.layers.GlobalAveragePooling2D(),
                tf.keras.layers.Dense(1, use_bias=False),
            ])
            model.layers[-1].set_weights([np.asarray([[42.0], [0.0], [0.0]], dtype=np.float32)])
            model.save(model_path)
            with patch.dict(os.environ, {"AGE_RUNTIME": "tensorflow"}), patch.object(api, "MODEL_PATH", model_path):
                self.check_prediction_modes()

    def test_flip_averages_both_views_and_handles_fixed_batch(self):
        class AsymmetricModel:
            def __init__(self, fixed_batch):
                self.input_shape = (fixed_batch, 16, 24, 3)
                self.calls = []

            def __call__(self, batch, training=False):
                self.calls.append(len(batch))
                return batch[:, 0, 0, 0, None] * 40 + 10

        rgb = np.zeros((16, 24, 3), dtype=np.uint8)
        rgb[:, :12, 0] = 255
        for fixed, expected_calls in ((None, [2]), (1, [1, 1])):
            with self.subTest(fixed=fixed), patch.dict(os.environ, {"AGE_VIEWS": "flip"}):
                model = AsymmetricModel(fixed)
                estimator = AgeEstimator(model, TF_STUB, "full")
                self.assertEqual(estimator.estimate(rgb), 30.0)
                self.assertEqual(model.calls, expected_calls)

    def test_reject_out_of_range_instead_of_clipping(self):
        with patch.dict(os.environ, {"AGE_OUTPUT_MULTIPLIER": "4"}):
            estimator = AgeEstimator(DemoModel(), TF_STUB, "full")
        with self.assertRaisesRegex(RuntimeError, "outside"):
            estimator.estimate(decode_image(image_bytes()))

    def test_ensemble_averages_valid_predictions_on_face_crop(self):
        estimator = AgeEstimator(DemoModel(), TF_STUB, "face", detector=SimpleNamespace(detect=lambda image: [(10, 10, 40, 40)]))
        estimator.candidate = SimpleNamespace(age=lambda face: {"value": 22})
        self.assertAlmostEqual(estimator.estimate(decode_image(image_bytes())), 34.0)


if __name__ == "__main__":
    unittest.main()
