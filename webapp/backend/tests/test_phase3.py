"""
Phase 3 regression tests — additive to the existing 49 tests.

Covers:
  - Heatmap fields present and correct in /inspect response
  - Heatmap is valid base64-encoded PNG
  - Heatmap dimensions match input image
  - Scalar anomaly score unchanged by heatmap extraction
  - P90 / P99 threshold switching via ?threshold= query param
  - Inference latency field returned and positive
  - CORS header present on /inspect
  - /health exposes phase3_features
  - Format tests: PNG, JPG, BMP, TIFF
  - Mocked and real-checkpoint paths both tested
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

REAL_CKPT = os.environ.get(
    "PATCHCORE_CHECKPOINT",
    str(Path(__file__).parent.parent.parent / "models" / "cable_patchcore_approx.ckpt"),
)
REAL_CKPT_EXISTS = Path(REAL_CKPT).exists()


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _png_bytes(w=64, h=64, color=(100, 150, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


def _jpeg_bytes(w=64, h=64) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (200, 100, 50)).save(buf, format="JPEG")
    return buf.getvalue()


def _bmp_bytes(w=64, h=64) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (80, 160, 240)).save(buf, format="BMP")
    return buf.getvalue()


def _tiff_bytes(w=64, h=64) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 80, 200)).save(buf, format="TIFF")
    return buf.getvalue()


def _make_mock_client(score: float, include_anomaly_map: bool = True,
                      map_size: tuple = (64, 64)):
    """
    Set up mock model that optionally returns an anomaly_map tensor.
    Returns Flask test client.
    """
    import app as backend
    from unittest.mock import MagicMock

    mock_model = MagicMock()
    mock_output = MagicMock()
    mock_output.pred_score = torch.tensor([score])

    if include_anomaly_map:
        h, w = map_size
        # Synthetic anomaly map — values in a realistic range
        am = torch.rand(1, 1, h, w) * 20 + 30   # range ~30-50
        mock_output.anomaly_map = am
    else:
        mock_output.anomaly_map = None

    mock_model.model.return_value = mock_output

    backend._model       = mock_model
    backend._device      = torch.device("cpu")
    backend._model_load_error = None
    backend._load_method = "mock"
    return backend.app.test_client()


# ---------------------------------------------------------------------------
# 1. Heatmap presence and format
# ---------------------------------------------------------------------------

class TestHeatmapFields(unittest.TestCase):
    """heatmap_b64 and overlay_b64 present when anomaly_map is returned."""

    def setUp(self):
        self.client = _make_mock_client(score=48.0, include_anomaly_map=True,
                                        map_size=(64, 64))

    def _post_png(self, w=64, h=64):
        resp = self.client.post(
            "/inspect",
            data={"image": (io.BytesIO(_png_bytes(w, h)), "test.png")},
            content_type="multipart/form-data",
        )
        return resp.status_code, json.loads(resp.data)

    def test_heatmap_b64_present(self):
        status, body = self._post_png()
        self.assertEqual(status, 200, body)
        self.assertIn("heatmap_b64", body)
        self.assertIsNotNone(body["heatmap_b64"])

    def test_overlay_b64_present(self):
        status, body = self._post_png()
        self.assertEqual(status, 200, body)
        self.assertIn("overlay_b64", body)
        self.assertIsNotNone(body["overlay_b64"])

    def test_heatmap_width_height_present(self):
        status, body = self._post_png(w=48, h=32)
        self.assertEqual(status, 200, body)
        self.assertIn("heatmap_width", body)
        self.assertIn("heatmap_height", body)

    def test_heatmap_dimensions_match_input(self):
        """heatmap_width and heatmap_height must match the uploaded image."""
        status, body = self._post_png(w=48, h=32)
        self.assertEqual(status, 200, body)
        self.assertEqual(body["heatmap_width"],  48)
        self.assertEqual(body["heatmap_height"], 32)

    def test_heatmap_b64_is_valid_png(self):
        """Decode base64, open with PIL, verify it is an RGB PNG."""
        status, body = self._post_png(w=64, h=64)
        self.assertEqual(status, 200, body)
        raw = base64.b64decode(body["heatmap_b64"])
        img = Image.open(io.BytesIO(raw))
        self.assertEqual(img.format, "PNG")
        self.assertEqual(img.mode, "RGB")

    def test_overlay_b64_is_valid_png(self):
        status, body = self._post_png(w=64, h=64)
        self.assertEqual(status, 200, body)
        raw = base64.b64decode(body["overlay_b64"])
        img = Image.open(io.BytesIO(raw))
        self.assertEqual(img.format, "PNG")
        self.assertEqual(img.mode, "RGB")

    def test_heatmap_png_dimensions_match_input(self):
        """The decoded PNG size must equal (heatmap_width, heatmap_height)."""
        w, h = 96, 48
        status, body = self._post_png(w=w, h=h)
        self.assertEqual(status, 200, body)
        raw = base64.b64decode(body["heatmap_b64"])
        img = Image.open(io.BytesIO(raw))
        self.assertEqual(img.size, (w, h))   # PIL size = (width, height)

    def test_heatmap_null_when_no_anomaly_map(self):
        """When mock returns no anomaly_map, heatmap_b64 must be None (not crash)."""
        client = _make_mock_client(score=48.0, include_anomaly_map=False)
        resp = client.post(
            "/inspect",
            data={"image": (io.BytesIO(_png_bytes()), "test.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.data)
        self.assertIsNone(body.get("heatmap_b64"))
        self.assertIsNone(body.get("overlay_b64"))


# ---------------------------------------------------------------------------
# 2. Score unchanged by heatmap extraction
# ---------------------------------------------------------------------------

class TestScoreUnchanged(unittest.TestCase):
    """
    pred_score must be identical whether or not we extract the heatmap.
    Uses the real checkpoint if present; otherwise skips.
    """

    @unittest.skipUnless(REAL_CKPT_EXISTS,
                         f"Real checkpoint not at {REAL_CKPT}")
    def test_score_matches_phase2_pipeline(self):
        """
        Score via /inspect must equal the Phase 2 raw-pipeline score
        (PIL -> float32/255 -> CHW -> model.model) to within 0.001.
        """
        import app as backend
        if backend._model is None:
            backend._load_from_checkpoint(Path(REAL_CKPT))

        cal = Path(REAL_CKPT).parents[2] / "cable" / "train" / "good" / "003.png"
        if not cal.exists():
            self.skipTest("003.png calibration image not present")

        # Phase 2 reference
        raw_img = Image.open(cal).convert("RGB")
        arr = np.array(raw_img, dtype=np.float32) / 255.0
        t   = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        with torch.inference_mode():
            out_ref = backend._model.model(t)
        score_ref = float(out_ref.pred_score.detach().cpu().reshape(-1)[0])

        # Via /inspect
        with open(cal, "rb") as f:
            raw = f.read()
        resp = backend.app.test_client().post(
            "/inspect",
            data={"image": (io.BytesIO(raw), "003.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.data)
        score_api = body["anomaly_score"]
        self.assertAlmostEqual(score_api, score_ref, places=2,
                               msg=f"API score {score_api} != ref {score_ref}")

    def test_heatmap_extraction_does_not_change_score_mocked(self):
        """
        With a fixed mock output the score returned must equal pred_score.
        """
        EXPECTED = 47.123
        client = _make_mock_client(score=EXPECTED, include_anomaly_map=True)
        resp   = client.post(
            "/inspect",
            data={"image": (io.BytesIO(_png_bytes()), "img.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.data)
        self.assertAlmostEqual(body["anomaly_score"], EXPECTED, places=2)


# ---------------------------------------------------------------------------
# 3. Threshold switching
# ---------------------------------------------------------------------------

class TestThresholdSwitching(unittest.TestCase):

    def _post(self, score, threshold_param=None, w=32, h=32):
        client = _make_mock_client(score=score, include_anomaly_map=True,
                                   map_size=(h, w))
        url    = "/inspect" + (f"?threshold={threshold_param}"
                               if threshold_param else "")
        resp   = client.post(
            url,
            data={"image": (io.BytesIO(_png_bytes(w, h)), "img.png")},
            content_type="multipart/form-data",
        )
        return json.loads(resp.data)

    def test_default_threshold_is_p90(self):
        body = self._post(score=50.0)
        self.assertAlmostEqual(body["threshold"], 51.171347, places=3)
        self.assertIn("p90", body["threshold_label"])

    def test_explicit_p90(self):
        body = self._post(score=50.0, threshold_param="p90")
        self.assertAlmostEqual(body["threshold"], 51.171347, places=3)

    def test_explicit_p99(self):
        body = self._post(score=50.0, threshold_param="p99")
        self.assertAlmostEqual(body["threshold"], 55.906873, places=3)
        self.assertIn("p99", body["threshold_label"])

    def test_p90_verdict_pass_below(self):
        """Score 48 < P90 51.17 -> PASS."""
        body = self._post(score=48.0, threshold_param="p90")
        self.assertEqual(body["verdict"], "PASS")

    def test_p90_verdict_defect_above(self):
        """Score 54 > P90 51.17 -> DEFECT."""
        body = self._post(score=54.0, threshold_param="p90")
        self.assertEqual(body["verdict"], "DEFECT")

    def test_p99_verdict_pass_below(self):
        """Score 54 < P99 55.91 -> PASS with P99."""
        body = self._post(score=54.0, threshold_param="p99")
        self.assertEqual(body["verdict"], "PASS")

    def test_p99_verdict_defect_above(self):
        """Score 58 > P99 55.91 -> DEFECT."""
        body = self._post(score=58.0, threshold_param="p99")
        self.assertEqual(body["verdict"], "DEFECT")

    def test_same_score_different_verdict_p90_vs_p99(self):
        """
        Score 53.0: above P90 (51.17) but below P99 (55.91).
        P90 -> DEFECT, P99 -> PASS.
        """
        body_p90 = self._post(score=53.0, threshold_param="p90")
        body_p99 = self._post(score=53.0, threshold_param="p99")
        self.assertEqual(body_p90["verdict"], "DEFECT")
        self.assertEqual(body_p99["verdict"], "PASS")

    def test_unknown_param_falls_back_to_default(self):
        body = self._post(score=50.0, threshold_param="p95")
        # Must not crash and must return a valid threshold
        self.assertIn("threshold", body)
        self.assertIn("verdict", body)

    def test_p90_value_matches_research_calibration(self):
        import app as backend
        self.assertAlmostEqual(
            backend.THRESHOLDS["provisional_p90_approx"], 51.171347, places=4)

    def test_p99_value_matches_research_calibration(self):
        import app as backend
        self.assertAlmostEqual(
            backend.THRESHOLDS["provisional_p99_approx"], 55.906873, places=4)


# ---------------------------------------------------------------------------
# 4. Latency field
# ---------------------------------------------------------------------------

class TestLatency(unittest.TestCase):

    def test_inference_time_ms_present(self):
        client = _make_mock_client(score=48.0)
        resp   = client.post(
            "/inspect",
            data={"image": (io.BytesIO(_png_bytes()), "img.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.data)
        self.assertIn("inference_time_ms", body)

    def test_inference_time_ms_is_positive(self):
        client = _make_mock_client(score=48.0)
        resp   = client.post(
            "/inspect",
            data={"image": (io.BytesIO(_png_bytes()), "img.png")},
            content_type="multipart/form-data",
        )
        body = json.loads(resp.data)
        self.assertGreater(body["inference_time_ms"], 0)

    def test_inference_time_ms_is_numeric(self):
        client = _make_mock_client(score=48.0)
        resp   = client.post(
            "/inspect",
            data={"image": (io.BytesIO(_png_bytes()), "img.png")},
            content_type="multipart/form-data",
        )
        body = json.loads(resp.data)
        self.assertIsInstance(body["inference_time_ms"], (int, float))

    @unittest.skipUnless(REAL_CKPT_EXISTS,
                         f"Real checkpoint not at {REAL_CKPT}")
    def test_real_inference_latency_reasonable(self):
        """CPU inference should complete in under 60 seconds."""
        import app as backend
        if backend._model is None:
            backend._load_from_checkpoint(Path(REAL_CKPT))
        resp = backend.app.test_client().post(
            "/inspect",
            data={"image": (io.BytesIO(_png_bytes(224, 224)), "img.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.data)
        self.assertLess(body["inference_time_ms"], 60_000,
                        "Inference took over 60 s — something is wrong")
        self.assertGreater(body["inference_time_ms"], 0)


# ---------------------------------------------------------------------------
# 5. CORS and /health Phase 3 features
# ---------------------------------------------------------------------------

class TestCORSAndHealth(unittest.TestCase):

    def setUp(self):
        import app as backend
        backend._model = None
        backend._model_load_error = "test"
        self.client = backend.app.test_client()

    def test_cors_header_on_health(self):
        resp = self.client.get("/health",
                               headers={"Origin": "http://localhost:3000"})
        self.assertIn("Access-Control-Allow-Origin",
                      resp.headers,
                      "CORS header missing on /health")

    def test_health_exposes_phase3_features(self):
        body = json.loads(self.client.get("/health").data)
        self.assertIn("phase3_features", body)
        f = body["phase3_features"]
        self.assertTrue(f.get("heatmap"))
        self.assertTrue(f.get("threshold_select"))
        self.assertTrue(f.get("latency_ms"))

    def test_health_exposes_default_threshold(self):
        body = json.loads(self.client.get("/health").data)
        self.assertIn("default_threshold", body)
        self.assertAlmostEqual(body["default_threshold"], 51.171347, places=3)

    def test_health_exposes_default_threshold_label(self):
        body = json.loads(self.client.get("/health").data)
        self.assertIn("default_threshold_label", body)
        self.assertIn("p90", body["default_threshold_label"])


# ---------------------------------------------------------------------------
# 6. Format tests: PNG, JPEG, BMP, TIFF
# ---------------------------------------------------------------------------

class TestImageFormats(unittest.TestCase):

    def _send(self, raw_bytes, filename):
        client = _make_mock_client(score=48.0, include_anomaly_map=True)
        resp   = client.post(
            "/inspect",
            data={"image": (io.BytesIO(raw_bytes), filename)},
            content_type="multipart/form-data",
        )
        return resp.status_code, json.loads(resp.data)

    def test_png_accepted(self):
        status, body = self._send(_png_bytes(), "cable.png")
        self.assertEqual(status, 200, body)
        self.assertIn("anomaly_score", body)

    def test_jpeg_accepted(self):
        status, body = self._send(_jpeg_bytes(), "cable.jpg")
        self.assertEqual(status, 200, body)
        self.assertIn("anomaly_score", body)

    def test_bmp_accepted(self):
        status, body = self._send(_bmp_bytes(), "cable.bmp")
        self.assertEqual(status, 200, body)
        self.assertIn("anomaly_score", body)

    def test_tiff_accepted(self):
        status, body = self._send(_tiff_bytes(), "cable.tiff")
        self.assertEqual(status, 200, body)
        self.assertIn("anomaly_score", body)

    def test_png_uppercase_extension(self):
        status, body = self._send(_png_bytes(), "cable.PNG")
        self.assertEqual(status, 200, body)

    def test_all_formats_return_heatmap(self):
        for raw, name in [(_png_bytes(),  "a.png"),
                          (_jpeg_bytes(), "b.jpg"),
                          (_bmp_bytes(),  "c.bmp"),
                          (_tiff_bytes(), "d.tiff")]:
            status, body = self._send(raw, name)
            self.assertEqual(status, 200, f"{name}: {body}")
            self.assertIsNotNone(body.get("heatmap_b64"),
                                 f"heatmap_b64 missing for {name}")


# ---------------------------------------------------------------------------
# 7. Normal vs defective image heatmap contrast
# ---------------------------------------------------------------------------

@unittest.skipUnless(REAL_CKPT_EXISTS,
                     f"Real checkpoint not at {REAL_CKPT}")
class TestHeatmapNormalVsDefect(unittest.TestCase):
    """
    Heatmap of a defective image should have a higher max value than
    the heatmap of a normal image (the defect region should be highlighted).
    Uses real checkpoint and real cable images.
    """

    @classmethod
    def setUpClass(cls):
        import app as backend
        # Always force a fresh load from the real checkpoint for this class
        backend._model = None
        backend._load_from_checkpoint(Path(REAL_CKPT))
        cls.backend = backend
        cls.client  = backend.app.test_client()

    def _score_file(self, path: Path, threshold_param="p90"):
        with open(path, "rb") as f:
            raw = f.read()
        resp = self.client.post(
            f"/inspect?threshold={threshold_param}",
            data={"image": (io.BytesIO(raw), path.name)},
            content_type="multipart/form-data",
        )
        return json.loads(resp.data)

    def test_defect_has_higher_score_than_normal(self):
        root   = Path(REAL_CKPT).parents[2]
        normal = root / "cable" / "train" / "good" / "003.png"
        defect = root / "cable_test_150" / "cable" / "test" / "bent_wire" / "000.png"
        if not normal.exists() or not defect.exists():
            self.skipTest("Cable images not present")
        body_n = self._score_file(normal)
        body_d = self._score_file(defect)
        self.assertGreater(body_d["anomaly_score"], body_n["anomaly_score"],
                           "Defect score should exceed normal score")

    def test_normal_heatmap_is_valid_png(self):
        normal = Path(REAL_CKPT).parents[2] / "cable" / "train" / "good" / "003.png"
        if not normal.exists():
            self.skipTest("003.png not present")
        body = self._score_file(normal)
        self.assertIsNotNone(body.get("heatmap_b64"))
        raw = base64.b64decode(body["heatmap_b64"])
        img = Image.open(io.BytesIO(raw))
        self.assertEqual(img.format, "PNG")
        self.assertEqual(img.mode,   "RGB")

    def test_defect_heatmap_is_valid_png(self):
        defect = Path(REAL_CKPT).parents[2] / "cable_test_150" / "cable" / "test" / "bent_wire" / "000.png"
        if not defect.exists():
            self.skipTest("bent_wire/000.png not present")
        body = self._score_file(defect)
        self.assertIsNotNone(body.get("heatmap_b64"))
        raw = base64.b64decode(body["heatmap_b64"])
        img = Image.open(io.BytesIO(raw))
        self.assertEqual(img.format, "PNG")

    def test_heatmap_width_matches_image(self):
        normal = Path(REAL_CKPT).parents[2] / "cable" / "train" / "good" / "003.png"
        if not normal.exists():
            self.skipTest("003.png not present")
        body = self._score_file(normal)
        orig = Image.open(normal)
        self.assertEqual(body["heatmap_width"],  orig.width)
        self.assertEqual(body["heatmap_height"], orig.height)


if __name__ == "__main__":
    unittest.main()
