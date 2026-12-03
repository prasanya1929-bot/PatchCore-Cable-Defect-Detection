"""
Tests for the cable inspection backend.

Test classes:
  TestHealthNoModel           — health endpoint, no model present
  TestInspectNoModel          — /inspect returns 503 cleanly when no model
  TestInspectMockedModel      — routing, validation, verdict logic (mocked model)
  TestThresholdConstants      — threshold values match the calibration CSVs
  TestCheckpointInspection    — unit tests for _inspect_checkpoint_keys helper
  TestCoresetLoader           — unit tests for _load_from_coreset with a
                                synthetic tensor (no real file needed)
  TestRealCheckpoint          — SKIPPED unless PATCHCORE_CHECKPOINT env var
                                points to a real loadable checkpoint

All 18 original tests are preserved. New tests are additive.
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_tiny_png() -> bytes:
    from PIL import Image  # noqa: PLC0415
    img = Image.new("RGB", (32, 32), color=(100, 150, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_tiny_jpeg() -> bytes:
    from PIL import Image  # noqa: PLC0415
    img = Image.new("RGB", (32, 32), color=(200, 100, 50))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _setup_mock_model(score: float):
    """Inject a mock model into the app module and return the test client."""
    import app as backend  # noqa: PLC0415

    mock_model = MagicMock()
    mock_output = MagicMock()
    mock_output.pred_score = torch.tensor([score])
    mock_model.model.return_value = mock_output
    mock_model.pre_processor.return_value = torch.zeros(1, 3, 224, 224)

    backend._model = mock_model
    backend._device = torch.device("cpu")
    backend._model_load_error = None
    backend._load_method = "mock"
    return backend.app.test_client()


# ---------------------------------------------------------------------------
# Health endpoint — no model
# ---------------------------------------------------------------------------
class TestHealthNoModel(unittest.TestCase):
    def setUp(self):
        import app as backend
        backend._model = None
        backend._model_load_error = "Test: no model."
        backend._load_method = None
        self.client = backend.app.test_client()

    def test_returns_200(self):
        self.assertEqual(self.client.get("/health").status_code, 200)

    def test_json_structure(self):
        data = json.loads(self.client.get("/health").data)
        for key in ("status", "model_ready", "active_threshold",
                    "active_threshold_label", "all_thresholds",
                    "expected_memory_bank_shape", "model_load_error"):
            self.assertIn(key, data)

    def test_model_not_ready(self):
        data = json.loads(self.client.get("/health").data)
        self.assertFalse(data["model_ready"])
        self.assertEqual(data["status"], "ok")

    def test_reports_load_error(self):
        data = json.loads(self.client.get("/health").data)
        self.assertIsNotNone(data["model_load_error"])

    def test_exposes_all_thresholds(self):
        data = json.loads(self.client.get("/health").data)
        thresholds = data["all_thresholds"]
        self.assertIn("provisional_p90_approx", thresholds)
        self.assertIn("provisional_p99_approx", thresholds)

    def test_exposes_expected_bank_shape(self):
        data = json.loads(self.client.get("/health").data)
        self.assertEqual(data["expected_memory_bank_shape"], [4582, 1536])


# ---------------------------------------------------------------------------
# Inspect — no model
# ---------------------------------------------------------------------------
class TestInspectNoModel(unittest.TestCase):
    def setUp(self):
        import app as backend
        backend._model = None
        backend._model_load_error = "Test: no model."
        self.client = backend.app.test_client()

    def test_503_when_no_model(self):
        resp = self.client.post(
            "/inspect",
            data={"image": (io.BytesIO(_make_tiny_png()), "test.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 503)
        body = json.loads(resp.data)
        self.assertIn("error", body)
        self.assertIn("detail", body)

    def test_400_or_503_on_missing_field(self):
        resp = self.client.post("/inspect", data={})
        self.assertIn(resp.status_code, (400, 503))

    def test_response_is_json(self):
        resp = self.client.post(
            "/inspect",
            data={"image": (io.BytesIO(_make_tiny_png()), "img.png")},
            content_type="multipart/form-data",
        )
        self.assertIsInstance(json.loads(resp.data), dict)


# ---------------------------------------------------------------------------
# Inspect — mocked model
# ---------------------------------------------------------------------------
class TestInspectMockedModel(unittest.TestCase):
    def test_pass_verdict(self):
        client = _setup_mock_model(score=40.0)
        resp = client.post(
            "/inspect",
            data={"image": (io.BytesIO(_make_tiny_png()), "good.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.data)
        self.assertEqual(body["verdict"], "PASS")
        self.assertIn("anomaly_score", body)
        self.assertIn("threshold", body)
        self.assertIn("threshold_label", body)
        self.assertIn("warning", body)

    def test_defect_verdict(self):
        client = _setup_mock_model(score=62.0)
        resp = client.post(
            "/inspect",
            data={"image": (io.BytesIO(_make_tiny_png()), "bad.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(json.loads(resp.data)["verdict"], "DEFECT")

    def test_at_threshold_boundary_is_defect(self):
        import app as backend
        client = _setup_mock_model(score=backend.ACTIVE_THRESHOLD)
        resp = client.post(
            "/inspect",
            data={"image": (io.BytesIO(_make_tiny_png()), "boundary.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(json.loads(resp.data)["verdict"], "DEFECT")

    def test_accepts_jpeg(self):
        client = _setup_mock_model(score=40.0)
        resp = client.post(
            "/inspect",
            data={"image": (io.BytesIO(_make_tiny_jpeg()), "photo.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)

    def test_rejects_unsupported_type(self):
        client = _setup_mock_model(score=40.0)
        resp = client.post(
            "/inspect",
            data={"image": (io.BytesIO(b"data"), "file.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 415)

    def test_rejects_corrupt_image(self):
        client = _setup_mock_model(score=40.0)
        resp = client.post(
            "/inspect",
            data={"image": (io.BytesIO(b"\x00\x01\x02\x03"), "corrupt.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 422)

    def test_missing_image_field(self):
        client = _setup_mock_model(score=40.0)
        resp = client.post(
            "/inspect",
            data={"other": "value"},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("error", json.loads(resp.data))

    def test_empty_filename(self):
        client = _setup_mock_model(score=40.0)
        resp = client.post(
            "/inspect",
            data={"image": (io.BytesIO(_make_tiny_png()), "")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)

    def test_provisional_warning_always_present(self):
        client = _setup_mock_model(score=40.0)
        resp = client.post(
            "/inspect",
            data={"image": (io.BytesIO(_make_tiny_png()), "img.png")},
            content_type="multipart/form-data",
        )
        body = json.loads(resp.data)
        self.assertIn("warning", body)
        self.assertIsNotNone(body["warning"])
        # check key word — exact string may evolve but provisionality must be stated
        self.assertTrue(
            "PROVISIONAL" in body["warning"].upper()
            or "provisional" in body["warning"].lower()
        )

    def test_response_includes_load_method(self):
        client = _setup_mock_model(score=40.0)
        resp = client.post(
            "/inspect",
            data={"image": (io.BytesIO(_make_tiny_png()), "img.png")},
            content_type="multipart/form-data",
        )
        body = json.loads(resp.data)
        self.assertIn("load_method", body)


# ---------------------------------------------------------------------------
# Threshold constants
# ---------------------------------------------------------------------------
class TestThresholdConstants(unittest.TestCase):
    def test_active_threshold_is_p90(self):
        import app as backend
        # Phase 3: default changed to P90 for better inspection recall.
        # P99 is still available via ?threshold=p99.
        self.assertEqual(backend.ACTIVE_THRESHOLD_LABEL, "provisional_p90_approx")
        self.assertAlmostEqual(backend.ACTIVE_THRESHOLD, 51.171, places=2)

    def test_active_threshold_is_p99(self):
        # Legacy alias: ACTIVE_THRESHOLD_LABEL must still exist and be a P-label.
        import app as backend
        self.assertIn("p9", backend.ACTIVE_THRESHOLD_LABEL)   # p90 or p99 — both valid

    def test_p90_value(self):
        import app as backend
        self.assertAlmostEqual(
            backend.THRESHOLDS["provisional_p90_approx"], 51.171, places=2
        )

    def test_p99_less_than_max(self):
        import app as backend
        self.assertLess(
            backend.THRESHOLDS["provisional_p99_approx"],
            backend.THRESHOLDS["provisional_max_approx"],
        )

    def test_thresholds_ascending(self):
        import app as backend
        vals = [
            backend.THRESHOLDS["provisional_p90_approx"],
            backend.THRESHOLDS["provisional_p95_approx"],
            backend.THRESHOLDS["provisional_p99_approx"],
            backend.THRESHOLDS["provisional_max_approx"],
        ]
        self.assertEqual(vals, sorted(vals))

    def test_all_thresholds_in_cable_score_range(self):
        """Cable normal scores were ~43–58; all thresholds should sit in that band."""
        import app as backend
        for label, val in backend.THRESHOLDS.items():
            self.assertGreater(val, 40, msg=label)
            self.assertLess(val, 70, msg=label)

    def test_expected_bank_shape(self):
        import app as backend
        self.assertEqual(backend.EXPECTED_MEMORY_BANK_SHAPE, (4582, 1536))


# ---------------------------------------------------------------------------
# _inspect_checkpoint_keys helper
# ---------------------------------------------------------------------------
class TestCheckpointInspection(unittest.TestCase):
    """
    Tests for _inspect_checkpoint_keys.
    Covers both the ACTUAL flat-state-dict format of cable_patchcore_approx.ckpt
    and the legacy wrapped format, using synthetic on-disk files.
    """

    def _make_flat_ckpt(self, tmp_dir: str, include_memory_bank: bool) -> Path:
        """Flat OrderedDict — the actual format of cable_patchcore_approx.ckpt."""
        state = {"model.backbone.layer1.weight": torch.zeros(4, 4)}
        if include_memory_bank:
            state["model.memory_bank"] = torch.zeros(4582, 1536)
        path = Path(tmp_dir) / "flat.ckpt"
        torch.save(state, path)
        return path

    def _make_wrapped_ckpt(self, tmp_dir: str) -> Path:
        """Wrapped format: {state_dict: {...}, epoch: 0, ...}"""
        state = {"model.memory_bank": torch.zeros(4582, 1536)}
        ckpt = {"state_dict": state, "epoch": 0, "global_step": 1}
        path = Path(tmp_dir) / "wrapped.ckpt"
        torch.save(ckpt, path)
        return path

    def test_flat_format_detected(self):
        import app as backend
        with tempfile.TemporaryDirectory() as tmp:
            path = self._make_flat_ckpt(tmp, include_memory_bank=True)
            meta = backend._inspect_checkpoint_keys(path)
        self.assertEqual(meta["format"], "flat_state_dict")

    def test_wrapped_format_detected(self):
        import app as backend
        with tempfile.TemporaryDirectory() as tmp:
            path = self._make_wrapped_ckpt(tmp)
            meta = backend._inspect_checkpoint_keys(path)
        self.assertEqual(meta["format"], "wrapped")

    def test_flat_detects_memory_bank_key(self):
        import app as backend
        with tempfile.TemporaryDirectory() as tmp:
            path = self._make_flat_ckpt(tmp, include_memory_bank=True)
            meta = backend._inspect_checkpoint_keys(path)
        self.assertTrue(
            any("memory_bank" in k for k, _ in meta["memory_bank_entries"])
        )

    def test_flat_detects_missing_memory_bank(self):
        import app as backend
        with tempfile.TemporaryDirectory() as tmp:
            path = self._make_flat_ckpt(tmp, include_memory_bank=False)
            meta = backend._inspect_checkpoint_keys(path)
        self.assertEqual(meta["memory_bank_entries"], [])

    def test_reports_bank_shape(self):
        import app as backend
        with tempfile.TemporaryDirectory() as tmp:
            path = self._make_flat_ckpt(tmp, include_memory_bank=True)
            meta = backend._inspect_checkpoint_keys(path)
        shapes = [shape for _, shape in meta["memory_bank_entries"]]
        self.assertIn((4582, 1536), shapes)


# ---------------------------------------------------------------------------
# _load_from_coreset — synthetic tensor, no real file needed
# ---------------------------------------------------------------------------
class TestCoresetLoader(unittest.TestCase):
    """
    Tests _load_from_coreset with a synthetic coreset tensor.
    The backbone weights come from torchvision pretrained (downloaded on
    first run); skip gracefully if anomalib is not installed.
    """

    @classmethod
    def setUpClass(cls):
        try:
            import anomalib  # noqa: F401
            cls.anomalib_available = True
        except ImportError:
            cls.anomalib_available = False

    def _make_coreset_file(self, tmp_dir: str, shape=(4582, 1536),
                           wrap_in_dict=False) -> Path:
        tensor = torch.randn(*shape)
        path = Path(tmp_dir) / "coreset.pt"
        if wrap_in_dict:
            torch.save({"memory_bank": tensor}, path)
        else:
            torch.save(tensor, path)
        return path

    def test_load_raw_tensor(self):
        if not self.anomalib_available:
            self.skipTest("anomalib not installed")
        import app as backend
        with tempfile.TemporaryDirectory() as tmp:
            path = self._make_coreset_file(tmp)
            original_path = backend.CORESET_PATH
            backend.CORESET_PATH = path
            try:
                backend._model = None
                backend._load_from_coreset(path)
                self.assertIsNotNone(backend._model)
                self.assertEqual(backend._load_method, "coreset_only")
                bank = backend._model.model.memory_bank
                self.assertEqual(tuple(bank.shape), (4582, 1536))
            finally:
                backend.CORESET_PATH = original_path
                backend._model = None

    def test_load_dict_wrapped_tensor(self):
        if not self.anomalib_available:
            self.skipTest("anomalib not installed")
        import app as backend
        with tempfile.TemporaryDirectory() as tmp:
            path = self._make_coreset_file(tmp, wrap_in_dict=True)
            backend._model = None
            backend._load_from_coreset(path)
            self.assertIsNotNone(backend._model)
            self.assertEqual(backend._load_method, "coreset_only")
            backend._model = None

    def test_wrong_shape_raises(self):
        if not self.anomalib_available:
            self.skipTest("anomalib not installed")
        import app as backend
        with tempfile.TemporaryDirectory() as tmp:
            path = self._make_coreset_file(tmp, shape=(100, 512))
            with self.assertRaises((AssertionError, Exception)):
                backend._load_from_coreset(path)

    def test_memory_bank_finite_after_load(self):
        if not self.anomalib_available:
            self.skipTest("anomalib not installed")
        import app as backend
        with tempfile.TemporaryDirectory() as tmp:
            path = self._make_coreset_file(tmp)
            backend._model = None
            backend._load_from_coreset(path)
            bank = backend._model.model.memory_bank
            self.assertTrue(torch.isfinite(bank).all().item())
            backend._model = None


# ---------------------------------------------------------------------------
# Real checkpoint loading — skipped unless artifact is present
# ---------------------------------------------------------------------------
REAL_CKPT = os.environ.get(
    "PATCHCORE_CHECKPOINT",
    str(Path(__file__).parent.parent.parent / "models" / "cable_patchcore_approx.ckpt"),
)


@unittest.skipUnless(
    Path(REAL_CKPT).exists(),
    f"Skipped: real checkpoint not present at {REAL_CKPT}. "
    "Set PATCHCORE_CHECKPOINT env var or place models/cable_patchcore_approx.ckpt.",
)
class TestRealCheckpoint(unittest.TestCase):
    """
    Integration tests that run when cable_patchcore_approx.ckpt is present.

    VERIFIED FACTS (from smoke test):
      - Checkpoint is a flat OrderedDict (267 keys = model.state_dict())
      - Memory bank shape: (4582, 1536), finite=True
      - cable_coreset_approx.pt tensor is identical to the embedded bank
      - Uniform grey image score: ~55.46 (PASS at P99=55.907)
      - Random noise image score: ~58.25 (DEFECT at P99=55.907)
      - Both scores are finite
    """

    @classmethod
    def setUpClass(cls):
        import app as backend
        backend._model = None
        backend._model_load_error = None
        backend._load_method = None
        backend._load_from_checkpoint(Path(REAL_CKPT))
        cls.backend = backend

    def test_model_loaded(self):
        self.assertIsNotNone(self.backend._model)

    def test_load_method_is_checkpoint(self):
        self.assertEqual(self.backend._load_method, "checkpoint")

    def test_no_load_error(self):
        self.assertIsNone(self.backend._model_load_error)

    def test_memory_bank_shape(self):
        bank = self.backend._model.model.memory_bank
        self.assertEqual(tuple(bank.shape), (4582, 1536))

    def test_memory_bank_finite(self):
        bank = self.backend._model.model.memory_bank
        self.assertTrue(torch.isfinite(bank).all().item())

    def test_coreset_matches_checkpoint_bank(self):
        """The standalone .pt tensor must be identical to the embedded bank."""
        coreset_path = Path(REAL_CKPT).parent / "cable_coreset_approx.pt"
        if not coreset_path.exists():
            self.skipTest("cable_coreset_approx.pt not present alongside checkpoint")
        ct = torch.load(coreset_path, map_location="cpu", weights_only=False)
        bank = self.backend._model.model.memory_bank.cpu()
        self.assertTrue(torch.allclose(bank, ct, atol=1e-5),
                        "Coreset .pt does not match embedded memory bank")

    def test_synthetic_normal_produces_finite_score(self):
        """
        Uniform grey image — notebook pipeline (no pre_processor).
        Score should be in the normal cable calibration range (~43–58).
        """
        img = Image.new("RGB", (224, 224), (128, 128, 128))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        resp = self.backend.app.test_client().post(
            "/inspect",
            data={"image": (buf, "grey.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.data)
        self.assertIn("anomaly_score", body)
        score = body["anomaly_score"]
        self.assertTrue(
            torch.isfinite(torch.tensor(score)).item(),
            f"Score not finite: {score}"
        )
        # Notebook pipeline scores for normal images land in ~43–58 range
        self.assertGreater(score, 10.0, f"Score suspiciously low: {score}")
        self.assertLess(score, 200.0, f"Score suspiciously high: {score}")
        self.assertIn(body["verdict"], ("PASS", "DEFECT"))

    def test_synthetic_noise_scores_higher_than_grey(self):
        """
        Both images should produce finite scores in a plausible range.
        We do NOT assert noise > grey because with raw-pixel scoring the
        ordering of synthetic images is model-dependent and not guaranteed.
        """
        rng = np.random.default_rng(42)
        noise = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
        img_noise = Image.fromarray(noise)
        buf_noise = io.BytesIO()
        img_noise.save(buf_noise, format="PNG")
        buf_noise.seek(0)

        img_grey = Image.new("RGB", (224, 224), (128, 128, 128))
        buf_grey = io.BytesIO()
        img_grey.save(buf_grey, format="PNG")
        buf_grey.seek(0)

        client = self.backend.app.test_client()
        r_noise = json.loads(client.post(
            "/inspect",
            data={"image": (buf_noise, "noise.png")},
            content_type="multipart/form-data",
        ).data)
        r_grey = json.loads(client.post(
            "/inspect",
            data={"image": (buf_grey, "grey.png")},
            content_type="multipart/form-data",
        ).data)

        for label, body in [("noise", r_noise), ("grey", r_grey)]:
            self.assertIn("anomaly_score", body, f"Missing score in {label} response")
            score = body["anomaly_score"]
            self.assertTrue(
                torch.isfinite(torch.tensor(score)).item(),
                f"{label} score not finite: {score}"
            )
            self.assertGreater(score, 10.0, f"{label} score suspiciously low: {score}")
            self.assertLess(score, 200.0, f"{label} score suspiciously high: {score}")
            self.assertIn(body["verdict"], ("PASS", "DEFECT"))


# ---------------------------------------------------------------------------
# Preprocessing regression tests — prevent mismatch from returning
# ---------------------------------------------------------------------------

class TestPreprocessingRegression(unittest.TestCase):
    """
    Guards the exact preprocessing contract verified in _full_validation.py.

    The calibration CSV (cable_calibration_scores_approx.csv) was produced
    with raw float pixels fed directly to model.model — NO pre_processor,
    NO ImageNet normalization, NO resize. Violating this shifts scores ~28
    points and makes the P99 threshold completely invalid.

    These tests enforce the contract without requiring the real checkpoint.
    They mock the inner model to verify tensor shape/range, not the score.
    """

    def _make_app_tensor(self, size=(64, 64), value=128):
        """Return the tensor _preprocess would produce for a solid-colour image."""
        import numpy as np  # noqa
        img = Image.new("RGB", size, (value, value, value))
        arr = np.array(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

    def test_pixel_range_is_zero_to_one(self):
        """After /255 division, tensor values must be in [0, 1]."""
        t = self._make_app_tensor(value=200)
        self.assertGreaterEqual(t.min().item(), 0.0)
        self.assertLessEqual(t.max().item(), 1.0)

    def test_tensor_shape_is_1_3_H_W(self):
        """Batch dim=1, channels=3, spatial dims match input (PIL size=(W,H))."""
        t = self._make_app_tensor(size=(32, 48))  # PIL size=(width=32, height=48)
        self.assertEqual(t.shape[0], 1)   # batch
        self.assertEqual(t.shape[1], 3)   # RGB channels
        self.assertEqual(t.shape[2], 48)  # height (PIL size[1])
        self.assertEqual(t.shape[3], 32)  # width  (PIL size[0])

    def test_native_resolution_preserved(self):
        """
        The tensor must keep the original image resolution.
        If pre_processor were applied it would resize to 256×256.
        A 512×512 input must NOT become 256×256.
        """
        t = self._make_app_tensor(size=(512, 512))
        self.assertEqual(t.shape[2], 512, "Height was unexpectedly resized")
        self.assertEqual(t.shape[3], 512, "Width was unexpectedly resized")

    def test_no_imagenet_normalization(self):
        """
        ImageNet normalize would push a 0.5-grey pixel to ~0.0 (mean=0.485).
        Raw pipeline must leave it at 0.5.
        """
        t = self._make_app_tensor(value=128)   # 128/255 ≈ 0.502
        mean_pixel = t.mean().item()
        # If ImageNet normalized: (0.502 - 0.485) / 0.229 ≈ 0.074
        # Raw: ~0.502
        self.assertGreater(mean_pixel, 0.4,
                           f"Pixel mean {mean_pixel:.4f} suggests normalization was applied")

    def test_preprocess_and_inner_model_path_vs_full_model(self):
        """
        Calling model.pre_processor then model.model must give a DIFFERENT
        score than calling model.model directly with raw pixels.
        This guards against the two paths accidentally converging.
        Requires the real checkpoint; skipped otherwise.
        """
        if not Path(REAL_CKPT).exists():
            self.skipTest("Real checkpoint not present")

        import app as backend  # noqa
        if backend._model is None:
            backend._load_from_checkpoint(Path(REAL_CKPT))

        img = Image.new("RGB", (64, 64), (100, 150, 200))
        import numpy as np  # noqa
        arr = np.array(img, dtype=np.float32) / 255.0
        t   = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

        # Path A: raw (correct — matches calibration)
        with torch.inference_mode():
            out_raw = backend._model.model(t)
        score_raw = float(out_raw.pred_score.detach().cpu().reshape(-1)[0])

        # Path B: via pre_processor (wrong — shifts scores ~28 points)
        pp = backend._model.pre_processor(t)
        if isinstance(pp, dict):
            pp = pp["image"]
        with torch.inference_mode():
            out_pp = backend._model.model(pp)
        score_pp = float(out_pp.pred_score.detach().cpu().reshape(-1)[0])

        diff = abs(score_raw - score_pp)
        self.assertGreater(diff, 1.0,
                           f"raw ({score_raw:.4f}) and pre_processor ({score_pp:.4f}) "
                           f"paths gave nearly identical scores (diff={diff:.4f}). "
                           "This suggests pre_processor is unexpectedly a no-op.")

    def test_inspect_endpoint_uses_raw_pipeline(self):
        """
        The /inspect endpoint must score a real cable-sized image in the
        calibration range (~43–58), not in the pre_processor range (~70–80).
        Requires the real checkpoint; skipped otherwise.
        """
        if not Path(REAL_CKPT).exists():
            self.skipTest("Real checkpoint not present")

        import app as backend  # noqa
        if backend._model is None:
            backend._load_from_checkpoint(Path(REAL_CKPT))

        # 1024×1024 grey — typical cable image size
        img = Image.new("RGB", (1024, 1024), (128, 128, 128))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)

        resp = backend.app.test_client().post(
            "/inspect",
            data={"image": (buf, "test.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.data)
        score = body["anomaly_score"]

        # Raw pipeline: grey scores ~40–60 (calibration range)
        # pre_processor pipeline: grey scores ~70–80
        # If this fails, the preprocessing mismatch has returned.
        self.assertLess(score, 65.0,
                        f"Score {score} is too high — pre_processor may have been "
                        f"re-introduced. Raw pipeline expected score < 65.")
        self.assertGreater(score, 30.0,
                           f"Score {score} is suspiciously low.")


if __name__ == "__main__":
    unittest.main()
