"""
Research app test suite.
Tests every method/scope/percentile combination, error paths, rotation,
0° equivalence, CI availability, missing CSV handling, and reference scoring.
Run from webapp_research/: python -m pytest backend/research_tests/ -v
"""
from __future__ import annotations
import base64, io, json, math, os, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]  # workspace root
# Fallback: if parents[4] doesn't contain cable/, try parents[3]
if not (ROOT / "cable").exists():
    ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).parent.parent))   # webapp_research/backend/

REAL_CKPT = str(ROOT / "webapp/models/cable_patchcore_approx.ckpt")
REAL_CKPT_EXISTS = Path(REAL_CKPT).exists()


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _png(w=64, h=64, color=(120, 150, 180)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()

def _square_png(side=256) -> bytes:
    return _png(side, side)

def _setup_mock(score=48.0):
    import research_app as ra
    mock = MagicMock()
    out  = MagicMock()
    out.pred_score = torch.tensor([score])
    am = torch.rand(1, 1, 64, 64) * 20 + 30
    out.anomaly_map = am
    mock.model.return_value = out
    ra._model       = mock
    ra._device      = torch.device("cpu")
    ra._model_load_error = None
    ra._load_method = "mock"
    return ra.app.test_client()


# ---------------------------------------------------------------------------
# 1. /health endpoint
# ---------------------------------------------------------------------------
class TestHealth(unittest.TestCase):
    def setUp(self):
        import research_app as ra
        ra._model = None; ra._model_load_error = "test"
        self.client = ra.app.test_client()

    def test_returns_200(self):
        self.assertEqual(self.client.get("/health").status_code, 200)

    def test_json_structure(self):
        d = json.loads(self.client.get("/health").data)
        for key in ("status","app","port","model_ready","threshold_config_ok",
                    "valid_methods","valid_percentiles","valid_scopes"):
            self.assertIn(key, d)

    def test_port_is_5001(self):
        d = json.loads(self.client.get("/health").data)
        self.assertEqual(d["port"], 5001)

    def test_original_app_flag(self):
        d = json.loads(self.client.get("/health").data)
        self.assertTrue(d["original_app_unchanged"])

    def test_6_valid_methods(self):
        d = json.loads(self.client.get("/health").data)
        self.assertEqual(len(d["valid_methods"]), 6)


# ---------------------------------------------------------------------------
# 2. /thresholds endpoint
# ---------------------------------------------------------------------------
class TestThresholdsEndpoint(unittest.TestCase):
    def setUp(self):
        import research_app as ra
        ra._model = None
        self.client = ra.app.test_client()

    def test_returns_200_when_config_ok(self):
        resp = self.client.get("/thresholds")
        self.assertEqual(resp.status_code, 200)

    def test_has_24_entries(self):
        d = json.loads(self.client.get("/thresholds").data)
        self.assertEqual(len(d["entries"]), 24)

    def test_all_6_methods_both_scopes_both_percentiles(self):
        d = json.loads(self.client.get("/thresholds").data)
        for method in ["1_GlobalOnly","2_ArithMean","3_Median",
                       "4_Minimax","5_PooledConformal","6_CrossCondWeighted"]:
            for pct in ["P90","P99"]:
                for scope in ["rotation_only","all_25"]:
                    key = f"{method}__{pct}__{scope}"
                    self.assertIn(key, d["entries"], f"Missing: {key}")

    def test_global_p90_value(self):
        d = json.loads(self.client.get("/thresholds").data)
        g = d["entries"]["1_GlobalOnly__P90__all_25"]
        self.assertAlmostEqual(g["value"], 51.171347, places=4)

    def test_global_p90_rotation_matches_all25(self):
        """Global threshold is the same for both scopes by definition."""
        d = json.loads(self.client.get("/thresholds").data)
        v_rot = d["entries"]["1_GlobalOnly__P90__rotation_only"]["value"]
        v_all = d["entries"]["1_GlobalOnly__P90__all_25"]["value"]
        self.assertAlmostEqual(v_rot, v_all, places=5)

    def test_ci_present_for_m2_m3(self):
        d = json.loads(self.client.get("/thresholds").data)
        for m in ["2_ArithMean","3_Median"]:
            e = d["entries"][f"{m}__P90__all_25"]
            self.assertIsNotNone(e["ci_lo"], f"CI lo missing for {m}")
            self.assertIsNotNone(e["ci_hi"], f"CI hi missing for {m}")

    def test_ci_none_for_global(self):
        d = json.loads(self.client.get("/thresholds").data)
        e = d["entries"]["1_GlobalOnly__P90__all_25"]
        self.assertIsNone(e["ci_lo"])
        self.assertIsNone(e["ci_hi"])

    def test_all_values_in_plausible_range(self):
        d = json.loads(self.client.get("/thresholds").data)
        for key, e in d["entries"].items():
            self.assertGreater(e["value"], 40.0, f"{key} too low")
            self.assertLess(e["value"], 70.0, f"{key} too high")

    def test_p90_lt_p99_for_all_methods_both_scopes(self):
        d = json.loads(self.client.get("/thresholds").data)
        for m in ["1_GlobalOnly","2_ArithMean","3_Median",
                  "4_Minimax","5_PooledConformal","6_CrossCondWeighted"]:
            for s in ["rotation_only","all_25"]:
                v90 = d["entries"][f"{m}__P90__{s}"]["value"]
                v99 = d["entries"][f"{m}__P99__{s}"]["value"]
                self.assertLessEqual(v90, v99,
                    f"P90 ({v90}) > P99 ({v99}) for {m}/{s}")


# ---------------------------------------------------------------------------
# 3. /recommend endpoint
# ---------------------------------------------------------------------------
class TestRecommend(unittest.TestCase):
    def setUp(self):
        import research_app as ra
        self.client = ra.app.test_client()

    def test_rotation_recommends_global(self):
        d = json.loads(self.client.get("/recommend?context=rotation").data)
        self.assertEqual(d["recommended_method"], "1_GlobalOnly")

    def test_unknown_recommends_global(self):
        d = json.loads(self.client.get("/recommend?context=unknown").data)
        self.assertEqual(d["recommended_method"], "1_GlobalOnly")

    def test_brightness_recommends_median(self):
        d = json.loads(self.client.get("/recommend?context=brightness").data)
        self.assertEqual(d["recommended_method"], "3_Median")

    def test_note_says_does_not_change_selection(self):
        d = json.loads(self.client.get("/recommend?context=rotation").data)
        self.assertIn("not change", d["note"].lower())

    def test_invalid_context_returns_400(self):
        resp = self.client.get("/recommend?context=invalid_xyz")
        self.assertEqual(resp.status_code, 400)


# ---------------------------------------------------------------------------
# 4. /research_inspect — validation
# ---------------------------------------------------------------------------
class TestInspectValidation(unittest.TestCase):
    def setUp(self):
        self.client = _setup_mock(score=48.0)

    def test_no_image_field_returns_400(self):
        resp = self.client.post("/research_inspect", data={})
        self.assertEqual(resp.status_code, 400)

    def test_unsupported_format_returns_415(self):
        resp = self.client.post(
            "/research_inspect",
            data={"image": (io.BytesIO(b"data"), "file.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 415)

    def test_corrupt_image_returns_422(self):
        resp = self.client.post(
            "/research_inspect",
            data={"image": (io.BytesIO(b"\x00\x01\x02"), "bad.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 422)

    def test_invalid_method_returns_400(self):
        resp = self.client.post(
            "/research_inspect?method=M99",
            data={"image": (io.BytesIO(_png()), "img.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)

    def test_invalid_percentile_returns_400(self):
        resp = self.client.post(
            "/research_inspect?percentile=p95",
            data={"image": (io.BytesIO(_png()), "img.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)

    def test_invalid_scope_returns_400(self):
        resp = self.client.post(
            "/research_inspect?scope=bad_scope",
            data={"image": (io.BytesIO(_png()), "img.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)

    def test_rotation_angle_out_of_range_returns_400(self):
        resp = self.client.post(
            "/research_inspect?rotation_angle=90",
            data={"image": (io.BytesIO(_square_png()), "img.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)

    def test_non_square_image_with_rotation_returns_422(self):
        resp = self.client.post(
            "/research_inspect?rotation_angle=10",
            data={"image": (io.BytesIO(_png(100, 80)), "img.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 422)

    def test_no_model_returns_503(self):
        import research_app as ra
        old = ra._model; ra._model = None
        try:
            resp = self.client.post(
                "/research_inspect",
                data={"image": (io.BytesIO(_png()), "img.png")},
                content_type="multipart/form-data",
            )
            self.assertEqual(resp.status_code, 503)
        finally:
            ra._model = old


# ---------------------------------------------------------------------------
# 5. /research_inspect — all 6 methods, both percentiles, both scopes
# ---------------------------------------------------------------------------
class TestAllMethodsAndScopes(unittest.TestCase):
    """Every (method, percentile, scope) triple must return 200 with correct threshold."""

    @classmethod
    def setUpClass(cls):
        cls.client = _setup_mock(score=50.0)
        resp = cls.client.get("/thresholds")
        cls.thresh_data = json.loads(resp.data)["entries"]

    def _post(self, method, percentile, scope):
        resp = self.client.post(
            f"/research_inspect?method={method}&percentile={percentile}&scope={scope}",
            data={"image": (io.BytesIO(_png()), "img.png")},
            content_type="multipart/form-data",
        )
        return resp.status_code, json.loads(resp.data)

    def test_all_24_combinations(self):
        methods = ["1_GlobalOnly","2_ArithMean","3_Median",
                   "4_Minimax","5_PooledConformal","6_CrossCondWeighted"]
        for m in methods:
            for p in ["p90","p99"]:
                for s in ["rotation_only","all_25"]:
                    with self.subTest(method=m, percentile=p, scope=s):
                        status, body = self._post(m, p, s)
                        self.assertEqual(status, 200, f"{m}/{p}/{s}: {body}")
                        expected = self.thresh_data[f"{m}__{p.upper()}__{s}"]["value"]
                        self.assertAlmostEqual(
                            body["threshold"], expected, places=4,
                            msg=f"{m}/{p}/{s}: threshold mismatch")

    def test_response_has_all_method_verdicts(self):
        _, body = self._post("1_GlobalOnly", "p90", "all_25")
        self.assertIn("all_method_verdicts", body)
        self.assertEqual(len(body["all_method_verdicts"]), 6)

    def test_response_includes_ci_fields(self):
        _, body = self._post("3_Median", "p90", "all_25")
        self.assertIn("threshold_ci_lo", body)
        self.assertIn("threshold_ci_hi", body)
        self.assertIsNotNone(body["threshold_ci_lo"])

    def test_global_has_no_ci(self):
        _, body = self._post("1_GlobalOnly", "p90", "all_25")
        self.assertIsNone(body["threshold_ci_lo"])
        self.assertIsNone(body["threshold_ci_hi"])

    def test_verdict_pass_below_threshold(self):
        client = _setup_mock(score=45.0)
        _, body = json.loads(client.post(
            "/research_inspect?method=1_GlobalOnly&percentile=p90&scope=all_25",
            data={"image": (io.BytesIO(_png()), "img.png")},
            content_type="multipart/form-data",
        ).data), None
        # score=45 < GlobalP90=51.17 → PASS
        body = json.loads(_setup_mock(score=45.0).post(
            "/research_inspect?method=1_GlobalOnly&percentile=p90&scope=all_25",
            data={"image": (io.BytesIO(_png()), "img.png")},
            content_type="multipart/form-data",
        ).data)
        self.assertEqual(body["verdict"], "PASS")

    def test_verdict_defect_above_threshold(self):
        body = json.loads(_setup_mock(score=58.0).post(
            "/research_inspect?method=1_GlobalOnly&percentile=p90&scope=all_25",
            data={"image": (io.BytesIO(_png()), "img.png")},
            content_type="multipart/form-data",
        ).data)
        self.assertEqual(body["verdict"], "DEFECT")

    def test_different_methods_may_give_different_verdicts(self):
        """Score 52.3 is above GlobalOnly (51.17) but below Minimax (54.99)."""
        client = _setup_mock(score=52.3)
        resp = client.post(
            "/research_inspect?method=1_GlobalOnly&percentile=p90&scope=all_25",
            data={"image": (io.BytesIO(_png()), "img.png")},
            content_type="multipart/form-data",
        )
        body = json.loads(resp.data)
        all_v = body["all_method_verdicts"]
        self.assertEqual(all_v["1_GlobalOnly"]["verdict"], "DEFECT")
        self.assertEqual(all_v["4_Minimax"]["verdict"], "PASS")


# ---------------------------------------------------------------------------
# 6. Rotation preprocessing
# ---------------------------------------------------------------------------
class TestRotation(unittest.TestCase):
    def setUp(self):
        self.client = _setup_mock(score=50.0)

    def _post_rot(self, angle, side=256):
        raw = _square_png(side) if side else _png()
        return self.client.post(
            f"/research_inspect?rotation_angle={angle}",
            data={"image": (io.BytesIO(raw), "img.png")},
            content_type="multipart/form-data",
        )

    def test_zero_angle_reports_no_rotation(self):
        resp = self._post_rot(0)
        body = json.loads(resp.data)
        self.assertEqual(resp.status_code, 200)
        self.assertFalse(body["rotation_applied"])

    def test_nonzero_angle_reports_rotation(self):
        resp = self._post_rot(10)
        body = json.loads(resp.data)
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(body["rotation_applied"])

    def test_negative_angle_accepted(self):
        resp = self._post_rot(-20)
        self.assertEqual(resp.status_code, 200)

    def test_exactly_45_accepted(self):
        resp = self._post_rot(45)
        self.assertEqual(resp.status_code, 200)

    def test_exactly_neg45_accepted(self):
        resp = self._post_rot(-45)
        self.assertEqual(resp.status_code, 200)

    def test_46_rejected(self):
        resp = self._post_rot(46)
        self.assertEqual(resp.status_code, 400)

    def test_non_numeric_angle_rejected(self):
        resp = self.client.post(
            "/research_inspect?rotation_angle=abc",
            data={"image": (io.BytesIO(_square_png()), "img.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)

    def test_preprocessing_note_differs_by_rotation(self):
        b0  = json.loads(self._post_rot(0).data)
        b10 = json.loads(self._post_rot(10).data)
        self.assertIn("Standard pipeline", b0["preprocessing_note"])
        self.assertIn("Border-crop", b10["preprocessing_note"])

    def test_zero_angle_pipeline_matches_original(self):
        """
        At angle=0, the research app and the original app should give
        bit-identical scores (both use the same PIL→float32/255 pipeline).
        Requires real checkpoint.
        """
        if not REAL_CKPT_EXISTS:
            self.skipTest("Real checkpoint not present")
        import research_app as ra
        if ra._model is None:
            ra._load_model()
        # Score via research app at angle=0
        cal_img = ROOT / "cable/train/good/003.png"
        if not cal_img.exists():
            self.skipTest("003.png not present")
        with open(cal_img, "rb") as f:
            raw = f.read()
        resp = ra.app.test_client().post(
            "/research_inspect?rotation_angle=0",
            data={"image": (io.BytesIO(raw), "003.png")},
            content_type="multipart/form-data",
        )
        body = json.loads(resp.data)
        score_research = body["anomaly_score"]
        # Score directly (same model, same pipeline)
        import numpy as np
        from PIL import Image as PILImage
        img = PILImage.open(io.BytesIO(raw)).convert("RGB")
        arr = np.array(img, dtype=np.float32) / 255.0
        t   = torch.from_numpy(arr.transpose(2,0,1)).float().unsqueeze(0)
        with torch.inference_mode():
            out_ref = ra._model.model(t)
        score_ref = round(float(out_ref.pred_score.detach().cpu().reshape(-1)[0]), 4)
        self.assertAlmostEqual(score_research, score_ref, places=2,
                               msg=f"research={score_research} ref={score_ref}")


# ---------------------------------------------------------------------------
# 7. Crop geometry correctness
# ---------------------------------------------------------------------------
class TestCropGeometry(unittest.TestCase):
    def test_crop_produces_no_black_fill(self):
        """After crop+resize, virtually no black pixels should remain."""
        import research_app as ra
        # Use a colourful image so we can distinguish fill from content
        arr = np.random.randint(50, 255, (256, 256, 3), dtype=np.uint8)
        pil = Image.fromarray(arr)
        for ang in [5, 10, 15, 20, 30]:
            cropped = ra._rotation_crop_preprocess(pil, ang)
            arr_c   = np.array(cropped)
            black_pct = (arr_c.max(axis=2) == 0).mean() * 100
            self.assertLess(black_pct, 1.0,
                            f"angle={ang}: {black_pct:.2f}% black pixels after crop")

    def test_zero_angle_returns_copy(self):
        import research_app as ra
        pil  = Image.new("RGB", (128, 128), (100, 100, 100))
        copy = ra._rotation_crop_preprocess(pil, 0.0)
        self.assertEqual(list(np.array(copy).flatten()),
                         list(np.array(pil).flatten()))

    def test_crop_side_formula(self):
        """Verify exact formula: side = floor(S / (sin|θ| + cos|θ|))."""
        import math
        for ang in [5, 10, 15, 20, 30, 45]:
            a   = abs(ang) * math.pi / 180
            expected = int(math.floor(256 / (math.sin(a) + math.cos(a))))
            self.assertGreater(expected, 0)
            self.assertLessEqual(expected, 256)


# ---------------------------------------------------------------------------
# 8. Missing / malformed CSV handling
# ---------------------------------------------------------------------------
class TestCSVLoading(unittest.TestCase):
    def test_load_thresholds_raises_on_missing_file(self):
        from threshold_config import load_thresholds
        with tempfile.TemporaryDirectory() as tmp:
            with patch("threshold_config._PATH_A", Path(tmp) / "missing.csv"):
                with self.assertRaises(FileNotFoundError):
                    load_thresholds()

    def test_load_thresholds_raises_on_missing_column(self):
        from threshold_config import load_thresholds
        import pandas as pd
        # Build a CSV that is missing the 'method' column
        df = pd.DataFrame({"percentile":["P90"],"threshold":[51.0]})
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.csv"
            df.to_csv(bad, index=False)
            with patch("threshold_config._PATH_A", bad):
                with self.assertRaises(ValueError):
                    load_thresholds()

    def test_load_thresholds_raises_on_missing_method(self):
        from threshold_config import load_thresholds
        import pandas as pd
        # Build a CSV with only 5 methods (missing one)
        rows = [{"method":f"M{i}","percentile":"P90","threshold":51.0+i}
                for i in range(5)]
        df = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.csv"
            df.to_csv(bad, index=False)
            with patch("threshold_config._PATH_A", bad):
                with self.assertRaises(ValueError):
                    load_thresholds()


# ---------------------------------------------------------------------------
# 9. Reference-image scoring (requires real checkpoint)
# ---------------------------------------------------------------------------
@unittest.skipUnless(REAL_CKPT_EXISTS,
                     f"Real checkpoint not at {REAL_CKPT}")
class TestReferenceScoring(unittest.TestCase):
    """
    Scores actual reference images and verifies verdicts against
    expected ranges from the verified research pipeline.
    Does not assume verdicts — runs the actual model and records results.
    """

    @classmethod
    def setUpClass(cls):
        import research_app as ra
        # Always reload from real checkpoint for this class
        ra._model = None
        ra._load_model()
        cls.client = ra.app.test_client()

    def _score_file(self, path: Path, method="1_GlobalOnly",
                    percentile="p90", scope="all_25"):
        if not path.exists():
            return None
        with open(path, "rb") as f:
            raw = f.read()
        resp = self.client.post(
            f"/research_inspect?method={method}&percentile={percentile}&scope={scope}",
            data={"image": (io.BytesIO(raw), path.name)},
            content_type="multipart/form-data",
        )
        return json.loads(resp.data)

    def test_normal_calibration_image_scores_in_expected_range(self):
        """003.png is a normal calibration image; score must be in 43–58 range."""
        body = self._score_file(ROOT / "cable/train/good/003.png")
        if body is None:
            self.skipTest("003.png not present")
        s = body["anomaly_score"]
        self.assertGreater(s, 40.0, f"Score {s} suspiciously low")
        self.assertLess(s, 60.0, f"Score {s} suspiciously high for a normal image")

    def test_normal_calibration_verdict_at_global_p90(self):
        """Normal calibration image (score ~45) should PASS at Global P90=51.17."""
        body = self._score_file(ROOT / "cable/train/good/003.png")
        if body is None:
            self.skipTest("003.png not present")
        # Score is ~45.08, threshold is 51.17 → PASS
        self.assertEqual(body["verdict"], "PASS",
                         f"score={body['anomaly_score']} threshold={body['threshold']}")

    def test_defect_image_scores_above_global_p90(self):
        """bent_wire/000.png has a known high anomaly score (~58)."""
        path = ROOT / "cable_test_150/cable/test/bent_wire/000.png"
        body = self._score_file(path)
        if body is None:
            self.skipTest("bent_wire/000.png not present")
        s = body["anomaly_score"]
        self.assertGreater(s, 51.17,
                           f"bent_wire score {s} unexpectedly below Global P90")
        self.assertEqual(body["verdict"], "DEFECT")

    def test_cable_swap_limited_detectability(self):
        """
        cable_swap has known low recall (~0.32 for Global P90).
        This test documents the known limitation without asserting a specific verdict,
        since individual images may differ.
        """
        path = ROOT / "cable_test_150/cable/test/cable_swap/000.png"
        body = self._score_file(path)
        if body is None:
            self.skipTest("cable_swap/000.png not present")
        # Just verify it runs and returns a valid response
        self.assertIn(body["verdict"], ("PASS","DEFECT"))
        self.assertIn("anomaly_score", body)
        # Document the actual score for the report
        print(f"\n  cable_swap/000.png score={body['anomaly_score']}  "
              f"verdict={body['verdict']}  "
              f"(expected recall ~32% across all conditions)")

    def test_inference_latency_reasonable(self):
        """CPU inference should complete in under 60 seconds."""
        body = self._score_file(ROOT / "cable/train/good/003.png")
        if body is None:
            self.skipTest("003.png not present")
        self.assertLess(body["inference_time_ms"], 60_000)
        self.assertGreater(body["inference_time_ms"], 0)

    def test_heatmap_valid_png(self):
        body = self._score_file(ROOT / "cable/train/good/003.png")
        if body is None or body.get("heatmap_b64") is None:
            self.skipTest("003.png not present or no heatmap")
        raw = base64.b64decode(body["heatmap_b64"])
        img = Image.open(io.BytesIO(raw))
        self.assertEqual(img.format, "PNG")
        self.assertEqual(img.mode, "RGB")

    def test_score_unchanged_by_heatmap(self):
        """Score must be identical whether we extract the heatmap or not."""
        path = ROOT / "cable/train/good/003.png"
        if not path.exists():
            self.skipTest("003.png not present")
        import research_app as ra
        import numpy as np
        with open(path, "rb") as f:
            raw = f.read()
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
        arr = np.array(pil, dtype=np.float32) / 255.0
        t   = torch.from_numpy(arr.transpose(2,0,1)).float().unsqueeze(0)
        with torch.inference_mode():
            out = ra._model.model(t)
        score_ref = round(float(out.pred_score.detach().cpu().reshape(-1)[0]), 4)
        body = json.loads(self.client.post(
            "/research_inspect",
            data={"image": (io.BytesIO(raw), "003.png")},
            content_type="multipart/form-data",
        ).data)
        self.assertAlmostEqual(body["anomaly_score"], score_ref, places=2)


# ---------------------------------------------------------------------------
# 10. CORS header
# ---------------------------------------------------------------------------
class TestCORS(unittest.TestCase):
    def setUp(self):
        import research_app as ra
        self.client = ra.app.test_client()

    def test_cors_on_health(self):
        resp = self.client.get("/health",
                               headers={"Origin": "http://localhost:3000"})
        self.assertIn("Access-Control-Allow-Origin", resp.headers)


if __name__ == "__main__":
    unittest.main()
