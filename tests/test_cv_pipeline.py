"""Comprehensive unit tests for pixel-only CV pipeline, occlusion detection, and scene simulator."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from cv.annotator import annotate_frame
from cv.backends import DebrisDetectorBackend, OnnxYoloDebrisBackend, OpenCVDebrisBackend
from cv.pipeline import analyze_floor_frame, compare_before_after
from sim.debris_simulator import DebrisSceneSimulator


class CvPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sim = DebrisSceneSimulator(site_id="street_plaza", seed=42)
        # Warm up OpenCV & simulator background caches once
        warm = cls.sim.render_frame(site_id="street_plaza", lighting="day", cleaned=True)
        analyze_floor_frame(warm, site_id="street_plaza", lighting="day")

    def test_simulator_determinism_and_shape(self) -> None:
        f1 = self.sim.render_frame(
            site_id="street_plaza",
            lighting="day",
            targets=[{"kind": "dry_snow", "radius_m": 1.1}],
            pedestrian_visible=True,
        )
        f2 = self.sim.render_frame(
            site_id="street_plaza",
            lighting="day",
            targets=[{"kind": "dry_snow", "radius_m": 1.1}],
            pedestrian_visible=True,
        )
        self.assertEqual(f1.shape, (720, 1280, 3))
        self.assertEqual(f1.dtype, np.uint8)
        self.assertTrue(np.array_equal(f1, f2))

    def test_all_six_classes_across_day_dusk_night(self) -> None:
        cases = [
            ("street_plaza", "dry_snow", False, None),
            ("street_plaza", "wet_snow", False, "snow_turbo"),
            ("street_plaza", "ice_patch", False, "slow_ice"),
            ("street_plaza", "large_obstacle", True, "bypass_obstacle"),
            ("campus_hall", "dry_trash", False, None),
            ("campus_hall", "wet_hazard", True, "bypass_obstacle"),
            ("campus_hall", "large_obstacle", True, "bypass_obstacle"),
        ]
        for lighting in ("day", "dusk", "night"):
            for site_id, kind, exp_avoid, exp_action in cases:
                with self.subTest(lighting=lighting, site_id=site_id, kind=kind):
                    frame = self.sim.render_frame(
                        site_id=site_id,
                        lighting=lighting,
                        targets=[{"kind": kind}],
                        cleaned=False,
                    )
                    res = analyze_floor_frame(frame, site_id=site_id, lighting=lighting)
                    self.assertTrue(res["ok"])
                    self.assertFalse(res["sensor_fouled"])
                    self.assertLess(res["processing_ms"], 150.0)
                    detected_kinds = [d["kind"] for d in res["detections"]]
                    self.assertIn(kind, detected_kinds, f"Expected {kind}, got {detected_kinds}")

                    matched = next(d for d in res["detections"] if d["kind"] == kind)
                    self.assertEqual(matched["avoid_contact"], exp_avoid)
                    self.assertTrue(bool(matched["label_ru"]))
                    self.assertEqual(len(matched["bbox"]), 4)
                    self.assertEqual(len(matched["ground_offset_m"]), 2)
                    self.assertGreater(matched["confidence"], 0.65)
                    if exp_action is not None:
                        self.assertEqual(res["recommended_action"], exp_action)

    def test_clean_frames_both_sites_and_all_lightings(self) -> None:
        for site_id in ("street_plaza", "campus_hall"):
            for lighting in ("day", "dusk", "night"):
                with self.subTest(site_id=site_id, lighting=lighting):
                    frame = self.sim.render_frame(site_id=site_id, lighting=lighting, cleaned=True)
                    res = analyze_floor_frame(frame, site_id=site_id, lighting=lighting)
                    self.assertTrue(res["is_clean"])
                    self.assertGreaterEqual(res["cleanliness_score"], 95.0)
                    self.assertEqual(res["detections"], [])
                    self.assertFalse(res["sensor_fouled"])
                    self.assertEqual(res["recommended_action"], "continue")

    def test_floor_camera_role_detection(self) -> None:
        frame = self.sim.render_frame(
            site_id="street_plaza",
            camera_role="floor",
            lighting="day",
            targets=[{"kind": "wet_snow"}],
        )
        res = analyze_floor_frame(frame, site_id="street_plaza", camera_role="floor", lighting="day")
        self.assertIn("wet_snow", [d["kind"] for d in res["detections"]])
        self.assertEqual(res["recommended_action"], "snow_turbo")

    def test_wet_snow_lens_occlusion_across_lighting(self) -> None:
        for lighting in ("day", "dusk", "night"):
            with self.subTest(lighting=lighting):
                clear_frame = self.sim.render_frame(
                    site_id="street_plaza",
                    lighting=lighting,
                    targets=[{"kind": "dry_snow"}],
                    sensor_occlusion_pct=0.0,
                )
                clear_res = analyze_floor_frame(clear_frame, site_id="street_plaza", lighting=lighting)
                self.assertLess(clear_res["sensor_occlusion_pct"], 10.0)
                self.assertFalse(clear_res["sensor_fouled"])

                mild_frame = self.sim.render_frame(
                    site_id="street_plaza",
                    lighting=lighting,
                    targets=[{"kind": "wet_snow"}],
                    sensor_occlusion_pct=20.0,
                )
                mild_res = analyze_floor_frame(mild_frame, site_id="street_plaza", lighting=lighting)
                self.assertGreater(mild_res["sensor_occlusion_pct"], 8.0)
                self.assertLess(mild_res["sensor_occlusion_pct"], 45.0)
                self.assertFalse(mild_res["sensor_fouled"])

                fouled_frame = self.sim.render_frame(
                    site_id="street_plaza",
                    lighting=lighting,
                    targets=[{"kind": "wet_snow"}],
                    sensor_occlusion_pct=65.0,
                )
                fouled_res = analyze_floor_frame(fouled_frame, site_id="street_plaza", lighting=lighting)
                self.assertGreaterEqual(fouled_res["sensor_occlusion_pct"], 45.0)
                self.assertTrue(fouled_res["sensor_fouled"])
                self.assertEqual(fouled_res["recommended_action"], "activate_heater_or_dock")
                self.assertFalse(fouled_res["is_clean"])

    def test_compare_before_after_and_saved_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            before_path = Path(tmp) / "before.jpg"
            after_path = Path(tmp) / "after.jpg"
            before = self.sim.render_frame(
                site_id="street_plaza",
                lighting="day",
                targets=[{"kind": "dry_snow"}, {"kind": "wet_snow"}],
                cleaned=False,
            )
            after = self.sim.render_frame(
                site_id="street_plaza",
                lighting="day",
                targets=[{"kind": "dry_snow"}, {"kind": "wet_snow"}],
                cleaned=True,
            )
            cmp = compare_before_after(
                before,
                after,
                site_id="street_plaza",
                lighting="day",
                save_before_path=str(before_path),
                save_after_path=str(after_path),
            )
            self.assertGreater(cmp["after_score"], cmp["before_score"])
            self.assertGreater(cmp["improvement_pct"], 25.0)
            self.assertTrue(cmp["verified_clean"])
            self.assertTrue(before_path.is_file())
            self.assertTrue(after_path.is_file())
            with Image.open(before_path) as im_b:
                self.assertEqual(im_b.size, (1280, 720))
            with Image.open(after_path) as im_a:
                self.assertEqual(im_a.size, (1280, 720))

    def test_annotator_preserves_input_and_draws_hud(self) -> None:
        frame = self.sim.render_frame(
            site_id="street_plaza",
            lighting="night",
            targets=[{"kind": "large_obstacle"}],
            sensor_occlusion_pct=65.0,
        )
        orig_copy = frame.copy()
        res = analyze_floor_frame(frame, site_id="street_plaza", lighting="night")
        annotated = annotate_frame(
            frame,
            res,
            telemetry={
                "site_id": "street_plaza",
                "pose": {"x": 2.5, "y": -1.0, "yaw_deg": 45.0},
                "cleaning_mode": "snow_blower",
                "battery_pct": 81.5,
            },
        )
        self.assertTrue(np.array_equal(frame, orig_copy), "annotate_frame must not mutate input")
        self.assertEqual(annotated.shape, frame.shape)
        self.assertEqual(annotated.dtype, np.uint8)
        self.assertFalse(np.array_equal(annotated, frame))

    def test_world_pose_projection_in_simulator(self) -> None:
        # Target directly 2.5 m in front of robot at (0, 0, yaw=0) should appear and be detected
        f_front = self.sim.render_frame(
            site_id="street_plaza",
            robot_pose=(0.0, 0.0, 0.0),
            targets=[{"id": "s1", "kind": "dry_snow", "x": 2.5, "y": 0.0, "radius_m": 1.1}],
        )
        res_front = analyze_floor_frame(f_front, site_id="street_plaza")
        self.assertIn("dry_snow", [d["kind"] for d in res_front["detections"]])

        # Target behind the robot at (-3.0, 0.0) should NOT be visible in camera
        f_behind = self.sim.render_frame(
            site_id="street_plaza",
            robot_pose=(0.0, 0.0, 0.0),
            targets=[{"id": "s1", "kind": "dry_snow", "x": -3.0, "y": 0.0, "radius_m": 1.1}],
        )
        res_behind = analyze_floor_frame(f_behind, site_id="street_plaza")
        self.assertTrue(res_behind["is_clean"])

    def test_onnx_yolo_backend_interface_and_fallback(self) -> None:
        self.assertTrue(issubclass(OpenCVDebrisBackend, DebrisDetectorBackend))
        self.assertTrue(issubclass(OnnxYoloDebrisBackend, DebrisDetectorBackend))

        backend = OnnxYoloDebrisBackend(model_path="nonexistent_model.onnx", fallback_to_opencv=True)
        self.assertFalse(backend.is_available())
        self.assertFalse(backend.load_model())
        self.assertEqual(len(backend.CLASS_NAMES), 6)

        frame = self.sim.render_frame(site_id="campus_hall", targets=[{"kind": "wet_hazard"}])
        tensor, scale, pad = backend.preprocess(frame)
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertGreater(scale, 0.0)
        self.assertEqual(len(pad), 2)

        # Synthetic YOLOv8 output tensor (1, 10, 1): 4 box coords + 6 classes, class 4 = wet_hazard
        synth = np.zeros((1, 10, 1), dtype=np.float32)
        synth[0, 0, 0] = 320.0
        synth[0, 1, 0] = 360.0
        synth[0, 2, 0] = 160.0
        synth[0, 3, 0] = 80.0
        synth[0, 4 + 4, 0] = 0.91
        decoded = backend.postprocess(synth, scale, pad, frame.shape[:2])
        self.assertEqual(len(decoded), 1)
        self.assertEqual(decoded[0]["kind"], "wet_hazard")
        self.assertTrue(decoded[0]["avoid_contact"])

        # Fallback execution through analyze_floor_frame
        res = analyze_floor_frame(frame, site_id="campus_hall", backend=backend)
        self.assertEqual(res["engine"], "onnx_yolo_fallback_opencv")
        self.assertIn("wet_hazard", [d["kind"] for d in res["detections"]])

        # Strict mode without fallback raises RuntimeError
        strict = OnnxYoloDebrisBackend(model_path="nonexistent_model.onnx", fallback_to_opencv=False)
        with self.assertRaises(RuntimeError):
            strict.detect(frame, site_id="campus_hall")


if __name__ == "__main__":
    unittest.main()
