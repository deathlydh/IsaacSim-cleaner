"""Comprehensive unit tests for pixel-only CV pipeline, occlusion detection, and scene simulator."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from cv.annotator import annotate_frame
from cv.backends import (
    DebrisDetectorBackend,
    OnnxYoloDebrisBackend,
    OpenCVDebrisBackend,
    discover_onnx_model_path,
)
from cv.pipeline import (
    analyze_floor_frame,
    compare_before_after,
    create_default_backend,
    get_active_cv_backend_name,
)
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

        # Fallback execution through analyze_floor_frame reports honest opencv_pixel_v1 metadata
        raw_detect = backend.detect(frame, site_id="campus_hall")
        self.assertEqual(raw_detect["engine"], "opencv_pixel_v1")
        self.assertEqual(raw_detect["backend_name"], "opencv_pixel_v1")
        self.assertEqual(raw_detect["cv_backend_active"], "opencv_pixel_v1")
        self.assertIsInstance(raw_detect["inference_ms"], float)
        self.assertGreaterEqual(raw_detect["inference_ms"], 0.0)

        res = analyze_floor_frame(frame, site_id="campus_hall", backend=backend)
        self.assertEqual(res["engine"], "opencv_pixel_v1")
        self.assertEqual(res["frame_quality"]["backend_name"], "opencv_pixel_v1")
        self.assertEqual(res["frame_quality"]["cv_backend_active"], "opencv_pixel_v1")
        self.assertGreaterEqual(res["frame_quality"]["inference_ms"], 0.0)
        self.assertIn("wet_hazard", [d["kind"] for d in res["detections"]])

        # Strict mode without fallback raises RuntimeError
        strict = OnnxYoloDebrisBackend(model_path="nonexistent_model.onnx", fallback_to_opencv=False)
        with self.assertRaises(RuntimeError):
            strict.detect(frame, site_id="campus_hall")

    def test_onnx_yolo_letterbox_preprocess_math(self) -> None:
        backend = OnnxYoloDebrisBackend(model_path="nonexistent.onnx", input_size=(640, 640))

        # Landscape 1280x720 -> scale 0.5, resized 640x360, pad_x=0, pad_y=140
        landscape = np.full((720, 1280, 3), 255, dtype=np.uint8)
        tensor, scale, (pad_x, pad_y) = backend.preprocess(landscape)
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertAlmostEqual(scale, 0.5, places=5)
        self.assertEqual((pad_x, pad_y), (0, 140))
        self.assertGreaterEqual(float(tensor.min()), 0.0)
        self.assertLessEqual(float(tensor.max()), 1.0)
        # Top & bottom letterbox borders filled with 114 / 255
        self.assertAlmostEqual(float(tensor[0, 0, 10, 320]), 114.0 / 255.0, places=3)
        self.assertAlmostEqual(float(tensor[0, 0, 630, 320]), 114.0 / 255.0, places=3)
        # Active center region is 1.0
        self.assertAlmostEqual(float(tensor[0, 0, 320, 320]), 1.0, places=3)

        # Portrait 640x320 (H=640, W=320) -> scale 1.0, pad_x=160, pad_y=0
        portrait = np.full((640, 320, 3), 200, dtype=np.uint8)
        tensor_p, scale_p, (px_p, py_p) = backend.preprocess(portrait)
        self.assertEqual(tensor_p.shape, (1, 3, 640, 640))
        self.assertAlmostEqual(scale_p, 1.0, places=5)
        self.assertEqual((px_p, py_p), (160, 0))
        self.assertAlmostEqual(float(tensor_p[0, 0, 320, 10]), 114.0 / 255.0, places=3)

    def test_onnx_yolo_postprocess_coco_84_and_nms(self) -> None:
        backend = OnnxYoloDebrisBackend(
            model_path="nonexistent.onnx",
            conf_threshold=0.35,
            iou_threshold=0.45,
        )
        # Scale=0.5, pad=(0, 140) corresponding to 1280x720
        scale = 0.5
        pad = (0, 140)
        orig_shape = (720, 1280)

        # 5 predictions in YOLOv8/YOLO11 [1, 84, N] format:
        # 0: COCO person (class 0) high conf 0.92
        # 1: Duplicate overlapping person (class 0) lower conf 0.71 -> MUST be suppressed by NMS
        # 2: COCO bench (class 13) conf 0.85 -> large_obstacle / cone_obstacle
        # 3: COCO bottle (class 39) conf 0.78 -> dry_trash / debris
        # 4: Below threshold person conf 0.15 -> filtered out
        raw = np.zeros((1, 84, 5), dtype=np.float32)
        raw[0, 0:4, 0] = [160.0, 320.0, 80.0, 180.0]
        raw[0, 4 + 0, 0] = 0.92

        raw[0, 0:4, 1] = [164.0, 322.0, 82.0, 178.0]
        raw[0, 4 + 0, 1] = 0.71

        raw[0, 0:4, 2] = [480.0, 360.0, 140.0, 70.0]
        raw[0, 4 + 13, 2] = 0.85

        raw[0, 0:4, 3] = [320.0, 440.0, 28.0, 46.0]
        raw[0, 4 + 39, 3] = 0.78

        raw[0, 0:4, 4] = [560.0, 260.0, 40.0, 80.0]
        raw[0, 4 + 0, 4] = 0.15

        decoded = backend.postprocess(raw, scale, pad, orig_shape)
        self.assertEqual(len(decoded), 3, f"Expected 3 boxes after NMS, got {decoded}")

        by_coco = {d["coco_class"]: d for d in decoded}
        self.assertIn("person", by_coco)
        self.assertIn("bench", by_coco)
        self.assertIn("bottle", by_coco)

        person = by_coco["person"]
        self.assertEqual(person["kind"], "large_obstacle")
        self.assertTrue(person["avoid_contact"])
        self.assertEqual(person["semantic_category"], "person")
        self.assertEqual(person["label_ru"], "Пешеход (ONNX)")
        self.assertAlmostEqual(person["confidence"], 0.92, places=2)
        # Unpadded coords: x1=(160-40)/0.5=240, y1=(320-90-140)/0.5=180, x2=400, y2=540
        self.assertEqual(person["bbox"], [240, 180, 400, 540])

        bench = by_coco["bench"]
        self.assertEqual(bench["kind"], "large_obstacle")
        self.assertTrue(bench["avoid_contact"])
        self.assertEqual(bench["semantic_category"], "cone_obstacle")

        bottle = by_coco["bottle"]
        self.assertEqual(bottle["kind"], "dry_trash")
        self.assertFalse(bottle["avoid_contact"])
        self.assertEqual(bottle["semantic_category"], "debris")

        # Also verify transposed [1, N, 84] layout yields identical count & classes
        decoded_t = backend.postprocess(np.transpose(raw, (0, 2, 1)), scale, pad, orig_shape)
        self.assertEqual(len(decoded_t), 3)
        self.assertEqual({d["coco_class"] for d in decoded_t}, {"person", "bench", "bottle"})

    def test_onnx_yolo_postprocess_end_to_end_6col_and_mock_session(self) -> None:
        backend = OnnxYoloDebrisBackend(
            model_path="nonexistent.onnx",
            conf_threshold=0.35,
            iou_threshold=0.45,
        )
        scale = 0.5
        pad = (0, 140)
        orig_shape = (720, 1280)

        # End-to-end NMS exported YOLO [1, N, 6]: [x1, y1, x2, y2, conf, class_id]
        raw_e2e = np.array(
            [
                [
                    [100.0, 200.0, 220.0, 420.0, 0.94, 0.0],   # person
                    [360.0, 300.0, 440.0, 420.0, 0.81, 10.0],  # fire hydrant -> large_obstacle
                    [500.0, 380.0, 540.0, 430.0, 0.67, 41.0],  # cup -> dry_trash
                    [20.0, 200.0, 60.0, 260.0, 0.12, 0.0],     # below conf threshold
                ]
            ],
            dtype=np.float32,
        )
        decoded = backend.postprocess(raw_e2e, scale, pad, orig_shape)
        self.assertEqual(len(decoded), 3)
        by_coco = {d["coco_class"]: d for d in decoded}
        self.assertEqual(by_coco["person"]["kind"], "large_obstacle")
        self.assertEqual(by_coco["person"]["semantic_category"], "person")
        self.assertTrue(by_coco["person"]["avoid_contact"])
        self.assertEqual(by_coco["fire hydrant"]["kind"], "large_obstacle")
        self.assertEqual(by_coco["fire hydrant"]["semantic_category"], "cone_obstacle")
        self.assertEqual(by_coco["cup"]["kind"], "dry_trash")
        self.assertFalse(by_coco["cup"]["avoid_contact"])

        # Simulate active ONNX Runtime session without needing real model weights on disk
        class _FakeInput:
            name = "images"

        class _FakeSession:
            def get_inputs(self):
                return [_FakeInput()]

            def run(self, _out, feeds):
                self.last_shape = feeds["images"].shape
                return [raw_e2e]

        fake_sess = _FakeSession()
        backend._session = fake_sess
        frame = self.sim.render_frame(site_id="street_plaza", lighting="day", cleaned=True)
        res = analyze_floor_frame(frame, site_id="street_plaza", backend=backend)

        self.assertEqual(fake_sess.last_shape, (1, 3, 640, 640))
        self.assertEqual(res["engine"], "onnx_yolo")
        self.assertEqual(res["frame_quality"]["backend_name"], "onnx_yolo")
        self.assertEqual(res["frame_quality"]["cv_backend_active"], "onnx_yolo")
        self.assertGreaterEqual(res["frame_quality"]["inference_ms"], 0.0)
        self.assertEqual(res["recommended_action"], "bypass_obstacle")
        self.assertEqual(get_active_cv_backend_name(backend), "onnx_yolo")

    def test_onnx_model_discovery_and_default_backend_helpers(self) -> None:
        with mock.patch.dict(os.environ, {"CLEANBOT_CV_ONNX_MODEL": "custom/path/yolo11n.onnx"}):
            discovered = discover_onnx_model_path()
            self.assertEqual(discovered, Path("custom/path/yolo11n.onnx"))

        with mock.patch.dict(os.environ, {"CLEANBOT_CV_ONNX_MODEL": ""}):
            default_backend = create_default_backend(model_path="definitely_missing_weights.onnx")
            self.assertIsInstance(default_backend, OpenCVDebrisBackend)
            self.assertEqual(get_active_cv_backend_name(default_backend), "opencv_pixel_v1")


if __name__ == "__main__":
    unittest.main()
