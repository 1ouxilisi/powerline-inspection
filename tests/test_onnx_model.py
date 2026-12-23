"""YOLO11 ONNX 轻量推理封装的纯函数单测（不加载权重、不需要 onnxruntime）。"""
import unittest

import numpy as np

from powerline_inspect.onnx_model import (
    decode_yolo_output,
    letterbox_bgr,
    nms_indices,
    preprocess_bgr,
    scale_boxes_to_image,
)


class TestOnnxModelHelpers(unittest.TestCase):
    def test_letterbox_and_preprocess(self):
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        canvas, r, left, top = letterbox_bgr(img, 960)
        self.assertEqual(canvas.shape, (960, 960, 3))
        self.assertEqual((r, left, top), (0.5, 0, 210))
        self.assertEqual(int(canvas[0, 0, 0]), 114)
        self.assertEqual(int(canvas[400, 400, 0]), 0)
        tensor, r2, left2, top2 = preprocess_bgr(img, 960)
        self.assertEqual(tensor.shape, (1, 3, 960, 960))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertEqual((r2, left2, top2), (0.5, 0, 210))
        self.assertLessEqual(float(tensor.max()), 1.0)

        small = np.zeros((50, 100, 3), dtype=np.uint8)
        canvas2, r3, left3, top3 = letterbox_bgr(small, 320)
        self.assertEqual((r3, left3, top3), (3.2, 0, 80))
        self.assertEqual(canvas2.shape, (320, 320, 3))
        self.assertEqual(int(canvas2[0, 0, 0]), 114)
        with self.assertRaises(ValueError):
            letterbox_bgr(np.zeros((0, 10, 3), dtype=np.uint8), 320)

    def test_decode_conf_nms_class_aware_and_max_det(self):
        out = np.zeros((1, 7, 5), dtype=np.float32)
        rows = [
            # cx, cy, w, h, class scores (3 classes)
            (50, 50, 20, 20, [0.0, 0.90, 0.0]),
            (51, 50, 20, 20, [0.0, 0.80, 0.0]),  # 同类重叠，被 NMS 抑制
            (50, 50, 20, 20, [0.70, 0.0, 0.0]),  # 不同类，保留
            (100, 100, 10, 10, [0.0, 0.0, 0.30]),
            (200, 200, 10, 10, [0.0, 0.0, 0.10]),  # 低于 conf
        ]
        for i, (cx, cy, w, h, scores) in enumerate(rows):
            out[0, :4, i] = [cx, cy, w, h]
            out[0, 4:, i] = scores
        boxes, cls, score = decode_yolo_output(out, num_classes=3, conf=0.25, iou=0.7)
        self.assertEqual(len(boxes), 3)
        self.assertEqual(cls.tolist(), [1, 0, 2])
        self.assertEqual([round(float(s), 2) for s in score], [0.9, 0.7, 0.3])
        self.assertEqual([round(float(v), 1) for v in boxes[0]], [40.0, 40.0, 60.0, 60.0])
        self.assertEqual([round(float(v), 1) for v in boxes[2]], [95.0, 95.0, 105.0, 105.0])

        boxes2, cls2, score2 = decode_yolo_output(out, num_classes=3, conf=0.25, iou=0.7, max_det=2)
        self.assertEqual(cls2.tolist(), [1, 0])
        self.assertEqual(len(boxes2), 2)
        boxes3, cls3, score3 = decode_yolo_output(out, num_classes=3, conf=0.5, iou=0.7)
        self.assertEqual(cls3.tolist(), [1, 0])
        boxes4, cls4, score4 = decode_yolo_output(out, num_classes=3, conf=0.99, iou=0.7)
        self.assertEqual((len(boxes4), len(cls4), len(score4)), (0, 0, 0))
        self.assertEqual(boxes4.shape, (0, 4))

    def test_decode_rejects_wrong_shape(self):
        with self.assertRaises(ValueError):
            decode_yolo_output(np.zeros((1, 6, 10), dtype=np.float32), num_classes=3)
        with self.assertRaises(ValueError):
            decode_yolo_output(np.zeros((6, 10), dtype=np.float32), num_classes=3)

    def test_nms_and_scale_boxes_to_image(self):
        boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [40, 40, 50, 50]], dtype=np.float32)
        scores = np.array([0.5, 0.9, 0.4], dtype=np.float32)
        self.assertEqual(nms_indices(boxes, scores, 0.5), [1, 2])
        self.assertEqual(nms_indices(np.zeros((0, 4), dtype=np.float32), np.zeros((0,)), 0.5), [])

        letter = np.array([[40, 410, 60, 710], [-100, -100, 2000, 2000]], dtype=np.float32)
        mapped = scale_boxes_to_image(letter, r=0.5, left=0, top=210, width=1920, height=1080)
        self.assertEqual([round(float(v), 1) for v in mapped[0]], [80.0, 400.0, 120.0, 1000.0])
        self.assertEqual([round(float(v), 1) for v in mapped[1]], [0.0, 0.0, 1920.0, 1080.0])
        empty = scale_boxes_to_image(np.zeros((0, 4), dtype=np.float32), r=0.5, left=0, top=0, width=10, height=10)
        self.assertEqual(empty.shape, (0, 4))


if __name__ == "__main__":
    unittest.main()