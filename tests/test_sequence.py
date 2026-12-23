"""多帧时序聚合单测（不加载权重）。"""
import json
import tempfile
import unittest
from pathlib import Path

from powerline_inspect.sequence import (
    associate_frames,
    build_sequence_report,
    render_timeline_html,
    write_sequence_outputs,
)


def ev(cls, conf, box, score, level="critical", inside=True):
    return {
        "class_name": cls, "confidence": conf, "bbox_px": list(box),
        "risk_score": score, "level": level, "inside_corridor": inside,
    }


def frame(fid, ts, events, size=(1000, 1000)):
    return {"id": fid, "timestamp_s": ts, "image_size": list(size), "events": events}


class TestSequence(unittest.TestCase):
    def make_frames(self):
        return [
            frame("f1", 0.0, [
                ev("car", 0.90, (100, 100, 200, 200), 81.0),
                ev("truck", 0.60, (600, 600, 700, 680), 52.0, "warn"),
            ]),
            # car shifted 10px (IoU > .25) → 同一 track；truck 消失；新 pedestrian 出现
            frame("f2", 2.0, [
                ev("car", 0.80, (110, 100, 210, 200), 72.0),
                ev("pedestrian", 0.55, (50, 700, 80, 760), 30.0, "info"),
            ]),
            # car 继续存在；truck 重新出现，距上一帧已断档 → 新 track
            frame("f3", 4.0, [
                ev("car", 0.85, (118, 102, 218, 202), 76.5),
                ev("truck", 0.70, (600, 600, 700, 680), 60.0, "warn"),
            ]),
        ]

    def test_associate_persistent_track(self):
        tracks = associate_frames(self.make_frames())
        car = next(t for t in tracks if t["class_name"] == "car")
        self.assertEqual(car["frame_count"], 3)
        self.assertEqual(car["frame_ids"], ["f1", "f2", "f3"])
        self.assertTrue(car["persistent"])
        self.assertEqual(car["max_level"], "critical")
        self.assertEqual(car["peak_score"], 81.0)
        self.assertAlmostEqual(car["max_confidence"], 0.9)

    def test_one_to_one_and_lifecycle(self):
        tracks = associate_frames(self.make_frames())
        # 3 个 car 帧合并成 1 条；truck 两帧中间断档，必须是 2 条独立 track
        self.assertEqual(sum(1 for t in tracks if t["class_name"] == "truck"), 2)
        self.assertEqual(sum(1 for t in tracks if t["class_name"] == "pedestrian"), 1)
        self.assertEqual(len(tracks), 4)

    def test_report_totals_and_scope(self):
        frames = self.make_frames()
        tracks = associate_frames(frames)
        report = build_sequence_report("seq", frames, tracks, "2026-12-23T12:00:00")
        self.assertEqual(report["totals"]["frames"], 3)
        self.assertEqual(report["totals"]["events"], 6)
        self.assertEqual(report["totals"]["tracks"], 4)
        self.assertEqual(report["totals"]["persistent_tracks"], 1)
        self.assertEqual(report["totals"]["merged_events"], 2)
        self.assertIn("不是真实飞行视频", report["scope_note"])

    def test_html_escapes_and_links(self):
        frames = self.make_frames()
        frames[0]["annotated_rel"] = "frames/f<1>_annotated.jpg"
        frames[0]["report_rel"] = "frames/f1_report.json"
        report = build_sequence_report("s&s", frames, associate_frames(frames),
                                       "2026-12-23T12:00:00")
        html = render_timeline_html(report)
        self.assertIn("s&amp;s", html)
        self.assertIn("f&lt;1&gt;_annotated.jpg", html)
        self.assertNotIn("f<1>", html)
        self.assertIn('href="frames/f1_report.json"', html)
        self.assertIn("跨帧持续", html)
        with tempfile.TemporaryDirectory() as td:
            out = write_sequence_outputs(td, report)
            saved = json.loads(Path(out["sequence_report_json"]).read_text(encoding="utf-8"))
            self.assertEqual(saved["totals"]["tracks"], 4)
            self.assertTrue(Path(out["timeline_html"]).exists())


if __name__ == "__main__":
    unittest.main()
