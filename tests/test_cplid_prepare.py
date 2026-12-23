"""CPLID VOC 转换逻辑单测（使用临时目录，不依赖真实数据集）。"""
import tempfile
import unittest
from pathlib import Path

from prepare_cplid import _boxes_from_xml, collect


def write_xml(path: Path, objects):
    items = []
    for name, box in objects:
        x1, y1, x2, y2 = box
        items.append(
            f"<object><name>{name}</name><bndbox>"
            f"<xmin>{x1}</xmin><ymin>{y1}</ymin>"
            f"<xmax>{x2}</xmax><ymax>{y2}</ymax>"
            "</bndbox></object>"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "<annotation><size><width>100</width><height>80</height></size>"
        + "".join(items) + "</annotation>", encoding="utf-8",
    )


class TestPrepareCplid(unittest.TestCase):
    def test_voc_to_yolo_boxes(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x.xml"
            write_xml(p, [("insulator", (10, 20, 50, 60)), ("defect", (60, 10, 80, 30))])
            boxes, (w, h) = _boxes_from_xml(p)
            self.assertEqual((w, h), (100, 80))
            self.assertEqual(len(boxes), 2)
            self.assertEqual(boxes[0][0], 0)
            self.assertEqual(boxes[1][0], 1)
            self.assertAlmostEqual(boxes[0][1], 0.30)
            self.assertAlmostEqual(boxes[0][3], 0.40)
            self.assertAlmostEqual(boxes[1][4], 0.25)

    def test_collect_merges_defect_sublabels(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "Normal_Insulators/images").mkdir(parents=True)
            (root / "Defective_Insulators/images").mkdir(parents=True)
            # 只需要空图像文件供遍历；collect 不读取像素
            (root / "Normal_Insulators/images/N1.jpg").write_bytes(b"")
            (root / "Defective_Insulators/images/D1.jpg").write_bytes(b"")
            write_xml(root / "Normal_Insulators/labels/N1.xml",
                      [("insulator", (1, 1, 99, 79))])
            write_xml(root / "Defective_Insulators/labels/insulator/D1.xml",
                      [("insulator", (1, 1, 99, 79))])
            write_xml(root / "Defective_Insulators/labels/defect/D1.xml",
                      [("defect", (40, 20, 60, 40))])
            normal, defect = collect(root)
            self.assertEqual(len(normal), 1)
            self.assertEqual(len(defect), 1)
            self.assertEqual(len(defect[0]["boxes"]), 2)
            self.assertEqual([b[0] for b in defect[0]["boxes"]], [0, 1])


if __name__ == "__main__":
    unittest.main()