#!/usr/bin/env python3
"""校验仓库内演示 JSON / HTML / 链接 / 一页纸的一致性（不加载权重）。"""
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo"


def load(rel: str):
    p = ROOT / rel
    assert p.is_file(), f"missing {rel}"
    return json.loads(p.read_text(encoding="utf-8"))


def check_totals(rel: str, expected: dict) -> dict:
    data = load(rel)
    got = data.get("totals", {})
    assert got == expected, f"{rel} totals mismatch: {got} != {expected}"
    return data


def check_html_links(html_path: Path) -> int:
    html = html_path.read_text(encoding="utf-8")
    n = 0
    for m in re.finditer(r'(?:src|href)="([^"]+)"', html):
        u = m.group(1)
        if u.startswith(("http://", "https://", "#", "mailto:", "data:", "javascript:")):
            continue
        target = (html_path.parent / unquote(u.split("#")[0].split("?")[0])).resolve()
        assert target.exists(), f"{html_path.relative_to(ROOT)} -> missing link {u}"
        n += 1
    return n


def main() -> None:
    batch = check_totals("demo/batch/batch_report.json",
                         {"images": 3, "events": 84, "critical": 9, "warn": 13, "info": 62})
    ins_batch = check_totals("demo/insulator_batch/insulator_batch_report.json",
                             {"images": 5, "with_defect": 3, "with_critical": 3, "defects": 3,
                              "critical": 3, "warn": 0, "insulators": 5})
    for name, data in [("batch", batch), ("insulator_batch", ins_batch)]:
        assert data.get("quality_warning_images") == 0, f"{name} unexpected quality warnings"
        for item in data["items"]:
            q = item.get("quality") or {}
            assert q.get("status") == "ok" and q.get("advisory_only") is True, \
                f"{name} item missing quality precheck: {item.get('id')}"
    seq = check_totals("demo/sequence/sequence_report.json",
                       {"frames": 3, "frames_with_critical": 3, "events": 145, "tracks": 60,
                        "persistent_tracks": 47, "critical_tracks": 9, "merged_events": 85})
    assert [f["id"] for f in seq["frames"]] == ["pan_0", "pan_1", "pan_2"]
    assert "平移裁剪" in seq.get("scope_note", ""), "sequence scope note must say pan-cropped demo"
    sortie = check_totals("demo/sortie_report/sortie_report.json",
                          {"queued": 6, "corridor_images": 3, "corridor_critical": 9,
                           "insulator_images": 5, "insulator_with_defect": 3,
                           "sequence_frames": 3, "sequence_tracks": 60,
                           "sequence_persistent": 47})
    assert sortie.get("human_review_required") is True
    assert len(sortie.get("review_queue", [])) == 6

    links = 0
    for page in ["demo/batch/index.html", "demo/insulator_batch/index.html",
                 "demo/sequence/index.html", "demo/sortie_report/index.html",
                 "demo/failure_cases/index.html", "demo/sortie_report/eval/index.html",
                 "demo/sortie_report/robustness/index.html"]:
        p = ROOT / page
        assert p.is_file(), f"missing {page}"
        links += check_html_links(p)
    sortie_html = (ROOT / "demo/sortie_report/index.html").read_text(encoding="utf-8")
    for needle in ['data-track-filter="corridor"', 'data-track-filter="insulator"',
                   'id="export-review"', "</script>", "多帧时序：3 帧 / 145 事件",
                   'href="../failure_cases/index.html"', 'id="import-service"',
                   'id="import-service-file"', 'service_review_export.example.json',
                   'service_review_ledger', 'href="eval/index.html"']:
        assert needle in sortie_html, f"sortie html missing {needle!r}"
    assert not re.search(r'src="(?:https?:)?//', sortie_html), "sortie page should not hotlink images"

    cve = load("docs/corridor_val_eval.json")
    assert cve["report_type"] == "corridor_val_eval"
    assert cve["dataset"]["images_evaluated"] == 548
    assert cve["dataset"]["split_counts"]["train_seen"] == 300
    assert cve["dataset"]["split_counts"]["legacy_val"] == 100
    assert cve["dataset"]["split_counts"]["clean_holdout"] == 148
    assert len(cve["models"]) == 2
    for m in cve["models"]:
        clean = m["eval_slices"]["clean_holdout"]
        assert clean["images"] == 148
        assert clean["detection"]["mAP50"] > 0
        assert clean["corridor_events"]["tp"] > 0
        assert clean["operating_point"]["precision"] > 0
    eval_html = (ROOT / "demo/sortie_report/eval/index.html").read_text(encoding="utf-8")
    for needle in ["clean_holdout", "泄漏审计", "train_seen", "走廊事件 F1", "bicycle", "corridor_val_eval.json",
                   "../robustness/index.html"]:
        assert needle in eval_html, f"corridor eval html missing {needle!r}"
    assert not re.search(r'src="(?:https?:)?//', eval_html), "corridor eval page should not hotlink resources"

    rob = load("docs/cplid_robustness.json")
    assert rob["report_type"] == "insulator_robustness"
    assert rob["dataset"]["images"] == 170
    assert rob["dataset"]["defect_images"] == 50 and rob["dataset"]["normal_images"] == 120
    assert rob["config"]["conf"] == 0.35 and rob["config"]["imgsz"] == 640
    conds = {c["id"]: c for c in rob["conditions"]}
    assert list(conds)[0] == "clean" and len(conds) >= 9
    clean = conds["clean"]
    assert clean["defect_images_flagged"] == 48 and clean["missed_defect_images"] == ["036", "055"]
    assert clean["normal_images_flagged"] == 0
    assert clean["box_tp"] == 48 and clean["box_fp"] == 1 and clean["box_fn"] == 2
    for c in rob["conditions"]:
        if c["id"] != "clean":
            assert set(c["delta_vs_clean"]) >= {"defect_image_recall", "box_f1", "normal_images_flagged"}
    assert "delta_vs_clean" not in clean
    assert rob["timing"]["by_condition_seconds"].keys() == conds.keys()
    assert rob["human_review_required"] is True
    assert len(rob["limitations"]) >= 4
    rob_html = (ROOT / "demo/sortie_report/robustness/index.html").read_text(encoding="utf-8")
    for needle in ["合成图像退化", "clean", "036, 055", "cplid_robustness.json", "../eval/index.html", "../index.html"]:
        assert needle in rob_html, f"robustness html missing {needle!r}"
    assert not re.search(r'src="(?:https?:)?//', rob_html), "robustness page should not hotlink resources"

    bench = load("docs/cplid_onnx_bench.json")
    assert bench["input"] == "1x3x640x640"
    assert bench["benchmark"]["threads_4"]["mean_ms"] > 0
    assert bench["benchmark"]["threads_1"]["mean_ms"] > 0
    onnx_val = load("docs/cplid_onnx_val.json")
    assert onnx_val["images"] == 170 and onnx_val["instances"] == 319
    assert onnx_val["overall"]["map50"] == 0.9616
    assert onnx_val["per_class"]["defect"]["map50"] == 0.9791
    onnx_batch = load("docs/cplid_onnx_val_batch.json")
    assert onnx_batch["compared_to_pytorch"]["defect_operating_point_match"] is True
    assert onnx_batch["ground_truth_check"]["detected_defect_images"] == 48
    assert onnx_batch["ground_truth_check"]["normal_images_flagged"] == 0
    ensemble = load("docs/cplid_ensemble_val.json")
    assert ensemble["config"]["tiles"] == "2x2"
    assert ensemble["config"]["overlap"] == 0.3
    eg = ensemble["ground_truth_check"]
    assert eg["detected_defect_images"] == 50
    assert eg["normal_images_flagged"] == 0
    assert eg["predicted_defect_boxes"] == 50
    assert eg["true_positive_defect_boxes"] == 50
    assert eg["false_positive_defect_boxes"] == 0
    assert eg["missed_defect_images"] == []
    sens = ensemble["overlap_sensitivity"]["predicted_defect_boxes_by_overlap"]
    assert sens["0.30"]["036"] == 1 and sens["0.30"]["055"] == 1
    assert sens["0.20"]["036"] == 0 and sens["0.20"]["055"] == 0
    assert "不能把" in ensemble.get("scope_note", "")

    pdf = (ROOT / "docs/powerline-inspection-one-pager.pdf").read_bytes()
    assert pdf.startswith(b"%PDF"), "one-pager is not a PDF"
    pages = len(re.findall(rb"/Type\s*/Page[^s]", pdf))
    assert pages == 1, f"one-pager should be 1 page, got {pages}"

    assert (ROOT / "docs/API_SERVICE.md").is_file(), "missing docs/API_SERVICE.md"
    assert (ROOT / "docs/service_screenshot.png").is_file(), "missing docs/service_screenshot.png"
    assert (ROOT / "docs/service_review_screenshot.png").is_file(), "missing docs/service_review_screenshot.png"
    assert (ROOT / "docs/service_batch_screenshot.png").is_file(), "missing docs/service_batch_screenshot.png"
    assert (ROOT / "docs/service_corridor_screenshot.png").is_file(), "missing docs/service_corridor_screenshot.png"
    assert (ROOT / "docs/service_corridor_batch_screenshot.png").is_file(), "missing docs/service_corridor_batch_screenshot.png"
    assert (ROOT / "docs/service_review_import_screenshot.png").is_file(), "missing docs/service_review_import_screenshot.png"
    assert (ROOT / "docs/service_corridor_manifest_screenshot.png").is_file(), "missing docs/service_corridor_manifest_screenshot.png"
    assert (ROOT / "docs/service_review_filter_screenshot.png").is_file(), "missing docs/service_review_filter_screenshot.png"
    bench = json.loads((ROOT / "docs/service_bench.json").read_text(encoding="utf-8"))
    assert bench.get("report_type") == "service_latency_bench"
    assert [lv["concurrency"] for lv in bench["levels"]] == [1, 2, 4]
    for lv in bench["levels"]:
        for key in ("corridor_inspect", "insulator_inspect"):
            cell = lv[key]
            assert cell["requests"] == cell["ok"] and cell["errors"] == 0, f"bench failure in {key} c={lv['concurrency']}"
            assert cell["p50_ms"] is not None and cell["rps"] > 0
    cor_onnx = json.loads((ROOT / "docs/corridor_onnx_verify.json").read_text(encoding="utf-8"))
    assert cor_onnx.get("report_type") == "corridor_onnx_verify"
    assert cor_onnx["totals"]["images"] == 3 and cor_onnx["totals"]["matched"] > 0
    assert cor_onnx["latency_ms"]["pytorch"]["median_ms"] > 0
    assert cor_onnx["latency_ms"]["onnx"]["median_ms"] > 0
    fail = load("demo/failure_cases/failure_cases.json")
    assert [x["id"] for x in fail["items"]] == ["036", "055", "018"]
    assert [x["predicted_defect_boxes"] for x in fail["items"]] == [0, 0, 2]
    assert [x["gt_defect_boxes"] for x in fail["items"]] == [1, 1, 1]
    print(f"demo artifacts OK: 7 dashboards, {links} local links, totals match, one-pager 1 page")


if __name__ == "__main__":
    main()
