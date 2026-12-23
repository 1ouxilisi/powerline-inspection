"""本地服务端复核台账：单进程内存 + 可选 JSON 文件持久化。

用于把 POST /api/inspect 的每次结果登记成可复核条目，记录人工复核状态
（pending / verified / flagged）与备注，并导出与统一复核单字段兼容的 JSON。
不是多用户工单系统：无鉴权、无限流，默认最多保留最近 100 条。
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_STATUSES = ("pending", "verified", "flagged")
MAX_NOTE_LEN = 200
MAX_IMAGE_NAME_LEN = 80

SCOPE_NOTE = (
    "本台账仅记录本机本地 HTTP 服务的推理结果与人工复核状态，用于演示"
    "服务端复核流转与 JSON 导出；无鉴权、非多用户、未接入工单系统，"
    "所有条目均需人工复核，不能作为现场验收记录。"
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sanitize_image_name(raw: str | None) -> str:
    """只保留文件名部分并限制长度；空值返回空串。"""
    if not raw:
        return ""
    text = str(raw).replace("\\", "/").split("/")[-1]
    text = "".join(ch for ch in text if ch.isprintable()).strip()
    return text[:MAX_IMAGE_NAME_LEN]


def validate_status(status: Any) -> str:
    if not isinstance(status, str) or status not in VALID_STATUSES:
        raise ValueError(f"status 必须是 {' / '.join(VALID_STATUSES)}")
    return status


def validate_note(note: Any) -> str:
    if not isinstance(note, str):
        raise ValueError("note 必须是字符串")
    note = note.strip()
    if len(note) > MAX_NOTE_LEN:
        raise ValueError(f"note 最长 {MAX_NOTE_LEN} 字符")
    return note


class ReviewLedger:
    """线程安全的复核条目登记与导出。"""

    def __init__(self, max_items: int = 100, store_path: str | Path | None = None):
        self.max_items = int(max_items)
        if self.max_items <= 0:
            raise ValueError("max_items 必须为正数")
        self.store_path = Path(store_path) if store_path else None
        self._lock = threading.Lock()
        self._items: list[dict[str, Any]] = []
        self._seq = 0
        if self.store_path is not None and self.store_path.is_file():
            self._load()

    def _load(self) -> None:
        data = json.loads(self.store_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("items"), list):
            raise ValueError(f"复核日志格式非法: {self.store_path}")
        items = []
        for raw in data["items"]:
            if not isinstance(raw, dict) or not raw.get("review_id"):
                raise ValueError(f"复核日志条目缺少 review_id: {self.store_path}")
            validate_status(raw.get("review_status", "pending"))
            raw["review_status"] = raw.get("review_status", "pending")
            raw["review_note"] = validate_note(raw.get("review_note", ""))
            raw.setdefault("track", "insulator")
            items.append(raw)
        self._items = items[-self.max_items:]
        seq = data.get("seq")
        if not isinstance(seq, int) or seq < len(self._items):
            seq = len(self._items)
            for item in self._items:
                rid = str(item.get("review_id", ""))
                if rid.startswith("svc-") and rid[4:].isdigit():
                    seq = max(seq, int(rid[4:]))
        self._seq = seq

    def _persist(self) -> None:
        if self.store_path is None:
            return
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "seq": self._seq, "items": self._items}
        fd, tmp = tempfile.mkstemp(
            dir=str(self.store_path.parent), prefix=self.store_path.name + ".", suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
            os.replace(tmp, self.store_path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def record(self, result: dict[str, Any], *, image_name: str | None = None) -> dict[str, Any]:
        """从一次 inspect 结果生成复核条目（不保存标注图 base64），支持两条轨道。"""
        summary = result.get("summary", {})
        quality = result.get("image_quality", {})
        weights = str(result.get("model", {}).get("weights") or "")
        track = str(result.get("track") or ("corridor" if "events" in result else "insulator"))
        if track not in ("insulator", "corridor"):
            track = "insulator"
        with self._lock:
            self._seq += 1
            rid = f"svc-{self._seq:04d}"
            name = sanitize_image_name(image_name) or f"{rid}.jpg"
            common = {
                "track": track,
                "id": rid,
                "review_id": rid,
                "image": name,
                "image_quality": {
                    "status": quality.get("status", ""),
                    "warning_codes": list(quality.get("warning_codes", [])),
                },
                "operating_point": dict(result.get("operating_point", {})),
                "weights": weights,
                "review_status": "pending",
                "review_note": "",
                "inspected_at": _now_iso(),
                "updated_at": _now_iso(),
                "human_review_required": True,
            }
            if track == "corridor":
                counts = summary.get("counts", {})
                total = int(summary.get("total", 0))
                critical = int(counts.get("critical", 0))
                warn = int(counts.get("warn", 0))
                info = int(counts.get("info", 0))
                top = summary.get("top_events") or []
                top_score = round(float(top[0].get("risk_score", 0.0)), 1) if top else None
                max_level = str(summary.get("max_level", "none"))
                item = {
                    **common,
                    "level": max_level,
                    "issue": "目标进入走廊或缓冲区" if total > 0 else "走廊内未检出目标",
                    "score": top_score if top_score is not None else 0.0,
                    "metric_label": "风险分",
                    "detail": (
                        f"目标 {total} · 严重 {critical} · 关注 {warn} · 提示 {info}"
                    ),
                    "event_count": total,
                    "critical_count": critical,
                    "warn_count": warn,
                    "info_count": info,
                    "max_level": max_level,
                    "max_risk_score": top_score,
                }
            else:
                defects = int(summary.get("defect_count", 0))
                critical = int(summary.get("critical_count", 0))
                warn = int(summary.get("warn_count", 0))
                insulators = int(summary.get("insulator_count", 0))
                max_conf = summary.get("max_defect_confidence")
                max_level = str(summary.get("max_level", "none"))
                score = round(float(max_conf) * 100.0, 1) if max_conf is not None else 0.0
                item = {
                    **common,
                    "level": max_level,
                    "issue": (
                        "检测到绝缘子缺陷候选" if defects > 0 else "未检出缺陷候选（正常候选）"
                    ),
                    "score": score,
                    "metric_label": "缺陷置信度",
                    "detail": (
                        f"缺陷候选 {defects} · 严重 {critical} · 关注 {warn} · 绝缘子串 {insulators}"
                    ),
                    "defect_count": defects,
                    "critical_count": critical,
                    "warn_count": warn,
                    "insulator_count": insulators,
                    "max_defect_confidence": max_conf,
                }
            self._items.append(item)
            if len(self._items) > self.max_items:
                del self._items[:-self.max_items]
            self._persist()
            return dict(item)

    def update(self, review_id: str, *, status: Any, note: Any = None) -> dict[str, Any]:
        """更新复核状态与可选备注；未知 review_id 抛 KeyError，非法字段抛 ValueError。"""
        status = validate_status(status)
        note = None if note is None else validate_note(note)
        with self._lock:
            for item in self._items:
                if item["review_id"] == review_id:
                    item["review_status"] = status
                    if note is not None:
                        item["review_note"] = note
                    item["updated_at"] = _now_iso()
                    self._persist()
                    return dict(item)
        raise KeyError(review_id)

    def list_items(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(x) for x in reversed(self._items)]

    def totals(self) -> dict[str, int]:
        with self._lock:
            items = list(self._items)
        insulator = [x for x in items if x.get("track", "insulator") == "insulator"]
        corridor = [x for x in items if x.get("track") == "corridor"]
        return {
            "items": len(items),
            "pending": sum(1 for x in items if x["review_status"] == "pending"),
            "verified": sum(1 for x in items if x["review_status"] == "verified"),
            "flagged": sum(1 for x in items if x["review_status"] == "flagged"),
            "insulator_items": len(insulator),
            "corridor_items": len(corridor),
            "with_defect": sum(1 for x in insulator if int(x.get("defect_count", 0)) > 0),
            "normal": sum(1 for x in insulator if int(x.get("defect_count", 0)) == 0),
            "corridor_with_target": sum(
                1 for x in corridor if int(x.get("event_count", 0)) > 0
            ),
            "critical": sum(1 for x in items if int(x.get("critical_count", 0)) > 0),
        }

    def export(self, *, weights: str = "", tracks: dict[str, str] | None = None) -> dict[str, Any]:
        with self._lock:
            items = [dict(x) for x in reversed(self._items)]
            max_items = self.max_items
        totals = self.totals()
        source: dict[str, Any] = {
            "service": "local-http-inspection-service",
            "weights": weights,
            "max_items": max_items,
            "persistence": "json_file" if self.store_path is not None else "memory_only",
        }
        if tracks:
            source["tracks"] = dict(tracks)
        return {
            "project": "powerline-uav-inspection",
            "report_type": "service_review_ledger",
            "generated_at": _now_iso(),
            "source": source,
            "review_queue": items,
            "totals": totals,
            "human_review_required": True,
            "scope_note": SCOPE_NOTE,
        }