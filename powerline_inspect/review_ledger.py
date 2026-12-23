"""本地服务端复核台账：单进程内存 + 可选 JSON 文件持久化。

用于把 POST /api/inspect 的每次结果登记成可复核条目，记录人工复核状态
（pending / verified / flagged）与备注，并导出与统一复核单字段兼容的 JSON。
不是多用户工单系统：无鉴权、无限流，默认最多保留最近 100 条。
"""
from __future__ import annotations

import copy
import csv
import io
import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_STATUSES = ("pending", "verified", "flagged")
VALID_TRACKS = ("insulator", "corridor")
MAX_NOTE_LEN = 200
MAX_IMAGE_NAME_LEN = 80
MAX_QUERY_LEN = 200
MAX_REVIEW_LIMIT = 200
CSV_COLUMNS = (
    "review_id", "track", "review_status", "review_note", "image", "level",
    "issue", "score", "metric_label", "detail", "event_count", "defect_count",
    "critical_count", "warn_count", "info_count", "weights",
    "inspected_at", "updated_at",
)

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


def compute_totals(items: list[dict[str, Any]]) -> dict[str, int]:
    """从台账条目列表计算导出汇总（供 ReviewLedger 与离线回写共用）。"""
    insulator = [x for x in items if x.get("track", "insulator") == "insulator"]
    corridor = [x for x in items if x.get("track") == "corridor"]
    return {
        "items": len(items),
        "pending": sum(1 for x in items if x.get("review_status") == "pending"),
        "verified": sum(1 for x in items if x.get("review_status") == "verified"),
        "flagged": sum(1 for x in items if x.get("review_status") == "flagged"),
        "insulator_items": len(insulator),
        "corridor_items": len(corridor),
        "with_defect": sum(1 for x in insulator if int(x.get("defect_count", 0) or 0) > 0),
        "normal": sum(1 for x in insulator if int(x.get("defect_count", 0) or 0) == 0),
        "corridor_with_target": sum(
            1 for x in corridor if int(x.get("event_count", 0) or 0) > 0
        ),
        "critical": sum(1 for x in items if int(x.get("critical_count", 0) or 0) > 0),
    }




def select_review_items(
    items: list[dict[str, Any]],
    *,
    status: str | None = None,
    track: str | None = None,
    q: str | None = None,
    limit: int | None = None,
    offset: int = 0,
) -> dict[str, Any]:
    """按状态/轨道/关键词筛选台账条目并按最新优先分页（不修改入参）。

    status 为空表示全部；track 为空表示全部；q 在编号、图片、问题、摘要、备注中
    做小写子串匹配。limit=None 表示不截断（CSV 导出用），否则为 1..200。
    """
    if status is not None:
        validate_status(status)
    if track is not None and track not in VALID_TRACKS:
        raise ValueError(f"track 必须是 {' / '.join(VALID_TRACKS)}")
    q_norm = (q or "").strip().lower()
    if len(q_norm) > MAX_QUERY_LEN:
        raise ValueError(f"q 最长 {MAX_QUERY_LEN} 字符")
    if isinstance(limit, bool) or (limit is not None and (
        not isinstance(limit, int) or not (1 <= limit <= MAX_REVIEW_LIMIT)
    )):
        raise ValueError(f"limit 必须是 1..{MAX_REVIEW_LIMIT} 的整数")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("offset 必须是非负整数")

    matched: list[dict[str, Any]] = []
    for item in reversed(items):
        if status is not None and item.get("review_status") != status:
            continue
        if track is not None and item.get("track", "insulator") != track:
            continue
        if q_norm:
            haystack = " ".join(
                str(item.get(key, "") or "")
                for key in (
                    "review_id", "id", "track", "image", "issue", "detail",
                    "review_note", "review_status",
                )
            ).lower()
            if q_norm not in haystack:
                continue
        matched.append(dict(item))
    page = matched[offset:] if limit is None else matched[offset:offset + limit]
    return {
        "items": page,
        "matched": len(matched),
        "returned": len(page),
        "offset": offset,
        "limit": limit,
        "filters": {"status": status, "track": track, "q": q_norm},
    }


def _csv_safe(value: Any) -> str:
    """转成 CSV 文本并阻止 Excel 公式注入（前导 = + - @ 及制表/回车加单引号）。"""
    if value is None:
        return ""
    text = str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text
    return text


def export_reviews_csv(items: list[dict[str, Any]]) -> str:
    """把台账条目序列化为带 UTF-8 BOM 的 CSV 文本（UTF-8 BOM 便于 Excel 识别中文）。"""
    out = io.StringIO()
    out.write("\ufeff")
    writer = csv.writer(out, lineterminator="\r\n")
    writer.writerow(CSV_COLUMNS)
    for item in items:
        writer.writerow([_csv_safe(item.get(col, "")) for col in CSV_COLUMNS])
    return out.getvalue()

def apply_review_entries(
    items: list[dict[str, Any]],
    payload: Any,
    *,
    now_iso: str | None = None,
) -> dict[str, Any]:
    """把统一复核单导出的浏览器复核 JSON 合并进台账条目（原地修改 items）。

    payload 形状：{"items": [{"track": "insulator"|"corridor", "id": "svc-0001",
    "status": "pending"|"verified"|"flagged", "note": "可选"}]}。
    - 只更新已存在的服务条目（按 track+id 匹配；未提供 track 时仅在 id 唯一时匹配）。
    - 支持可选 note 覆盖服务端备注；浏览器默认导出不含 note，此时保留服务端原备注。
    - 未知条目与非法条目只计数，不抛异常，不中断其他条目；payload 结构非法才抛 ValueError。
    - 状态和备注都未变化的条目不更新时间戳，也不计入 changed。
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise ValueError("复核导入 JSON 需要包含 items 数组")
    now = now_iso or _now_iso()
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    by_id: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        rid = str(item.get("review_id") or item.get("id") or "")
        track = str(item.get("track") or "insulator")
        if not rid:
            continue
        by_key[(track, rid)] = item
        by_id.setdefault(rid, []).append(item)
    applied = changed = unchanged = skipped_unknown = skipped_invalid = 0
    applied_ids: list[str] = []
    unknown_ids: list[str] = []
    invalid_entries: list[dict[str, Any]] = []
    for idx, entry in enumerate(payload.get("items", [])):
        if not isinstance(entry, dict):
            skipped_invalid += 1
            if len(invalid_entries) < 20:
                invalid_entries.append({"index": idx, "reason": "not_object"})
            continue
        rid = str(entry.get("id") or entry.get("review_id") or "").strip()
        track = entry.get("track")
        if track is not None and track not in ("insulator", "corridor"):
            skipped_invalid += 1
            if len(invalid_entries) < 20:
                invalid_entries.append({"index": idx, "id": rid, "reason": "invalid_track"})
            continue
        if not rid:
            skipped_invalid += 1
            if len(invalid_entries) < 20:
                invalid_entries.append({"index": idx, "reason": "missing_id"})
            continue
        try:
            status = validate_status(entry.get("status"))
        except ValueError:
            skipped_invalid += 1
            if len(invalid_entries) < 20:
                invalid_entries.append({"index": idx, "id": rid, "reason": "invalid_status"})
            continue
        note_present = "note" in entry
        note = None
        if note_present:
            try:
                note = validate_note(entry.get("note"))
            except ValueError:
                skipped_invalid += 1
                if len(invalid_entries) < 20:
                    invalid_entries.append({"index": idx, "id": rid, "reason": "invalid_note"})
                continue
        if track in ("insulator", "corridor"):
            target = by_key.get((track, rid))
        else:
            matches = by_id.get(rid, [])
            target = matches[0] if len(matches) == 1 else None
        if target is None:
            skipped_unknown += 1
            unknown_ids.append(rid)
            continue
        applied += 1
        applied_ids.append(rid)
        did_change = False
        if target.get("review_status") != status:
            target["review_status"] = status
            did_change = True
        if note_present and target.get("review_note", "") != note:
            target["review_note"] = note
            did_change = True
        if did_change:
            target["updated_at"] = now
            changed += 1
        else:
            unchanged += 1
    return {
        "applied": applied,
        "changed": changed,
        "unchanged": unchanged,
        "skipped_unknown": skipped_unknown,
        "skipped_invalid": skipped_invalid,
        "applied_ids": applied_ids,
        "unknown_ids": unknown_ids,
        "invalid_entries": invalid_entries,
    }


def merge_review_state_into_export(
    export_payload: dict[str, Any],
    review_payload: Any,
    *,
    now_iso: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """离线合并：把统一复核单导出的复核 JSON 应用到 service_review_ledger 导出对象。

    返回 (新的导出对象, 导入汇总)。不修改入参；更新 generated_at / totals，并在
    review_import 中记录最近一次导入摘要与时间。
    """
    if not isinstance(export_payload, dict) or export_payload.get("report_type") != "service_review_ledger":
        raise ValueError("服务台账导出需要 report_type=service_review_ledger")
    queue = export_payload.get("review_queue")
    if not isinstance(queue, list):
        raise ValueError("服务台账导出缺少 review_queue 数组")
    out = copy.deepcopy(export_payload)
    now = now_iso or _now_iso()
    summary = apply_review_entries(out["review_queue"], review_payload, now_iso=now)
    out["generated_at"] = now
    out["totals"] = compute_totals(out["review_queue"])
    out["review_import"] = {"imported_at": now, **summary}
    return out, summary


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
        return compute_totals(items)

    def select_items(
        self,
        *,
        status: str | None = None,
        track: str | None = None,
        q: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> dict[str, Any]:
        with self._lock:
            items = list(self._items)
        return select_review_items(items, status=status, track=track, q=q, limit=limit, offset=offset)

    def export_csv(
        self,
        *,
        status: str | None = None,
        track: str | None = None,
        q: str | None = None,
    ) -> str:
        selection = self.select_items(status=status, track=track, q=q)
        return export_reviews_csv(selection["items"])

    def apply_review_state(self, payload: Any) -> dict[str, Any]:
        """把统一复核单导出的复核 JSON 应用到当前台账；返回导入汇总与最新 totals。"""
        with self._lock:
            summary = apply_review_entries(self._items, payload)
            if summary["changed"] > 0:
                self._persist()
            summary = dict(summary)
            summary["totals"] = compute_totals(self._items)
            return summary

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