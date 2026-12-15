"""Cyrillic-capable PDF (ReportLab + Windows TTF fallback) and UTF-8 BOM CSV reports for CleanBot S1."""
from __future__ import annotations

import csv
from datetime import datetime
import io
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from backend.database import DataService
from backend.models import INCIDENT_KIND_RU
from mission.fsm import get_state_label_ru


_FONTS_REGISTERED = False
FONT_REGULAR = "Helvetica"
FONT_BOLD = "Helvetica-Bold"


def _ensure_cyrillic_fonts() -> tuple[str, str]:
    """Register Windows/Linux Cyrillic TrueType fonts for ReportLab with graceful fallback."""
    global _FONTS_REGISTERED, FONT_REGULAR, FONT_BOLD
    if _FONTS_REGISTERED:
        return FONT_REGULAR, FONT_BOLD
    _FONTS_REGISTERED = True

    reg_candidates = [
        (r"C:\Windows\Fonts\arial.ttf", "ArialCyr"),
        (r"C:\Windows\Fonts\segoeui.ttf", "SegoeUICyr"),
        (r"C:\Windows\Fonts\calibri.ttf", "CalibriCyr"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSansCyr"),
    ]
    bold_candidates = [
        (r"C:\Windows\Fonts\arialbd.ttf", "ArialCyr-Bold"),
        (r"C:\Windows\Fonts\segoeuib.ttf", "SegoeUICyr-Bold"),
        (r"C:\Windows\Fonts\calibrib.ttf", "CalibriCyr-Bold"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSansCyr-Bold"),
    ]
    for path, name in reg_candidates:
        if Path(path).is_file():
            try:
                pdfmetrics.registerFont(TTFont(name, path))
                FONT_REGULAR = name
                break
            except Exception:
                pass
    for path, name in bold_candidates:
        if Path(path).is_file():
            try:
                pdfmetrics.registerFont(TTFont(name, path))
                FONT_BOLD = name
                break
            except Exception:
                pass
    if FONT_BOLD == "Helvetica-Bold" and FONT_REGULAR != "Helvetica":
        FONT_BOLD = FONT_REGULAR
    return FONT_REGULAR, FONT_BOLD


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except Exception:
        return None


def _fmt_ts_ru(ts: str | None) -> str:
    dt = _parse_iso(ts)
    if dt is None:
        return "—"
    return dt.strftime("%d.%m.%Y %H:%M:%S UTC")


ATTACHMENT_RU: dict[str, str] = {
    "snow_plow_auger": "Снегоуборочный модуль (Отвал + Шнекоротор)",
    "indoor_vacuum": "Модуль пылесоса кампуса (Щётки + Вакуум + Бункер)",
}


def build_mission_report(db: DataService, mission_id: int) -> dict[str, Any] | None:
    mission = db.get_mission(mission_id)
    if mission is None:
        return None
    site = db.get_site(mission["site_id"])
    incidents = db.list_incidents(mission_id=mission_id, limit=500)
    service_cycles = db.list_service_cycles(mission_id)
    events = db.list_events(mission_id=mission_id, limit=500)

    t_start = _parse_iso(mission.get("started_at") or mission.get("created_at"))
    t_end = _parse_iso(mission.get("finished_at"))
    duration_s = round((t_end - t_start).total_seconds(), 1) if (t_start and t_end) else None

    by_kind: dict[str, int] = {}
    for inc in incidents:
        k = inc["kind"]
        by_kind[k] = by_kind.get(k, 0) + 1

    mission_payload = dict(mission)
    mission_payload["incidents_count"] = len(incidents)
    mission_payload["service_cycles"] = max(int(mission.get("service_cycles") or 0), len(service_cycles))

    return {
        "report_type": "cleanbot_mission_report",
        "mission": mission_payload,
        "mission_id": mission["id"],
        "mission_name": mission["name"],
        "site_id": mission["site_id"],
        "site_name": site["name"] if site else mission["site_id"],
        "attachment_type": mission["attachment_type"],
        "attachment_name_ru": ATTACHMENT_RU.get(mission["attachment_type"], mission["attachment_type"]),
        "uses_hopper": bool(site["uses_hopper"]) if site else (mission["attachment_type"] == "indoor_vacuum"),
        "adapter_mode": mission["adapter_mode"],
        "scenario_name": mission["scenario_name"],
        "cleaning_mode": mission["cleaning_mode"],
        "started_by": mission["started_by"],
        "status": mission["status"],
        "status_ru": get_state_label_ru(mission["status"]),
        "created_at": mission["created_at"],
        "started_at": mission["started_at"],
        "finished_at": mission["finished_at"],
        "duration_s": duration_s,
        "metrics": {
            "total_cells": mission["total_cells"],
            "cleaned_cells": mission["cleaned_cells"],
            "skipped_cells": mission["skipped_cells"],
            "cleaned_area_m2": mission["cleaned_area_m2"],
            "coverage_pct": mission["coverage_pct"],
            "snow_cleared_m3": mission["snow_cleared_m3"],
            "collected_items": mission["collected_items"],
            "collected_kg": mission["collected_kg"],
            "service_cycles_count": len(service_cycles),
            "incidents_count": len(incidents),
            "events_count": len(events),
        },
        "incidents_by_kind": by_kind,
        "incidents": incidents,
        "service_cycles": service_cycles,
        "events": events[:50],
        "summary": mission.get("summary", {}),
    }


def _make_pdf_styles() -> dict[str, ParagraphStyle]:
    f_reg, f_bold = _ensure_cyrillic_fonts()
    base = getSampleStyleSheet()
    return {
        "banner_title": ParagraphStyle(
            "BannerTitle", parent=base["Normal"], fontName=f_bold, fontSize=15.5, leading=19, textColor=colors.white
        ),
        "banner_sub": ParagraphStyle(
            "BannerSub", parent=base["Normal"], fontName=f_reg, fontSize=9.2, leading=13, textColor=colors.HexColor("#CBD5E1")
        ),
        "h2": ParagraphStyle(
            "H2", parent=base["Normal"], fontName=f_bold, fontSize=11.5, leading=15,
            textColor=colors.HexColor("#0F172A"), spaceBefore=8, spaceAfter=4
        ),
        "cell": ParagraphStyle(
            "Cell", parent=base["Normal"], fontName=f_reg, fontSize=8.1, leading=10.5, textColor=colors.HexColor("#1E293B")
        ),
        "cell_bold": ParagraphStyle(
            "CellBold", parent=base["Normal"], fontName=f_bold, fontSize=8.1, leading=10.5, textColor=colors.HexColor("#0F172A")
        ),
        "th": ParagraphStyle(
            "TH", parent=base["Normal"], fontName=f_bold, fontSize=8.2, leading=10.5, textColor=colors.white
        ),
        "kpi_val": ParagraphStyle(
            "KPIVal", parent=base["Normal"], fontName=f_bold, fontSize=15.5, leading=19, alignment=1
        ),
        "kpi_lbl": ParagraphStyle(
            "KPILbl", parent=base["Normal"], fontName=f_reg, fontSize=7.8, leading=10, alignment=1,
            textColor=colors.HexColor("#475569")
        ),
    }


def render_mission_report_pdf(db: DataService, mission_id: int) -> bytes | None:
    """Render Russian Cyrillic PDF cleaning shift report with before/after thumbnails."""
    report = build_mission_report(db, mission_id)
    if report is None:
        return None
    styles = _make_pdf_styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=12 * mm,
        bottomMargin=12 * mm,
        title=f"Акт уборки CleanBot S1 — миссия #{mission_id}",
    )
    w = A4[0] - 28 * mm
    story: list[Any] = []

    # Header banner
    banner = Table(
        [
            [Paragraph(f"АКТ ВЫПОЛНЕНИЯ УБОРКИ №{mission_id} — CleanBot S1", styles["banner_title"])],
            [Paragraph(f"{report['site_name']}  |  {report['attachment_name_ru']}  |  {report['status_ru']}", styles["banner_sub"])],
        ],
        colWidths=[w],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
        ("LINEBELOW", (0, 1), (-1, 1), 3, colors.HexColor("#8B5CF6")),
        ("TOPPADDING", (0, 0), (-1, 0), 11),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 9),
        ("LEFTPADDING", (0, 0), (-1, -1), 13),
        ("RIGHTPADDING", (0, 0), (-1, -1), 13),
    ]))
    story.append(banner)
    story.append(Spacer(1, 5 * mm))

    # KPI cards
    m = report["metrics"]
    third_val = f"{m['collected_kg']:.1f} кг" if report["uses_hopper"] else f"{m['snow_cleared_m3']:.1f} м³"
    third_lbl = "Собрано пылесосом" if report["uses_hopper"] else "Убрано снега"
    kpi_cards = [
        (f"{m['coverage_pct']:.1f}%", "Покрытие площади", "#10B981"),
        (f"{m['cleaned_area_m2']:.1f} м²", "Очищенная площадь", "#06B6D4"),
        (third_val, third_lbl, "#8B5CF6"),
        (str(m["service_cycles_count"]), "Циклов станции", "#F59E0B"),
    ]
    kpi_cells = []
    for val, lbl, hex_c in kpi_cards:
        st_v = ParagraphStyle("kv", parent=styles["kpi_val"], textColor=colors.HexColor(hex_c))
        kpi_cells.append([[Paragraph(val, st_v)], [Paragraph(lbl, styles["kpi_lbl"])]])
    kpi_tbl = Table([[Table(c, colWidths=[w / 4 - 4]) for c in kpi_cells]], colWidths=[w / 4] * 4)
    kpi_tbl.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD5E1")),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 4 * mm))

    # Section 1: Metadata
    dur_str = f"{report['duration_s']:.1f} с" if report["duration_s"] is not None else "в процессе"
    story.append(Paragraph("1. Общие сведения о смене уборки", styles["h2"]))
    meta_rows = [
        [Paragraph("Параметр", styles["th"]), Paragraph("Значение", styles["th"])],
        [Paragraph("Название смены", styles["cell_bold"]), Paragraph(report["mission_name"], styles["cell"])],
        [Paragraph("Локация", styles["cell_bold"]), Paragraph(f"{report['site_name']} ({report['site_id']})", styles["cell"])],
        [Paragraph("Навесной модуль", styles["cell_bold"]), Paragraph(report["attachment_name_ru"], styles["cell"])],
        [Paragraph("Статус / Сценарий", styles["cell_bold"]), Paragraph(f"{report['status_ru']} ({report['scenario_name']})", styles["cell"])],
        [Paragraph("Режим / Оператор", styles["cell_bold"]), Paragraph(f"{report['adapter_mode']} / {report['started_by']}", styles["cell"])],
        [Paragraph("Начало — Завершение", styles["cell_bold"]), Paragraph(f"{_fmt_ts_ru(report['started_at'])} — {_fmt_ts_ru(report['finished_at'])} ({dur_str})", styles["cell"])],
        [Paragraph("Клетки покрытия", styles["cell_bold"]), Paragraph(f"Убрано {m['cleaned_cells']} из {m['total_cells']} (пропущено/помечено: {m['skipped_cells']})", styles["cell"])],
    ]
    meta_tbl = Table(meta_rows, colWidths=[50 * mm, w - 50 * mm])
    meta_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(meta_tbl)
    story.append(Spacer(1, 4 * mm))

    # Section 2: Incidents & CV Before/After
    story.append(Paragraph(f"2. Зафиксированные инциденты и проверки CV ({len(report['incidents'])})", styles["h2"]))
    if report["incidents"]:
        inc_rows = [[
            Paragraph("Тип объекта", styles["th"]),
            Paragraph("Зона", styles["th"]),
            Paragraph("Действие робота", styles["th"]),
            Paragraph("До -> После", styles["th"]),
            Paragraph("Статус проверки", styles["th"]),
        ]]
        for inc in report["incidents"][:20]:
            inc_rows.append([
                Paragraph(inc["kind_ru"], styles["cell_bold"]),
                Paragraph(str(inc.get("zone_id") or "—"), styles["cell"]),
                Paragraph(inc["action_taken_ru"], styles["cell"]),
                Paragraph(f"{inc['before_score']:.0f}% -> {inc['after_score']:.0f}%", styles["cell"]),
                Paragraph(inc["operator_status_ru"], styles["cell"]),
            ])
        inc_tbl = Table(inc_rows, colWidths=[44 * mm, 16 * mm, 52 * mm, 32 * mm, w - 144 * mm], repeatRows=1)
        inc_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("TOPPADDING", (0, 0), (-1, -1), 3.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(inc_tbl)

        # Embed up to 3 before/after or annotated JPEG thumbnails
        thumbs: list[tuple[str, Path]] = []
        for inc in report["incidents"]:
            for label_prefix, url_key in (("CV", "annotated_image_url"), ("После", "after_image_url")):
                u = inc.get(url_key) or ""
                if u.startswith("/api/v1/media/"):
                    fpath = db.media_dir / u[len("/api/v1/media/"):]
                    if fpath.is_file():
                        thumbs.append((f"{label_prefix}: {inc['kind_ru']}", fpath))
                        if len(thumbs) >= 3:
                            break
            if len(thumbs) >= 3:
                break

        if thumbs:
            story.append(Spacer(1, 3 * mm))
            tw = min(56 * mm, (w - 8 * mm) / len(thumbs))
            th = tw * 9.0 / 16.0
            img_row = [RLImage(str(p), width=tw, height=th) for _, p in thumbs]
            cap_row = [Paragraph(cap, styles["kpi_lbl"]) for cap, _ in thumbs]
            t_tbl = Table([img_row, cap_row], colWidths=[w / len(thumbs)] * len(thumbs))
            t_tbl.setStyle(TableStyle([
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]))
            story.append(t_tbl)
    else:
        story.append(Paragraph("Инцидентов за смену не зафиксировано.", styles["cell"]))

    # Section 3: Service Cycles
    if report["service_cycles"]:
        story.append(Spacer(1, 4 * mm))
        story.append(Paragraph("3. Циклы обслуживания на станции", styles["h2"]))
        sc_rows = [[
            Paragraph("Причина возврата", styles["th"]),
            Paragraph("Батарея", styles["th"]),
            Paragraph("Бункер", styles["th"]),
            Paragraph("Оптика (снег)", styles["th"]),
            Paragraph("Время", styles["th"]),
        ]]
        for sc in report["service_cycles"]:
            sc_rows.append([
                Paragraph(sc["trigger_reason_ru"], styles["cell_bold"]),
                Paragraph(f"{sc['battery_before']:.0f}% -> {sc['battery_after']:.0f}%", styles["cell"]),
                Paragraph(f"{sc['hopper_before']:.0f}% -> {sc['hopper_after']:.0f}%", styles["cell"]),
                Paragraph(f"{sc['occlusion_before']:.0f}% -> {sc['occlusion_after']:.0f}%", styles["cell"]),
                Paragraph(_fmt_ts_ru(sc["started_at"]), styles["cell"]),
            ])
        sc_tbl = Table(sc_rows, colWidths=[56 * mm, 28 * mm, 26 * mm, 28 * mm, w - 138 * mm])
        sc_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("TOPPADDING", (0, 0), (-1, -1), 3.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ]))
        story.append(sc_tbl)

    doc.build(story)
    return buf.getvalue()


def render_mission_report_csv(db: DataService, mission_id: int) -> bytes | None:
    """Render UTF-8 BOM CSV shift report for Russian Excel."""
    report = build_mission_report(db, mission_id)
    if report is None:
        return None
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Раздел", "Поле / Тип", "Зона", "Действие / Код", "Значение / Оценка", "Время"])
    writer.writerow(["Миссия", "ID", "", "", report["mission_id"], report["created_at"]])
    writer.writerow(["Миссия", "Название", "", "", report["mission_name"], report["started_at"] or ""])
    writer.writerow(["Миссия", "Локация", "", report["site_id"], report["site_name"], ""])
    writer.writerow(["Миссия", "Навесной модуль", "", report["attachment_type"], report["attachment_name_ru"], ""])
    writer.writerow(["Миссия", "Статус", "", report["status"], report["status_ru"], report["finished_at"] or ""])
    m = report["metrics"]
    writer.writerow(["Метрики", "Покрытие (%)", "", "", m["coverage_pct"], ""])
    writer.writerow(["Метрики", "Площадь (м²)", "", "", m["cleaned_area_m2"], ""])
    writer.writerow(["Метрики", "Убрано снега (м³)", "", "", m["snow_cleared_m3"], ""])
    writer.writerow(["Метрики", "Собрано / сдвинуто (кг)", "", "", m["collected_kg"], ""])
    writer.writerow(["Метрики", "Циклы станции", "", "", m["service_cycles_count"], ""])
    for inc in report["incidents"]:
        writer.writerow([
            "Инцидент",
            INCIDENT_KIND_RU.get(inc["kind"], inc["kind"]),
            inc.get("zone_id") or "",
            inc["action_taken_ru"],
            f"До {inc['before_score']:.0f}% -> После {inc['after_score']:.0f}% ({inc['operator_status_ru']})",
            inc["created_at"],
        ])
    for sc in report["service_cycles"]:
        writer.writerow([
            "Сервис",
            sc["trigger_reason_ru"],
            "",
            sc["trigger_reason"],
            f"Бат: {sc['battery_before']:.0f}%->{sc['battery_after']:.0f}%, Бункер: {sc['hopper_before']:.0f}%->{sc['hopper_after']:.0f}%, Оптика: {sc['occlusion_before']:.0f}%->{sc['occlusion_after']:.0f}%",
            sc["started_at"],
        ])
    return buf.getvalue().encode("utf-8-sig")
