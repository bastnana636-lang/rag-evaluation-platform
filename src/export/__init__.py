"""
Export Module — PDF and Word report generation
==================================================
Generates formatted RAG evaluation reports from JSON result data.
Supports PDF (via reportlab) and Word/DOCX (via python-docx).
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

# Register CJK font support for reportlab PDF
try:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont

    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    _CJK_FONT_REGISTERED = True
except Exception as e:
    logger.warning(f"Failed to register CJK font for PDF: {e}")
    _CJK_FONT_REGISTERED = False


# ── Data Models ──────────────────────────────────────────────


@dataclass
class ExportConfig:
    format: str = "pdf"  # "pdf" or "word"
    include_per_question: bool = False
    title: str = "RAG 评测报告"


# ── Report Exporter ─────────────────────────────────────────


class ReportExporter:
    """Export RAG evaluation results to PDF or Word.

    Usage:
        exporter = ReportExporter()
        path = exporter.export(report_data, output_path, format="pdf")
    """

    def __init__(self, config: ExportConfig | None = None):
        self.config = config or ExportConfig()

    def export(
        self,
        report_data: dict,
        output_path: str | Path,
    ) -> Path:
        """Export report to the specified format.

        Args:
            report_data: JSON result data from /api/results/{filename}
            output_path: Output file path
            format: "pdf" or "word"

        Returns:
            Path to the generated file
        """
        output_path = Path(output_path)
        format_str = self.config.format

        if format_str == "pdf":
            return self._export_pdf(report_data, output_path)
        elif format_str == "word":
            return self._export_word(report_data, output_path)
        else:
            raise ValueError(f"Unsupported format: {format_str}")

    def _export_pdf(self, data: dict, path: Path) -> Path:
        """Generate PDF report using reportlab."""
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table,
            TableStyle, PageBreak,
        )

        path.parent.mkdir(parents=True, exist_ok=True)

        # Use a temp file for Unicode-safe path
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp_path = tmp.name

        doc = SimpleDocTemplate(
            tmp_path,
            pagesize=A4,
            rightMargin=2 * cm,
            leftMargin=2 * cm,
            topMargin=2 * cm,
            bottomMargin=2 * cm,
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "CNTitle",
            parent=styles["Title"],
            fontName="STSong-Light" if _CJK_FONT_REGISTERED else "Helvetica",
            fontSize=18,
            leading=24,
        )
        heading_style = ParagraphStyle(
            "CNHeading",
            parent=styles["Heading2"],
            fontName="STSong-Light" if _CJK_FONT_REGISTERED else "Helvetica",
            fontSize=14,
            leading=18,
        )
        body_style = ParagraphStyle(
            "CNBody",
            parent=styles["Normal"],
            fontName="STSong-Light" if _CJK_FONT_REGISTERED else "Helvetica",
            fontSize=10,
            leading=14,
        )

        elements = []

        # Title
        title = data.get("config", {}).get("title", self.config.title)
        if data.get("type") == "comparison":
            title = title or "RAG 评测 — 对比报告"
        else:
            title = title or "RAG 评测报告"
        elements.append(Paragraph(title, title_style))
        elements.append(Spacer(1, 0.5 * cm))

        # Meta info
        meta_text = f"生成时间: {data.get('generated_at', '—')}"
        if data.get("total_experiments"):
            meta_text += f" | 实验数: {data['total_experiments']}"
        if data.get("total_time_s"):
            meta_text += f" | 总耗时: {data['total_time_s']:.1f}s"
        elements.append(Paragraph(meta_text, body_style))
        elements.append(Spacer(1, 0.4 * cm))

        # Best config
        if data.get("overall_best"):
            elements.append(Paragraph(f"🥇 最佳配置: {data['overall_best']}", heading_style))
            elements.append(Spacer(1, 0.2 * cm))

        if data.get("best_by_metric"):
            for metric, label in data["best_by_metric"].items():
                elements.append(Paragraph(f"  {metric}: {label}", body_style))
            elements.append(Spacer(1, 0.4 * cm))

        # Metrics summary table
        if data.get("metrics_summary"):
            elements.append(Paragraph("指标汇总", heading_style))
            table_data = [["指标", "均值", "标准差", "最小值", "最大值", "中位数"]]
            for name, stats in data["metrics_summary"].items():
                table_data.append([
                    name,
                    f"{stats.get('mean', 0):.4f}",
                    f"{stats.get('std', 0):.4f}",
                    f"{stats.get('min', 0):.4f}",
                    f"{stats.get('max', 0):.4f}",
                    f"{stats.get('median', 0):.4f}",
                ])
            t = Table(table_data, colWidths=[4 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm])
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.9, 0.95, 1.0)),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.Color(0.85, 0.85, 0.85)),
                ("FONTNAME", (0, 0), (-1, -1),
                 "STSong-Light" if _CJK_FONT_REGISTERED else "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("LEADING", (0, 0), (-1, -1), 12),
                ("ALIGN", (0, 0), (-1, 0), "CENTER"),
            ]))
            elements.append(t)
            elements.append(Spacer(1, 0.3 * cm))

        # Comparison cells table
        if data.get("cells"):
            elements.append(PageBreak())
            elements.append(Paragraph("实验详情", heading_style))
            cells = data["cells"]
            # Get metric names from first cell
            metric_names = []
            for c in cells:
                if c.get("metrics"):
                    metric_names = list(c["metrics"].keys())[:5]
                    break

            headers = ["配置", "模型", "Chunk", "Top-K", "Reranker"] + metric_names
            col_widths = [5 * cm, 2.5 * cm, 1.5 * cm, 1.2 * cm, 1.5 * cm] + [2 * cm] * len(metric_names)
            table_data = [headers]

            for c in cells:
                row = [
                    c.get("label", "")[:60],
                    c.get("embedding_model", ""),
                    str(c.get("chunk_size", "")),
                    str(c.get("top_k", "")),
                    "ON" if c.get("use_reranker") else "OFF",
                ]
                for m in metric_names:
                    val = c.get("metrics", {}).get(m, "")
                    row.append(f"{val:.4f}" if isinstance(val, float) else str(val))
                table_data.append(row)

            t = Table(table_data, colWidths=col_widths)
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.9, 0.95, 1.0)),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.Color(0.85, 0.85, 0.85)),
                ("FONTNAME", (0, 0), (-1, -1),
                 "STSong-Light" if _CJK_FONT_REGISTERED else "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("LEADING", (0, 0), (-1, -1), 10),
                ("ALIGN", (0, 0), (-1, 0), "CENTER"),
            ]))
            elements.append(t)

        # Build PDF
        doc.build(elements)

        # Copy temp file to target path
        import shutil
        shutil.copy(tmp_path, str(path))
        os.remove(tmp_path)

        logger.info(f"PDF exported to {path}")
        return path

    def _export_word(self, data: dict, path: Path) -> Path:
        """Generate Word/DOCX report using python-docx."""
        from docx import Document
        from docx.shared import Pt, Cm, Inches
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml.ns import qn

        path.parent.mkdir(parents=True, exist_ok=True)
        doc = Document()

        # Title
        title = data.get("config", {}).get("title", self.config.title)
        if data.get("type") == "comparison":
            title = title or "RAG 评测 — 对比报告"
        else:
            title = title or "RAG 评测报告"
        h = doc.add_heading(title, level=0)
        h.alignment = WD_ALIGN_PARAGRAPH.CENTER

        # Meta
        meta_text = f"生成时间: {data.get('generated_at', '—')}"
        if data.get("total_experiments"):
            meta_text += f"  |  实验数: {data['total_experiments']}"
        if data.get("total_time_s"):
            meta_text += f"  |  总耗时: {data['total_time_s']:.1f}s"
        doc.add_paragraph(meta_text)

        # Best config
        if data.get("overall_best"):
            doc.add_heading(f"最佳配置: {data['overall_best']}", level=2)
        if data.get("best_by_metric"):
            for metric, label in data["best_by_metric"].items():
                doc.add_paragraph(f"  {metric}: {label}")

        # Metrics summary table
        if data.get("metrics_summary"):
            doc.add_heading("指标汇总", level=2)
            headers = ["指标", "均值", "标准差", "最小值", "最大值", "中位数"]
            table = doc.add_table(rows=1, cols=len(headers))
            table.style = "Light Grid Accent 1"
            hdr_cells = table.rows[0].cells
            for i, h_text in enumerate(headers):
                hdr_cells[i].text = h_text

            for name, stats in data["metrics_summary"].items():
                row_cells = table.add_row().cells
                row_cells[0].text = name
                row_cells[1].text = f"{stats.get('mean', 0):.4f}"
                row_cells[2].text = f"{stats.get('std', 0):.4f}"
                row_cells[3].text = f"{stats.get('min', 0):.4f}"
                row_cells[4].text = f"{stats.get('max', 0):.4f}"
                row_cells[5].text = f"{stats.get('median', 0):.4f}"

        # Comparison cells
        if data.get("cells"):
            doc.add_heading("实验详情", level=2)
            cells = data["cells"]

            metric_names = []
            for c in cells:
                if c.get("metrics"):
                    metric_names = list(c["metrics"].keys())[:5]
                    break

            headers = ["配置", "模型", "Chunk", "Top-K", "Reranker"] + metric_names
            table = doc.add_table(rows=1, cols=len(headers))
            table.style = "Light Grid Accent 1"
            hdr_cells = table.rows[0].cells
            for i, h_text in enumerate(headers):
                hdr_cells[i].text = h_text

            for c in cells:
                row_cells = table.add_row().cells
                row_cells[0].text = c.get("label", "")[:60]
                row_cells[1].text = c.get("embedding_model", "")
                row_cells[2].text = str(c.get("chunk_size", ""))
                row_cells[3].text = str(c.get("top_k", ""))
                row_cells[4].text = "ON" if c.get("use_reranker") else "OFF"
                for j, m in enumerate(metric_names):
                    val = c.get("metrics", {}).get(m, "")
                    row_cells[5 + j].text = f"{val:.4f}" if isinstance(val, float) else str(val)

        # Footer
        doc.add_paragraph("")
        doc.add_paragraph(f"报告由 RAG Evaluation Platform 自动生成", style="Subtle Reference")

        doc.save(str(path))
        logger.info(f"Word document exported to {path}")
        return path
