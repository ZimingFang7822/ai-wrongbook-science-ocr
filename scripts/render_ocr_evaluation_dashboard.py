"""Render a presentation-ready 16:9 OCR evaluation dashboard from audit JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


BG = "#F6F8FC"
INK = "#172033"
MUTED = "#667085"
BLUE = "#2563EB"
TEAL = "#0F9F8F"
ORANGE = "#F59E0B"
RED = "#E5484D"
LIGHT_BLUE = "#DBEAFE"
LIGHT_TEAL = "#D1FAE5"
LIGHT_ORANGE = "#FEF3C7"
LIGHT_RED = "#FEE2E2"


def pick_chinese_font() -> str | None:
    preferred = ("Microsoft YaHei", "Microsoft YaHei UI", "Noto Sans CJK SC", "SimHei")
    fonts = {item.name: item.fname for item in fm.fontManager.ttflist}
    for name in preferred:
        if name in fonts:
            return fonts[name]
    return None


def card(ax, x: float, y: float, w: float, h: float, label: str, value: str, detail: str, color: str) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.025", linewidth=0, facecolor="white"))
    ax.add_patch(FancyBboxPatch((x + 0.025, y + h - 0.042), 0.055, 0.012, boxstyle="round,pad=0,rounding_size=0.006", linewidth=0, facecolor=color))
    ax.text(x + 0.025, y + h - 0.063, label, fontsize=12, color=MUTED, va="top")
    ax.text(x + 0.025, y + h - 0.101, value, fontsize=26, fontweight="bold", color=INK, va="top")
    ax.text(x + 0.025, y + 0.024, detail, fontsize=10.5, color=MUTED, va="bottom")


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    health = report["pipeline_health"]
    accuracy = report.get("reference_accuracy") or {}
    font_path = pick_chinese_font()
    if font_path:
        plt.rcParams["font.family"] = fm.FontProperties(fname=font_path).get_name()
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(16, 9), dpi=160, facecolor=BG)
    canvas = fig.add_axes([0, 0, 1, 1]); canvas.set_xlim(0, 1); canvas.set_ylim(0, 1); canvas.axis("off")

    canvas.text(0.055, 0.942, "OCR 模型批量评估驾驶舱", fontsize=25, fontweight="bold", color=INK, va="center")
    canvas.text(0.055, 0.902, f"测试集：{report['scope']['scan_images']} 张扫描件 · 全量流水线审计 + 分层视觉伪标注抽检", fontsize=11.5, color=MUTED, va="center")
    canvas.add_patch(FancyBboxPatch((0.814, 0.905), 0.127, 0.052, boxstyle="round,pad=0.012,rounding_size=0.025", linewidth=0, facecolor=LIGHT_ORANGE))
    canvas.text(0.8775, 0.931, "半自动可用", ha="center", va="center", fontsize=13, color="#9A6200", fontweight="bold")

    card(canvas, 0.055, 0.680, 0.205, 0.178, "字符准确率（视觉抽检）", pct(accuracy.get("character_accuracy", 0)), f"CER {pct(accuracy.get('cer', 0))} · {accuracy.get('reference_characters', 0)} 字符", TEAL)
    card(canvas, 0.278, 0.680, 0.205, 0.178, "区域完全匹配率", pct(accuracy.get("exact_match_rate", 0)), f"{accuracy.get('sample_size', 0)} 个区域 · 95% CI {pct(accuracy.get('exact_match_95ci', [0, 0])[0])}–{pct(accuracy.get('exact_match_95ci', [0, 0])[1])}", BLUE)
    scope = report["scope"]
    coverage_detail = f"{health['matched_pages']}/{scope['scan_images']} 张"
    card(canvas, 0.501, 0.680, 0.205, 0.178, "页面覆盖率", pct(health["page_coverage"]), coverage_detail, ORANGE)
    card(canvas, 0.724, 0.680, 0.205, 0.178, "需复核元素", pct(health["human_review_rate"]), f"{round(health['human_review_rate'] * health['elements'])}/{health['elements']} 个元素", RED)

    # Reliability bars
    left = fig.add_axes([0.055, 0.345, 0.43, 0.285], facecolor="white")
    for spine in left.spines.values(): spine.set_visible(False)
    left.set_title("运营质量：覆盖与复核负担", loc="left", fontsize=14, fontweight="bold", color=INK, pad=16)
    labels = ["页面覆盖", "非空文本", "无需复核", "低置信度占比"]
    values = [health["page_coverage"], health["nonempty_text_rate"], 1 - health["human_review_rate"], health["risk_flag_counts"].get("low_confidence", 0) / health["elements"]]
    colors = [BLUE, TEAL, TEAL, ORANGE]
    left.barh(range(4), values, color=colors, height=0.42, edgecolor="none")
    left.set_yticks(range(4), labels, fontsize=11, color=INK); left.invert_yaxis()
    left.set_xlim(0, 1.10); left.set_xticks([]); left.grid(False)
    for i, value in enumerate(values): left.text(min(value + 0.025, 1.04), i, pct(value), va="center", fontsize=11, color=INK, fontweight="bold")
    left.text(0, 3.70, "注：低置信度用于触发复核，不等同于最终错误率。", fontsize=9.5, color=MUTED)

    # Source composition
    right = fig.add_axes([0.535, 0.345, 0.394, 0.285], facecolor="white")
    for spine in right.spines.values(): spine.set_visible(False)
    right.set_title("识别路径构成（1671 个元素）", loc="left", fontsize=14, fontweight="bold", color=INK, pad=16)
    source_names = {"paddle_line": "Paddle 行识别", "direct_vl_page": "直通 VL", "yolo_block_vl": "YOLO 分块 + VL", "layout_block": "版面分块", "paddle_line+hybrid": "行识别 + Hybrid", "mixed_line_split": "混合行拆分"}
    items = sorted(health["source_counts"].items(), key=lambda x: x[1], reverse=True)
    values2 = [item[1] for item in items]; labels2 = [source_names.get(item[0], item[0]) for item in items]
    palette = [BLUE, TEAL, ORANGE, "#8B5CF6", "#EC4899", "#94A3B8"]
    wedges, _ = right.pie(values2, startangle=90, colors=palette[:len(values2)], wedgeprops={"width": 0.38, "edgecolor": "white"})
    right.text(0, 0.08, "多路径", ha="center", va="center", fontsize=13, color=INK, fontweight="bold")
    right.text(0, -0.12, "融合 OCR", ha="center", va="center", fontsize=10, color=MUTED)
    right.legend(wedges, [f"{name}  {count}" for name, count in zip(labels2, values2)], loc="center left", bbox_to_anchor=(0.94, 0.5), frameon=False, fontsize=9.2, labelspacing=0.9)

    # Bottom conclusion panel
    canvas.add_patch(FancyBboxPatch((0.055, 0.092), 0.874, 0.185, boxstyle="round,pad=0.015,rounding_size=0.022", linewidth=0, facecolor="white"))
    canvas.text(0.080, 0.237, "汇报结论", fontsize=13, fontweight="bold", color=INK, va="center")
    canvas.text(0.080, 0.193, "文本识别已具备较好可用性；建议以风险标记驱动复核，暂不建议取消人工兜底。", fontsize=15, color=INK, va="center")
    canvas.text(0.080, 0.142, "主要待优化：① 修复少量多余符号/幻觉文本；② 将公式、图表单列为专门基准集；③ 降低复核比例。", fontsize=11.2, color=MUTED, va="center")
    canvas.text(0.080, 0.109, "评估边界：文字准确率来自 23 个分层视觉伪标注区域（非人工金标准）；图表与公式未计入纯文本 CER。", fontsize=9.5, color=MUTED, va="center")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    main()
