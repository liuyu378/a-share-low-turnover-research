"""Display research reports and reference documentation."""
import re
from urllib.parse import quote

import streamlit as st

from dashboard.context import PROJECT_ROOT, page_intro


def guide_id(path, docs):
    if path.is_relative_to(docs):
        return path.relative_to(docs).as_posix()
    return "../" + path.relative_to(PROJECT_ROOT).as_posix()


def render_document(path, entries, docs):
    def local_link(match):
        label, target = match.groups()
        document, separator, anchor = target.partition("#")
        if "://" in document or not document.endswith(".md"):
            return match.group(0)
        destination = (path.parent / document).resolve()
        if destination in entries.values():
            suffix = "#" + anchor if separator else ""
            return f"[{label}](?guide={quote(guide_id(destination, docs))}{suffix})"
        return match.group(0)

    content = path.read_text(encoding="utf-8")
    cursor = 0
    for match in re.finditer(r"!\[([^\]]*)\]\(([^)]+)\)", content):
        st.markdown(re.sub(r"\[([^\]]+)\]\(([^)]+)\)", local_link, content[cursor:match.start()]))
        caption, target = match.groups()
        if "://" in target:
            st.markdown(match.group(0))
            cursor = match.end()
            continue
        destination = (path.parent / target).resolve()
        if destination.is_relative_to(PROJECT_ROOT) and destination.is_file():
            if destination.suffix.lower() == ".svg":
                st.image(destination.read_text(encoding="utf-8"), caption=caption, width="stretch")
            else:
                st.image(str(destination), caption=caption, width="stretch")
        else:
            st.markdown(match.group(0))
        cursor = match.end()
    st.markdown(re.sub(r"\[([^\]]+)\]\(([^)]+)\)", local_link, content[cursor:]))


def render():
    page_intro("研究文档", "查看回测结果、数据口径和研究方法。")
    docs = PROJECT_ROOT / "docs"
    entries = {
        "低换手率研究报告": docs / "lowturn/REPORT.md",
        "复现指南": docs / "lowturn/REPRODUCE.md",
        "基本面归因": docs / "LOWTURN_FUNDAMENTALS.md",
        "项目首页说明": PROJECT_ROOT / "README.md",
        "框架说明": PROJECT_ROOT / "FRAMEWORK.md",
        "使用指南": docs / "USER_GUIDE.md",
        "因子与策略研究方法": docs / "FACTOR_RESEARCH_METHOD.md",
        "账户复核": docs / "MANUAL_REVIEW.md",
        "数据使用与更新": docs / "DATA_USAGE.md",
        "自定义因子": docs / "CUSTOM_FACTORS.md",
        "成交模型与限制": docs / "EXECUTION_ASSUMPTIONS.md",
        "合成演示图表": PROJECT_ROOT / "examples/synthetic_demo/README.md",
    }
    for name in (
        "ARCHITECTURE", "BAOSTOCK_SUPPLEMENT", "CASE_STUDY", "CORPORATE_ACTION_AUDIT",
        "CSMAR_DOWNLOAD_AUDIT", "DAILY_WORKFLOW", "DASHBOARD", "DATA_CONTRACT",
        "DATA_MIGRATION", "FACTOR_GUIDE", "MAINTENANCE_LOG", "ML_RESEARCH",
        "PROJECT_STATUS", "RESEARCH_CHECKLIST", "RESEARCH_SPEC", "STRATEGY_LAB", "TUSHARE_SETUP",
    ):
        entries["参考 · " + name] = docs / (name + ".md")
    requested = st.query_params.get("guide")
    labels = list(entries)
    initial = next((i for i, label in enumerate(labels) if guide_id(entries[label], docs) == requested), 0)
    chosen = st.selectbox("选择研究文档", labels, index=initial)
    path = entries[chosen]
    if path.is_file():
        render_document(path, entries, docs)
    else:
        st.info("未找到所选文档。")
