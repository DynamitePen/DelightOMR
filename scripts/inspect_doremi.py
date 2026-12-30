"""解析 DoReMi 按页拆分的 OMR 元数据 XML,统计类别并核对表情相关类别。

用法:
    python scripts/inspect_doremi.py --root data/DoReMi --out data/doremi_class_stats.json

注意:优先解析 Parsed_by_page_omr_xml 目录(根标签 <Page>),避免与整谱 OMR_XML(根 <Pages>)重复计数。
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

# 表情相关类别关键字(DoReMi 命名风格:dynamicFF / gradualDynamic / articStaccatoAbove ...)
EXPRESSION_PATTERNS = (
    "dynamic", "gradualDynamic", "artic", "ornament", "slur", "tie",
    "tuplet", "fermata", "pedal", "tempo", "wiggle", "text",
)


def is_per_page_metadata(p: Path) -> bool:
    """根标签为 <Page>(而非 <Pages> 或 MusicXML/MEI)。"""
    try:
        head = p.read_bytes()[:8192]
    except OSError:
        return False
    return b"<Pages" not in head and b"<Page " in head


def extract_nodes(page_elem: ET.Element):
    nodes = []
    for node in page_elem.findall("Nodes/Node"):
        cls = node.findtext("ClassName")
        if cls is None:
            continue
        t = float(node.findtext("Top") or 0)
        l = float(node.findtext("Left") or 0)
        w = float(node.findtext("Width") or 0)
        h = float(node.findtext("Height") or 0)
        nodes.append((cls, l, t, w, h))
    return nodes


def parse_page_nodes(xml_path: Path):
    """返回 (page_index -> [(class, x, y, w, h), ...])。兼容根 <Page> 与 <Pages>。"""
    pages = {}
    try:
        root = ET.parse(xml_path).getroot()
        if root.tag == "Page":
            idx = int(root.attrib.get("pageIndex", "0"))
            pages[idx] = extract_nodes(root)
        elif root.tag == "Pages":
            for child in root.findall("Page"):
                idx = int(child.attrib.get("pageIndex", "0"))
                pages[idx] = extract_nodes(child)
    except ET.ParseError as e:
        print(f"  [warn] 解析失败 {xml_path.name}: {e}", file=sys.stderr)
    return pages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/DoReMi", help="DoReMi 解压目录")
    ap.add_argument("--out", default="data/doremi_class_stats.json")
    args = ap.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        print(f"[error] 目录不存在: {root}", file=sys.stderr)
        sys.exit(1)

    files = sorted(p for p in root.rglob("*.xml") if is_per_page_metadata(p))
    if not files:
        print("[error] 未找到按页 OMR 元数据 XML", file=sys.stderr)
        sys.exit(1)

    counts: Counter = Counter()
    n_nodes = 0
    for p in files:
        for _idx, nodes in parse_page_nodes(p).items():
            for cls, *_ in nodes:
                counts[cls] += 1
                n_nodes += 1

    print(f"元数据文件数: {len(files)}  标注对象总数: {n_nodes}  类别数: {len(counts)}")

    expression = {k: v for k, v in counts.items()
                  if any(k.startswith(p) for p in EXPRESSION_PATTERNS)}
    print("\n=== 表情相关类别 ===")
    for k, v in sorted(expression.items()):
        print(f"  {k:<32} {v}")

    print("\n=== 频率 Top 30 类别 ===")
    for k, v in counts.most_common(30):
        print(f"  {k:<32} {v}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"n_files": len(files), "n_nodes": n_nodes, "n_classes": len(counts),
         "counts": dict(counts.most_common()), "expression": dict(sorted(expression.items()))},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n统计已保存: {out}")


if __name__ == "__main__":
    main()
