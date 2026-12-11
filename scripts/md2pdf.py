"""把 Markdown 技术报告转成 A4 PDF（markdown → HTML → Edge headless 打印）。

用法: python md2pdf.py <input.md> <output.pdf>
依赖: python-markdown + Microsoft Edge（--headless --print-to-pdf）

特性：
- 把 md 里引用的**本地图片**按 md 所在目录解析并内联为 base64 data URI（PDF 因此自包含）
- 代码块强制换行、表格行不跨页断开
- PDF /Title 用干净标题（不含内部代号）
"""
import base64
import mimetypes
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

EDGE_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]

PDF_TITLE = "AIC-2026-83397036 技术方案 · 最终提交模型"

CSS = """
@page { size: A4; margin: 16mm 16mm 12mm; }
body { font-family: "Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", sans-serif;
       font-size: 10.5pt; line-height: 1.65; color: #1a1a1a; }
h1 { font-size: 18pt; border-bottom: 2px solid #333; padding-bottom: 6px; }
h2 { font-size: 14pt; margin-top: 20px; border-left: 4px solid #446; padding-left: 8px; }
h3 { font-size: 12pt; margin-top: 14px; color: #234; }
table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 9.5pt; table-layout: auto; }
th, td { border: 1px solid #bbb; padding: 5px 7px; text-align: left; vertical-align: top; word-break: break-word; }
th { background: #eef2f7; }
h1, h2, h3, h4 { break-after: avoid; page-break-after: avoid; }
th:first-child, td:first-child { min-width: 3.6em; }
tr, td, th { break-inside: avoid; page-break-inside: avoid; }
code { font-family: Consolas, "Courier New", monospace; background: #f4f4f4;
       padding: 1px 2px; border-radius: 2px; font-size: 9.5pt; }
pre { background: #f6f6f6; border: 1px solid #ddd; padding: 8px 10px;
      font-size: 9pt; white-space: pre-wrap; word-break: break-all; overflow: visible; }
pre code { background: none; padding: 0; white-space: pre-wrap; word-break: break-all; }
blockquote { border-left: 3px solid #bbb; margin-left: 0; padding-left: 10px; color: #555; }
img { max-width: 100%; height: auto; display: block; margin: 14px auto; }
figure { margin: 10px 0; }
"""


def find_edge() -> str:
    for path in EDGE_CANDIDATES:
        if Path(path).exists():
            return path
    raise SystemExit("找不到 Edge")


def inline_images(body: str, base_dir: Path):
    """把 <img ... src="相对路径"> 内联为 data URI。返回 (新body, 内联数, 缺失列表)。"""
    stats = {"n": 0, "missing": []}

    def _sub(m):
        tag = m.group(0)
        src_m = re.search(r'src="([^"]+)"', tag)
        if not src_m:
            return tag
        rel = src_m.group(1)
        if rel.startswith(("data:", "http://", "https://")):
            return tag
        p = (base_dir / rel).resolve()
        if not p.is_file():
            stats["missing"].append(str(p))
            return tag
        mime = mimetypes.guess_type(p.name)[0] or "image/png"
        b64 = base64.b64encode(p.read_bytes()).decode()
        stats["n"] += 1
        return tag.replace(rel, "data:%s;base64,%s" % (mime, b64))

    body = re.sub(r"<img\b[^>]*>", _sub, body)
    return body, stats["n"], stats["missing"]


def main() -> int:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    text = src.read_text(encoding="utf-8")
    body = markdown.markdown(
        text, extensions=["tables", "fenced_code", "codehilite", "toc", "sane_lists", "nl2br"]
    )
    body, n_inlined, missing = inline_images(body, src.parent)
    if n_inlined:
        print("内联本地图片 %d 张" % n_inlined)
    if missing:
        print("[warn] 以下图片未找到，将渲染为破图: %s" % missing)

    html = ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">\n'
            "<title>%s</title><style>%s</style></head><body>%s</body></html>"
            % (PDF_TITLE, CSS, body))
    tmp_html = dst.with_suffix(".html")
    tmp_html.write_text(html, encoding="utf-8")
    cmd = [
        find_edge(), "--headless=new", "--disable-gpu", "--no-sandbox",
        "--print-to-pdf=%s" % dst, "--no-pdf-header-footer",
        "--user-data-dir=%s" % (Path(tempfile.gettempdir()) / "edge_pdf_profile"),
        tmp_html.as_uri(),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=300)
    if not dst.exists():
        print(result.stdout[-800:], result.stderr[-800:])
        raise SystemExit("PDF 未生成")
    print("OK: %s  %d bytes  h2=%d  imgs=%d"
          % (dst, dst.stat().st_size, body.count("<h2"), n_inlined))
    tmp_html.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
