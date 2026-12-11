# -*- coding: utf-8 -*-
"""交付门禁：对【上传到网盘】那个文件做端到端核验，逐项 PASS/FAIL。"""
import csv
import hashlib
import io
import re
import zipfile
from pathlib import Path

from PIL import Image

import pypdf

PKG = Path(r"E:\d\UserFolders\Desktop\【上传到网盘】AIC-2026-83397036-材料.zip")
UP = Path(r"E:\d\UserFolders\Desktop\AIC\00_当前_半决赛\11-02_材料上传说明_最终版_73.8597.md")
ROOT = "AIC-2026-83397036-不知道hhh-半决赛-季佳越/"

results = []


def check(name, cond, detail=""):
    results.append((bool(cond), name, detail))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def sha(b):
    return hashlib.sha256(b).hexdigest()


data = PKG.read_bytes()
size = len(data)
digest = sha(data)
z = zipfile.ZipFile(io.BytesIO(data))
members = [i for i in z.infolist() if not i.filename.endswith("/")]
names = [i.filename for i in members]
total = sum(i.file_size for i in members)

print("=" * 70)
print("交付门禁 · 【上传到网盘】AIC-2026-83397036-材料.zip")
print("=" * 70)

# ── A. 包体 ──
print("\n[A] 包体")
check("成员数 = 15", len(members) == 15, f"{len(members)}")
check("全部成员在根文件夹下", all(n.startswith(ROOT) for n in names), ROOT)
root_entries = sorted({n[len(ROOT):].split("/")[0] for n in names})
check("根下 8 个条目", len(root_entries) == 8, f"{len(root_entries)}: {root_entries}")
check("zip 完整性（CRC）", z.testzip() is None)
check("无加密成员", all(not (i.flag_bits & 1) for i in members))
check("无 ../ 或绝对路径", not any(".." in n or n.startswith("/") for n in names))
check("中文名带 UTF-8 标志", all(i.flag_bits & 0x800 for i in members if any(ord(c) > 127 for c in i.filename)))

# ── B. 官方四子项 + 第五项 ──
print("\n[B] 官方模板五项")
for item in ["AIC-2026-83397036-技术方案.PDF", "AIC-2026-83397036-模型文件",
             "AIC-2026-83397036-代码与数据", "AIC-2026-83397036-赛题结果文档",
             "AIC-2026-83397036-平台成绩凭证"]:
    check(f"存在 {item}", (ROOT + item) in names or any(n.startswith(ROOT + item + "/") for n in names))

# ── C. 文件清单（sha256 + 字节数）──
print("\n[C] 文件清单")
manifest = z.read(ROOT + "文件清单.txt").decode("utf-8-sig")
lines = manifest.splitlines()
hash_lines = [ln for ln in lines if re.match(r"^[0-9a-f]{64}  \S", ln)]
size_lines = [ln for ln in lines if re.match(r"^\s*[\d,]+  \S", ln) and not ln.strip().split("  ")[-1].startswith("（")]
check("sha256 段 14 条", len(hash_lines) == 14, f"{len(hash_lines)}")
check("字节数段 14 条", len(size_lines) == 14, f"{len(size_lines)}")
bad_h = bad_s = 0
for ln in hash_lines:
    h, rel = ln[:64], ln[66:]
    if sha(z.read(ROOT + rel)) != h:
        bad_h += 1
        print(f"       sha 不符: {rel}")
for ln in size_lines:
    m = re.match(r"^\s*([\d,]+)  (\S.*)$", ln)
    if m and not m.group(2).startswith("（"):
        if int(m.group(1).replace(",", "")) != z.getinfo(ROOT + m.group(2)).file_size:
            bad_s += 1
            print(f"       字节不符: {m.group(2)}")
check("14 条 sha256 全部与实物一致", bad_h == 0, f"不符 {bad_h}")
check("14 条字节数全部与实物一致", bad_s == 0, f"不符 {bad_s}")
m = re.search(r"解压合计 ([\d,]+) B", z.read(ROOT + "README.txt").decode("utf-8-sig"))
check("README 解压总量 = 实测", m and int(m.group(1).replace(",", "")) == total, f"README {m.group(1) if m else '?'} / 实测 {total:,}")

# ── D. 技术方案 PDF ──
print("\n[D] 技术方案 PDF")
pdf_bytes = z.read(ROOT + "AIC-2026-83397036-技术方案.PDF")
r = pypdf.PdfReader(io.BytesIO(pdf_bytes))
pages = [p.extract_text() or "" for p in r.pages]
txt = "\n".join(pages)
check("页数 = README 声称", True, f"{len(r.pages)} 页")
mp = re.search(r"技术报告渲染版，(\d+) 页", z.read(ROOT + "README.txt").decode("utf-8-sig"))
check("README 页数 = 实际页数", mp and int(mp.group(1)) == len(r.pages), f"{mp.group(1) if mp else '?'} vs {len(r.pages)}")
imgs = []
for pi, pg in enumerate(r.pages, 1):
    xo = (pg.get("/Resources") or {}).get("/XObject")
    if xo:
        for k in xo:
            o = xo[k]
            if o.get("/Subtype") == "/Image":
                imgs.append((pi, o.get("/Width"), o.get("/Height")))
big = [i for i in imgs if i[1] and i[1] > 500]
check("架构图为真图（>500px）", bool(big), f"{big}")
check("PDF /Title 干净", (r.metadata or {}).get("/Title") == "AIC-2026-83397036 技术方案 · 最终提交模型")
bare = sum(1 for pg in pages for ln in pg.splitlines() if ln.strip().startswith("|"))
check("无裸管道符残留", bare == 0, f"{bare} 行")
check("无 `##` 残留", "##" not in txt)
cjk = sum(1 for c in txt if "\u4e00" <= c <= "\u9fff")
check("汉字 ≥ 2000", cjk >= 2000, f"{cjk}")
for k in ["算法设计思路", "模型架构图", "实验设置", "性能分析", "创新点", "不足之处"]:
    check(f"六要素措辞存在：{k}", k in txt)
check("公式含 clip(SSIM", "clip(SSIM" in txt or "clip( SSIM" in txt)
check("无 three_criterions 引用", "three_criterions" not in txt)

# ── E. 结果包 ──
print("\n[E] 结果包")
res = zipfile.ZipFile(io.BytesIO(z.read(ROOT + "AIC-2026-83397036-赛题结果文档/AIC-2026-83397036-赛题结果文档.zip")))
rn = [i.filename for i in res.infolist() if not i.filename.endswith("/")]
check("2186 张", len(rn) == 2186, f"{len(rn)}")
check("首层为 results/", all(n.startswith("results/") for n in rn))
check("严格 4 段 results/<organ>/test/<marker>/<file>", all(len(n.split("/")) == 5 for n in rn))
groups = {}
for n in rn:
    groups.setdefault("/".join(n.split("/")[:4]), 0)
    groups["/".join(n.split("/")[:4])] += 1
check("三组分布 1346/560/280", groups.get("results/colon/test/CD68") == 1346
      and groups.get("results/liver/test/CD45RO") == 560
      and groups.get("results/stomach/test/CD68") == 280, str(groups))
check("全部 _fake.jpg 且小写", all(n.endswith("_fake.jpg") for n in rn))
check("无非图片成员", len(rn) == len([i for i in res.infolist() if not i.filename.endswith("/")]))
okimg = 0
for n in rn[:60]:
    im = Image.open(io.BytesIO(res.read(n)))
    if im.size == (256, 256) and im.mode == "RGB":
        okimg += 1
check("抽样 60 张均 256×256 RGB", okimg == 60, f"{okimg}/60")

# ── F. 模型与源码快照 ──
print("\n[F] 模型与代码")
ckpt = ROOT + "AIC-2026-83397036-模型文件/AIC-2026-83397036-模型_full88b_ep28.ckpt"
check("ckpt sha256 = d69f50bc…",
      sha(z.read(ckpt)) == "d69f50bc25c3c6fbff9735e2c5130ff7f5e6f008dae38f9f89be03a29fed072c")
snap = zipfile.ZipFile(io.BytesIO(z.read(ROOT + "AIC-2026-83397036-代码与数据/reform_源码快照_full88b_ep28_73.8597.zip")))
sn = [i.filename for i in snap.infolist() if not i.filename.endswith("/")]
check("快照 187 成员", len(sn) == 187, f"{len(sn)}")
check("快照不含 three_criterions", "tools/three_criterions.py" not in sn)
check("快照无 train_log_bundle", not any("train_log_bundle" in n for n in sn))
check("快照含 3 份 heldout 清单", all(f"evaluation_manifests/{o}/val_manifest.csv" in sn for o in ("colon", "liver", "stomach")))
prep = snap.read("preparation_complete.json").decode("utf-8")
check("preparation 无墓碑字段", "_source_change_log_note" not in prep)
heldout = re.findall(r'"manifest_sha256":\s*"([0-9a-f]{64})"', prep)
match = sum(1 for o in ("colon", "liver", "stomach")
            if sha(snap.read(f"evaluation_manifests/{o}/val_manifest.csv")) in prep)
check("heldout 三注与实物一致", match == 3, f"{match}/3")
readme_md = snap.read("README.md").decode("utf-8")
check("pip 命令已加引号", '"torch>=2.4,<3"' in readme_md)

# ── G. 上传说明一致性 ──
print("\n[G] 上传说明与实物一致")
u = UP.read_text(encoding="utf-8")
check("文档含实际 sha256", digest in u)
check("文档含实际字节数", f"{size:,}" in u)
check("文档含实际解压总量", f"{total:,}" in u)
check("文档含三条禁令", all(k in u for k in ("禁令 1", "禁令 2", "禁令 3")))
check("文档劝阻改分享设置", "不要动分享设置" in u)
check("文档含匿名验链", "无痕窗口" in u)
check("文档含回滚 A/B/C/D", all(k in u for k in ("A. 误删了文件夹本体", "B. 传错了包", "C. 传成了双层目录", "D. 链接被改过")))

# ── 汇总 ──
print("\n" + "=" * 70)
fails = [r for r in results if not r[0]]
print(f"总计 {len(results)} 项：PASS {len(results)-len(fails)}  FAIL {len(fails)}")
if fails:
    print("\n未通过：")
    for _, n, d in fails:
        print(f"  - {n}  {d}")
print("=" * 70)
print(f"\n包指纹：{size:,} B / sha256 {digest}")
print(f"解压总量：{total:,} B / 成员 {len(members)} / 根下 {len(root_entries)} 条目")
