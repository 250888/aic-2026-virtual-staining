# -*- coding: utf-8 -*-
"""终版全套复验：结构完整性 + 10 处修复逐项 + 全文扫描。"""
import io
import re
import zipfile
from pathlib import Path

import pypdf

PKG = Path(r"E:\d\UserFolders\Desktop\【上传到网盘】AIC-2026-83397036-材料.zip")
R = "AIC-2026-83397036-不知道hhh-半决赛-季佳越/"

z = zipfile.ZipFile(PKG)
names = [i.filename for i in z.infolist() if not i.filename.endswith("/")]
snap = zipfile.ZipFile(io.BytesIO(z.read(R + "AIC-2026-83397036-代码与数据/reform_源码快照_full88b_ep28_73.8597.zip")))
pages = [(p.extract_text() or "") for p in pypdf.PdfReader(io.BytesIO(z.read(R + "AIC-2026-83397036-技术方案.PDF"))).pages]
pdf = "\n".join(pages)

cmd = z.read(R + "AIC-2026-83397036-代码与数据/训练与推理命令.md").decode("utf-8-sig")
sp = z.read(R + "AIC-2026-83397036-代码与数据/数据划分说明.md").decode("utf-8-sig")
ev = z.read(R + "AIC-2026-83397036-平台成绩凭证/平台成绩凭证.md").decode("utf-8-sig")
rd = z.read(R + "README.txt").decode("utf-8-sig")
rdm = snap.read("README_代码快照.md").decode("utf-8-sig")
mdl = z.read(R + "AIC-2026-83397036-模型文件/模型说明.md").decode("utf-8-sig")
cs = z.read(R + "提交记录.csv").decode("utf-8-sig")

print("=" * 64)
print("A. 结构完整性")
print("=" * 64)
roots = sorted({n[len(R):].split("/")[0] for n in names})
print(f"  外层成员 {len(names)} | 根下条目 {len(roots)}")
print(f"  文件清单 sha 条数: {z.read(R+'文件清单.txt').decode('utf-8-sig').count('  ')}")
import hashlib
lst = z.read(R + "文件清单.txt").decode("utf-8-sig")
shas = [l for l in lst.splitlines() if re.match(r"^[0-9a-f]{64}  \S", l)]
bad = sum(1 for l in shas if hashlib.sha256(z.read(R + l[66:])).hexdigest() != l[:64])
print(f"  清单 {len(shas)} 条 / 不符 {bad}")

print("\n" + "=" * 64)
print("B. PDF 版面与标记")
print("=" * 64)
print(f"  页数 {len(pages)} | 汉字 {sum(1 for c in pdf if 0x4e00 <= ord(c) <= 0x9fff)}")
print(f"  裸露 ** {pdf.count('**')} | 行首裸- {sum(1 for pg in pages for ln in pg.splitlines() if re.match(r'^-\s+\S', ln.strip()))}")
print(f"  含--- {sum(1 for pg in pages if '---' in pg)} | 含## {sum(1 for pg in pages if '##' in pg)}")
uneven = [(i, t.count("（"), t.count("）")) for i, t in enumerate(pages, 1) if t.count("（") != t.count("）")]
print(f"  括号不平衡页: {uneven if uneven else '无'}")
print(f"  页码全覆盖: {all(('第 %d 页 / 共 %d 页' % (i, len(pages))) in pages[i-1] for i in range(1, len(pages)+1))}")
print(f"  双句号: {pdf.count('。。') + pdf.count('）。。')} | 空格标点: {' ，' in pdf or ' ）' in pdf}")

print("\n" + "=" * 64)
print("C. 文档结构完整性（表格/代码块/引用块）")
print("=" * 64)
for nm, txt in [("训练与推理命令", cmd), ("数据划分说明", sp), ("README_代码快照", rdm), ("模型说明", mdl)]:
    lines = txt.splitlines()
    # 表格被切断：连续以 | 开头的行中间出现非 | 行
    broken = 0
    in_tbl = False
    for i, ln in enumerate(lines):
        if ln.startswith("|"):
            in_tbl = True
        elif in_tbl and ln.strip() == "":
            in_tbl = False
        elif in_tbl and not ln.startswith("|"):
            broken += 1
            in_tbl = False
    # 代码块配对
    fences = sum(1 for ln in lines if ln.strip().startswith("```"))
    # 代码块内是否有行内注释（续行符后接 #）
    inline_comment = len(re.findall(r"\\\s+#", txt))
    print(f"  {nm}: 表格断裂 {broken} | 代码围栏 {fences}（{'配对' if fences % 2 == 0 else '不配对!'}）"
          f" | 续行符后注释 {inline_comment}")

print("\n" + "=" * 64)
print("D. 上一轮 10 处修复逐项")
print("=" * 64)
CHECKS = [
    ("① 平台限制块在表格之后", cmd.find("> **平台限制**") > cmd.find("| `logs/train.log`")),
    ("② p10 括号闭合", all(t.count("（") == t.count("）") for t in pages)),
    ("③ 1.96 段归属标注", "不属下文 §8.2" in pdf),
    ("④ 无双句号", "。。" not in pdf and "）。。" not in pdf),
    ("⑤ 估计值句号", "不使用说明文档中的估计值。" in pdf),
    ("⑥a 代码块无行内注释", "# ⚠️ 该目录下的 results/" not in cmd),
    ("⑥b 块后有 rmtree 警告", "递归删除后重建" in cmd),
    ("⑦ 无行内残留 >", "改参数无效果。> " not in cmd),
    ("⑧ README 指代", "。这些壳中，" in rdm),
    ("⑨a 逐图计算后平均", "逐图计算后平均" in sp),
    ("⑨b 半决赛权重式", "0.1×colon + 0.2×liver + 0.7×stomach" in sp),
    ("⑩ 无 0. 编号", "\n0. **包内文件时间戳" not in pdf),
]
ok = 0
for nm, v in CHECKS:
    print(f"  [{'OK' if v else 'FAIL'}] {nm}")
    ok += v
print(f"  → {ok}/{len(CHECKS)}")

print("\n" + "=" * 64)
print("E. 更早的修复是否还在（抽样 10 项）")
print("=" * 64)
OLD = [
    ("R17 灰度辨析", "不得为单通道" in pdf),
    ("R18 限结果提交", "本项限「结果提交」压缩包" in pdf.replace("\n", "")),
    ("时间戳 1980", "1980-01-01" in pdf),
    ("分布差", "分布差" in pdf),
    ("f3std ep85 归属", "f3std ep85" in pdf and "不是 ep28" in pdf.replace("**", "")),
    ("11、12 次备注列", "第 11、12 次" in pdf),
    ("validate_single_target 不可删", "不可删" in rdm),
    ("契约表 5 变量", "AIC_PRIMARY_SOURCE" in rdm),
    ("(organ, ROI) 空格统一", "(organ,ROI)" not in pdf),
    ("赛题全名", "免疫组化" in pdf),
]
ok2 = 0
for nm, v in OLD:
    print(f"  [{'OK' if v else 'FAIL'}] {nm}")
    ok2 += v
print(f"  → {ok2}/{len(OLD)}")

print("\n" + "=" * 64)
print("F. 结果包与快照")
print("=" * 64)
res = zipfile.ZipFile(io.BytesIO(z.read(R + "AIC-2026-83397036-赛题结果文档/AIC-2026-83397036-赛题结果文档.zip")))
rn = res.namelist()
print(f"  结果包成员 {len(rn)} | 全 _fake.jpg: {all(n.endswith('_fake.jpg') for n in rn)}")
print(f"  快照成员 {len(snap.namelist())} | source_files 数:", end=" ")
import json
prep = json.loads(snap.read("preparation_complete.json").decode("utf-8"))
print(len(prep.get("source_files") or {}))
