# -*- coding: utf-8 -*-
"""核：本地待传目录 vs 最新 zip vs 网盘，三者是否一致。"""
import hashlib
import zipfile
from pathlib import Path

import pymupdf

PKG = Path(r"E:\d\UserFolders\Desktop\【上传到网盘】AIC-2026-83397036-材料.zip")
D = Path(r"E:\d\UserFolders\Desktop\AIC\00_当前_半决赛\作品材料\AIC-2026-83397036-不知道hhh-半决赛-季佳越")
R = "AIC-2026-83397036-不知道hhh-半决赛-季佳越/"

# 网盘实测（本轮 __DISK_SHARE_V2_LOCALS__.file_list）
CLOUD = {
    "AIC-2026-83397036-技术方案.PDF": 1816488, "README.txt": 6457,
    "提交记录.csv": 4904, "文件清单.txt": 3259,
    "AIC-2026-83397036-代码与数据/reform_源码快照_full88b_ep28_73.8597.zip": 3745779,
    "AIC-2026-83397036-代码与数据/数据划分说明.md": 6014,
    "AIC-2026-83397036-代码与数据/训练与推理命令.md": 17118,
    "AIC-2026-83397036-平台成绩凭证/排行榜_第26名_73.8597.png": 296909,
    "AIC-2026-83397036-平台成绩凭证/平台成绩_73.8597_参赛信息.png": 208474,
    "AIC-2026-83397036-平台成绩凭证/平台成绩_73.8597_成绩信息.png": 56312,
    "AIC-2026-83397036-平台成绩凭证/平台成绩凭证.md": 4259,
    "AIC-2026-83397036-模型文件/AIC-2026-83397036-模型_full88b_ep28.ckpt": 271146746,
    "AIC-2026-83397036-模型文件/effective_config_full88b_ep28.yaml": 8133,
    "AIC-2026-83397036-模型文件/模型说明.md": 3792,
    "AIC-2026-83397036-赛题结果文档/AIC-2026-83397036-赛题结果文档.zip": 34612145,
}

z = zipfile.ZipFile(PKG)
ZIP = {i.filename[len(R):]: i.file_size for i in z.infolist() if not i.filename.endswith("/")}
ZIP_SHA = {i.filename[len(R):]: hashlib.sha256(z.read(i.filename)).hexdigest()
           for i in z.infolist() if not i.filename.endswith("/")}

DIR = {}
DIR_SHA = {}
for p in D.rglob("*"):
    if p.is_file():
        rel = p.relative_to(D).as_posix()
        b = p.read_bytes()
        DIR[rel] = len(b)
        DIR_SHA[rel] = hashlib.sha256(b).hexdigest()

print("=" * 76)
print("三方比对：磁盘目录  vs  本地 zip  vs  网盘")
print("=" * 76)
print(f"{'文件':<52}{'磁盘':>11}{'zip':>11}{'网盘':>11}")
ok = 0
for k in sorted(set(DIR) | set(ZIP) | set(CLOUD)):
    a, b, c = DIR.get(k), ZIP.get(k), CLOUD.get(k)
    same = (a == b == c)
    ok += same
    flag = "✓" if same else "✗"
    print(f"{k:<52}{str(a):>11}{str(b):>11}{str(c):>11}  {flag}")
print("-" * 76)
print(f"  条目  磁盘 {len(DIR)} / zip {len(ZIP)} / 网盘 {len(CLOUD)}")
print(f"  合计  磁盘 {sum(DIR.values()):,} / zip {sum(ZIP.values()):,} / 网盘 {sum(CLOUD.values()):,}")
print(f"  三方一致 {ok}/{len(ZIP)}")

print("\n" + "=" * 76)
print("磁盘目录里的 PDF（这是网盘上那份的本地母本）")
print("=" * 76)
doc = pymupdf.open(str(D / "AIC-2026-83397036-技术方案.PDF"))
imgs = []
for i, pg in enumerate(doc, 1):
    for im in pg.get_images(full=True):
        info = doc.extract_image(im[0])
        imgs.append((i, info["width"], info["height"]))
txt = "".join(pg.get_text() or "" for pg in doc)
print(f"  页数 {doc.page_count} | 汉字 {sum(1 for c in txt if 0x4e00 <= ord(c) <= 0x9fff)}")
print("  图: " + "  ".join(f"p{a}({b}×{c})" for a, b, c in imgs))
key = ["PSNR 按 50dB 归一化并封顶", "project.output_root", "未被入口链引用",
       "仅作量级参照", "名次1", "本节内部的跨域比较", "第 12 次换 wavelet 臂"]
for k in key:
    print(f"  [{'OK' if k in txt else '--'}] {k}")
print(f"  PDF sha256 = {DIR_SHA['AIC-2026-83397036-技术方案.PDF'][:16]}…")

final = (len(DIR) == len(ZIP) == len(CLOUD)
         and sum(DIR.values()) == sum(ZIP.values()) == sum(CLOUD.values())
         and ok == len(ZIP)
         and all(DIR_SHA[k] == ZIP_SHA[k] for k in ZIP))
print("\n  " + ("结论：三者完全一致 ✅" if final else "结论：存在差异 ❌"))
