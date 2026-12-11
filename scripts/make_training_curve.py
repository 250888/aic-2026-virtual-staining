# -*- coding: utf-8 -*-
"""训练后段曲线 v4：修底部注释被裁、峰值标签越框。"""
import io
import re
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PKG = Path(r"E:\d\UserFolders\Desktop\【上传到网盘】AIC-2026-83397036-材料.zip")
OUT = Path(r"E:\d\UserFolders\Desktop\AIC\00_当前_半决赛\curve_diagram.png")
R = "AIC-2026-83397036-不知道hhh-半决赛-季佳越/"

FONT_CANDS = [r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc",
              r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc"]


def load_font(size):
    for c in FONT_CANDS:
        try:
            return ImageFont.truetype(c, size)
        except Exception:
            continue
    return ImageFont.load_default()


F_TITLE, F_AXIS, F_TICK, F_NOTE = load_font(34), load_font(22), load_font(19), load_font(20)

z = zipfile.ZipFile(PKG)
snap = zipfile.ZipFile(io.BytesIO(
    z.read(R + "AIC-2026-83397036-代码与数据/reform_源码快照_full88b_ep28_73.8597.zip")))
log = snap.read("logs/train.log").decode("utf-8", "replace")

rows = []
for ln in log.splitlines():
    m = re.search(r"Epoch (\d+)/88 complete \| loss=([0-9.]+) \| [^|]+ \| val_ssim=([0-9.]+) "
                  r"\| val_psnr=([0-9.]+) \| official_score=([0-9.]+)", ln)
    if m:
        rows.append(tuple(float(x) for x in m.groups()))

E0, E1 = 18, 36
sel = [r for r in rows if E0 <= r[0] <= E1]
print("  parsed %d / selected %d" % (len(rows), len(sel)))

W, H = 2200, 1000
img = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(img)
d.text((W // 2 - 470, 24),
       "图 2  训练后段（epoch %d–%d，数据直接取自 logs/train.log）" % (E0, E1),
       font=F_TITLE, fill=(30, 30, 40))

PANELS = [
    ("val SSIM（训练期就地验证，stomach 280 张）", 2, 0.8240, 0.8280),
    ("official score = 0.7×SSIM + 0.3×clip(PSNR/50)", 4, 0.7540, 0.7580),
]

for pi, (title, col, lo, hi) in enumerate(PANELS):
    x0 = 150 + pi * 1060
    y0, pw, ph = 150, 880, 520
    d.rectangle([x0, y0, x0 + pw, y0 + ph], outline=(150, 155, 170), width=2)
    d.text((x0, y0 - 42), title, font=F_AXIS, fill=(40, 40, 60))

    for k in range(5):
        gy = y0 + ph - ph * k / 4
        d.line([x0, gy, x0 + pw, gy], fill=(232, 234, 240), width=1)
        d.text((x0 - 98, gy - 13), "%.4f" % (lo + (hi - lo) * k / 4), font=F_TICK, fill=(90, 95, 110))

    for e in range(E0, E1 + 1, 2):
        gx = x0 + pw * (e - E0) / (E1 - E0)
        d.line([gx, y0 + ph, gx, y0 + ph + 6], fill=(150, 155, 170), width=1)
        d.text((gx - 12, y0 + ph + 12), str(e), font=F_TICK, fill=(90, 95, 110))
    d.text((x0 + pw // 2 - 22, y0 + ph + 44), "epoch", font=F_TICK, fill=(90, 95, 110))

    pts = [(x0 + pw * (r[0] - E0) / (E1 - E0),
            y0 + ph - ph * (min(max(r[col], lo), hi) - lo) / (hi - lo)) for r in sel]
    d.line(pts, fill=(70, 110, 200), width=4, joint="curve")
    for gx, gy in pts:
        d.ellipse([gx - 4, gy - 4, gx + 4, gy + 4], fill=(70, 110, 200))

    peak = max(sel, key=lambda r: r[col])
    px = x0 + pw * (peak[0] - E0) / (E1 - E0)
    py = y0 + ph - ph * (peak[col] - lo) / (hi - lo)
    d.line([px, py, px, y0 + ph], fill=(210, 90, 80), width=2)
    d.ellipse([px - 9, py - 9, px + 9, py + 9], outline=(210, 90, 80), width=3)
    lab = "峰值 epoch %d = %.4f" % (peak[0], peak[col])
    tw = d.textlength(lab, font=F_NOTE)
    if px + 16 + tw <= x0 + pw - 6:
        lx = px + 16
    else:
        lx = px - 16 - tw
    ly = py - 40 if py - 40 > y0 + 8 else py + 16
    d.text((lx, ly), lab, font=F_NOTE, fill=(190, 70, 60))

d.text((150, H - 96),
       "读法：epoch 29 即提交的 ckpt（ckpt 内部 epoch 字段为 28，0 基）；epoch 30–36 两项指标均未超过该峰值。",
       font=F_NOTE, fill=(90, 95, 110))
d.text((150, H - 66),
       "epoch 1–17 已快速收敛（1: 0.511 / 4: 0.810 / 12: 0.822），纵轴聚焦后段故未入图。",
       font=F_NOTE, fill=(90, 95, 110))
d.text((150, H - 36),
       "注：本曲线为训练期就地验证（stomach 280 张 / CD68 / organ=unknown），与 §8.2 三器官 heldout、§8.4 三域口径不同，不可混读。",
       font=F_NOTE, fill=(120, 125, 140))

img.save(OUT, "PNG")
print("  OK %s  %s  %s B" % (OUT, img.size, format(OUT.stat().st_size, ",")))
