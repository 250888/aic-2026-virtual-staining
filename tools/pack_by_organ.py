#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pack_by_organ.py — 按器官只提交「该器官最优单 marker」的确定性打包器
====================================================================

目标形态（R14：每器官 1~4 marker，未提交 marker 不计零分、不参与平均）：

    results/stomach/test/CD68/<stem>_fake.jpg     （仅此一个 marker 子目录）
    results/liver/test/CD45RO/<stem>_fake.jpg     （仅此一个 marker 子目录）
    results/colon/test/CD68/<stem>_fake.jpg       （仅此一个 marker 子目录）

依据（2026-10-31 全量 Val 逐 marker 评测，marker_eval.py 产出，选点已定死）：
    stomach CD68 0.7556 > CD45RO 0.7091 > Vimentin 0.6954 > HLA-DR 0.6853
    liver   CD45RO 0.7652 > Vimentin 0.7397 > HLA-DR 0.7319 > CD68 0.7139
    colon   CD68 0.7333 > HLA-DR 0.6828 > Vimentin 0.6631 > CD45RO 0.6412
    加权（0.1×colon + 0.2×liver + 0.7×stomach）单选 = 0.7553（vs 现行双 marker 0.7293，+0.026）

合规要点：
    * 训练 targets=['CD68','CD45RO']，提交并集仍是 {CD68, CD45RO} ⇒ 训=交（R05/R14 允许）
    * 按器官固定选一个输出头（不是逐图择优，不触 R07）
    * 选点依据 = 本地全量 Val（R13 允许），Test 前定死，未使用平台分
    * 无 TTA（R09）、单张前向（R06）、无输出后处理（R11）、只读 Test 输入 DAPI

模型加载路径 100% 复用已在集群跑通的代码（marker_eval.py / residual_diagnostics.py 同源）：
    vs_cli._load_model_for_evaluation(cfg, ckpt)
      → 内部 _build_model + load_checkpoint(use_ema_as_model=…)（EMA = payload.ema.shadow）
      → 权重来源断言（loaded_weight_source 必须符合 --weights）
    1 通道灰度补丁（勿删）：首个 Conv2d in_channels 会推成 2，实际 forward 要 C=1 灰度
      → arr.mean(axis=-1, keepdims=True)
    call_model(model, x, target, model_kwargs={"organ_id": organ}) 做 head 路由
    pick_pred 从 RestorationOutput/dict/Tensor 取出该 marker 的预测

用法（集群 Linux，PYTHONPATH 指向 reform/src）：

  ① Test 出包（默认 organ→marker 映射即目标形态）：
    <DATA_ROOT>/venv/bin/python pack_by_organ.py \
        --mode test \
        --checkpoint <DATA_ROOT>/runs/exp-f3std-1028/checkpoints/last.ckpt \
        --config    <DATA_ROOT>/runs/exp-f3std-1028/effective_config.yaml \
        --data-root <DATA_ROOT>/dataset/semifinal_20261025 \
        --out-zip   <DATA_ROOT>/runs/cap-organbest/submission_semifinal_<TAG>.zip \
        --work-dir  <DATA_ROOT>/runs/cap-organbest/work \
        --expect-counts colon:1346,liver:560,stomach:280

  ② Val 口径确认（确认映射 = 该 ckpt 各器官最优头；可用 --scan-all-markers 出全表）：
    <DATA_ROOT>/venv/bin/python pack_by_organ.py \
        --mode val \
        --checkpoint <ckpt> --config <recipe.yaml> \
        --data-root "<DATA_ROOT>/dataset/eval_{organ}" \
        --scan-all-markers

打包后本脚本自动做 ZIP 结构校验（三器官各自只有规定 marker / 张数=官方 Test 输入数 /
stem 一一对应 / 抽样 256×256 8-bit RGB / _fake 命名）；本机再用 staging/verify_pkg.py
做独立最后闸门（其 EXPECTED 与本映射完全一致，无需修改）。
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
import sys
import traceback
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# 常量：organ → marker 映射显式声明（唯一配置源，不在逻辑里硬编码）
SEED = 2026
ORGANS = ("stomach", "liver", "colon")
MARKERS = ("CD68", "CD45RO", "HLA-DR", "Vimentin")
DEFAULT_ORGAN_MARKER = {
    "stomach": "CD68",     # Val 0.7556（4 头最优）
    "liver": "CD45RO",     # Val 0.7652（4 头最优）
    "colon": "CD68",       # Val 0.7333（4 头最优）
}
# 官方 Test 输入张数（verify_pkg.py 同源；用于 --expect-counts 缺省校验参考）
OFFICIAL_TEST_COUNTS = {"colon": 1346, "liver": 560, "stomach": 280}
SRC_DEFAULT = "<DATA_ROOT>/reform/src"
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
CANON_MARKERS = {
    "dapi": "DAPI", "hladr": "HLA-DR", "cd45ro": "CD45RO",
    "vimentin": "Vimentin", "cd68": "CD68",
}


# ---------------------------------------------------------------------------
# 通用工具
def log(msg: str) -> None:
    print(f"[organ-pack] {msg}", flush=True)


def fatal(msg: str, code: int = 2) -> None:
    print(f"[FATAL] {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def canon_marker(value: str) -> str:
    key = re.sub(r"[^a-z0-9]", "", str(value).casefold())
    if key not in CANON_MARKERS:
        fatal(f"不认识的 marker: {value!r}，可选: {sorted(set(CANON_MARKERS.values()))}")
    return CANON_MARKERS[key]


def parse_map(items: list[str] | None) -> dict[str, str]:
    """解析 --map organ:marker 列表；缺省用 DEFAULT_ORGAN_MARKER。"""
    if not items:
        return dict(DEFAULT_ORGAN_MARKER)
    out: dict[str, str] = {}
    for item in items:
        if ":" not in item:
            fatal(f"--map 格式应为 organ:marker，收到: {item}")
        organ, marker = item.split(":", 1)
        organ = organ.strip().lower()
        if organ not in ORGANS:
            fatal(f"--map 非法器官: {organ}（只能是 {ORGANS}）")
        out[organ] = canon_marker(marker)
    missing = [o for o in ORGANS if o not in out]
    if missing:
        fatal(f"--map 必须覆盖三器官，缺: {missing}（也可不传 --map 用默认映射）")
    return {o: out[o] for o in ORGANS}


def parse_counts(items: str | None) -> dict[str, int]:
    """解析 --expect-counts colon:1346,liver:560,stomach:280。"""
    if not items:
        return {}
    out: dict[str, int] = {}
    for item in items.split(","):
        item = item.strip()
        if not item:
            continue
        organ, _, n = item.partition(":")
        organ = organ.strip().lower()
        if organ not in ORGANS or not n.isdigit():
            fatal(f"--expect-counts 格式应为 organ:N（逗号分隔），收到片段: {item}")
        out[organ] = int(n)
    return out


# ---------------------------------------------------------------------------
# 图像 I/O（与 marker_eval.py 相同）
def read_hwc(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        if image.mode in {"1", "L", "I;16", "I", "F"}:
            converted = image.convert("L")
        else:
            converted = image.convert("RGB")
        array = np.asarray(converted, dtype=np.uint8).copy()
    if array.ndim == 2:
        array = array[..., None]
    return array


def to_chw(array_hwc: np.ndarray, channels: int):
    """HWC uint8 → [C,H,W] float32 张量，按模型输入通道数适配。"""
    import torch

    arr = array_hwc.astype(np.float32) / 255.0
    if channels == 2:
        # ★集群实测补丁（勿删）：首个 Conv2d in_channels 推成 2，但 forward 实际
        #   要求 C=1 灰度 ⇒ 压成单通道喂入（与已跑通的 marker_eval/freqgain 一致）。
        if arr.shape[-1] > 1:
            arr = arr.mean(axis=-1, keepdims=True)
        return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
    if arr.shape[-1] == 1 and channels == 3:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] == 3 and channels == 1:
        arr = arr.mean(axis=-1, keepdims=True)
    elif arr.shape[-1] != channels:
        fatal(f"无法把 {array_hwc.shape[-1]} 通道图像适配到 {channels} 通道")
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def expected_input_channels(model) -> int:
    import torch.nn as nn

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            return int(module.in_channels)
    return 3


def save_fake_jpg(gray01: np.ndarray, dest: Path, quality: int = 100) -> None:
    """[0,1] 灰度 → 8-bit RGB JPEG（q=100、subsampling=0，与官方写出器一致；
    平台拒收 mode=L，灰度复制到三通道，不改像素内容）。"""
    from PIL import Image

    arr = np.clip(np.rint(gray01.astype(np.float64) * 255.0), 0, 255).astype(np.uint8)
    image = Image.fromarray(arr, mode="L").convert("RGB")
    image.save(dest, format="JPEG", quality=int(quality), subsampling=0, optimize=False)


# ---------------------------------------------------------------------------
# 模型加载（复用已验证路径：vs_cli._load_model_for_evaluation + EMA + 断言）
def load_config(path: str | None, payload_embedded=None) -> dict:
    if path:
        try:
            from virtual_staining.config import load_config as _load

            cfg = _load(path)
            log(f"配置经项目 load_config 加载（合并 default.yaml）: {path}")
            return cfg
        except Exception as exc:
            fatal(f"加载配置失败 {path}: {type(exc).__name__}: {exc}")
    if isinstance(payload_embedded, dict):
        log("配置回退到 ckpt 内嵌 payload['config']")
        return copy.deepcopy(payload_embedded)
    fatal("既没给 --config，ckpt 里也没有 config 字段")


def torch_load_payload(path: str):
    import torch

    p = Path(path)
    if not p.is_file():
        fatal(f"--checkpoint 不存在: {p}")
    try:
        try:
            return torch.load(p, map_location="cpu", weights_only=False)
        except TypeError:
            return torch.load(p, map_location="cpu")
    except Exception as exc:
        fatal(f"torch.load 失败 {p}: {type(exc).__name__}: {exc}")


def load_model(cfg: dict, checkpoint: str, weights: str):
    """cfg + ckpt → (model, payload)。EMA 走 _load_model_for_evaluation 内部
    load_checkpoint(use_ema_as_model=True)（即 payload.ema.shadow 进模型）；
    加载后断言权重来源，杜绝"以为是 EMA 其实是 raw"。"""
    import torch
    import torch.nn as nn
    from virtual_staining import cli as vs_cli

    cfg = copy.deepcopy(cfg)
    cfg.setdefault("inference", {})["weight_source"] = weights  # auto|ema|raw → 显式
    try:
        model, payload = vs_cli._load_model_for_evaluation(cfg, checkpoint)
    except Exception as exc:
        fatal(
            f"vs_cli._load_model_for_evaluation 失败: {type(exc).__name__}: {exc}\n"
            "→ 检查 --config 是否为该 run 的 recipe/effective_config；"
            "或省略 --config 用 ckpt 内嵌 config。"
        )
    if not isinstance(model, nn.Module):
        fatal(f"加载结果不是 nn.Module: {type(model)}")
    source = str(payload.get("loaded_weight_source", "?")).casefold()
    if weights in {"ema", "raw"} and source != weights:
        fatal(f"权重来源断言失败：请求 {weights}，实际 {source}（拒绝打包）")
    ema = payload.get("ema")
    has_shadow = isinstance(ema, dict) and "shadow" in ema
    log(
        f"模型加载完成：weight_source={source}  ema.shadow 存在={has_shadow}  "
        f"ckpt targets={payload.get('targets')}"
    )
    return model, payload


# ---------------------------------------------------------------------------
# 前向（call_model 路由 + pick_pred，与 marker_eval.py 相同）
def _is_oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower()


def forward_raw(model, x, marker: str, organ: str):
    from virtual_staining.engine.common import call_model

    kwargs = {"organ_id": organ} if organ else {}
    try:
        return call_model(model, x, marker, model_kwargs=kwargs)
    except Exception as exc:
        if _is_oom(exc):
            raise
        fatal(f"call_model 失败（{marker}, organ={organ}）: {type(exc).__name__}: {exc}")


def _match_pred_key(keys, marker: str) -> str | None:
    norm = re.sub(r"[^a-z0-9]", "", marker.casefold())
    normalized = {re.sub(r"[^a-z0-9]", "", str(k).casefold()): k for k in keys}
    if norm in normalized:
        return normalized[norm]
    for key in keys:
        if norm and norm in re.sub(r"[^a-z0-9]", "", str(key).casefold()):
            return key
    return None


def pick_pred(out, marker: str):
    """从 Tensor / dict / RestorationOutput 取出该 marker 的 4D 预测 [0,1]。"""
    import torch

    if isinstance(out, torch.Tensor):
        pred = out
    else:
        preds = getattr(out, "predictions", None)
        if not isinstance(preds, dict) and isinstance(out, dict):
            nested = out.get("predictions")
            preds = nested if isinstance(nested, dict) else out
        if isinstance(preds, dict):
            tensors = {str(k): v for k, v in preds.items() if isinstance(v, torch.Tensor)}
            if not tensors:
                fatal(f"模型输出里没有张量预测，可用键: {list(preds)[:8]}")
            key = _match_pred_key(tensors.keys(), marker)
            if key is None:
                if len(tensors) == 1:
                    key = next(iter(tensors))
                else:
                    fatal(f"输出键 {list(tensors)[:8]} 找不到 marker {marker!r}，无法选预测")
            pred = tensors[key]
        else:
            single = getattr(out, "prediction", None)
            if isinstance(single, torch.Tensor):
                pred = single
            else:
                fatal(f"无法从模型输出 {type(out).__name__} 提取预测")
    if pred.ndim == 3:
        pred = pred.unsqueeze(0)
    if pred.ndim != 4:
        fatal(f"预测张量形状异常: {tuple(pred.shape)}（期望 4D [B,C,H,W]）")
    return pred.float().clamp(0.0, 1.0)


def predict_gray(model, x, marker: str, organ: str) -> np.ndarray:
    """单张前向 → 灰度 [H,W] ∈ [0,1]（多通道预测取均值，与 marker_eval 同口径）。"""
    import torch

    with torch.no_grad():
        pred = pick_pred(forward_raw(model, x, marker, organ), marker)
    return pred[0].detach().cpu().numpy().astype(np.float32).mean(axis=0)


# ---------------------------------------------------------------------------
# 数据发现：Test/Val 的 DAPI 输入目录
def _images_in(directory: Path) -> list[Path]:
    try:
        return sorted(
            (p for p in directory.iterdir() if p.is_file() and p.suffix.casefold() in IMG_EXT),
            key=lambda p: p.name.casefold(),
        )
    except OSError:
        return []


def _norm_stem(path: Path) -> str:
    stem = path.stem
    while stem.casefold().endswith("_fake"):
        stem = stem[: -len("_fake")]
    return stem


def find_dapi_dir(organ_root: Path, split: str) -> Path:
    """找 <organ_root>/<split>/DAPI；找不到则在 <organ_root>/<split> 下搜名为 DAPI 的目录。"""
    primary = organ_root / split / "DAPI"
    if primary.is_dir() and _images_in(primary):
        return primary
    search = organ_root / split
    if search.is_dir():
        for path in sorted(search.rglob("*")):
            if path.is_dir() and path.name.casefold() == "dapi" and _images_in(path):
                return path
    fatal(
        f"找不到 {organ_root} 的 {split} 输入 DAPI 目录（试过 {primary} 与 rglob）。"
        f"实际内容: {[p.name for p in sorted(search.iterdir())][:12] if search.is_dir() else 'split 目录不存在'}"
    )


def find_val_target_dir(organ_root: Path, marker: str) -> Path:
    primary = organ_root / "val" / marker
    if primary.is_dir() and _images_in(primary):
        return primary
    fatal(f"找不到 Val GT 目录: {primary}")


# ---------------------------------------------------------------------------
# 指标（marker_eval.py 同口径：灰度 skimage SSIM data_range=1.0）
_WARNED = False


def _box_mean(a: np.ndarray, k: int) -> np.ndarray:
    pad = k // 2
    padded = np.pad(a, pad, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (k, k))
    return windows.mean(axis=(-1, -2))


def _box_ssim(y: np.ndarray, yhat: np.ndarray, k: int = 7) -> float:
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_y, mu_h = _box_mean(y, k), _box_mean(yhat, k)
    var_y = np.maximum(_box_mean(y * y, k) - mu_y ** 2, 0.0)
    var_h = np.maximum(_box_mean(yhat * yhat, k) - mu_h ** 2, 0.0)
    cov = _box_mean(y * yhat, k) - mu_y * mu_h
    ssim = ((2 * mu_y * mu_h + c1) * (2 * cov + c2)) / ((mu_y ** 2 + mu_h ** 2 + c1) * (var_y + var_h + c2))
    return float(np.mean(ssim))


def gray_ssim(y: np.ndarray, yhat: np.ndarray) -> float:
    global _WARNED
    try:
        from skimage.metrics import structural_similarity

        return float(structural_similarity(y, yhat, data_range=1.0))
    except Exception as exc:
        if not _WARNED:
            log(f"skimage SSIM 不可用（{exc}），改用纯 numpy 7×7 盒滤波 SSIM")
            _WARNED = True
        return _box_ssim(y, yhat)


def gray_psnr(y: np.ndarray, yhat: np.ndarray) -> float:
    mse = float(np.mean((y.astype(np.float64) - yhat.astype(np.float64)) ** 2))
    return float(10.0 * np.log10(1.0 / max(mse, 1e-12)))


def official_score(ssim: float, psnr: float) -> float:
    return 0.7 * ssim + 0.3 * min(max(psnr / 50.0, 0.0), 1.0)


# ---------------------------------------------------------------------------
# Test 模式：三器官推理 → results/<organ>/test/<MARKER>/ → ZIP → 校验
def run_test_inference(model, cfg: dict, organ_marker: dict[str, str],
                       data_root: Path, results_dir: Path,
                       quality: int) -> dict[str, dict]:
    """每器官只对映射 marker 推理；results 目录里不会出现任何其它 marker 子目录。"""
    import torch

    inch = expected_input_channels(model)
    log(f"模型输入通道(首个 Conv2d)={inch}（=2 时自动走 1 通道灰度补丁）")
    cfg_organ = str((cfg.get("data", {}) or {}).get("organ", "") or "")
    counts: dict[str, dict] = {}
    device = next(model.parameters()).device
    for organ, marker in organ_marker.items():
        dapi_dir = find_dapi_dir(data_root / organ, "test")
        inputs = _images_in(dapi_dir)
        if not inputs:
            fatal(f"{dapi_dir} 里没有图像")
        organ_id = cfg_organ if cfg_organ and cfg_organ.casefold() not in {"auto", ""} else organ
        dest_dir = results_dir / organ / "test" / marker
        dest_dir.mkdir(parents=True, exist_ok=True)
        log(f"== {organ}: {len(inputs)} 张 DAPI → {marker}（organ_id={organ_id}）")
        for index, src in enumerate(inputs, start=1):
            x = to_chw(read_hwc(src), inch).unsqueeze(0).to(device)
            gray = predict_gray(model, x, marker, organ_id)
            if gray.shape != (256, 256):
                fatal(f"{organ}/{src.name}: 预测尺寸 {gray.shape} != (256,256)")
            save_fake_jpg(gray, dest_dir / f"{_norm_stem(src)}_fake.jpg", quality)
            if index % 50 == 0 or index == len(inputs):
                log(f"   {organ} {index}/{len(inputs)}（{src.stem}）")
        counts[organ] = {
            "marker": marker,
            "n_inputs": len(inputs),
            "n_written": len(_images_in(dest_dir)),
            "input_stems": sorted(_norm_stem(p) for p in inputs),
        }
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return counts


def build_zip(results_dir: Path, out_zip: Path) -> dict:
    """确定性 ZIP：成员排序 + 时间戳固定 1980-01-01（整包 sha 可复现）。"""
    if out_zip.exists():
        out_zip.unlink()
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    members = 0
    fixed_dt = (1980, 1, 1, 0, 0, 0)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(results_dir.rglob("*")):
            if path.is_file():
                rel = path.relative_to(results_dir)
                info = zipfile.ZipInfo(str(Path("results") / rel), date_time=fixed_dt)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                archive.writestr(info, path.read_bytes())
                members += 1
    digest = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    return {"zip": str(out_zip), "bytes": out_zip.stat().st_size,
            "members": members, "sha256": digest}


def validate_zip(zip_path: Path, organ_marker: dict[str, str],
                 expect_counts: dict[str, int], counts: dict[str, dict],
                 n_samples: int = 12) -> dict:
    """打包后 ZIP 硬校验（本脚本内置的第一道闸；本机 verify_pkg.py 是独立第二道）：
      ① 第一层仅 results
      ② 每器官目录**只有**映射规定的 marker 子目录（无多余 marker）
      ③ 张数 = 官方 Test 输入数（--expect-counts）且与实际输入扫描一致
      ④ 文件 stem 与 Test 输入 stem 一一对应
      ⑤ 抽样：256×256、8-bit RGB、_fake.jpg 命名
    """
    from PIL import Image

    errors: list[str] = []
    report: dict = {"zip": str(zip_path), "per_dir": {}}
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        bad_member = z.testzip()
        if bad_member:
            errors.append(f"zip 损坏成员: {bad_member}")
        tops = sorted({n.split("/")[0] for n in names})
        if tops != ["results"]:
            errors.append(f"第一层必须只有 results，实际 {tops}")
        imgs = [n for n in names if n.lower().endswith((".png", ".jpg", ".jpeg"))]
        non_img = [n for n in names if not n.lower().endswith((".png", ".jpg", ".jpeg"))]
        if non_img:
            errors.append(f"非图片成员应为空: {non_img[:5]}")

        # ② 精确目录集合：每器官恰好一个规定 marker 目录
        want_dirs = {f"results/{o}/test/{m}" for o, m in organ_marker.items()}
        got_dirs = {"/".join(n.split("/")[:4]) for n in imgs}
        for extra in sorted(got_dirs - want_dirs):
            errors.append(f"多余 marker 目录（禁止出现）: {extra}")
        for missing in sorted(want_dirs - got_dirs):
            errors.append(f"缺少 marker 目录: {missing}")

        # ③ ④ 张数与 stem 一一对应
        for organ, marker in organ_marker.items():
            d = f"results/{organ}/test/{marker}"
            stems = sorted(
                _norm_stem(Path(n)) for n in imgs
                if n.startswith(d + "/") and n.rsplit("/", 1)[-1].lower().endswith(".jpg")
            )
            input_stems = counts.get(organ, {}).get("input_stems", [])
            n = len(stems)
            want_n = expect_counts.get(organ)
            entry = {"marker": marker, "count": n, "expect": want_n}
            if want_n is not None and n != want_n:
                errors.append(f"{d}: 张数 {n} != 官方 Test 输入 {want_n}")
            if input_stems and stems != input_stems:
                missing = sorted(set(input_stems) - set(stems))
                extra = sorted(set(stems) - set(input_stems))
                errors.append(
                    f"{d}: stem 与 Test 输入不一一对应（缺 {len(missing)} 例 {missing[:3]}；"
                    f"多 {len(extra)} 例 {extra[:3]}）"
                )
            report["per_dir"][d] = entry

        # ⑤ 抽样像素/命名
        random.seed(SEED)
        sample = random.sample(imgs, min(n_samples, len(imgs)))
        badpix = []
        for n in sample:
            with z.open(n) as fh:
                im = Image.open(BytesIO(fh.read()))
                name_ok = n.lower().endswith("_fake.jpg")
                if im.size != (256, 256) or im.mode != "RGB" or not name_ok:
                    badpix.append((n, im.size, im.mode, name_ok))
        if badpix:
            errors.append(f"抽样像素/命名不合格: {badpix[:3]}")
        report["sampled"] = len(sample)
        report["members"] = len(names)
        report["images"] = len(imgs)

    report["errors"] = errors[:50]
    report["ok"] = not errors
    return report


# ---------------------------------------------------------------------------
# Val 模式：确认映射 = 该 ckpt 各器官最优头
def run_val_confirmation(model, organ_marker: dict[str, str], data_root_tpl: str,
                         scan_all: bool, strict_best: bool) -> int:
    import torch

    device = next(model.parameters()).device
    inch = expected_input_channels(model)
    rows: list[dict] = []
    best_ok = True
    for organ, mapped in organ_marker.items():
        organ_root = Path(data_root_tpl.replace("{organ}", organ))
        if not organ_root.is_dir():
            fatal(f"Val 数据根不存在: {organ_root}（--data-root 需含 {{organ}} 占位符）")
        dapi_dir = find_dapi_dir(organ_root, "val")
        inputs = _images_in(dapi_dir)
        markers = list(MARKERS) if scan_all else [mapped]
        log(f"== val {organ}: {len(inputs)} 张，评 {markers}")
        scores: dict[str, dict] = {}
        for marker in markers:
            gt_dir = find_val_target_dir(organ_root, marker)
            gt_map = {_norm_stem(p): p for p in _images_in(gt_dir)}
            ssims, psnrs, sc = [], [], []
            for src in inputs:
                stem = _norm_stem(src)
                if stem not in gt_map:
                    fatal(f"{organ}/{marker}: Val GT 缺 {stem}.jpg（配对失败）")
                x = to_chw(read_hwc(src), inch).unsqueeze(0).to(device)
                yhat = predict_gray(model, x, marker, organ)
                y = read_hwc(gt_map[stem]).astype(np.float32).mean(axis=-1) / 255.0
                if yhat.shape != y.shape:
                    fatal(f"{organ}/{marker}/{stem}: 预测 {yhat.shape} != GT {y.shape}")
                s, p = gray_ssim(y, yhat), gray_psnr(y, yhat)
                ssims.append(s); psnrs.append(p); sc.append(official_score(s, p))
            scores[marker] = {
                "n": len(sc), "official_score": float(np.mean(sc)),
                "ssim": float(np.mean(ssims)), "psnr_db": float(np.mean(psnrs)),
            }
            log(f"   {organ}/{marker}: score={scores[marker]['official_score']:.6f} "
                f"(SSIM {scores[marker]['ssim']:.5f}, PSNR {scores[marker]['psnr_db']:.3f} dB)")
        argmax = max(scores, key=lambda m: scores[m]["official_score"])
        if argmax != mapped:
            best_ok = False
            log(f"⚠ {organ}: 映射={mapped} 但本 ckpt 实测最优={argmax}"
                f"（{scores[argmax]['official_score']:.6f} > {scores[mapped]['official_score']:.6f}）")
        rows.append({"organ": organ, "mapped": mapped, "argmax": argmax, "scores": scores})
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    per = {r["organ"]: r["scores"][r["mapped"]]["official_score"] for r in rows}
    weighted = 0.1 * per["colon"] + 0.2 * per["liver"] + 0.7 * per["stomach"]
    log("══════ Val 确认（映射 marker 口径） ══════")
    for r in rows:
        log(f"  {r['organ']:<8} 映射={r['mapped']:<8} 实测最优={r['argmax']:<8} "
            f"score={per[r['organ']]:.6f}")
    log(f"  本地加权（0.1colon+0.2liver+0.7stomach）= {weighted:.6f}")
    if strict_best and not best_ok:
        fatal("--strict-best：存在器官映射 marker 非该 ckpt 实测最优，拒绝继续")
    return 0


# ---------------------------------------------------------------------------
# CLI
def main(argv=None) -> int:
    import os

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    ap = argparse.ArgumentParser(
        description="按器官只提交最优单 marker 的确定性打包器（含 ZIP 硬校验）")
    ap.add_argument("--mode", choices=["test", "val"], default="test",
                    help="test=推理 Test 并出提交 ZIP；val=在 Val 上确认映射（不出包）")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default="", help="recipe/effective_config yaml；省略则用 ckpt 内嵌 config")
    ap.add_argument("--data-root", required=True,
                    help="test 模式：三器官数据根（<root>/<organ>/test/DAPI）；"
                         "val 模式：含 {organ} 占位符的模板，如 <DATA_ROOT>/dataset/eval_{organ}")
    ap.add_argument("--out-zip", default="", help="test 模式输出 ZIP 路径")
    ap.add_argument("--work-dir", required=True, help="工作目录（results/ 落这里）")
    ap.add_argument("--map", nargs="*", default=None, metavar="ORGAN:MARKER",
                    help=f"覆盖 organ→marker 映射；缺省 {DEFAULT_ORGAN_MARKER}")
    ap.add_argument("--expect-counts", default="",
                    help="官方 Test 张数硬校验，如 colon:1346,liver:560,stomach:280")
    ap.add_argument("--weights", default="ema", choices=["ema", "auto", "raw"],
                    help="默认 ema（=payload.ema.shadow 进模型）")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--src", default=SRC_DEFAULT, help="reform/src 源码根（sys.path 插入）")
    ap.add_argument("--jpeg-quality", type=int, default=100)
    ap.add_argument("--scan-all-markers", action="store_true",
                    help="val 模式：每器官评全部 4 个 marker 出全表")
    ap.add_argument("--strict-best", action="store_true",
                    help="val 模式：映射 marker 非实测最优则退出码 2")
    ap.add_argument("--skip-validate", action="store_true", help="跳过内置 ZIP 校验（不推荐）")
    args = ap.parse_args(argv)

    set_seed(args.seed)
    if args.src:
        sys.path.insert(0, args.src)

    organ_marker = parse_map(args.map)
    expect_counts = parse_counts(args.expect_counts)
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    log(f"organ→marker 映射: {organ_marker}")

    payload0 = torch_load_payload(args.checkpoint)
    cfg = load_config(args.config or None,
                      payload0.get("config") if isinstance(payload0, dict) else None)
    model, payload = load_model(cfg, args.checkpoint, args.weights)
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    log(f"device={device}  weight_source={payload.get('loaded_weight_source')}")

    if args.mode == "val":
        return run_val_confirmation(model, organ_marker, args.data_root,
                                    args.scan_all_markers, args.strict_best)

    # ---- test 模式 ----
    if not args.out_zip:
        fatal("test 模式必须给 --out-zip")
    results_dir = work / "results"
    if results_dir.exists():
        import shutil

        shutil.rmtree(results_dir)
    counts = run_test_inference(model, cfg, organ_marker, Path(args.data_root),
                                results_dir, args.jpeg_quality)

    info = build_zip(results_dir, Path(args.out_zip))
    log("✓ " + json.dumps(info, ensure_ascii=False))

    if args.skip_validate:
        log("⚠ 已跳过内置 ZIP 校验（--skip-validate）")
    else:
        report = validate_zip(Path(args.out_zip), organ_marker, expect_counts, counts)
        (Path(args.out_zip).with_suffix(".zip.validate.json")).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if not report["ok"]:
            for e in report["errors"]:
                log(f"  ✗ {e}")
            log("ZIP 校验 FAIL，包不可提交")
            return 1
        log("✓ ZIP 校验 PASS：三器官各仅 1 个规定 marker、张数=官方 Test 输入、stem 一一对应")

    summary = {
        "organ_marker": organ_marker,
        "counts": {o: {k: v for k, v in c.items() if k != "input_stems"}
                   for o, c in counts.items()},
        "zip": info,
        "weights": payload.get("loaded_weight_source"),
        "seed": args.seed,
        "checkpoint": str(args.checkpoint),
        "config": args.config or "<ckpt embedded>",
    }
    Path(args.out_zip).with_suffix(".zip.manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"清单已写: {Path(args.out_zip).with_suffix('.zip.manifest.json')}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
