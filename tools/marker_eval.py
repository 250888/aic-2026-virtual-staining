#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
marker_eval.py — f3std(4头) 模型在 Val 上逐 marker 真实得分评测
==============================================================

背景：此前用「常数基线 SSIM」判断哪个 marker 容易拿分是错的——
模型看 DAPI 输入时能预测得很好（实证：liver CD45RO 常数基线 0.7712，
平台实测 78.3）。本脚本用真模型在真 Val 上算每个 marker 的可达分数，
同时输出同批「常数基线」作对照：
  模型真实分 − 常数基线分 = 模型可预测性（DAPI 条件化带来的增益）

模型加载路径 100% 复用已在集群跑通的 residual_diagnostics.py 逻辑：
  - 配置来自 ckpt 内嵌 payload["config"]（data.targets = 4 marker）
  - 权重 pick_state 自动优先 payload.ema.shadow，键重合度日志可见
  - ★ 模型实际要 1 通道灰度输入（首个 Conv2d in_channels 会推成 2，
    必须压成单通道灰度喂入——to_chw 的 channels==2 分支，勿删）
  - call_model 做 target 路由（task_name=marker，organ_id 自动过滤）
  - 输出 RestorationOutput → pick_pred 取 predictions[marker]

部署环境（集群 Linux）：
  Python: <DATA_ROOT>/venv/bin/python
  源码:   <DATA_ROOT>/reform/src（--src 可改）

用法：
  # 单 marker
  <DATA_ROOT>/venv/bin/python marker_eval.py \
      --checkpoint <DATA_ROOT>/runs/exp-f3std-1028/checkpoints/last.ckpt \
      --data-root  <DATA_ROOT>/dataset/eval_stomach \
      --marker CD68 \
      --out <DATA_ROOT>/diag/marker_eval/stomach_CD68 \
      --nsamples 80

  # 一个器官一次跑完 4 个 marker（模型只加载一次，推荐）
  ... marker_eval.py --checkpoint ... --data-root .../eval_stomach \
      --marker CD68,CD45RO,HLA-DR,Vimentin \
      --out <DATA_ROOT>/diag/marker_eval/stomach --nsamples 80

抽样：默认每 marker 取 80 张（seed=2026 确定性抽样；同一器官下各
marker 文件名相同 ⇒ 抽到的 stem 相同，横向可比）。

产出（全部落盘到 --out）：
  summary_<marker>.csv   逐图: stem,ssim,psnr,score,pred_mean,target_mean,
                         residual_mean,const_ssim,const_psnr,const_score
  summary_<marker>.json  该 marker 汇总（均分/SSIM/PSNR/常数基线/delta/bias）
  table.csv / table.txt  多 marker 时的汇总表
  stdout                 每 marker 中文汇总 + 最终表格

常数基线定义：取同批 Val 目标的全局均值 c，对每张图用常数图 c 预测，
算同样的 SSIM/PSNR/官方分再平均——与旧「常数基线」分析同口径。

退出码：
  0 = 正常完成
  2 = 模型/checkpoint/数据加载失败（打印明确错误，绝不静默产出错误结果）
  1 = 其它未预期异常（带 traceback）
"""
from __future__ import annotations

import argparse
import copy
import csv
import inspect
import json
import math
import random
import re
import sys
import traceback
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# 常量
SEED = 2026
SRC_DEFAULT = "<DATA_ROOT>/reform/src"
OUT_DEFAULT_ROOT = "<DATA_ROOT>/diag/marker_eval"
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
CANON_MARKERS = {
    "dapi": "DAPI",
    "hladr": "HLA-DR",
    "cd45ro": "CD45RO",
    "vimentin": "Vimentin",
    "cd68": "CD68",
}
_WARNED_SSIM_FALLBACK = False


# ---------------------------------------------------------------------------
# 通用小工具（与 residual_diagnostics.py 相同）
def log(msg: str) -> None:
    print(f"[marker-eval] {msg}", flush=True)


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
    except Exception:
        pass


def pick_device(name: str):
    import torch

    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            fatal("--device cuda 但 torch.cuda.is_available() 为 False")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _is_oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower()


def write_csv(path: Path, header, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# marker 目录名规范化 / 配对（与 residual_diagnostics.py 相同）
def _norm_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def canon_marker(value: str) -> str:
    key = _norm_key(Path(str(value)).name)
    if key not in CANON_MARKERS:
        fatal(f"不认识的 marker: {value!r}，可选: {sorted(set(CANON_MARKERS.values()))}")
    return CANON_MARKERS[key]


def _norm_marker_dirname(name: str) -> str | None:
    return CANON_MARKERS.get(_norm_key(name))


def _images_in(directory: Path) -> list[Path]:
    try:
        return sorted(
            (p for p in directory.iterdir() if p.is_file() and p.suffix.casefold() in IMG_EXT),
            key=lambda p: p.name.casefold(),
        )
    except OSError:
        return []


def find_marker_dirs(root: Path, max_depth: int = 4) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {}
    try:
        from virtual_staining.data.discovery import find_marker_directories

        for md in find_marker_directories(root, max_depth=max_depth):
            found.setdefault(md.marker, []).append(Path(md.path))
        log(f"项目 find_marker_directories 可用，命中: {sorted(found)}")
    except Exception as exc:
        log(f"项目 find_marker_directories 不可用（{exc}），使用本地扫描兜底")
    try:
        for path in root.rglob("*"):
            if not path.is_dir():
                continue
            depth = len(path.relative_to(root).parts)
            if depth > max_depth:
                continue
            marker = _norm_marker_dirname(path.name)
            if marker:
                found.setdefault(marker, []).append(path)
    except OSError as exc:
        log(f"本地扫描部分失败（{exc}），已用已找到的目录")
    return found


def _best_marker_dir(found: dict[str, list[Path]], marker: str, data_root: Path) -> Path:
    dirs = found.get(marker) or []
    if not dirs:
        fatal(
            f"在 {data_root} 下没有找到 marker 目录 {marker!r}（深度≤4）。"
            f"已找到的 marker: {sorted(found) or '无'}。"
            f"可用 --dapi-dir / --target-dir 直接指定两个图像目录。"
        )
    dirs = sorted(set(dirs), key=lambda p: -len(_images_in(p)))
    if len(dirs) > 1:
        log(f"marker {marker} 命中 {len(dirs)} 个目录，取图像最多的: {dirs[0]}")
    if not _images_in(dirs[0]):
        fatal(f"marker 目录 {dirs[0]} 里没有图像（支持 {sorted(IMG_EXT)}）")
    return dirs[0]


def _pair_stem(path: Path) -> str:
    return re.sub(r"\s+", "", path.stem.casefold())


def _strip_marker_tokens(stem: str) -> str:
    tokens = re.split(r"[_\-\s.]+", stem.casefold())
    kept = [t for t in tokens if t not in CANON_MARKERS and t != ""]
    return "_".join(kept)


def collect_pairs(
    data_root: str,
    marker: str,
    dapi_dir: str = "",
    target_dir: str = "",
    nsamples: int | None = None,
    seed: int = SEED,
) -> list[tuple[str, Path, Path]]:
    """返回 [(配对键, dapi路径, target路径)]，按键排序后确定性抽样。"""
    root = Path(data_root)
    if not root.is_dir():
        fatal(f"--data-root 不存在: {root}")

    # ★ 优先用 <root>/val/ 下的显式目录（eval_<organ>/val 结构），
    #   防止 test/ 等同名目录被"取图像最多"规则抢走导致错配。
    if not dapi_dir and not target_dir:
        val_dapi = root / "val" / "DAPI"
        val_target = root / "val" / marker
        if val_dapi.is_dir() and val_target.is_dir():
            dapi_dir, target_dir = str(val_dapi), str(val_target)
            log(f"使用 val 结构显式目录: DAPI={dapi_dir}  {marker}={target_dir}")

    if dapi_dir and target_dir:
        d_paths, t_paths = _images_in(Path(dapi_dir)), _images_in(Path(target_dir))
        if not d_paths:
            fatal(f"--dapi-dir 里没有图像: {dapi_dir}")
        if not t_paths:
            fatal(f"--target-dir 里没有图像: {target_dir}")
        log(f"使用显式目录: DAPI={dapi_dir}  {marker}={target_dir}")
    else:
        found = find_marker_dirs(root)
        d_paths = _images_in(_best_marker_dir(found, "DAPI", root)) if "DAPI" in found else []
        t_paths = _images_in(_best_marker_dir(found, marker, root)) if marker in found else []
        if not d_paths:
            fatal(f"{root} 下没找到 DAPI 图像，可用 --dapi-dir 指定")
        if not t_paths:
            fatal(f"{root} 下没找到 {marker} 图像，可用 --target-dir 指定")

    d_map = {_pair_stem(p): p for p in d_paths}
    t_map = {_pair_stem(p): p for p in t_paths}
    common = sorted(set(d_map) & set(t_map))
    rule = "stem(去空白+小写)"
    if not common:
        d_map2, t_map2 = {}, {}
        for p in d_paths:
            d_map2.setdefault(_strip_marker_tokens(p.stem), p)
        for p in t_paths:
            t_map2.setdefault(_strip_marker_tokens(p.stem), p)
        common = sorted(set(d_map2) & set(t_map2))
        if common:
            d_map, t_map = d_map2, t_map2
            rule = "stem(去 marker token)"
            log(f"直接 stem 配对为空，改用「去 marker token」规则，配上 {len(common)} 对")
    if not common:
        fatal(
            "DAPI 与目标 marker 一张图都配不上对。\n"
            f"  DAPI 侧前 5 个 stem: {[p.stem for p in d_paths[:5]]}\n"
            f"  {marker} 侧前 5 个 stem: {[p.stem for p in t_paths[:5]]}"
        )
    log(f"配对规则={rule}，可用样本 {len(common)} 对（要求 nsamples={nsamples}）")

    if nsamples and len(common) > nsamples:
        rng = np.random.default_rng(seed)
        idx = sorted(rng.choice(len(common), size=nsamples, replace=False).tolist())
        common = [common[i] for i in idx]
    return [(key, d_map[key], t_map[key]) for key in common]


# ---------------------------------------------------------------------------
# 图像 I/O（镜像项目 read_image_array：uint8 → [0,1]）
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


def to_gray(array_hwc: np.ndarray) -> np.ndarray:
    return array_hwc.astype(np.float32).mean(axis=-1) / 255.0


def to_chw(array_hwc: np.ndarray, channels: int):
    """HWC uint8 → [C,H,W] float32 张量，按模型输入/输出通道数适配。"""
    import torch

    arr = array_hwc.astype(np.float32) / 255.0
    if channels == 2:
        # ★集群实测补丁（勿删）：本模型首个 Conv2d 的 in_channels 会推成 2，但
        #   forward 实际要求 BCHW 1 通道灰度（call_model 报 "Expected BCHW input
        #   with 1 channels"）⇒ 统一压成单通道灰度喂入（与已跑通的 freqgain 一致）。
        if arr.shape[-1] > 1:
            arr = arr.mean(axis=-1, keepdims=True)
        return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
    if arr.shape[-1] == 1 and channels == 3:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] == 3 and channels == 1:
        arr = arr.mean(axis=-1, keepdims=True)
    elif arr.shape[-1] != channels:
        if channels == 1:
            arr = arr.mean(axis=-1, keepdims=True)
        elif arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        else:
            fatal(f"无法把 {array_hwc.shape[-1]} 通道图像适配到 {channels} 通道")
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def expected_input_channels(model) -> int:
    import torch.nn as nn

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            return int(module.in_channels)
    return 3


# ---------------------------------------------------------------------------
# 配置与模型加载（与 residual_diagnostics.py 相同的宽松多路路径，全失败 exit 2）
def load_yaml_config(path: str) -> dict:
    try:
        from virtual_staining.config import load_config

        config = load_config(path)
        log(f"配置经项目 load_config 加载（会合并 configs/default.yaml）: {path}")
        return config
    except Exception as exc:
        log(f"项目 load_config 失败（{type(exc).__name__}: {exc}），退回直接解析 YAML")
    try:
        import yaml
    except ImportError as exc:
        fatal(f"缺 PyYAML，无法解析配置：{exc}")
    try:
        value = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except Exception as exc:
        fatal(f"读取配置失败 {path}: {type(exc).__name__}: {exc}")
    if not isinstance(value, dict):
        fatal(f"配置根不是 mapping: {path}")
    log(f"配置已直接解析（未合并 default.yaml）: {path}")
    return value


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


def _looks_like_state(value: dict) -> bool:
    if not value:
        return False
    sample = list(value.values())[:64]
    tensors = sum(1 for v in sample if hasattr(v, "shape") and hasattr(v, "dtype"))
    return tensors >= max(1, int(0.8 * len(sample)))


def _collect_states(payload, depth: int = 0, path: str = "payload", out=None) -> list:
    out = [] if out is None else out
    if isinstance(payload, dict):
        if _looks_like_state(payload):
            out.append((path, payload))
        if depth < 3:
            for key, value in payload.items():
                if isinstance(value, dict):
                    _collect_states(value, depth + 1, f"{path}.{key}", out)
    return out


def _strip_module_prefix(state: dict) -> dict:
    if state and all(str(k).startswith("module.") for k in state):
        return {str(k)[7:]: v for k, v in state.items()}
    return {str(k): v for k, v in state.items()}


def pick_state(payload, model, weights: str = "auto"):
    """从多份候选权重里挑与模型键重合度最高的一份；auto 时并列优先 EMA。"""
    target_keys = set(model.state_dict())
    candidates = []
    for src_path, state in _collect_states(payload):
        state = _strip_module_prefix(state)
        overlap = len(target_keys & set(state)) / max(1, len(target_keys))
        candidates.append((src_path, state, overlap))
    if not candidates:
        top = list(payload)[:20] if isinstance(payload, dict) else type(payload).__name__
        fatal(f"checkpoint 里没有找到任何 state_dict。顶层键/类型: {top}")
    candidates.sort(key=lambda item: -item[2])
    best_overlap = candidates[0][2]
    if best_overlap < 0.5:
        listing = [(p, round(o, 3)) for p, _, o in candidates[:6]]
        fatal(
            f"权重候选与模型参数最高重合度只有 {best_overlap:.1%}（模型 {len(target_keys)} 键），"
            f"recipe 与 ckpt 很可能不匹配。候选(路径,重合度)={listing}\n"
            "→ 检查 --config 是否就是该 run 的 recipe.yaml；或留空 --config 改用 ckpt 内嵌 config。"
        )
    near = [c for c in candidates if c[2] >= best_overlap - 0.02]
    chosen = None
    if weights in {"auto", "ema"}:
        chosen = next((c for c in near if "ema" in c[0].casefold()), None)
    if chosen is None and weights == "raw":
        chosen = next((c for c in near if "ema" not in c[0].casefold()), None)
    chosen = chosen or near[0]
    log(
        f"选用权重来源={chosen[0]}，键重合度={chosen[2]:.1%}，"
        f"候选共 {len(candidates)} 份，weights={weights}"
    )
    return chosen[1], chosen[0], chosen[2]


def load_state_lenient(model, state: dict, overlap: float) -> None:
    try:
        model.load_state_dict(state, strict=True)
        log("state_dict strict=True 加载成功")
        return
    except Exception as strict_exc:
        model_keys = list(model.state_dict())
        missing = [k for k in model_keys if k not in state]
        unexpected = [k for k in state if k not in set(model_keys)]
        if len(missing) > 0.05 * max(1, len(model_keys)):
            fatal(
                f"strict 加载失败且缺失键过多（{len(missing)}/{len(model_keys)}，>{5}%），"
                f"继续加载会产出错误结果，拒绝执行。\n"
                f"  strict 报错: {strict_exc}\n"
                f"  缺失前 8: {missing[:8]}\n  多余前 8: {unexpected[:8]}"
            )
        model.load_state_dict(state, strict=False)
        log(
            f"strict=False 兜底加载（missing={len(missing)} unexpected={len(unexpected)}，"
            f"重合度={overlap:.1%}）\n  missing 前 5: {missing[:5]}\n  unexpected 前 5: {unexpected[:5]}"
        )


def _build_model_from(config: dict, targets: tuple[str, ...]):
    """先用与训练完全一致的 cli._build_model，再退到 registry.build_model。"""
    cfg = copy.deepcopy(config)
    data = cfg.setdefault("data", {})
    if targets:
        data["targets"] = list(targets)
    if "model" not in cfg:
        return None, "配置缺少 model 段"
    errors = []
    try:
        from virtual_staining.cli import _build_model

        return _build_model(cfg), "virtual_staining.cli._build_model"
    except Exception as exc:
        errors.append(f"cli._build_model: {type(exc).__name__}: {exc}")
    try:
        from virtual_staining.models import build_model

        return build_model(cfg), "virtual_staining.models.build_model"
    except Exception as exc:
        errors.append(f"models.build_model: {type(exc).__name__}: {exc}")
    return None, " | ".join(errors)


def load_model(args, marker: str):
    """配置 → 建模型 → 宽松加载权重。失败一律 exit 2。"""
    payload = torch_load_payload(args.checkpoint)
    if not isinstance(payload, dict):
        fatal(f"checkpoint 顶层不是 dict，而是 {type(payload).__name__}")

    saved_targets = payload.get("targets") if isinstance(payload.get("targets"), (list, tuple)) else ()
    saved_targets = tuple(str(t) for t in saved_targets)

    configs: list[tuple[str, dict]] = []
    if args.config:
        configs.append((f"recipe:{args.config}", load_yaml_config(args.config)))
    embedded = payload.get("config")
    if isinstance(embedded, dict):
        configs.append(("ckpt:payload.config", embedded))
    if not configs:
        fatal("既没给 --config，ckpt 里也没有 config 字段，无法重建模型")

    model, build_via, used_cfg, used_label = None, None, None, None
    errors = []
    for label, cfg in configs:
        data_targets = tuple(str(t) for t in (cfg.get("data", {}) or {}).get("targets", []) or ())
        targets = saved_targets or data_targets or (marker,)
        built, how = _build_model_from(cfg, targets)
        if built is None:
            errors.append(f"[{label}] {how}")
            continue
        model, build_via, used_cfg, used_label = built, how, cfg, label
        log(f"模型构建成功：via={how}，来源={label}，targets={targets}")
        break
    if model is None:
        fatal("所有建模路径都失败：\n  - " + "\n  - ".join(errors))

    avail = getattr(model, "target_names", None)
    if avail is None:
        single = getattr(model, "target_name", None)
        avail = (single,) if single else ()
    if avail:
        norm_avail = {_norm_key(a): a for a in avail}
        if _norm_key(marker) not in norm_avail:
            fatal(f"--marker {marker} 不在该模型支持的目标里: {list(avail)}，请换 --marker")

    state, src, overlap = pick_state(payload, model, args.weights)
    load_state_lenient(model, state, overlap)

    organ = args.organ
    if not organ:
        name = Path(args.data_root).name.casefold()
        organ = name.split("_", 1)[1] if name.startswith("eval_") else name
    cfg_organ = (used_cfg.get("data", {}) or {}).get("organ")
    if cfg_organ and str(cfg_organ).casefold() not in {"auto", ""}:
        organ = str(cfg_organ)

    meta = {
        "config": used_cfg,
        "config_source": used_label,
        "payload": payload,
        "build_via": build_via,
        "weight_source": src,
        "weight_overlap": overlap,
        "targets": list(avail) or list(saved_targets),
        "organ": organ,
        "targets_saved": list(saved_targets),
    }
    return model, meta


def resolve_tta(args, meta) -> str:
    if args.tta != "auto":
        return args.tta
    cfg_tta = str((meta["config"].get("inference", {}) or {}).get("tta", "none")).casefold()
    return "d4" if cfg_tta in {"d4", "true", "1"} else "none"


# ---------------------------------------------------------------------------
# 前向与预测提取（与 residual_diagnostics.py 相同）
def forward_raw(model, x, marker: str, organ: str):
    attempts: list[str] = []
    try:
        from virtual_staining.engine.common import call_model

        kwargs = {"organ_id": organ} if organ else {}
        return call_model(model, x, marker, model_kwargs=kwargs)
    except ImportError:
        pass
    except Exception as exc:
        if _is_oom(exc):
            raise
        attempts.append(f"项目 call_model(task_name+organ_id): {type(exc).__name__}: {exc}")
    try:
        signature = inspect.signature(model.forward)
        kwargs = {}
        if "task_name" in signature.parameters:
            kwargs["task_name"] = marker
        if "organ_id" in signature.parameters and organ:
            kwargs["organ_id"] = organ
        if kwargs:
            return model(x, **kwargs)
        attempts.append("forward 签名里没有 task_name/organ_id，跳过")
    except Exception as exc:
        if _is_oom(exc):
            raise
        attempts.append(f"签名过滤调用: {type(exc).__name__}: {exc}")
    try:
        return model(x)
    except Exception as exc:
        if _is_oom(exc):
            raise
        attempts.append(f"裸调用 model(x): {type(exc).__name__}: {exc}")
    fatal(
        "模型前向失败（三次尝试全部报错）：\n  - " + "\n  - ".join(attempts)
        + "\n→ 可能该模型需要额外输入（context_tiles/邻域等）或参数类型不符。"
    )


def _match_pred_key(keys, marker: str) -> str | None:
    norm_marker = _norm_key(marker)
    normalized = {_norm_key(k): k for k in keys}
    if norm_marker in normalized:
        return normalized[norm_marker]
    for key in keys:
        if norm_marker and norm_marker in _norm_key(key):
            return key
    return None


def pick_pred(out, marker: str):
    """从 Tensor / dict / RestorationOutput 里取出 marker 对应的 4D 预测。"""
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
                    fatal(f"输出键 {list(tensors)[:8]} 里找不到 marker {marker!r}，无法选预测")
            pred = tensors[key]
        else:
            single = getattr(out, "prediction", None)
            if isinstance(single, torch.Tensor):
                pred = single
            else:
                fatal(f"无法从模型输出 {type(out).__name__} 中提取预测")
    if pred.ndim == 3:
        pred = pred.unsqueeze(0)
    if pred.ndim != 4:
        fatal(f"预测张量形状异常: {tuple(pred.shape)}（期望 4D [B,C,H,W]）")
    return pred.float().clamp(0.0, 1.0)


def predict_once(model, x, marker: str, organ: str):
    """单张前向（无 TTA——官方评测口径即朴素前向），返回 [1,C,H,W] ∈ [0,1]。"""
    return pick_pred(forward_raw(model, x, marker, organ), marker)


# ---------------------------------------------------------------------------
# 指标：SSIM / PSNR / 官方分（skimage 优先，与平台同口径）
def _box_mean(a: np.ndarray, k: int) -> np.ndarray:
    pad = k // 2
    padded = np.pad(a, pad, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (k, k))
    return windows.mean(axis=(-1, -2))


def _box_ssim(y: np.ndarray, yhat: np.ndarray, k: int = 7) -> float:
    c1, c2 = 0.01**2, 0.03**2
    mu_y, mu_h = _box_mean(y, k), _box_mean(yhat, k)
    var_y = np.maximum(_box_mean(y * y, k) - mu_y**2, 0.0)
    var_h = np.maximum(_box_mean(yhat * yhat, k) - mu_h**2, 0.0)
    cov = _box_mean(y * yhat, k) - mu_y * mu_h
    ssim = ((2 * mu_y * mu_h + c1) * (2 * cov + c2)) / ((mu_y**2 + mu_h**2 + c1) * (var_y + var_h + c2))
    return float(np.mean(ssim))


def gray_ssim(y: np.ndarray, yhat: np.ndarray) -> float:
    global _WARNED_SSIM_FALLBACK
    try:
        from skimage.metrics import structural_similarity

        return float(structural_similarity(y, yhat, data_range=1.0))
    except Exception as exc:
        if not _WARNED_SSIM_FALLBACK:
            log(f"skimage SSIM 不可用（{exc}），改用纯 numpy 盒滤波 SSIM（7×7）")
            _WARNED_SSIM_FALLBACK = True
        return _box_ssim(y, yhat)


def gray_psnr(y: np.ndarray, yhat: np.ndarray) -> float:
    mse = float(np.mean((y.astype(np.float64) - yhat.astype(np.float64)) ** 2))
    return float(10.0 * np.log10(1.0 / max(mse, 1e-12)))


def official_score(ssim: float, psnr: float) -> float:
    """官方指标：0.7×SSIM + 0.3×clip(PSNR/50, 0, 1)。"""
    return 0.7 * ssim + 0.3 * min(max(psnr / 50.0, 0.0), 1.0)


# ---------------------------------------------------------------------------
# 单 marker 评测主流程
def eval_marker(args, model, meta, device, marker: str, out: Path) -> dict:
    pairs = collect_pairs(args.data_root, marker, args.dapi_dir, args.target_dir, args.nsamples, args.seed)
    log(f"device={device} marker={marker} 样本={len(pairs)} organ={meta['organ']}")

    inch = expected_input_channels(model)
    import torch

    rows = []
    targets_gray: list[np.ndarray] = []
    ssims, psnrs, scores = [], [], []
    c_ssim_s, c_psnr_s, c_score_s = [], [], []

    # 第一遍：推理 + 收集 target 灰度（常数基线的常数 = 同批 target 全局均值）
    per_image: list[tuple[str, np.ndarray, np.ndarray]] = []
    for index, (key, dapi_path, target_path) in enumerate(pairs, start=1):
        dapi = read_hwc(dapi_path)
        target = read_hwc(target_path)
        if dapi.shape[:2] != target.shape[:2]:
            fatal(f"DAPI 与 target 空间尺寸不一致: {dapi_path.name} {dapi.shape[:2]} vs {target.shape[:2]}")
        x = to_chw(dapi, inch).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = predict_once(model, x, marker, meta["organ"])
        pred_np = pred[0].detach().cpu().numpy()  # C,H,W
        if pred_np.shape[1:] != dapi.shape[:2]:
            fatal(f"预测尺寸 {pred_np.shape[1:]} ≠ 目标尺寸 {dapi.shape[:2]}")
        yhat = pred_np.astype(np.float32).mean(axis=0)
        y = to_gray(target)
        per_image.append((key, yhat, y))
        targets_gray.append(y)
        if index % 10 == 0 or index == len(pairs):
            log(f"{marker} 推理 {index}/{len(pairs)}（{key}）")

    const_c = float(np.mean([t.mean() for t in targets_gray]))
    log(f"{marker} 常数基线常数 c = 同批 target 全局均值 = {const_c:.6f}")

    # 第二遍：指标（模型 + 常数基线）
    for key, yhat, y in per_image:
        ssim = gray_ssim(y, yhat)
        psnr = gray_psnr(y, yhat)
        score = official_score(ssim, psnr)
        const_img = np.full_like(y, const_c)
        c_ssim = gray_ssim(y, const_img)
        c_psnr = gray_psnr(y, const_img)
        c_score = official_score(c_ssim, c_psnr)
        pred_mean, target_mean = float(yhat.mean()), float(y.mean())
        rows.append([
            key, f"{ssim:.6f}", f"{psnr:.4f}", f"{score:.6f}",
            f"{pred_mean:.6f}", f"{target_mean:.6f}", f"{(pred_mean - target_mean):.6f}",
            f"{c_ssim:.6f}", f"{c_psnr:.4f}", f"{c_score:.6f}",
        ])
        ssims.append(ssim)
        psnrs.append(psnr)
        scores.append(score)
        c_ssim_s.append(c_ssim)
        c_psnr_s.append(c_psnr)
        c_score_s.append(c_score)

    write_csv(
        out / f"summary_{_norm_key(marker)}.csv",
        ["stem", "ssim", "psnr", "score", "pred_mean", "target_mean", "residual_mean",
         "const_ssim", "const_psnr", "const_score"],
        rows,
    )

    mean_ssim = float(np.mean(ssims))
    mean_psnr = float(np.mean(psnrs))
    mean_score = float(np.mean(scores))
    mean_c_ssim = float(np.mean(c_ssim_s))
    mean_c_psnr = float(np.mean(c_psnr_s))
    mean_c_score = float(np.mean(c_score_s))
    mean_pred = float(np.mean([float(r[4]) for r in rows]))
    mean_tgt = float(np.mean([float(r[5]) for r in rows]))
    bias_pct = (mean_pred / max(mean_tgt, 1e-9) - 1.0) * 100.0

    summary = {
        "organ": meta["organ"],
        "marker": marker,
        "n_images": len(pairs),
        "seed": args.seed,
        "model_score": mean_score,
        "model_ssim": mean_ssim,
        "model_psnr": mean_psnr,
        "const_score": mean_c_score,
        "const_ssim": mean_c_ssim,
        "const_psnr": mean_c_psnr,
        "delta_model_minus_const": mean_score - mean_c_score,
        "pred_mean": mean_pred,
        "target_mean": mean_tgt,
        "bias_pct": bias_pct,
        "const_c": const_c,
        "checkpoint": args.checkpoint,
        "weight_source": meta["weight_source"],
        "weight_overlap": meta["weight_overlap"],
        "config_source": meta["config_source"],
        "tta": str(args.tta),
    }
    (out / f"summary_{_norm_key(marker)}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    log("")
    log(f"══════ organ={meta['organ']}  marker={marker}  n={len(pairs)} ══════")
    log(f"  模型真实分均分   = {mean_score:.6f}  (SSIM={mean_ssim:.5f}  PSNR={mean_psnr:.3f} dB)")
    log(f"  常数基线均分     = {mean_c_score:.6f}  (SSIM={mean_c_ssim:.5f}  PSNR={mean_c_psnr:.3f} dB)")
    log(f"  模型 − 基线      = {mean_score - mean_c_score:+.6f}")
    log(f"  pred_mean={mean_pred:.5f}  target_mean={mean_tgt:.5f}  bias={bias_pct:+.2f}%")
    log("")
    return summary


# ---------------------------------------------------------------------------
# CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="f3std(4头) 模型在 Val 上逐 marker 真实得分评测（含常数基线对照）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--checkpoint", required=True, help="如 .../exp-f3std-1028/checkpoints/last.ckpt")
    parser.add_argument("--data-root", required=True, help="如 <DATA_ROOT>/dataset/eval_stomach")
    parser.add_argument("--marker", required=True,
                        help="目标 marker，单个或逗号分隔多个：CD68,CD45RO,HLA-DR,Vimentin")
    parser.add_argument("--out", default="", help="输出目录，缺省 " + OUT_DEFAULT_ROOT)
    parser.add_argument("--nsamples", type=int, default=80, help="每 marker 抽样张数（默认 80）")
    parser.add_argument("--seed", type=int, default=SEED, help="随机种子，固定 2026")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--src", default=SRC_DEFAULT, help="项目源码根（sys.path 插入）")
    parser.add_argument("--tta", default="none", choices=["auto", "none", "d4"],
                        help="默认 none（官方评测口径为朴素前向）")
    parser.add_argument("--weights", default="auto", choices=["auto", "ema", "raw"],
                        help="auto=并列时优先 EMA")
    parser.add_argument("--config", default="", help="配置 yaml（缺省则用 ckpt 内嵌 config）")
    parser.add_argument("--dapi-dir", default="", help="手动指定 DAPI 图像目录")
    parser.add_argument("--target-dir", default="", help="手动指定目标 marker 图像目录")
    parser.add_argument("--organ", default="", help="器官 id（缺省从 data-root 名推断）")
    return parser


def main(argv=None) -> None:
    # 可复现性：cublas 确定性（与项目训练环境一致，提前于 torch 导入设置）
    import os

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    parser = build_parser()
    args = parser.parse_args(argv)

    set_seed(args.seed)
    if args.src:
        sys.path.insert(0, args.src)
    device = pick_device(args.device)

    markers = []
    for token in str(args.marker).split(","):
        token = token.strip()
        if token:
            markers.append(canon_marker(token))
    # 去重保序
    seen = set()
    markers = [m for m in markers if not (m in seen or seen.add(m))]
    if not markers:
        fatal("--marker 解析后为空")

    out = Path(args.out) if args.out else Path(OUT_DEFAULT_ROOT)
    out.mkdir(parents=True, exist_ok=True)

    # 模型只加载一次，逐 marker 评测（targets 用 ckpt 内嵌的 4-marker）
    model, meta = load_model(args, markers[0])
    model.to(device)
    model.eval()
    log(f"weight_source={meta['weight_source']} overlap={meta['weight_overlap']:.1%} organ={meta['organ']}")

    summaries = []
    for marker in markers:
        summaries.append(eval_marker(args, model, meta, device, marker, out))

    # 汇总表（单 marker 时也写，保持接口一致）
    if len(summaries) > 1:
        table_rows = [
            [s["organ"], s["marker"], s["n_images"],
             f"{s['model_score']:.6f}", f"{s['model_ssim']:.6f}", f"{s['model_psnr']:.3f}",
             f"{s['const_score']:.6f}", f"{s['delta_model_minus_const']:+.6f}"]
            for s in summaries
        ]
        write_csv(
            out / "table.csv",
            ["organ", "marker", "n", "model_score", "model_ssim", "model_psnr",
             "const_score", "delta"],
            table_rows,
        )
        lines = [
            f"{s['organ']:<8} {s['marker']:<9} n={s['n_images']:<4} "
            f"模型={s['model_score']:.6f}  基线={s['const_score']:.6f}  Δ={s['delta_model_minus_const']:+.6f}"
            for s in summaries
        ]
        (out / "table.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        log("════════ 汇总（本进程） ════════")
        for line in lines:
            log("  " + line)
        log(f"汇总表已写: {out / 'table.csv'}")

    log(f"产出目录: {out}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
