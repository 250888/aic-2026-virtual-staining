"""Independent no-TTA review adapter; imports the primary model/metric code.

Prepared for review only: no task/policy registration or worker activation here.
Requires immutable, explicitly approved checkpoint/config/manifest hashes.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

MARKERS = ("CD68", "CD45RO", "HLA-DR", "Vimentin")
REQUIRED = {"no_tta": True, "batch_size": 1, "single_target": True, "seed": 2026,
            "extra_model_inputs": False, "postprocessing": False, "selection_split": "val"}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_file(path, expected):
    if len(expected) != 64 or sha(path) != expected:
        raise ValueError(f"Immutable input SHA256 mismatch: {path}")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read_val(path, data_root):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 280:
        raise ValueError("This review requires the approved 280-image Stomach Val")
    names = []
    for row in rows:
        if row.get("split") != "val" or row.get("source_split") != "train":
            raise ValueError("Val must be derived solely from official Train")
        for field in ("dapi_path", "cd68_path", "cd45ro_path", "hla_dr_path", "vimentin_path"):
            relative = Path(row[field])
            file = (Path(data_root) / relative).resolve()
            if relative.is_absolute() or ".." in relative.parts or not relative.parts or relative.parts[0] != "train":
                raise ValueError("Only official Train-relative paired inputs are allowed")
            if not file.is_relative_to(Path(data_root).resolve()) or not file.is_file():
                raise ValueError(f"Missing or unsafe paired file: {relative}")
        names.append(row["dapi_path"])
    if len(set(names)) != 280:
        raise ValueError("Val contains duplicate DAPI entries")
    return rows


def aggregate(records):
    if len(records) != 1120:
        raise ValueError("Require exactly 280 records for each of four markers")
    per_marker = {}
    for marker in MARKERS:
        rows = [row for row in records if row["target"] == marker]
        if len(rows) != 280 or len({row["stem"] for row in rows}) != 280:
            raise ValueError(f"Incomplete or repeated marker: {marker}")
        ssim = [float(row["jpg_ssim"]) for row in rows]
        psnr = [float(row["jpg_psnr"]) for row in rows]
        if not all(math.isfinite(x) for x in ssim) or any(math.isnan(x) for x in psnr):
            raise ValueError("Invalid metric value")
        scores = [0.7 * s + 0.3 * min(p / 50.0, 1.0) for s, p in zip(ssim, psnr)]
        if not all(math.isfinite(x) for x in scores):
            raise ValueError("Invalid per-image official score")
        per_marker[marker] = {"n": 280, "ssim": math.fsum(ssim) / 280,
                              "psnr_capped50_db": math.fsum(min(x, 50) for x in psnr) / 280,
                              "official_score": math.fsum(scores) / 280}
    return {"per_marker": per_marker, "n_images": 1120,
            "official_score_mean": math.fsum(v["official_score"] for v in per_marker.values()) / 4}


def model_hash(model):
    import torch
    value = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value.update(name.encode())
        value.update(str(tensor.dtype).encode())
        value.update(str(tuple(tensor.shape)).encode())
        value.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return value.hexdigest()


def run(args):
    source = Path(args.code_root).resolve()
    out = Path(args.out).resolve()
    if not out.parent.is_relative_to(Path("<DATA_ROOT>/runs")) or not out.parent.name.startswith("exp-"):
        raise ValueError("Output must be in the reviewer's independent exp- directory")
    if out.exists():
        raise ValueError("Completed review output already exists; do not repeat evaluation")
    for path, expected in ((args.checkpoint, args.checkpoint_sha256), (args.config, args.config_sha256),
                           (args.val_manifest, args.val_manifest_sha256)):
        checked_file(path, expected)
    rows = read_val(args.val_manifest, args.data_root)
    os.chdir(source)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.path.insert(0, str(source / "src"))
    import torch
    from virtual_staining.config import load_config, save_effective_config
    from virtual_staining.cli import _load_model_for_evaluation, _checkpoint_runtime_config, _make_loader
    from virtual_staining.engine.validator import Validator
    from compliance_monitor import ComplianceMonitor

    files = ["src/virtual_staining/cli.py", "src/virtual_staining/config.py",
             "src/virtual_staining/engine/validator.py", "src/virtual_staining/engine/common.py",
             "src/virtual_staining/data/dataset.py", "src/virtual_staining/data/manifest.py",
             "src/virtual_staining/models/multi_marker_restorer.py"]
    before_source = {name: sha(source / name) for name in files}
    config = load_config(args.config, include_resolved=False)
    if config["inference"].get("jpeg_quality") != 100 or config["inference"].get("jpeg_subsampling") != 0:
        raise ValueError("Unapproved JPEG representation; do not select a saving format by score")
    config["project"].update(seed=2026, output_root=str(out.parent), artifact_root=str(out.parent / "artifacts"))
    config["train"].update(batch_size=1, task_name=None, device="cuda", deterministic=True, cudnn_benchmark=False)
    config["data"].update(num_workers=0, max_val_samples=None)
    config["inference"].update(batch_size=1, tta="none", tta_policy="configured", context=False, weight_source="best_jpg")
    config["validation"].update(tta=False, primary_domain="jpg")
    if not torch.cuda.is_available():
        raise RuntimeError("Use the authorized GPU container; no silent CPU fallback")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_float32_matmul_precision(str(config["train"].get("float32_matmul_precision", "high")))
    model, payload = _load_model_for_evaluation(config, args.checkpoint)
    checked_file(args.checkpoint, args.checkpoint_sha256)
    runtime = _checkpoint_runtime_config(config, payload)
    if runtime["model"].get("context", {}).get("enabled") or getattr(model, "heavy_detail_unet", None) is not None:
        raise ValueError("Unreviewed extra-image or multi-target model branch")
    model.eval().to("cuda")
    initial = model_hash(model)
    monitor = ComplianceMonitor(model)

    class SingleTargetValidator(Validator):
        def _predict(self, inputs, task_name, model_kwargs=None, prototype_diagnostics=None, prototype_metadata=None):
            if self.tta or task_name not in MARKERS or self.task_name != task_name:
                raise ValueError("A single fixed no-TTA target is required")
            if set(model_kwargs or {}) - {"organ_id"}:
                raise ValueError("Unexpected context/image input")
            # Metadata stays in audit records. Never pass organ_id to the model.
            with self._autocast():
                output = self.model(inputs, task_name=task_name)
            if set(output.predictions) != {task_name}:
                raise ValueError("Multiple-target forward is forbidden")
            return output.predictions

        def _target_image_spec(self, target, reference):
            spec = super()._target_image_spec(target, reference)
            if spec.mode != "RGB" or spec.storage_channels != 3:
                raise ValueError("Fixed RGB JPEG storage is required")
            self.rgb_checks = getattr(self, "rgb_checks", 0) + 1
            return spec

    rgb = {marker: {"mode": "RGB", "storage_channels": 3, "logical_channels": 1} for marker in MARKERS}
    records = []
    rgb_checks = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    save_effective_config(runtime, out.parent / "review_effective_config.yaml")
    try:
        for marker in MARKERS:
            current = copy.deepcopy(runtime)
            current["data"].update(targets=[marker], submit_targets=[marker])
            current["train"]["task_name"] = marker
            current["validation"]["task_name"] = marker
            loader = _make_loader(args.val_manifest, args.data_root, current, train=False)
            if loader.batch_size != 1 or loader.dataset.transform is not None or len(loader.dataset) != 280:
                raise ValueError("Loader does not preserve one complete official Val image")
            validator = SingleTargetValidator(model, loader, config=current, device="cuda", use_ema=False,
                        task_name=marker, tta="none", image_spec=rgb, progress_label=f"jia independent {marker}")
            result = validator.evaluate(records_path=out.parent / "per_image" / f"{marker}.csv")
            records.extend(result["records"])
            rgb_checks += validator.rgb_checks
            if model_hash(model) != initial:
                raise ValueError("Model parameters/buffers changed during evaluation")
            write_json(out.parent / "progress.json", {"completed_marker": marker, "model_forwards": monitor.calls})
        summary = aggregate(records)
        if monitor.calls != 1120 or rgb_checks != 1120:
            raise ValueError("Incomplete single-target/RGB runtime evidence")
        for path, expected in ((args.checkpoint, args.checkpoint_sha256), (args.config, args.config_sha256),
                               (args.val_manifest, args.val_manifest_sha256)):
            checked_file(path, expected)
        if before_source != {name: sha(source / name) for name in files}:
            raise ValueError("Primary source changed during review")
        evidence = dict(REQUIRED, val_sha256=args.val_manifest_sha256, config_sha256=args.config_sha256,
                        checkpoint_sha256=args.checkpoint_sha256, runtime=monitor.report(), rgb_storage_checks=rgb_checks,
                        model_state_before=initial, model_state_after=model_hash(model), source_files=before_source,
                        loaded_weight_source=payload["loaded_weight_source"], checkpoint_epoch=payload.get("epoch"),
                        no_test_used=True, parameter_updates=False, jpeg_quality=100, jpeg_subsampling=0)
        write_json(args.compliance, evidence)
        summary.update(checkpoint_sha256=args.checkpoint_sha256, config_sha256=args.config_sha256,
                       val_manifest_sha256=args.val_manifest_sha256, checkpoint_epoch=payload.get("epoch"),
                       loaded_weight_source=payload["loaded_weight_source"], tta="none", batch_size=1,
                       generated_at=time.time(), source_files=before_source, review_status="intermediate_not_final_acceptance")
        write_json(out, summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    finally:
        monitor.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", default="<DATA_ROOT>/reform")
    for key in ("config", "checkpoint", "data-root", "val-manifest", "out", "compliance",
                "checkpoint-sha256", "config-sha256", "val-manifest-sha256"):
        parser.add_argument("--" + key, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
