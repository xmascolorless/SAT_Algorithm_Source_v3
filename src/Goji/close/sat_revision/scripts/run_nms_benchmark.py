from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms

from common import json_write, package_root, sha256

IOU = 0.45
MAX_DET = 5000
CONFIDENCES = (0.001,)
WARMUPS = 5
REPEATS = 25


def tile_starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    out, pos = [], 0
    while True:
        out.append(pos)
        if pos + tile >= length:
            return out
        pos = min(pos + stride, length - tile)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def decode_candidates(raw, confidence: float) -> torch.Tensor:
    """Decode YOLOv8 Detect raw prediction into pre-NMS candidates.

    Columns: xyxy, confidence, class_id, stable_candidate_id. The first five
    columns are the exact shared input to both NMS implementations.
    """
    pred = raw[0] if isinstance(raw, (tuple, list)) else raw
    if not isinstance(pred, torch.Tensor) or pred.ndim != 3:
        raise TypeError(f"Unexpected raw prediction type/shape: {type(pred)} / {getattr(pred, 'shape', None)}")
    # Ultralytics YOLOv8 Detect output is [B, 4+nc, anchors].
    if pred.shape[1] < pred.shape[2] and pred.shape[1] <= 128:
        pred = pred.transpose(1, 2)
    x = pred[0].float()
    if x.shape[1] < 5:
        raise ValueError(f"Prediction has fewer than 5 columns: {tuple(x.shape)}")
    xywh = x[:, :4]
    scores, classes = x[:, 4:].max(dim=1)
    mask = scores > confidence
    idx = torch.nonzero(mask, as_tuple=False).flatten()
    if idx.numel() == 0:
        return torch.empty((0, 7), device=x.device, dtype=torch.float32)
    selected = x[idx]
    boxes = selected[:, :4].clone()
    boxes[:, 0] = selected[:, 0] - selected[:, 2] / 2
    boxes[:, 1] = selected[:, 1] - selected[:, 3] / 2
    boxes[:, 2] = selected[:, 0] + selected[:, 2] / 2
    boxes[:, 3] = selected[:, 1] + selected[:, 3] / 2
    out = torch.cat([
        boxes,
        scores[idx, None],
        classes[idx, None].float(),
        idx[:, None].float(),
    ], dim=1)
    order = torch.argsort(out[:, 4], descending=True, stable=True)
    # Ultralytics default pre-NMS cap is 30,000 candidates; our cap is explicit.
    return out[order[:30000]]


def cpu_greedy_nms(candidates: torch.Tensor, iou: float, max_det: int) -> list[int]:
    """Replica of the submitted NumPy greedy NMS (single fruit class)."""
    if candidates.numel() == 0:
        return []
    arr = candidates.detach().float().cpu().numpy()
    order = np.argsort(-arr[:, 4])
    sorted_arr = arr[order]
    x1, y1, x2, y2 = (
        sorted_arr[:, 0], sorted_arr[:, 1], sorted_arr[:, 2], sorted_arr[:, 3]
    )
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ids = np.arange(len(sorted_arr))
    keep: list[int] = []
    while ids.size:
        i = ids[0]
        keep.append(int(order[i]))
        if ids.size == 1:
            break
        rest = ids[1:]
        inter = (
            np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
            * np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        )
        overlap = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-9)
        ids = rest[overlap <= iou]
    return keep[:max_det]


def gpu_batched_nms(candidates: torch.Tensor, iou: float, max_det: int) -> list[int]:
    if candidates.numel() == 0:
        return []
    keep = batched_nms(candidates[:, :4].contiguous(), candidates[:, 4].contiguous(),
                       candidates[:, 5].to(torch.int64), iou)
    return keep[:max_det].detach().cpu().tolist()


class RouteRunner:
    def __init__(self, weights: Path, imgsz: int, device_id: str, mode: str):
        from ultralytics import YOLO
        from ultralytics.models.yolo.detect.predict import DetectionPredictor

        self.mode = mode
        self.imgsz = imgsz
        self.wrapper = YOLO(str(weights))
        self.predictor = DetectionPredictor(overrides={
            "model": str(weights), "task": "detect", "mode": "predict",
            "imgsz": imgsz, "conf": 0.001, "iou": IOU, "max_det": MAX_DET,
            "device": device_id, "rect": True, "verbose": False, "save": False,
        })
        self.predictor.setup_model(self.wrapper.model, verbose=False)
        self.device = self.predictor.device
        if self.device.type != "cuda":
            raise RuntimeError(f"NMS timing requires CUDA; current device is {self.device}")
        self.wrapper.model.eval()

    def _forward_raw(self, image: np.ndarray):
        self.predictor.setup_source(
            [image], stride=int(max(self.wrapper.model.stride))
        )
        x = self.predictor.preprocess([image])
        raw = self.predictor.model(x)
        return raw, x

    def generate(self, image: np.ndarray, confidence: float) -> tuple[torch.Tensor, dict]:
        """Run the route's model stage and return exactly the pre-global-NMS set."""
        if self.mode == "whole":
            raw, _x = self._forward_raw(image)
            candidates = decode_candidates(raw, confidence)
            return candidates, {
                "pre_nms_candidates": int(candidates.shape[0]),
                "tile_local_kept": None,
                "tiles": 1,
            }

        try:
            from ultralytics.utils.nms import non_max_suppression
        except ImportError:
            from ultralytics.utils.ops import non_max_suppression
        from ultralytics.utils import ops

        tile, stride = self.imgsz, int(round(self.imgsz * 0.75))
        h, w = image.shape[:2]
        xs, ys = tile_starts(w, tile, stride), tile_starts(h, tile, stride)
        merged: list[torch.Tensor] = []
        candidate_count = 0
        tile_kept_count = 0
        source_id = 0
        for y0 in ys:
            for x0 in xs:
                crop = image[y0:min(y0 + tile, h), x0:min(x0 + tile, w)]
                if crop.size == 0:
                    continue
                raw, x = self._forward_raw(crop)
                cands = decode_candidates(raw, confidence)
                candidate_count += int(cands.shape[0])
                det = non_max_suppression(
                    raw, confidence, IOU, max_det=MAX_DET, nc=len(self.wrapper.names)
                )[0]
                if det is None or det.numel() == 0:
                    continue
                det = det.clone()
                det[:, :4] = ops.scale_boxes(x.shape[2:], det[:, :4], crop.shape)
                det[:, [0, 2]] += x0
                det[:, [1, 3]] += y0
                n = det.shape[0]
                ids = torch.arange(source_id, source_id + n, device=det.device, dtype=torch.float32)
                source_id += n
                # x1,y1,x2,y2,score,class,stable_global_id
                merged.append(torch.cat([det[:, :6].float(), ids[:, None]], dim=1))
                tile_kept_count += int(n)
        candidates = torch.cat(merged, dim=0) if merged else torch.empty((0, 7), device=self.device)
        return candidates, {
            "pre_nms_candidates": candidate_count,
            "tile_local_kept": tile_kept_count,
            "tiles": len(xs) * len(ys),
        }


def candidate_digest(candidates: torch.Tensor) -> str:
    arr = candidates.detach().float().cpu().contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def benchmark_candidates(candidates: torch.Tensor, device: torch.device) -> dict:
    # Validate both implementations before timing.
    cpu_keep = cpu_greedy_nms(candidates, IOU, MAX_DET)
    gpu_keep = gpu_batched_nms(candidates, IOU, MAX_DET)
    identical = cpu_keep == gpu_keep
    if not identical and set(cpu_keep) == set(gpu_keep):
        identical = True

    nms_samples = {"cpu_s": [], "gpu_s": []}
    for _ in range(WARMUPS):
        cpu_greedy_nms(candidates, IOU, MAX_DET)
        gpu_batched_nms(candidates, IOU, MAX_DET)
        sync(device)
    for _ in range(REPEATS):
        sync(device)
        t0 = time.perf_counter()
        cpu_greedy_nms(candidates, IOU, MAX_DET)
        sync(device)
        nms_samples["cpu_s"].append(time.perf_counter() - t0)

        sync(device)
        t0 = time.perf_counter()
        gpu_batched_nms(candidates, IOU, MAX_DET)
        sync(device)
        nms_samples["gpu_s"].append(time.perf_counter() - t0)
    return {
        "candidate_count": int(candidates.shape[0]),
        "cpu_kept": len(cpu_keep),
        "gpu_kept": len(gpu_keep),
        "retained_indices_identical": identical,
        "cpu_keep_indices_sha256": hashlib.sha256(
            np.asarray(cpu_keep, dtype=np.int64).tobytes()
        ).hexdigest(),
        "gpu_keep_indices_sha256": hashlib.sha256(
            np.asarray(gpu_keep, dtype=np.int64).tobytes()
        ).hexdigest(),
        "candidate_sha256": candidate_digest(candidates),
        "cpu_nms_median_s": statistics.median(nms_samples["cpu_s"]),
        "gpu_nms_median_s": statistics.median(nms_samples["gpu_s"]),
        "speed_ratio_cpu_over_gpu": (
            statistics.median(nms_samples["cpu_s"]) / statistics.median(nms_samples["gpu_s"])
            if statistics.median(nms_samples["gpu_s"]) > 0 else None
        ),
        "cpu_nms_samples_s": nms_samples["cpu_s"],
        "gpu_nms_samples_s": nms_samples["gpu_s"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--whole2048-weights", required=True)
    ap.add_argument("--tile1024-weights", required=True)
    ap.add_argument(
        "--images-dir",
        default=None,
        help="Directory containing the six fixed timing frames (default: bundled assets)",
    )
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    pkg = package_root()
    output = Path(a.output_dir).expanduser().resolve() / "nms_benchmark"
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if str(a.device) == "0" else f"cuda:{a.device}")
    if not torch.cuda.is_available() or torch.cuda.get_device_name(device) != "NVIDIA GeForce RTX 5070 Ti":
        raise RuntimeError("This timing comparison requires an NVIDIA GeForce RTX 5070 Ti CUDA device.")

    weights = {
        "whole2048": Path(a.whole2048_weights).expanduser().resolve(),
        "tile1024": Path(a.tile1024_weights).expanduser().resolve(),
    }
    images_dir = (
        Path(a.images_dir).expanduser().resolve()
        if a.images_dir
        else pkg / "assets" / "nms_images"
    )
    image_manifest = json.loads((pkg / "expected" / "nms_images_manifest.json").read_text(encoding="utf-8"))
    images = []
    for entry in image_manifest["images"]:
        p = images_dir / entry["file"]
        if sha256(p) != entry["sha256"]:
            raise ValueError(f"Timing-frame checksum mismatch: {p.name}")
        image = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if image is None:
            raise IOError(f"Cannot read timing frame: {p}")
        images.append((p, image))

    arm_specs = [
        ("whole2048", "whole", 2048),
        ("tile1024", "tile", 1024),
    ]
    records = []
    raw_path = output / "nms_raw.jsonl"
    analysis_parameters_sha = sha256(pkg / "analysis_parameters.json")
    weight_sha_by_arm = {arm: sha256(path) for arm, path in weights.items()}
    expected_signatures = {}

    def record_signature(arm: str, path: Path, confidence: float, size: int) -> str:
        obj = {
            "analysis_parameters_sha256": analysis_parameters_sha,
            "arm": arm,
            "image": path.name,
            "image_sha256": sha256(path),
            "weights_sha256": weight_sha_by_arm[arm],
            "model_input_px": size,
            "confidence": confidence,
            "iou": IOU,
            "max_det": MAX_DET,
            "warmups": WARMUPS,
            "repetitions": REPEATS,
            "device": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "torchvision": __import__("torchvision").__version__,
        }
        return hashlib.sha256(
            json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    # A resumed measurement is reusable only if its full input/protocol signature matches.
    done = set()
    if raw_path.is_file():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
                if item.get("status") == "COMPLETE":
                    done.add((item["arm"], item["image"], item["confidence"],
                              item.get("run_signature")))
            except Exception:
                continue
    with raw_path.open("a", encoding="utf-8") as raw_log:
        for arm, mode, size in arm_specs:
            runner = RouteRunner(weights[arm], size, str(a.device), mode)
            weight_sha = sha256(weights[arm])
            for path, image in images:
                for conf in CONFIDENCES:
                    signature = record_signature(arm, path, conf, size)
                    expected_signatures[(arm, path.name, conf)] = signature
                    key = (arm, path.name, conf, signature)
                    if key in done:
                        continue
                    # Candidate generation timing includes preprocessing, forward,
                    # and (for tile mode) per-tile Ultralytics local NMS.
                    for _ in range(WARMUPS):
                        runner.generate(image, conf)
                    sync(device)
                    generation = []
                    candidate = None
                    route_counts = None
                    for rep in range(REPEATS):
                        sync(device)
                        t0 = time.perf_counter()
                        candidate, route_counts = runner.generate(image, conf)
                        sync(device)
                        dt = time.perf_counter() - t0
                        generation.append(dt)
                    assert candidate is not None and route_counts is not None
                    nms_result = benchmark_candidates(candidate, device)
                    rec = {
                        "status": "COMPLETE",
                        "arm": arm,
                        "mode": mode,
                        "image": path.name,
                        "image_sha256": sha256(path),
                        "width": int(image.shape[1]),
                        "height": int(image.shape[0]),
                        "confidence": conf,
                        "run_signature": signature,
                        "iou": IOU,
                        "max_det": MAX_DET,
                        "model_input_px": size,
                        "candidate_generation_median_s_after_5_warmups": statistics.median(generation),
                        "route_counts": route_counts,
                        "nms": nms_result,
                        "route_total_cpu_stage_sum_s": statistics.median(generation) + nms_result["cpu_nms_median_s"],
                        "route_total_gpu_stage_sum_s": statistics.median(generation) + nms_result["gpu_nms_median_s"],
                        "weights_sha256": weight_sha,
                        "device": torch.cuda.get_device_name(device),
                        "gpu_total_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
                        "timed_repetitions": REPEATS,
                        "nms_warmup_repetitions": WARMUPS,
                    }
                    raw_log.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    raw_log.flush()
                    records.append(rec)
                    print(f"[NMS] {arm} {path.name} conf={conf:.2f} "
                          f"cand={route_counts['pre_nms_candidates']} "
                          f"legacy/GPU kept={nms_result['cpu_kept']}/{nms_result['gpu_kept']} "
                          f"same={nms_result['retained_indices_identical']}", flush=True)

    # Include all resumed and newly generated rows in the final summary.
    records = []
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            expected_sig = expected_signatures.get(
                (rec.get("arm"), rec.get("image"), rec.get("confidence"))
            )
            if rec.get("status") == "COMPLETE" and rec.get("run_signature") == expected_sig:
                records.append(rec)
    expected_n = len(arm_specs) * len(images) * len(CONFIDENCES)
    keys = [(r["arm"], r["image"], r["confidence"]) for r in records]
    if len(keys) != expected_n or len(set(keys)) != expected_n:
        raise RuntimeError(
            f"NMS 当前协议应恰有 {expected_n} 个唯一记录，实际 {len(keys)}；禁止汇总不完整结果"
        )
    invalid = [r for r in records if not r["nms"]["retained_indices_identical"]]
    parameters = json.loads((pkg / "analysis_parameters.json").read_text(encoding="utf-8"))
    boot = parameters["nms_benchmark"]["bootstrap"]
    rng = np.random.default_rng(int(boot["seed"]))
    by_arm = {}
    for arm in ("whole2048", "tile1024"):
        rows = sorted((r for r in records if r["arm"] == arm), key=lambda r: r["image"])
        ratios = np.asarray([r["nms"]["speed_ratio_cpu_over_gpu"] for r in rows], dtype=float)
        if len(rows) != 6 or not np.all(np.isfinite(ratios)):
            raise ValueError(f"{arm}: expected six finite NMS speed ratios.")
        boot_medians = np.empty(int(boot["repetitions"]), dtype=float)
        for b in range(len(boot_medians)):
            ids = rng.choice(len(ratios), size=len(ratios), replace=True)
            boot_medians[b] = np.median(ratios[ids])
        by_arm[arm] = {
            "n_frames": len(rows),
            "median_candidate_count": float(np.median([r["nms"]["candidate_count"] for r in rows])),
            "median_cpu_global_nms_s": float(np.median([r["nms"]["cpu_nms_median_s"] for r in rows])),
            "median_gpu_batched_nms_s": float(np.median([r["nms"]["gpu_nms_median_s"] for r in rows])),
            "median_route_candidate_generation_s": float(np.median([
                r["candidate_generation_median_s_after_5_warmups"] for r in rows
            ])),
            "median_paired_cpu_over_gpu_speed_ratio": float(np.median(ratios)),
            "paired_frame_speed_ratios": ratios.tolist(),
            "descriptive_95_percentile_bootstrap_ci_for_median_ratio": [
                float(np.percentile(boot_medians, 2.5)),
                float(np.percentile(boot_medians, 97.5)),
            ],
            "median_route_stage_sum_cpu_s": float(np.median(
                [r["route_total_cpu_stage_sum_s"] for r in rows]
            )),
            "median_route_stage_sum_gpu_s": float(np.median(
                [r["route_total_gpu_stage_sum_s"] for r in rows]
            )),
        }
    summary = {
        "analysis": "CPU and GPU NMS timing comparison.",
        "candidate_sets_identical": not invalid,
        "n_records": len(records),
        "invalid_records": [{"arm": r["arm"], "image": r["image"], "confidence": r["confidence"]}
                            for r in invalid],
        "weights": {arm: {"path": str(p), "sha256": sha256(p)} for arm, p in weights.items()},
        "device": torch.cuda.get_device_name(device),
        "bootstrap_specification": boot,
        "per_arm_summary": by_arm,
        "records": records,
    }
    json_write(output / "nms_summary.json", summary)
    if invalid:
        raise RuntimeError("At least one NMS result retained a different candidate set; no timing comparison is reported.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as e:
        print(f"[FAIL-STOP][NMS] {type(e).__name__}: {e}", file=sys.stderr)
        raise SystemExit(2)
