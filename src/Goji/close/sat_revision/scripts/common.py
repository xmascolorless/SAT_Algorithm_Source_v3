from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_initial_weights(path: Path) -> Path:
    """Download the pinned Ultralytics YOLOv8n release asset when absent."""
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        return path
    try:
        from ultralytics.utils.downloads import attempt_download_asset

        resolved = Path(
            attempt_download_asset(
                path, repo="ultralytics/assets", release="v8.4.0"
            )
        ).expanduser().resolve()
    except Exception as exc:
        raise RuntimeError(
            "The initial YOLOv8n weights are missing and could not be downloaded "
            "from the Ultralytics v8.4.0 release. Check network access, or place "
            "the authorized yolov8n.pt file at the requested output directory's "
            "assets/yolov8n.pt path."
        ) from exc
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Ultralytics did not provide the expected initial weights: {resolved}"
        )
    return resolved


def json_read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def file_fingerprint(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def run_checked(cmd: list[str], cwd: Path, log_path: Path, env: dict[str, str] | None = None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        log.write("COMMAND: " + subprocess.list2cmdline(cmd) + "\n\n")
        log.flush()
        proc = subprocess.Popen(
            cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1
        )
        assert proc.stdout is not None
        tail: list[str] = []
        for line in proc.stdout:
            log.write(line)
            log.flush()
            tail.append(line.rstrip())
            if len(tail) > 30:
                tail.pop(0)
            if line.strip():
                print(line.rstrip(), flush=True)
        code = proc.wait()
        if code:
            raise RuntimeError(
                f"步骤失败（退出码 {code}）：{subprocess.list2cmdline(cmd)}；日志：{log_path}\n"
                + "\n".join(tail[-15:])
            )


def completion_signature(package_root: Path, input_files: list[Path], settings: dict[str, Any]) -> str:
    """Stable signature over frozen package settings plus input file hashes."""
    package_manifest = package_root / "SHA256SUMS.txt"
    obj = {
        "settings": settings,
        "inputs": [
            {"rel": str(p.resolve()), "sha256": sha256(p), "bytes": p.stat().st_size}
            for p in sorted(input_files)
        ],
        "analysis_parameters_sha256": sha256(package_root / "analysis_parameters.json"),
        "package_manifest_sha256": sha256(package_manifest) if package_manifest.is_file() else None,
    }
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def output_hashes(paths: list[Path]) -> dict[str, str]:
    return {str(p): sha256(p) for p in paths if p.is_file()}


def tree_manifest(root: Path, include_top_dirs: set[str] | None = None) -> dict[str, Any]:
    root = root.resolve()
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if include_top_dirs is not None and rel.split("/", 1)[0] not in include_top_dirs:
            continue
        files.append({
            "path": rel,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        })
    canonical = "\n".join(
        f"{item['sha256']}  {item['path']}" for item in files
    ).encode("utf-8")
    return {
        "algorithm": "sha256",
        "file_count": len(files),
        "tree_sha256": hashlib.sha256(canonical).hexdigest(),
        "files": files,
    }


def write_or_check_json(path: Path, value: Any, label: str) -> None:
    if path.is_file():
        if json_read(path) != value:
            raise ValueError(f"{label} 已存在但内容不匹配，拒绝静默覆盖：{path}")
    else:
        json_write(path, value)


def verify_static_package(package_root: Path) -> dict[str, Any]:
    manifest = require_file(package_root / "SHA256SUMS.txt", "包内 SHA256SUMS.txt")
    expected: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"包内 SHA256 清单行格式错误：{line}")
        expected[parts[1].lstrip("*").strip()] = parts[0].lower()
    actual = {
        path.relative_to(package_root).as_posix()
        for path in package_root.rglob("*")
        if path.is_file()
        and path.name != "SHA256SUMS.txt"
        and not any(part in {"__pycache__", ".git"} for part in path.relative_to(package_root).parts)
    }
    missing, extra = sorted(set(expected) - actual), sorted(actual - set(expected))
    if missing or extra:
        raise ValueError(f"包内文件清单不一致；缺失={missing[:6]}；多出={extra[:6]}")
    bad = [name for name, digest in expected.items()
           if sha256(package_root / name) != digest]
    if bad:
        raise ValueError(f"包内 SHA256 校验失败：{bad[:6]}")
    return {"status": "PASS", "file_count": len(expected), "manifest_sha256": sha256(manifest)}


def completed(marker: Path, signature: str, outputs: list[Path]) -> bool:
    if not marker.is_file():
        return False
    try:
        doc = json_read(marker)
        if doc.get("signature") != signature:
            return False
        expected = doc.get("outputs", {})
        actual = output_hashes(outputs)
        return bool(outputs) and len(actual) == len(outputs) and actual == expected
    except Exception:
        return False


def mark_completed(marker: Path, signature: str, outputs: list[Path], detail: dict[str, Any]) -> None:
    json_write(marker, {
        "status": "COMPLETE",
        "signature": signature,
        "outputs": output_hashes(outputs),
        "detail": detail,
    })


def require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{label}不存在：{path}")
    return path.resolve()


def require_dir(path: Path, label: str) -> Path:
    if not path.is_dir():
        raise FileNotFoundError(f"{label}目录不存在：{path}")
    return path.resolve()


def package_root() -> Path:
    return Path(__file__).resolve().parents[1]


def current_python() -> str:
    return sys.executable
