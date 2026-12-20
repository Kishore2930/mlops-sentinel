"""File-backed Model Registry with SHA-256 checksums, canary routing, and instant rollback."""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ModelRegistry:
    """Thread-safe local JSON model registry tracking active, canary, and archived versions."""

    def __init__(self, root_dir: str | Path = "registry") -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root_dir / "manifest.json"
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = {}
        if not self.manifest_path.exists():
            self._write_manifest(
                {
                    "active_version": None,
                    "previous_active_version": None,
                    "canary_version": None,
                    "canary_ratio": 0.0,
                    "models": {},
                }
            )

    def _read_manifest(self) -> dict[str, Any]:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def _write_manifest(self, manifest: dict[str, Any]) -> None:
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tmp.replace(self.manifest_path)

    @staticmethod
    def _sha256(content: bytes) -> str:
        return hashlib.sha256(content).hexdigest()

    def register(
        self,
        artifact: dict[str, Any],
        version: str | None = None,
        promote_to: str | None = "active",
    ) -> dict[str, Any]:
        with self._lock:
            manifest = self._read_manifest()
            if version is None:
                next_num = len(manifest["models"]) + 1
                version = f"v{next_num}.0.0"

            artifact_path = self.root_dir / f"model_{version}.json"
            payload = {
                **artifact,
                "version": version,
                "registered_at": datetime.now(timezone.utc).isoformat(),
            }
            encoded = json.dumps(payload, indent=2).encode("utf-8")
            artifact_path.write_bytes(encoded)
            checksum = self._sha256(encoded)

            entry = {
                "version": version,
                "file": artifact_path.name,
                "sha256": checksum,
                "algorithm": artifact["algorithm"],
                "metrics": artifact["metrics"],
                "registered_at": payload["registered_at"],
                "stage": "archived",
            }
            manifest["models"][version] = entry
            self._cache[version] = payload

            if promote_to == "active":
                prev = manifest.get("active_version")
                if prev and prev != version:
                    manifest["previous_active_version"] = prev
                    if prev in manifest["models"]:
                        manifest["models"][prev]["stage"] = "archived"
                manifest["active_version"] = version
                entry["stage"] = "active"
            elif promote_to == "canary":
                old_canary = manifest.get("canary_version")
                if old_canary and old_canary in manifest["models"] and old_canary != version:
                    manifest["models"][old_canary]["stage"] = "archived"
                manifest["canary_version"] = version
                manifest["canary_ratio"] = manifest.get("canary_ratio") or 0.2
                entry["stage"] = "canary"

            self._write_manifest(manifest)
            return entry

    def promote(self, version: str, stage: str = "active", canary_ratio: float = 0.2) -> dict[str, Any]:
        if stage not in {"active", "canary"}:
            raise ValueError("stage must be 'active' or 'canary'")
        with self._lock:
            manifest = self._read_manifest()
            if version not in manifest["models"]:
                raise KeyError(f"Model version '{version}' not found")

            if stage == "active":
                prev = manifest.get("active_version")
                if prev and prev != version:
                    manifest["previous_active_version"] = prev
                    if prev in manifest["models"]:
                        manifest["models"][prev]["stage"] = "archived"
                if manifest.get("canary_version") == version:
                    manifest["canary_version"] = None
                    manifest["canary_ratio"] = 0.0
                manifest["active_version"] = version
                manifest["models"][version]["stage"] = "active"
            else:
                old_canary = manifest.get("canary_version")
                if old_canary and old_canary in manifest["models"] and old_canary != version:
                    manifest["models"][old_canary]["stage"] = "archived"
                manifest["canary_version"] = version
                manifest["canary_ratio"] = max(0.0, min(1.0, float(canary_ratio)))
                manifest["models"][version]["stage"] = "canary"

            self._write_manifest(manifest)
            return manifest

    def rollback(self) -> dict[str, Any]:
        with self._lock:
            manifest = self._read_manifest()
            prev = manifest.get("previous_active_version")
            curr = manifest.get("active_version")
            if not prev or prev not in manifest["models"]:
                raise RuntimeError("No previous active model version available for rollback")

            manifest["active_version"] = prev
            manifest["previous_active_version"] = curr
            manifest["canary_version"] = None
            manifest["canary_ratio"] = 0.0
            manifest["models"][prev]["stage"] = "active"
            if curr and curr in manifest["models"]:
                manifest["models"][curr]["stage"] = "archived"
            self._write_manifest(manifest)
            return manifest

    def get_manifest(self) -> dict[str, Any]:
        with self._lock:
            return self._read_manifest()

    def load_artifact(self, version: str) -> dict[str, Any]:
        with self._lock:
            if version in self._cache:
                return self._cache[version]
            manifest = self._read_manifest()
            if version not in manifest["models"]:
                raise KeyError(f"Model version '{version}' not found")
            entry = manifest["models"][version]
            path = self.root_dir / entry["file"]
            raw = path.read_bytes()
            if self._sha256(raw) != entry["sha256"]:
                raise RuntimeError(f"Integrity check failed for model '{version}' (SHA-256 mismatch)")
            artifact = json.loads(raw.decode("utf-8"))
            self._cache[version] = artifact
            return artifact
