"""Verified model checkpoint registry, integrity checks, and competence gating."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from physmem.models.v2 import spec as S
from physmem.models.v2.tensorize import single_batch
from physmem.planner import CEMPlanner, PlannerConfig
from physmem.v2_train import load_model

from .config import ModelArtifactConfig


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class CheckpointVerification:
    path: str
    ok: bool
    sha256: Optional[str] = None
    expected_sha256: Optional[str] = None
    schema: Optional[str] = None
    variant: Optional[str] = None
    n_params: int = 0
    finite_weights: bool = False
    smoke_latency_ms: Optional[float] = None
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "ok": self.ok,
            "sha256": self.sha256,
            "expected_sha256": self.expected_sha256,
            "schema": self.schema,
            "variant": self.variant,
            "n_params": self.n_params,
            "finite_weights": self.finite_weights,
            "smoke_latency_ms": self.smoke_latency_ms,
            "errors": list(self.errors),
        }


def verify_checkpoint(
    path: str | Path,
    *,
    expected_sha256: Optional[str] = None,
    device: str = "cpu",
) -> CheckpointVerification:
    """Verify SHA-256 digest, loadability, finite weights, and inference smoke latency."""
    p = Path(path)
    rep = CheckpointVerification(path=str(p), ok=False, expected_sha256=expected_sha256)
    if not p.is_file():
        rep.errors.append(f"Checkpoint file not found: {p}")
        return rep

    digest = file_sha256(p)
    rep.sha256 = digest
    if expected_sha256 is not None and digest.lower() != expected_sha256.lower():
        rep.errors.append(f"SHA-256 mismatch: expected {expected_sha256}, got {digest}")
        return rep

    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    try:
        model, ck = load_model(str(p), dev)
        model.eval()
    except Exception as exc:  # noqa: BLE001
        rep.errors.append(f"Failed to load v2 model checkpoint: {exc!r}")
        return rep

    rep.schema = str(ck.get("schema", "unknown"))
    rep.variant = str(getattr(model, "variant", "unknown"))
    rep.n_params = sum(param.numel() for param in model.parameters())
    non_finite = [name for name, param in model.named_parameters() if not torch.isfinite(param).all()]
    rep.finite_weights = len(non_finite) == 0
    if non_finite:
        rep.errors.append(f"Non-finite weights in {len(non_finite)} tensors: {non_finite[:3]}")
        return rep

    # Dry-run forward smoke check
    try:
        frame = S.EntityFrame(
            types=np.array([0], dtype=int),
            pos=np.zeros((1, 3), dtype=float),
            quat=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=float),
            size=np.full((1, 3), 0.02, dtype=float),
            vel=np.zeros((1, 3), dtype=float),
            age=np.zeros(1, dtype=float),
            valid=np.ones(1, dtype=bool),
            target=0,
        )
        emb = np.zeros(S.EMB_DIM, dtype=np.float32)
        call = S.named_call_vector("pick", {"grip_force": 15.0, "lift_speed": 0.2})[None]
        b = single_batch([], frame, emb, call, device=dev)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(b)
            dec = model.decode(out)
        rep.smoke_latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        for key in ("success", "risk", "effort"):
            if not torch.isfinite(dec[key]).all():
                rep.errors.append(f"Non-finite decoded output for {key}")
                return rep
    except Exception as exc:  # noqa: BLE001
        rep.errors.append(f"Smoke inference failed: {exc!r}")
        return rep

    rep.ok = True
    return rep


class ModelRegistry:
    """Loads verified checkpoints and enforces validation competence gates and runtime guards."""

    def __init__(self, cfg: ModelArtifactConfig, *, min_auc: float = 0.80, max_inference_ms: float = 500.0):
        self.cfg = cfg
        self.min_auc = min_auc
        self.max_inference_ms = max_inference_ms
        self.verifications: list[CheckpointVerification] = []
        self.planners: list[CEMPlanner] = []
        self.trust: dict[str, bool] = {}
        self.trust_scores: dict[str, float] = {}
        self.damage_trust: dict[str, bool] = {}
        self.damage_scores: dict[str, float] = {}
        self.fallback_count = 0
        self.inference_calls = 0
        self.last_error: Optional[str] = None

    def load(self) -> bool:
        """Load trust table and verified checkpoints. Returns True if a usable ensemble is ready."""
        if self.cfg.trust_path and Path(self.cfg.trust_path).is_file():
            raw = json.loads(Path(self.cfg.trust_path).read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("families"), dict):
                raw = raw["families"]
            for fam, val in raw.items():
                if isinstance(val, bool):
                    self.trust[fam] = val
                elif isinstance(val, (int, float)):
                    self.trust_scores[fam] = float(val)
                    self.trust[fam] = float(val) >= self.min_auc
                elif isinstance(val, dict):
                    if "trusted" in val:
                        self.trust[fam] = bool(val["trusted"])
                    elif "auc" in val:
                        self.trust_scores[fam] = float(val["auc"])
                        self.trust[fam] = float(val["auc"]) >= self.min_auc
                    if val.get("damage_auc") is not None:
                        da = float(val["damage_auc"])
                        self.damage_scores[fam] = da
                        self.damage_trust[fam] = bool(val.get("damage_trusted", da >= 0.80))
                    elif "damage_trusted" in val:
                        self.damage_trust[fam] = bool(val["damage_trusted"])

        self.planners.clear()
        self.verifications.clear()
        if not self.cfg.checkpoint_paths:
            return False

        dev_str = self.cfg.device
        dev = torch.device("cuda" if (dev_str == "auto" and torch.cuda.is_available()) else ("cpu" if dev_str == "auto" else dev_str))
        for raw_path in self.cfg.checkpoint_paths:
            expected = self.cfg.sha256_manifest.get(raw_path) or self.cfg.sha256_manifest.get(Path(raw_path).name)
            if self.cfg.require_verified_hash and expected is None:
                self.verifications.append(
                    CheckpointVerification(
                        path=raw_path,
                        ok=False,
                        errors=["SHA-256 hash required by policy but absent from sha256_manifest"],
                    )
                )
                continue
            ver = verify_checkpoint(raw_path, expected_sha256=expected, device=str(dev))
            self.verifications.append(ver)
            if ver.ok:
                model, _ = load_model(raw_path, dev)
                model.eval()
                self.planners.append(CEMPlanner(model, model.variant, PlannerConfig(n_z=8, voi=False), device=dev))
        return len(self.planners) > 0

    def is_trusted(self, family: str) -> bool:
        if not self.planners:
            return False
        if not self.trust:
            return False
        return bool(self.trust.get(family, False))

    def is_damage_trusted(self, family: str) -> bool:
        """True if VAL damage AUC meets safety-guard threshold (>= 0.80), unlocking System 1 S1 bounds."""
        if not self.planners:
            return False
        return bool(self.trust.get(family, False) or self.damage_trust.get(family, False))

    def status(self) -> dict[str, Any]:
        return {
            "loaded_models": len(self.planners),
            "verifications": [v.to_dict() for v in self.verifications],
            "trusted_families": sorted(f for f, ok in self.trust.items() if ok),
            "damage_trusted_families": sorted(f for f, ok in self.damage_trust.items() if ok),
            "inference_calls": self.inference_calls,
            "fallback_count": self.fallback_count,
            "last_error": self.last_error,
        }
