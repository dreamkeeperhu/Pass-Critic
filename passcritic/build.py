"""Construct the system from a YAML config (see configs/)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from .calibration import Thresholds
from .controller import Controller, ControllerConfig
from .critic import load_critic
from .dag import load_dags
from .envs.base import make_benchmark
from .features import ActionNormalizer
from .memory import MemoryConfig, OfflineStore
from .policy import CandidateSampler, OpenPIPolicy
from .progress import ClipBackbone, FrontierTracker, ProgressEstimator


def load_config(path: str, overrides: list[str] | None = None) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:  # dotted.key=value
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return cfg


def build_benchmark(cfg):
    return make_benchmark(cfg["benchmark"]["name"], **cfg["benchmark"].get("kwargs", {}))


def build_policy(cfg, env):
    p = cfg["policy"]
    if p["type"] == "openpi":
        return OpenPIPolicy(p["config_name"], p["checkpoint_dir"], action_dim=env.action_dim,
                            action_horizon=p.get("action_horizon", 50))
    if p["type"] == "toy":
        from .envs.toy import ToyPolicy
        return ToyPolicy(env.n, env.horizon)
    raise ValueError(p["type"])


def build_vision(cfg):
    if cfg.get("clip") == "toy":
        from .envs.toy import ToyVision
        return ToyVision()
    return ClipBackbone(cfg.get("clip", "openai/clip-vit-base-patch32"), device=cfg.get("device", "cuda"))


def build_estimator(cfg) -> ProgressEstimator:
    est = ProgressEstimator()
    path = cfg.get("progress_estimator")
    if path and Path(path).exists():
        est.load_state_dict(torch.load(path, map_location="cpu")["state_dict"])
    return est.eval()


def build_controller(cfg, env, *, vision=None, policy=None) -> tuple[Controller, dict]:
    vision = vision or build_vision(cfg)
    policy = policy or build_policy(cfg, env)
    estimator = build_estimator(cfg)
    sampler = CandidateSampler(policy, cfg.get("num_candidates", 8), cfg.get("num_families", 4),
                               cfg.get("family_correlation", 0.5), cfg.get("seed", 0))
    ccfg = ControllerConfig(**cfg.get("controller", {}))
    critic, meta = (None, {})
    if ccfg.mode not in ("greedy", "constant_anchor", "random"):
        critic, meta = load_critic(cfg["critic"], cfg.get("device", "cuda"))
    norm = ActionNormalizer.from_dict(meta["normalizer"]) if "normalizer" in meta else ActionNormalizer(
        np.zeros(env.action_dim, np.float32), np.ones(env.action_dim, np.float32), tuple(env.gripper_channels))
    thresholds, scalar_tau = None, 0.0
    if cfg.get("thresholds") and Path(cfg["thresholds"]).exists():
        thresholds = Thresholds.from_json(Path(cfg["thresholds"]).read_text())
        scalar_file = Path(cfg["thresholds"].replace(".json", "_scalar.json"))
        if scalar_file.exists():
            scalar_tau = Thresholds.from_json(scalar_file.read_text()).tau
    memory = OfflineStore(MemoryConfig(**cfg.get("memory", {"enabled": False})))
    dags = load_dags(cfg["dags"]) if cfg.get("dags") else {}
    controller = Controller(ccfg, critic=critic, thresholds=thresholds, sampler=sampler,
                            tracker_factory=lambda dag: FrontierTracker(dag, estimator, vision),
                            vision=vision, normalizer=norm, memory=memory, scalar_tau=scalar_tau)
    return controller, dags


def dump_json(obj, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2))
