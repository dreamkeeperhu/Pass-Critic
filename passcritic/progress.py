"""CLIP backbone, progress estimator Phi, and frontier tracking (Sec. 3.2, App. D.5).

For each stage, Phi scores completion from three CLIP ViT-B/32 embeddings:
the current image (averaged over views), its difference from the reference view
(the first frame after reset), and the text embedding of the combined
task--stage description. The 3 x 512 = 1536 features pass through a
1536 -> 256 -> 1 MLP with a sigmoid output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn

from .dag import TaskDAG

CLIP_DIM = 512  # projected image / text embedding of ViT-B/32
CLIP_TOKEN_DIM = 768  # width of the final-layer patch tokens


class ClipBackbone:
    """Frozen CLIP ViT-B/32 used by the progress estimator and the critic."""

    def __init__(self, model: str = "openai/clip-vit-base-patch32", device: str = "cuda"):
        from transformers import CLIPModel, CLIPProcessor

        self.device = device
        self.processor = CLIPProcessor.from_pretrained(model)
        self.model = CLIPModel.from_pretrained(model).to(device).eval()
        self._text_cache: dict[str, Tensor] = {}

    @torch.inference_mode()
    def encode_views(self, views: Sequence[np.ndarray]) -> tuple[Tensor, Tensor]:
        """Return (pooled embeddings [V, 512], patch tokens [V, 49, 768]) for RGB views."""

        inputs = self.processor(images=list(views), return_tensors="pt").to(self.device)
        out = self.model.vision_model(pixel_values=inputs["pixel_values"])
        pooled = self.model.visual_projection(out.pooler_output)
        tokens = out.last_hidden_state[:, 1:, :]  # drop CLS, keep patch tokens
        return _l2(pooled).float().cpu(), tokens.float().cpu()

    @torch.inference_mode()
    def encode_text(self, texts: Sequence[str]) -> Tensor:
        missing = [t for t in texts if t not in self._text_cache]
        if missing:
            inputs = self.processor(text=missing, return_tensors="pt", padding=True, truncation=True).to(self.device)
            emb = _l2(self.model.get_text_features(**inputs)).float().cpu()
            self._text_cache.update(dict(zip(missing, emb)))
        return torch.stack([self._text_cache[t] for t in texts])


def stage_text(instruction: str, stage_description: str) -> str:
    return f"{instruction.strip()} Stage: {stage_description.strip()}"


class ProgressEstimator(nn.Module):
    """Per-stage completion probability from 1536-D CLIP features."""

    def __init__(self, hidden: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(3 * CLIP_DIM, hidden), nn.GELU(), nn.Linear(hidden, 1))

    @staticmethod
    def features(current: Tensor, reference: Tensor, stage_text_emb: Tensor) -> Tensor:
        """current/reference: [V, 512] view embeddings; stage_text_emb: [S, 512] -> [S, 1536]."""

        cur = current.mean(dim=0)
        diff = cur - reference.mean(dim=0)
        num_stages = stage_text_emb.shape[0]
        return torch.cat((cur.expand(num_stages, -1), diff.expand(num_stages, -1), stage_text_emb), dim=-1)

    def forward(self, features: Tensor) -> Tensor:
        return self.mlp(features).squeeze(-1)  # logits

    def completion_probs(self, current: Tensor, reference: Tensor, stage_text_emb: Tensor) -> Tensor:
        with torch.no_grad():
            return torch.sigmoid(self(self.features(current, reference, stage_text_emb)))


@dataclass
class ProgressState:
    """Output of one frontier update at decision point t."""

    completed: tuple[str, ...]
    frontier: tuple[str, ...]
    stage_probs: dict[str, float]

    @property
    def stage(self) -> str | None:
        """The active frontier stage (first in DAG order), used for prompts and memory."""

        return self.frontier[0] if self.frontier else None

    @property
    def done(self) -> bool:
        return not self.frontier


class FrontierTracker:
    """Maps an observation to S_t = Phi(o_t) and the frontier z_t of the task DAG."""

    def __init__(self, dag: TaskDAG, estimator: ProgressEstimator, clip: ClipBackbone, threshold: float = 0.5):
        self.dag, self.estimator, self.clip, self.threshold = dag, estimator, clip, threshold
        texts = [stage_text(dag.instruction, s.description) for s in dag.stages]
        self.stage_emb = clip.encode_text(texts)
        self.reference: Tensor | None = None

    def reset(self, views: Sequence[np.ndarray], current: Tensor | None = None) -> ProgressState:
        """Store the first frame after reset as the reference view."""

        self.reference = current if current is not None else self.clip.encode_views(views)[0]
        return self.update(views, current=self.reference)

    def update(self, views: Sequence[np.ndarray], current: Tensor | None = None) -> ProgressState:
        if self.reference is None:
            raise RuntimeError("call reset() at the start of every episode")
        if current is None:
            current, _ = self.clip.encode_views(views)
        probs = self.estimator.completion_probs(current, self.reference, self.stage_emb).tolist()
        return state_from_probs(self.dag, dict(zip(self.dag.ids, probs)), self.threshold)


def state_from_probs(dag: TaskDAG, probs: dict[str, float], threshold: float = 0.5) -> ProgressState:
    """Threshold per-stage probabilities and close S_t under prerequisites.

    A stage judged complete implies its prerequisites were satisfied, so its
    ancestors are added to S_t. Stages are not latched across decisions, which
    lets the frontier move back when the scene is disturbed (Figure 1).
    """

    completed = {sid for sid, p in probs.items() if p >= threshold}
    for sid in list(completed):
        completed |= dag.ancestors(sid)
    ordered = tuple(s for s in dag.ids if s in completed)
    return ProgressState(ordered, dag.frontier(completed), dict(probs))


def _l2(x: Tensor) -> Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)
