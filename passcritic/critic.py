"""Pass-Critic network (Eq. 3) and its training objective (App. D.4).

PassCritic = (g_rho, g_f, g_s, g_r) o h: a shared 3 x 256 GELU MLP trunk h
followed by the phase head (past / frontier / future), the feasibility head,
the rank head, and the recovery-risk head.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .features import FEATURE_DIM, CandidateEncoder, DecisionInputs
from .semantics import Phase, VerdictPosterior, verdict_posterior


@dataclass
class CriticOutput:
    phase_logits: Tensor  # [K, 3]
    feasibility_logit: Tensor  # [K]
    rank: Tensor  # [K]  s_k
    risk_logit: Tensor  # [K]

    @property
    def risk(self) -> Tensor:
        return torch.sigmoid(self.risk_logit)

    @property
    def posterior(self) -> VerdictPosterior:
        return verdict_posterior(self.phase_logits, self.feasibility_logit)


class PassCritic(nn.Module):
    def __init__(self, hidden: int = 256, depth: int = 3):
        super().__init__()
        self.encoder = CandidateEncoder()
        layers, width = [], FEATURE_DIM
        for _ in range(depth):
            layers += [nn.Linear(width, hidden), nn.GELU()]
            width = hidden
        self.trunk = nn.Sequential(*layers)
        self.phase_head = nn.Linear(hidden, 3)
        self.feasibility_head = nn.Linear(hidden, 1)
        self.rank_head = nn.Linear(hidden, 1)
        self.risk_head = nn.Linear(hidden, 1)

    def forward_features(self, x: Tensor) -> CriticOutput:
        h = self.trunk(x)
        return CriticOutput(self.phase_head(h), self.feasibility_head(h).squeeze(-1),
                            self.rank_head(h).squeeze(-1), self.risk_head(h).squeeze(-1))

    def forward(self, inputs: DecisionInputs) -> CriticOutput:
        return self.forward_features(self.encoder(inputs))

    @torch.no_grad()
    def score(self, inputs: DecisionInputs) -> CriticOutput:
        self.eval()
        device = next(self.parameters()).device
        return self(inputs.to(device))


# ---------------------------------------------------------------- training
@dataclass
class CriticLabels:
    """Targets for one candidate set ([K] each).

    rank: counterfactual success of executing the candidate and continuing with
          the anchor policy (offline counterfactual evaluation).
    phase: past / frontier / future relation of the stage the candidate targets
           (from predicate transitions; synthetic perturbations add hard cases).
    feasible: whether a frontier-targeting candidate realizes its transition.
    risk: whether executing the candidate loses an episode that the anchor path wins.
    """

    rank: Tensor
    phase: Tensor
    feasible: Tensor
    risk: Tensor

    def to(self, device) -> "CriticLabels":
        return CriticLabels(*(getattr(self, f).to(device) for f in self.__dataclass_fields__))


@dataclass
class LossWeights:
    rank: float = 1.0
    phase: float = 1.0
    feasibility: float = 1.0
    risk: float = 0.5


def critic_loss(out: CriticOutput, y: CriticLabels, w: LossWeights = LossWeights()) -> dict[str, Tensor]:
    """Listwise (ListNet) ranking loss plus phase, feasibility, and risk losses."""

    target = y.rank.float()
    if target.sum() > 0:
        rank = -(target / target.sum() * F.log_softmax(out.rank, dim=0)).sum()
    else:  # no success-reaching candidate: no ranking signal in this group
        rank = out.rank.sum() * 0.0
    phase = F.cross_entropy(out.phase_logits, y.phase.long())
    frontier = y.phase.long() == int(Phase.FRONTIER)
    feas = (F.binary_cross_entropy_with_logits(out.feasibility_logit[frontier], y.feasible[frontier].float())
            if frontier.any() else out.feasibility_logit.sum() * 0.0)
    risk = F.binary_cross_entropy_with_logits(out.risk_logit, y.risk.float())
    total = w.rank * rank + w.phase * phase + w.feasibility * feas + w.risk * risk
    return {"total": total, "rank": rank, "phase": phase, "feasibility": feas, "risk": risk}


def save_critic(model: PassCritic, path: str, **meta) -> None:
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_critic(path: str, device: str = "cpu") -> tuple[PassCritic, dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    model = PassCritic().to(device)
    model.load_state_dict(payload["state_dict"])
    return model.eval(), payload.get("meta", {})
