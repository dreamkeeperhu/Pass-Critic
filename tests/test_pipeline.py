"""End-to-end run on the synthetic task: collect, train, calibrate, and deploy with memory."""

import numpy as np
import torch

from passcritic.calibration import OverrideRecord, calibrate
from passcritic.controller import Controller, ControllerConfig
from passcritic.critic import PassCritic, critic_loss
from passcritic.data import CollectConfig, StageLibrary, collect_episode, group_labels, group_to_inputs
from passcritic.decision import admitted_set
from passcritic.envs.toy import ToyPolicy, ToyStages, ToyVision
from passcritic.features import FEATURE_DIM, ActionNormalizer
from passcritic.memory import MemoryConfig, OfflineStore
from passcritic.policy import CandidateSampler
from passcritic.progress import FrontierTracker, ProgressEstimator


def test_end_to_end_toy():
    torch.manual_seed(0)
    env, vision = ToyStages(), ToyVision()
    dag = env.dag()
    sampler = CandidateSampler(ToyPolicy(), num_candidates=8, num_families=4)
    norm = ActionNormalizer(np.zeros(env.action_dim, np.float32), np.ones(env.action_dim, np.float32), env.gripper_channels)
    library, store = StageLibrary(), OfflineStore(MemoryConfig())
    groups = []
    for ep in range(3):
        groups += collect_episode(env, dag, "toy_chain", 100 + ep, sampler=sampler, vision=vision, norm=norm,
                                  library=library, store=store, cfg=CollectConfig(max_decisions=6, continuation_decisions=6),
                                  episode=ep)
    assert groups and groups[0]["view_tokens"].shape[1:] == (49, 768)

    critic = PassCritic()
    opt = torch.optim.AdamW(critic.parameters(), lr=1e-3)
    for g in groups:
        out = critic(group_to_inputs(g, norm))
        assert critic.encoder(group_to_inputs(g, norm)).shape[-1] == FEATURE_DIM == 416
        loss = critic_loss(out, group_labels(g))["total"]
        opt.zero_grad()
        loss.backward()
        opt.step()

    records = []
    for g in groups:
        out = critic.score(group_to_inputs(g, norm))
        records.append(OverrideRecord(str(g["episode"]), 0.0, False))
        adm = admitted_set(out, calibrate(records, alpha=0.5))
        if adm:
            k = max(adm, key=lambda i: float(out.rank[i]))
            m = float(out.rank[k] - out.rank[0])
            if m > 0:
                records.append(OverrideRecord(str(g["episode"]), m, bool(g["labels"]["risk"][k] > 0)))
    th = calibrate(records, alpha=0.5)

    estimator = ProgressEstimator()
    memory = OfflineStore(MemoryConfig(enabled=True))
    controller = Controller(ControllerConfig(max_decisions=12), critic=critic, thresholds=th, sampler=sampler,
                            tracker_factory=lambda d: FrontierTracker(d, estimator, vision), vision=vision,
                            normalizer=norm, memory=memory)
    memory.reset_task("toy_chain")
    for ep in range(3):
        res = controller.run_episode(env, dag, "toy_chain", seed=ep, episode=ep)
        assert res.decisions and all(d["kind"] in ("accept", "anchor") for d in res.decisions)
    assert memory.active["toy_chain"], "memory should hold consolidated records after episodes"

    for mode in ("greedy", "random", "scalar_gated", "fourway_ungated", "fourway_gated"):
        c = Controller(ControllerConfig(mode=mode, max_decisions=12), critic=critic, thresholds=th, sampler=sampler,
                       tracker_factory=lambda d: FrontierTracker(d, estimator, vision), vision=vision, normalizer=norm)
        assert c.run_episode(env, dag, "toy_chain", seed=0).decisions
