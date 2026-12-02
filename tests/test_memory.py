import numpy as np

from passcritic.memory import MemoryConfig, MemoryRecord, OfflineStore, OnlineBuffer


def rec(stage, family, summary, outcome, decision=0):
    return MemoryRecord("t", 0, decision, stage, family, 0, list(summary), "progressing", [1, 0, 0, 0], 0.0, 0.0, outcome)


def test_consolidation_dedups_by_stage_and_family():
    store, buf = OfflineStore(MemoryConfig()), OnlineBuffer()
    buf.write(rec("grasp", 0, [1, 0], 0.25, 0))
    buf.write(rec("grasp", 0, [1, 0.1], 0.0, 1))
    buf.write(rec("grasp", 1, [0, 1], 0.25, 2))
    assert store.consolidate(buf) == 2 and not buf.records
    assert {r.count for r in store.active["t"]} == {1, 2}


def test_window_and_archive():
    store, buf = OfflineStore(MemoryConfig(active_window=2)), OnlineBuffer()
    for fam in range(3):
        buf.write(rec("s", fam, [1, fam], 0.1))
    store.consolidate(buf)
    assert len(store.active["t"]) == 2 and len(store.archive["t"]) == 1


def test_phase_aligned_top4_and_features():
    store, buf = OfflineStore(MemoryConfig()), OnlineBuffer()
    for fam in range(4):
        buf.write(rec("grasp", fam, [1, fam], 0.2))
    buf.write(rec("place", 0, [1, 0], 0.2))
    store.consolidate(buf)
    r = store.retrieve("t", ["grasp"], np.array([1.0, 0.0], np.float32))
    assert len(r.records) == 4 and all(x.stage == "grasp" for x in r.records)
    assert r.similarity == sorted(r.similarity, reverse=True)
    f = store.alignment_features(r, family=0)
    assert f.shape == (24,) and f[-1] == 1.0
    empty = store.retrieve("t", ["verify"], np.array([1.0, 0.0], np.float32))
    assert not store.alignment_features(empty, 0).any()
    off = OfflineStore(MemoryConfig(enabled=False))
    assert off.family_weights("t", ["grasp"], 4) is None


def test_generation_bias_prefers_productive_family():
    store, buf = OfflineStore(MemoryConfig()), OnlineBuffer()
    buf.write(rec("grasp", 0, [1, 0], 0.5))
    buf.write(rec("grasp", 1, [0, 1], -0.25))
    store.consolidate(buf)
    w = store.family_weights("t", ["grasp"], 3)
    assert np.isclose(w.sum(), 1.0) and w[0] > w[2] > w[1]
