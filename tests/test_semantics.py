import torch

from passcritic.semantics import Phase, Verdict, compose_verdict, set_level_failure_verdict, verdict_posterior


def test_priority_rule():
    assert compose_verdict(Phase.PAST, True) is Verdict.REDUNDANT
    assert compose_verdict(Phase.FUTURE, True) is Verdict.PREMATURE
    assert compose_verdict(Phase.FRONTIER, False) is Verdict.INFEASIBLE
    assert compose_verdict(Phase.FRONTIER, True) is Verdict.PROGRESSING


def test_posterior_is_a_distribution():
    post = verdict_posterior(torch.randn(5, 3), torch.randn(5))
    assert torch.allclose(post.verdict.sum(-1), torch.ones(5))
    assert torch.allclose(post.p_progress, post.verdict[:, 0])
    assert len(post.hard) == 5


def test_failure_tie_order_prefers_infeasible():
    probs = torch.tensor([[0.0, 0.5, 0.0, 0.5]])  # premature == infeasible
    assert set_level_failure_verdict(probs) is Verdict.INFEASIBLE
    probs = torch.tensor([[0.1, 0.2, 0.6, 0.1]])
    assert set_level_failure_verdict(probs) is Verdict.REDUNDANT
