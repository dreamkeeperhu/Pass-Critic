import json

import pytest

from passcritic.dag import DagError, Stage, TaskDAG, dag_agreement, extract_dag, parse_dag, repair_dag


def dual_arm():
    stages = tuple(Stage(s, s.replace("_", " ")) for s in ("left_approach", "right_approach", "lift", "verify"))
    edges = (("left_approach", "lift"), ("right_approach", "lift"), ("lift", "verify"))
    return TaskDAG(stages, edges, "lift_pot", "lift the pot with both arms")


def test_frontier_follows_eq1():
    dag = dual_arm()
    assert dag.frontier([]) == ("left_approach", "right_approach")
    assert dag.frontier(["left_approach"]) == ("right_approach",)
    assert dag.frontier(["left_approach", "right_approach"]) == ("lift",)
    assert dag.relation("verify", ["left_approach"]) == 2
    assert dag.relation("left_approach", ["left_approach"]) == 0


def test_cycle_rejected():
    with pytest.raises(DagError):
        TaskDAG((Stage("a", "a"), Stage("b", "b")), (("a", "b"), ("b", "a")))


def test_two_pass_extraction_compresses_oversized_draft():
    big = {"nodes": [{"id": f"n{i}", "description": f"step {i}"} for i in range(9)], "edges": []}
    small = {"nodes": [{"id": "approach", "description": "approach"}, {"id": "grasp", "description": "grasp"}],
             "edges": [["approach", "grasp"]]}
    replies = iter([json.dumps(big), json.dumps(small)])
    dag, trace = extract_dag(lambda system, user: next(replies), task="t", instruction="pick it up")
    assert trace["source"] == "second_pass" and dag.ids == ("approach", "grasp")


def test_repair_drops_bad_edges():
    dag = repair_dag('{"nodes":[{"id":"a","description":"a"},{"id":"b","description":"b"}],'
                     '"edges":[["a","b"],["b","a"],["a","zzz"]]}')
    assert dag.edges == (("a", "b"),)


def test_agreement_identity():
    dag = dual_arm()
    score = dag_agreement(dag, dag)
    assert score["stage_set"] == 1.0 and score["ordering"] == 1.0 and score["exact"]
    assert parse_dag(json.dumps(dag.to_dict())).ids == dag.ids
