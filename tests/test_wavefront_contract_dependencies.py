"""Contract readiness for explicitly registered wavefront dependencies."""
import pytest

from pact.wavefront import WavefrontScheduler
from tests.test_wavefront import _make_tree


def _scheduler(*leaves: str, max_concurrent: int = 10) -> WavefrontScheduler:
    specs = [("root", "", list(leaves))]
    specs.extend((cid, "root", []) for cid in leaves)
    return WavefrontScheduler(_make_tree(specs), max_concurrent=max_concurrent)


def test_dependent_contract_waits_while_independent_work_starts():
    ws = _scheduler("mix", "paint", "label")
    ws.set_dependencies("paint", ["mix"])

    assert set(ws.compute_ready_set()) == {
        ("mix", "contract"), ("label", "contract"), ("root", "contract"),
    }

    ws.advance("mix", "contract")
    assert set(ws.compute_ready_set()) == {
        ("paint", "contract"), ("label", "contract"), ("mix", "test"),
        ("root", "contract"),
    }


@pytest.mark.parametrize(("first", "second"), [("mix", "dry"), ("dry", "mix")])
def test_contract_waits_for_all_prerequisite_contracts(first, second):
    ws = _scheduler("mix", "dry", "finish")
    ws.set_dependencies("finish", ["mix", "dry"])

    ws.advance(first, "contract")
    assert set(ws.compute_ready_set()) == {
        (first, "test"), (second, "contract"), ("root", "contract"),
    }

    ws.advance(second, "contract")
    assert set(ws.compute_ready_set()) == {
        ("finish", "contract"), ("mix", "test"), ("dry", "test"),
        ("root", "contract"),
    }


def test_contract_chain_releases_one_step_at_a_time():
    ws = _scheduler("mix", "paint", "label")
    ws.set_dependencies("paint", ["mix"])
    ws.set_dependencies("label", ["paint"])

    ws.advance("mix", "contract")
    assert set(ws.compute_ready_set()) == {
        ("paint", "contract"), ("mix", "test"), ("root", "contract"),
    }

    ws.advance("paint", "contract")
    assert set(ws.compute_ready_set()) == {
        ("label", "contract"), ("paint", "test"), ("mix", "test"),
        ("root", "contract"),
    }

    ws.advance("mix", "test")
    ws.advance("paint", "test")
    assert set(ws.compute_ready_set()) == {
        ("label", "contract"), ("mix", "implement"), ("root", "contract"),
    }

    ws.advance("mix", "implement")
    assert ("paint", "implement") in ws.compute_ready_set()


def test_blocked_contract_does_not_consume_concurrency_slot():
    ws = _scheduler("alpha", "zinc", max_concurrent=1)
    ws.set_dependencies("alpha", ["zinc"])

    assert ws.compute_ready_set() == [("zinc", "contract")]


def test_dependency_registered_after_ready_query_blocks_contract():
    ws = _scheduler("stamp", "carve")
    assert set(ws.compute_ready_set()) == {
        ("stamp", "contract"), ("carve", "contract"), ("root", "contract"),
    }

    ws.set_dependencies("stamp", ["carve"])
    assert set(ws.compute_ready_set()) == {
        ("carve", "contract"), ("root", "contract"),
    }

    ws.advance("carve", "contract")
    assert set(ws.compute_ready_set()) == {
        ("stamp", "contract"), ("carve", "test"), ("root", "contract"),
    }


def test_parent_contract_waits_only_for_registered_dependencies_in_tree():
    ws = _scheduler("mix", "label")
    ws.set_dependencies("root", ["pigments.catalog", "mix"])

    assert set(ws.compute_ready_set()) == {("mix", "contract"), ("label", "contract")}
    ws.advance("mix", "contract")
    assert ("root", "contract") in ws.compute_ready_set()

    ws.advance("mix", "test")
    assert ("root", "contract") in ws.compute_ready_set()
    ws.advance("mix", "implement")
    assert ("root", "contract") in ws.compute_ready_set()
