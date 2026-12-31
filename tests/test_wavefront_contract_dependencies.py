"""Contract readiness for explicitly registered wavefront dependencies."""
from pact.schemas import ComponentContract, DecompositionTree
from pact.wavefront import WavefrontScheduler
from tests.test_wavefront import _make_tree


def _tree(root: str, leaves: list[str]) -> DecompositionTree:
    return _make_tree([(root, "", leaves)] + [(cid, root, []) for cid in leaves])


def test_dependent_contract_runs_alongside_prerequisite_tests():
    tree = _tree("tray", ["tag", "glaze", "clay"])
    ws = WavefrontScheduler(tree, max_concurrent=10)
    ws.set_dependencies("glaze", ["clay"])

    assert ws.compute_ready_set() == [
        ("clay", "contract"), ("tag", "contract"), ("tray", "contract"),
    ]

    ws.advance("clay", "contract")
    assert ws.compute_ready_set() == [
        ("glaze", "contract"),
        ("tag", "contract"),
        ("clay", "test"),
        ("tray", "contract"),
    ]


def test_contract_waits_for_all_prerequisites():
    tree = _tree("root", ["bind", "print", "fold"])
    ws = WavefrontScheduler(tree, max_concurrent=10)
    ws.set_dependencies("bind", ["fold", "print"])

    ws.advance("fold", "contract")
    assert ws.compute_ready_set() == [
        ("print", "contract"), ("fold", "test"), ("root", "contract"),
    ]

    ws.advance("print", "contract")
    assert ws.compute_ready_set() == [
        ("bind", "contract"),
        ("fold", "test"),
        ("print", "test"),
        ("root", "contract"),
    ]


def test_contract_chain_releases_one_leaf_at_a_time():
    tree = _tree("root", ["ship", "pack", "cut"])
    ws = WavefrontScheduler(tree, max_concurrent=10)
    ws.set_dependencies("ship", ["pack"])
    ws.set_dependencies("pack", ["cut"])

    assert ws.compute_ready_set() == [("cut", "contract"), ("root", "contract")]

    ws.advance("cut", "contract")
    assert ws.compute_ready_set() == [
        ("pack", "contract"), ("cut", "test"), ("root", "contract"),
    ]

    ws.advance("pack", "contract")
    assert ws.compute_ready_set() == [
        ("ship", "contract"),
        ("cut", "test"),
        ("pack", "test"),
        ("root", "contract"),
    ]

    # Pack can finish its tests, but its implementation still waits for cut.
    ws.advance("pack", "test")
    assert ws.compute_ready_set() == [
        ("ship", "contract"), ("cut", "test"), ("root", "contract"),
    ]


def test_blocked_contract_does_not_take_the_only_slot():
    tree = _tree("root", ["amber", "zinc"])
    ws = WavefrontScheduler(tree, max_concurrent=1)
    ws.set_dependencies("amber", ["zinc"])

    assert ws.compute_ready_set() == [("zinc", "contract")]
    ws.advance("zinc", "contract")
    assert ws.compute_ready_set() == [("amber", "contract")]


def test_registering_dependency_changes_the_next_ready_set():
    tree = _tree("root", ["carve", "stamp"])
    # Only set_dependencies registers the edge with the scheduler.
    tree.nodes["stamp"].contract = ComponentContract(
        component_id="stamp", name="stamp", description="Stamp", dependencies=["carve"],
    )
    ws = WavefrontScheduler(tree, max_concurrent=10)
    assert ws.compute_ready_set() == [
        ("carve", "contract"), ("stamp", "contract"), ("root", "contract"),
    ]

    ws.set_dependencies("stamp", ["carve"])
    assert ws.compute_ready_set() == [("carve", "contract"), ("root", "contract")]

    ws.advance("carve", "contract")
    assert ws.compute_ready_set() == [
        ("stamp", "contract"), ("carve", "test"), ("root", "contract"),
    ]


def test_parent_contract_waits_only_for_registered_dependencies_in_tree():
    tree = _tree("album", ["cover", "page"])
    ws = WavefrontScheduler(tree, max_concurrent=10)
    ws.set_dependencies("album", ["ink", "cover"])

    assert ws.compute_ready_set() == [("cover", "contract"), ("page", "contract")]

    ws.advance("cover", "contract")
    assert ws.compute_ready_set() == [
        ("page", "contract"), ("cover", "test"), ("album", "contract"),
    ]


def test_attached_contract_does_not_count_as_completion():
    tree = _tree("root", ["label", "paper", "dye"])
    tree.nodes["dye"].contract = ComponentContract(
        component_id="dye", name="dye", description="Dye",
    )
    ws = WavefrontScheduler(tree, max_concurrent=10)
    ws.set_dependencies("label", ["dye", "paper"])
    for phase in ("contract", "test", "implement"):
        ws.advance("paper", phase)

    assert ws.compute_ready_set() == [("dye", "contract"), ("root", "contract")]

    ws.advance("dye", "contract")
    assert ws.compute_ready_set() == [
        ("label", "contract"), ("dye", "test"), ("root", "contract"),
    ]

    # Replaying dye's contract must not requeue its tests or block label.
    ws.advance("dye", "test")
    ws.advance("dye", "contract")
    assert ws.compute_ready_set() == [
        ("label", "contract"), ("dye", "implement"), ("root", "contract"),
    ]


def test_parent_prerequisite_satisfies_dependents_in_every_later_phase():
    tree = _make_tree([
        ("root", "", ["album", "label"]),
        ("album", "root", ["page"]),
        ("page", "album", []),
        ("label", "root", []),
    ])
    ws = WavefrontScheduler(tree, max_concurrent=10)
    ws.set_dependencies("label", ["album"])
    assert ("label", "contract") not in ws.compute_ready_set()

    for phase in ("contract", "test", "implement"):
        assert ("album", phase) in ws.compute_ready_set()
        ws.advance("album", phase)
        assert ("label", "contract") in ws.compute_ready_set()

    assert ("album", "integrate") not in ws.compute_ready_set()
    for phase in ("contract", "test", "implement"):
        ws.advance("page", phase)

    for phase in ("integrate", "complete"):
        assert ("album", phase) in ws.compute_ready_set()
        ws.advance("album", phase)
        assert ("label", "contract") in ws.compute_ready_set()
