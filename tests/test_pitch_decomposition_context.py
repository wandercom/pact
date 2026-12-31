"""Shaping decisions carried into the decomposition prompt."""

from __future__ import annotations

import re

from pact.pitch_utils import build_pitch_context_for_handoff
from pact.project import ProjectManager
from pact.schemas_shaping import (
    Affordance,
    Appetite,
    Breadboard,
    Connection,
    FitCheck,
    Place,
    RabbitHole,
    RabbitHoleStatus,
    RegionMap,
    ShapingPitch,
    ShapingStatus,
)

NEGATIVE_FIT = re.compile(r"\b(?:no|not|false|doesn['’]t|fails?|exceeds?)\b", re.I)


def test_saved_light_pitch_keeps_problem_and_exclusions(tmp_path):
    project = ProjectManager(tmp_path)
    pitch = ShapingPitch(
        problem="Duplicate leaf labels",
        appetite=Appetite.small,
        no_gos=["No automatic renaming"],
        status=ShapingStatus.shaped,
    )
    project.save_pitch(pitch)
    saved = project.load_pitch()
    assert isinstance(saved, ShapingPitch)

    ctx = build_pitch_context_for_handoff(saved)
    assert "Duplicate leaf labels" in ctx
    assert "Appetite: small" in ctx
    assert "No automatic renaming" in ctx


def test_saved_problem_escapes_nul_for_cli():
    pitch = ShapingPitch.model_validate_json(
        r'{"problem":"Split records at \u0000","appetite":"small"}'
    )

    ctx = build_pitch_context_for_handoff(pitch)
    assert "\x00" not in ctx
    assert r"Problem: Split records at \u0000" in ctx
    assert "Appetite: small" in ctx


def test_handoff_preserves_literal_escapes_and_multiline_text():
    problem = r"Keep \0, \x00 and \u0000 literal" + "\nSplit at → instead"
    pitch = ShapingPitch(problem=problem, appetite=Appetite.small)

    ctx = build_pitch_context_for_handoff(pitch)
    assert problem in ctx


def test_handoff_escapes_repeated_nuls_in_nested_fields():
    pitch = ShapingPitch(
        problem="Read delimited records",
        appetite=Appetite.small,
        solution_breadboard=Breadboard(
            affordances=[Affordance(name="Split", description="A\x00\x00B")],
        ),
        no_gos=["Drop \x00"],
    )

    ctx = build_pitch_context_for_handoff(pitch)
    assert "\x00" not in ctx
    assert r"A\u0000\u0000B" in ctx
    assert r"Drop \u0000" in ctx


def test_handoff_distinguishes_opposite_delimiter_exclusions():
    forward = ShapingPitch.model_validate_json(
        r'{"problem":"Keep delimiters distinct","appetite":"small",'
        r'"no_gos":["Never convert [\u0000] to [\\u0000]"]}'
    )
    reverse = ShapingPitch.model_validate_json(
        r'{"problem":"Keep delimiters distinct","appetite":"small",'
        r'"no_gos":["Never convert [\\u0000] to [\u0000]"]}'
    )

    forward_ctx = build_pitch_context_for_handoff(forward)
    reverse_ctx = build_pitch_context_for_handoff(reverse)
    assert forward_ctx != reverse_ctx
    assert "\x00" not in forward_ctx
    assert "\x00" not in reverse_ctx
    assert r"Never convert [\u0000] to [\\u0000]" in forward_ctx
    assert r"Never convert [\\u0000] to [\u0000]" in reverse_ctx


def test_handoff_preserves_literal_only_exclusions():
    exclusion = r"Never convert [\u0000] to [\\u0000]"
    pitch = ShapingPitch(
        problem="Keep delimiters distinct",
        appetite=Appetite.small,
        no_gos=[exclusion],
    )

    ctx = build_pitch_context_for_handoff(pitch)
    assert exclusion in ctx


def test_handoff_distinguishes_nul_from_literal_in_separate_pitches():
    delimiters = ["\x00", r"\u0000", "\\" + "\x00", r"\\u0000", r"\\\u0000"]
    contexts = set()
    for delimiter in delimiters:
        pitch = ShapingPitch(
            problem="Keep delimiters distinct",
            appetite=Appetite.small,
            no_gos=[f"Keep [{delimiter}]"],
        )
        ctx = build_pitch_context_for_handoff(pitch)
        assert "\x00" not in ctx
        contexts.add(ctx)

    assert len(contexts) == len(delimiters)


def test_handoff_keeps_unrelated_backslashes_when_escaping_nul():
    exclusion = r"Keep C:\leaves\new and literal \0, \x00 and \u0001"
    pitch = ShapingPitch(
        problem="Split at \x00",
        appetite=Appetite.small,
        no_gos=[exclusion, "Keep [\\" + "\x00]", r"Keep [\\u0000]"],
    )

    ctx = build_pitch_context_for_handoff(pitch)
    assert exclusion in ctx
    assert r"Keep [\\\u0000]" in ctx
    assert r"Keep [\\\\u0000]" in ctx


def test_breadboard_keeps_affordance_without_places():
    pitch = ShapingPitch(
        problem="Rows scroll out of view",
        appetite=Appetite.small,
        solution_breadboard=Breadboard(
            affordances=[Affordance(name="Pin", description="Keep this row visible")],
        ),
    )

    ctx = build_pitch_context_for_handoff(pitch)
    assert "Pin" in ctx
    assert "Keep this row visible" in ctx


def test_rabbit_hole_keeps_mitigation_with_risk():
    pitch = ShapingPitch(
        problem="Editing interrupted",
        appetite=Appetite.small,
        rabbit_holes=[
            RabbitHole(
                description="Lost edits",
                status=RabbitHoleStatus.patched,
                mitigation="Keep a draft copy",
            ),
        ],
    )

    ctx = build_pitch_context_for_handoff(pitch)
    assert "Lost edits" in ctx
    assert "patched" in ctx
    assert "Keep a draft copy" in ctx


def test_region_keeps_responsibilities_and_annotation():
    pitch = ShapingPitch(
        problem="Leaves change order",
        appetite=Appetite.big,
        solution_region_map=RegionMap(
            regions={"Sorting": ["Compare leaves", "Break ties"]},
            annotations="Stable order",
        ),
    )

    ctx = build_pitch_context_for_handoff(pitch)
    assert "Appetite: big" in ctx
    assert "Sorting" in ctx
    assert "Compare leaves" in ctx
    assert "Break ties" in ctx
    assert "Stable order" in ctx


def test_negative_fit_check_keeps_verdict_and_notes():
    pitch = ShapingPitch(
        problem="Slow label editing",
        appetite=Appetite.small,
        fit_check=FitCheck(
            appetite=Appetite.small,
            fits=False,
            notes="Remove bulk editing",
        ),
    )

    ctx = build_pitch_context_for_handoff(pitch)
    assert "fit" in ctx.lower()
    assert NEGATIVE_FIT.search(ctx), ctx
    assert "Remove bulk editing" in ctx


def test_positive_fit_check_without_notes():
    pitch = ShapingPitch(
        problem="Slow label editing",
        appetite=Appetite.small,
        fit_check=FitCheck(appetite=Appetite.small, fits=True),
    )

    ctx = build_pitch_context_for_handoff(pitch)
    assert "fit" in ctx.lower()
    assert re.search(r"\b(?:fits|yes|true|pass(?:es)?|within)\b", ctx, re.I), ctx
    assert not NEGATIVE_FIT.search(ctx), ctx
    assert "None" not in ctx


def test_connection_keeps_description_with_endpoints_and_action():
    pitch = ShapingPitch(
        problem="Leaves need filing",
        appetite=Appetite.small,
        solution_breadboard=Breadboard(
            places=[
                Place(name="Tray", description="Waiting area"),
                Place(name="Shelf"),
            ],
            connections=[
                Connection(
                    from_place="Tray",
                    to_place="Shelf",
                    affordance="Transfer",
                    description="Move selected leaves",
                ),
            ],
        ),
    )

    ctx = build_pitch_context_for_handoff(pitch)
    assert "Waiting area" in ctx
    assert "Tray -> Shelf" in ctx
    assert "Transfer" in ctx
    assert "Move selected leaves" in ctx
    assert "None" not in ctx


def test_partial_pitch_keeps_supplied_details_without_placeholders():
    pitch = ShapingPitch(
        problem="Unfiled leaves",
        appetite=Appetite.small,
        solution_breadboard=Breadboard(
            places=[Place(name="Desk"), Place(name="Tray"), Place(name="Shelf")],
            affordances=[Affordance(name="Mark"), Affordance(name="File")],
            connections=[
                Connection(from_place="Tray", to_place="Shelf", affordance="File"),
            ],
        ),
        rabbit_holes=[RabbitHole(description="Misplaced copies")],
        solution_region_map=RegionMap(regions={"Filing": ["Choose a shelf"]}),
    )

    ctx = build_pitch_context_for_handoff(pitch)
    assert "Unfiled leaves" in ctx
    assert "Desk" in ctx
    assert "Mark" in ctx
    assert "Misplaced copies" in ctx
    assert "Choose a shelf" in ctx
    assert "None" not in ctx


def test_minimal_pitch_omits_unsupplied_details():
    pitch = ShapingPitch(problem="Missing leaf labels", appetite=Appetite.small)

    ctx = build_pitch_context_for_handoff(pitch)
    assert "None" not in ctx
    assert "Breadboard" not in ctx
    assert "Flows" not in ctx
    assert "affordance" not in ctx.lower()
    assert "Rabbit Holes" not in ctx
    assert "No-Gos" not in ctx
    assert "region" not in ctx.lower()
    assert "fit" not in ctx.lower()
