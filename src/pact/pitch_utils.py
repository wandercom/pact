"""Shared pitch summary utilities for CLI, design doc, and handoff brief.

format_pitch_summary() is the single source of truth for pitch display.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pact.schemas_shaping import ShapingPitch


@dataclass
class PitchSummary:
    """Structured summary of a ShapingPitch for display."""
    appetite: str
    breadboard_place_count: int
    rabbit_hole_count: int
    no_go_count: int
    problem_statement: str
    has_region_map: bool
    has_fit_check: bool


def extract_pitch_summary(pitch: ShapingPitch) -> PitchSummary:
    """Extract a display summary from a ShapingPitch."""
    return PitchSummary(
        appetite=str(pitch.appetite),
        breadboard_place_count=(
            len(pitch.solution_breadboard.places)
            if pitch.solution_breadboard else 0
        ),
        rabbit_hole_count=len(pitch.rabbit_holes),
        no_go_count=len(pitch.no_gos),
        problem_statement=pitch.problem,
        has_region_map=pitch.solution_region_map is not None,
        has_fit_check=pitch.fit_check is not None,
    )


def format_pitch_summary(pitch: ShapingPitch) -> str:
    """Format a ShapingPitch as a human-readable multi-line summary."""
    summary = extract_pitch_summary(pitch)
    lines = [
        f"Appetite: {summary.appetite}",
        f"Problem: {summary.problem_statement[:120]}",
        f"Breadboard Places: {summary.breadboard_place_count}",
        f"Rabbit Holes: {summary.rabbit_hole_count}",
        f"No-Gos: {summary.no_go_count}",
    ]
    if summary.has_region_map:
        lines.append("Region Map: yes")
    if summary.has_fit_check:
        lines.append("Fit Check: yes")
    return "\n".join(lines)


def _breadboard_item(label: str, description: str | None) -> str:
    """Format a place, action, or flow with its optional description."""
    desc = f" — {description}" if description else ""
    return f"  - {label}{desc}"


def build_pitch_context_for_handoff(pitch: ShapingPitch) -> str:
    """Build shaping context for decomposition and handoff briefs."""
    sections = [f"Appetite: {pitch.appetite}", f"Problem: {pitch.problem}"]

    breadboard = pitch.solution_breadboard
    if breadboard and (
        breadboard.places or breadboard.affordances or breadboard.connections
    ):
        sections.append("")
        sections.append("Breadboard:")
        for place in breadboard.places:
            sections.append(_breadboard_item(place.name, place.description))
        if breadboard.affordances:
            sections.append("Affordances:")
            for action in breadboard.affordances:
                sections.append(_breadboard_item(action.name, action.description))
        if breadboard.connections:
            sections.append("Flows:")
            for conn in breadboard.connections:
                flow = f"{conn.from_place} -> {conn.to_place} ({conn.affordance})"
                sections.append(_breadboard_item(flow, conn.description))

    if pitch.rabbit_holes:
        sections.append("")
        sections.append("Rabbit Holes:")
        for rh in pitch.rabbit_holes:
            status = f" [{rh.status}]" if rh.status else ""
            mitigation = f" — Mitigation: {rh.mitigation}" if rh.mitigation else ""
            sections.append(f"  - {rh.description}{status}{mitigation}")

    if pitch.no_gos:
        sections.append("")
        sections.append("No-Gos:")
        for ng in pitch.no_gos:
            sections.append(f"  - {ng}")

    region_map = pitch.solution_region_map
    if region_map and (region_map.regions or region_map.annotations):
        sections.append("")
        sections.append("Region Map:")
        for name, responsibilities in region_map.regions.items():
            details = f": {', '.join(responsibilities)}" if responsibilities else ""
            sections.append(f"  - {name}{details}")
        if region_map.annotations:
            sections.append(f"  Annotations: {region_map.annotations}")

    fit = pitch.fit_check
    if fit:
        verdict = "fits" if fit.fits else "does not fit"
        sections.append("")
        sections.append(f"Fit Check: Solution {verdict} the {fit.appetite} appetite")
        if fit.notes:
            sections.append(f"  Notes: {fit.notes}")

    # Claude Code passes the prompt as a process argument, which cannot contain NUL.
    context = "\n".join(sections)
    if "\x00" not in context:
        return context

    # Mark escaped pitches so a lone NUL differs from a literal escape.
    # Double only backslash runs that can become part of a NUL escape.
    notation = (
        r"In this pitch, read each \\ before u0000 as one backslash "
        r"and a remaining \u0000 as NUL."
    )
    escaped = re.sub(r"(?<!\\)(\\+)(?=\x00|u0000)", r"\1\1", context)
    return notation + "\n" + escaped.replace("\x00", r"\u0000")
