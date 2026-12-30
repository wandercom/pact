"""Protect task and seed data during loading and report invalid artifacts by name."""

import pytest

from pact.constrain import (
    get_seeded_component_names,
    inspect_constrain_artifacts,
    load_constrain_artifacts,
    merge_constrain_into_task,
    validate_constrain_artifacts,
)


def test_load_bundle_and_preserve_task_context(tmp_path):
    prompt = "Build a formatter.\nKeep indentation.\n"
    (tmp_path / "prompt.md").write_text(prompt)
    (tmp_path / "constraints.yaml").write_text("line_width: 72\n")
    (tmp_path / "component_map.yaml").write_text("components: [{id: formatter}]\n")
    (tmp_path / "trust_policy.yaml").write_text("allow: [local]\n")

    ctx = load_constrain_artifacts(tmp_path)

    assert ctx.prompt == prompt
    assert ctx.constraints == {"line_width": 72}
    assert ctx.component_map == {"components": [{"id": "formatter"}]}
    assert ctx.trust_policy == {"allow": ["local"]}
    task = "Format the sample.\n\n## Notes\nPreserve comments."
    merged = merge_constrain_into_task(task, ctx)
    assert merged.startswith(prompt)
    assert task in merged[len(prompt):]


def test_missing_id_is_reported_without_losing_ordered_seeds(tmp_path):
    (tmp_path / "component_map.yaml").write_text(
        "components:\n  - id: reader\n  - name: unnamed\n  - id: formatter\n  - id: writer\n"
    )
    ctx = load_constrain_artifacts(tmp_path)

    assert validate_constrain_artifacts(ctx) == ["component_map.yaml: component[1] missing 'id'"]
    assert get_seeded_component_names(ctx) == ["reader", "formatter", "writer"]


def test_inspection_accepts_one_mib_prompt(tmp_path):
    (tmp_path / "prompt.md").write_bytes(b"x" * 1_048_576)

    report = inspect_constrain_artifacts(tmp_path)

    assert report["files"]["prompt.md"]["status"] == "present"
    assert report["files"]["prompt.md"]["bytes"] == 1_048_576
    assert report["errors"] == []
    assert report["shape_valid"] is True


def test_inspection_rejects_prompt_one_byte_over_limit(tmp_path):
    (tmp_path / "prompt.md").write_bytes(b"x" * 1_048_577)

    report = inspect_constrain_artifacts(tmp_path)

    item = report["files"]["prompt.md"]
    assert item["status"] == "invalid"
    assert item["reason"] == "Artifact exceeds 1 MiB inspection limit."
    assert report["errors"] == ["prompt.md"]
    assert report["shape_valid"] is False


@pytest.mark.parametrize(
    ("filename", "payload"),
    [
        ("prompt.md", b"invalid byte: \xff"),
        ("constraints.yaml", b"options: [unfinished"),
        ("component_map.yaml", b"components: [{id: '   '}]"),
    ],
)
def test_inspection_reports_invalid_artifact(tmp_path, filename, payload):
    (tmp_path / filename).write_bytes(payload)

    report = inspect_constrain_artifacts(tmp_path)

    assert report["files"][filename]["status"] == "invalid"
    assert report["errors"] == [filename]
    assert report["shape_valid"] is False
