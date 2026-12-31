"""Exercise the generated Claude team command with a local recording worker."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from pact.backends.agent_runtime import build_tmux_agent_command, wrap_worker_prompt
from pact.interface_stub import render_handoff_brief
from pact.schemas import ComponentContract, FieldSpec, FunctionContract


_WORKER = r"""
claude() {
    printf '%s\000' "$@" >> argv
    cat > stdin
    echo '{"result":"blue"}'
    echo 'worker diagnostic' >&2
    return "$worker_status"
}
"""


def _assert_delivery(
    tmp_path: Path, prompt: bytes, *, filename: str = "prompt.md",
    max_turns: int = 0, worker_status: int = 0,
):
    prompt_file = tmp_path / filename
    prompt_file.parent.mkdir(parents=True, exist_ok=True)
    prompt_file.write_bytes(prompt)
    output = tmp_path / "out.txt"
    cmd = build_tmux_agent_command(
        provider="claude",
        prompt_file=prompt_file,
        output_file=str(output),
        model="test-model",
        max_turns=max_turns,
    )
    subprocess.run(
        ["/bin/sh", "-c", _WORKER + cmd],
        cwd=tmp_path, stdin=subprocess.DEVNULL, check=True,
        env={"PATH": os.defpath, "worker_status": str(worker_status)},
    )

    args = (tmp_path / "argv").read_text().removesuffix("\0").split("\0")
    if max_turns:
        assert args.count("--max-turns") == 1
        assert args[args.index("--max-turns") + 1] == str(max_turns)
    else:
        assert "--max-turns" not in args
    assert (tmp_path / "stdin").read_bytes() == prompt
    assert args.count("-p") == 1
    assert args[args.index("--model") + 1] == "test-model"
    assert args[args.index("--output-format") + 1] == "json"
    assert len(args) == (7 if max_turns else 5)
    assert output.read_bytes() == b'{"result":"blue"}\nworker diagnostic\n__CF_AGENT_DONE__\n'


def test_three_paragraphs_and_indented_python_reach_stdin(tmp_path: Path):
    prompt = (
        b"Read the tile list.\n\n"
        b"Keep the original order.\n\n"
        b"Use this example:\n"
        b"def blue_tiles(tiles):\n"
        b"    for tile in tiles:\n"
        b"        if tile.color == 'blue':\n"
        b"            yield tile\n"
    )
    _assert_delivery(tmp_path, prompt)


def test_python_glob_stays_literal_in_worker_directory(tmp_path: Path):
    (tmp_path / "fern.py").touch()
    (tmp_path / "moss.py").touch()
    _assert_delivery(tmp_path, b"List files matching *.py without opening them.")


def test_prompt_cannot_supply_extra_turn_arguments(tmp_path: Path):
    prompt = b"Explain what --max-turns 19 would do."
    _assert_delivery(tmp_path, prompt, max_turns=3)


def test_spaced_path_preserves_tabs_and_two_trailing_newlines(tmp_path: Path):
    prompt = b"\tTile\tCount\n\tBlue\t  3\n\n"
    _assert_delivery(tmp_path, prompt, filename="notes/blue tiles.md")


def test_fence_register_and_contract_arrive_as_one_handoff(tmp_path: Path):
    contract = ComponentContract(
        component_id="tiles", name="Tiles", description="Count blue tiles",
        processing_register="systematic-verification",
        functions=[FunctionContract(
            name="count_blue", description="Count the blue entries",
            inputs=[FieldSpec(name="colors", type_ref="list[str]")],
            output_type="int",
        )],
    )
    brief = render_handoff_brief(
        "tiles", contract, {"tiles": contract},
        processing_register=contract.processing_register,
    )
    prompt = wrap_worker_prompt(brief + "\n\nImplement the contract and run the tests.")
    _assert_delivery(tmp_path, prompt.encode())


def test_failed_worker_still_captures_output_and_marks_completion(tmp_path: Path):
    _assert_delivery(tmp_path, b"Check the tiles.", worker_status=1)
