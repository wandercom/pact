"""A saved Rust certificate covers the project-owned code behind the calculation."""

import re
import shutil

import pytest

from tests.test_language_target_cli import certified_calculation, implement_calculation, pact


def _add_enclosing_library(project, implementation):
    manifest = """\
[package]
name = "calculation-project"
version = "0.1.0"
edition = "2021"

[lib]
name = "calculation_math"

[dependencies]
pair_sum = { path = "crates/pair_sum" }
"""
    helper = project / "src/operations/doubling.rs"
    dependency = project / "crates/pair_sum/src/lib.rs"
    helper.parent.mkdir(parents=True, exist_ok=True)
    dependency.parent.mkdir(parents=True, exist_ok=True)
    (project / "Cargo.toml").write_text(manifest)
    (project / "src/lib.rs").write_text("mod operations;\npub use operations::doubling::twice;\n")
    (helper.parent / "mod.rs").write_text("pub mod doubling;\n")
    helper.write_text(
        "pub fn twice<T: Copy + std::ops::Add<Output = T>>(n: T) -> T {\n"
        "    pair_sum::add(n, n)\n}\n"
    )
    (project / "crates/pair_sum/Cargo.toml").write_text(
        '[package]\nname = "pair_sum"\nversion = "0.1.0"\nedition = "2021"\n'
    )
    dependency.write_text(
        "pub fn add<T: Copy + std::ops::Add<Output = T>>(a: T, b: T) -> T {\n"
        "    a + b\n}\n"
    )

    # Replace only the known fixture's multiplication. Its public function and
    # event instrumentation still drive all three native suites.
    wired, count = re.subn(
        r"\b(\w+(?:\.\w+)*)\s*\*\s*2\b", r"calculation_math::twice(\1)",
        implementation.read_text(),
    )
    assert count == 1, "Expected one multiplication by two in the arithmetic fixture"
    implementation.write_text(wired)
    return helper, dependency


@pytest.mark.skipif(
    not shutil.which("cargo") or not shutil.which("rustc"), reason="Cargo and rustc are required",
)
def test_saved_certificate_covers_enclosing_library_and_local_dependency(pact, tmp_path):
    project, component, implementation = implement_calculation(pact, tmp_path, "rust")
    helper, dependency = _add_enclosing_library(project, implementation)
    certified_calculation(pact, project, component)

    def verify():
        return pact("certify", project, "--verify-only")

    fresh = verify()
    assert fresh.returncode == 0, fresh.stdout + fresh.stderr

    # Both edits still double the input. A verifier that merely reruns the
    # calculation would accept the stale certificate in both cases.
    for source, before, after in (
        (helper, b"pair_sum::add(n, n)", b"pair_sum::add::<T>(n, n)"),
        (dependency, b"a + b", b"std::ops::Add::add(a, b)"),
    ):
        original = source.read_bytes()
        assert original.count(before) == 1
        source.write_bytes(original.replace(before, after))
        stale = verify()
        assert stale.returncode != 0, f"Certificate still verified after editing {source}"
        source.write_bytes(original)
        restored = verify()
        assert restored.returncode == 0, restored.stdout + restored.stderr
