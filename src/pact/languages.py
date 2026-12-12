"""Conventions shared by project setup, artifact authors and native verification."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LanguageTarget:
    name: str
    extension: str
    test_extension: str
    framework: str
    executable: str


TARGETS = {
    "python": LanguageTarget("Python", ".py", ".py", "pytest", "pytest"),
    "typescript": LanguageTarget("TypeScript", ".ts", ".test.ts", "node:test", "node"),
    "javascript": LanguageTarget("JavaScript", ".js", ".test.js", "node:test", "node"),
    "php": LanguageTarget("PHP", ".php", ".php", "PHP CLI", "php"),
    "ruby": LanguageTarget("Ruby", ".rb", ".rb", "Minitest", "ruby"),
    "rust": LanguageTarget("Rust", ".rs", ".rs", "rustc --test", "rustc"),
    "go": LanguageTarget("Go", ".go", ".go", "go test", "go"),
}


def validate_language(value: str) -> str:
    if not isinstance(value, str) or value not in TARGETS:
        raise ValueError(
            f"Unsupported language {value!r}. Choose from {', '.join(TARGETS)}."
        )
    return value


def target_for(language: str) -> LanguageTarget:
    return TARGETS[validate_language(language)]


def component_source_files(directory: Path, language: str) -> list[Path]:
    """Select the component-owned files that can supply native source evidence."""
    target = target_for(language)
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing implementation directory: {directory}")
    if language == "rust":
        from pact.cargo import rust_inputs

        files = sorted(p for p in rust_inputs(directory) if p.suffix == ".rs" and p.is_file())
    else:
        files = sorted(p for p in directory.rglob(f"*{target.extension}") if p.is_file())
    if any(not p.resolve().is_relative_to(directory.resolve()) for p in files):
        raise ValueError(f"{target.name} source escapes component directory: {directory}")
    if not any(p.read_bytes().strip() for p in files):
        raise FileNotFoundError(f"No {target.name} implementation in {directory}")
    return files


def module_filename(component_id: str, language: str) -> str:
    return component_id.replace("-", "_") + target_for(language).extension


def suite_instructions(
    component_id: str, language: str, test_framework: str = ""
) -> str:
    """How the selected test file locates its component in the native runner."""
    filename = module_filename(component_id, language)
    module = filename.removesuffix(target_for(language).extension)
    if language in ("typescript", "javascript") and test_framework in (
        "vitest",
        "jest",
    ):
        framework_hint = (
            "Import test and expect from 'vitest'."
            if test_framework == "vitest"
            else "Use Jest's global test and expect, or import them from '@jest/globals' in ESM."
        )
        return (
            f"{framework_hint} Load {filename} using the absolute "
            "component directory in process.env.PACT_IMPL_DIR. Use the project's module configuration."
        )
    return {
        "python": f"Use pytest and import {module}.",
        "typescript": f"Use node:test and node:assert/strict. Import named exports from './{filename}'. Use erasable TypeScript syntax.",
        "javascript": f"Use node:test and node:assert/strict. Import named exports from './{filename}'.",
        "php": f"Use PHP CLI. require_once __DIR__ . '/{filename}'; define test_* functions using assert() or throwing on failure.",
        "ruby": f"Use minitest/autorun with Minitest::Test methods named test_*. Use require_relative '{module}'.",
        "rust": f"Use #[test] functions and use crate::{module}::*; Pact declares the component modules in the test crate.",
        "go": "Use package pactcomponent and the testing package with TestXxx(t *testing.T) functions. Component functions are in the same package.",
    }[language]


def source_instructions(component_id: str, language: str) -> str:
    target = target_for(language)
    filename = module_filename(component_id, language)
    text = f"Write {target.name} source to src/{component_id}/{filename}. "
    if language == "python":
        text += "Use Python 3.12+ and preserve the public types and signatures."
    elif language in ("typescript", "javascript"):
        text += "Use named exports matching the supplied suite."
    else:
        text += suite_instructions(component_id, language)
    if language == "rust":
        text += (
            f" If the contract uses serde derives or serde_json::Value, supply Cargo.toml in "
            f'src/{component_id}/ with [lib] path = "{filename}" and the required serde '
            "(derive feature) or serde_json dependencies."
        )
    if language != "python":
        text += (
            " Keep the component module and its children individually importable. "
            "When PACT_EVENT_LOG is set, append one JSON object per line "
            "on each public function invocation and completion or error, with event and pact_key "
            f"(literal PACT:{component_id}:<function>). Otherwise the event sink is optional."
        )
    return text
