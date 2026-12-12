"""Conventions shared by project setup, artifact authors and native verification."""

from dataclasses import dataclass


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


def module_filename(component_id: str, language: str) -> str:
    return component_id.replace("-", "_") + target_for(language).extension


def suite_instructions(component_id: str, language: str) -> str:
    """How the selected test file locates its component in the native runner."""
    filename = module_filename(component_id, language)
    module = filename.removesuffix(target_for(language).extension)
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
    text = f"Write {target.name} source to src/{component_id}/{filename}. {suite_instructions(component_id, language)}"
    if language != "python":
        text += (
            " Pact stages each component module alongside the selected suite. "
            "Use the standard library. When PACT_EVENT_LOG is set, append one JSON object per line "
            "on each public function invocation and completion or error, with event and pact_key "
            f"(literal PACT:{component_id}:<function>). Otherwise the event sink is optional."
        )
    return text
