"""Conventions shared by project setup, artifact authors and native verification."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LanguageTarget:
    name: str
    extension: str
    test_extension: str
    framework: str


TARGETS = {
    "python": LanguageTarget("Python", ".py", ".py", "pytest"),
    "typescript": LanguageTarget("TypeScript", ".ts", ".test.ts", "node:test"),
    "javascript": LanguageTarget("JavaScript", ".js", ".test.js", "node:test"),
    "php": LanguageTarget("PHP", ".php", ".php", "PHP CLI"),
    "ruby": LanguageTarget("Ruby", ".rb", ".rb", "Minitest"),
    "rust": LanguageTarget("Rust", ".rs", ".rs", "rustc --test"),
    "go": LanguageTarget("Go", ".go", ".go", "go test"),
}


def validate_language(value: str) -> str:
    if not isinstance(value, str) or value not in TARGETS:
        raise ValueError(f"Unsupported language {value!r}. Choose from {', '.join(TARGETS)}.")
    return value


def target_for(language: str) -> LanguageTarget:
    return TARGETS[validate_language(language)]
