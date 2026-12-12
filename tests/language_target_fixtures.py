"""Independent arithmetic examples returned at the model boundary."""

import re
from pathlib import Path


EXTENSIONS = {
    "python": "py", "typescript": "ts", "php": "php", "ruby": "rb",
    "rust": "rs", "go": "go", "javascript": "js",
}

TEMPLATES = Path(__file__).with_name("fixtures") / "pact_language_targets"


def render(kind, target, component):
    extension = EXTENSIONS[target]
    # The two Node suites share their three assertions and import the actual native extension.
    template_ext = "js" if kind == "suite" and target == "typescript" else extension
    template = (TEMPLATES / f"{kind}.{template_ext}.in").read_text(encoding="utf-8")
    module = component.replace("-", "_")
    return (template.replace("COMPONENT_ID", component)
            .replace("MODULE_NAME", module)
            .replace("CLASS_NAME", "".join(part.capitalize() for part in module.split("_")))
            .replace("MODULE_EXT", extension))


def requested_target(request):
    """Respond from the actual request; the provider has no expected target setting."""
    names = "|".join(EXTENSIONS)
    selection = re.findall(rf"\b(?:target|language)(?:\s+language)?[\s:`=\"']+({names})\b",
                           request, re.I)
    if len(set(name.lower() for name in selection)) == 1:
        return selection[-1].lower()
    cues = {
        "python": r"\bpython\b|\bpytest\b|\.py\b",
        "ruby": r"\bruby\b|\bminitest\b|\.rb\b",
        "php": r"\bphp(?:unit)?\b", "rust": r"\brust\b|\blibtest\b|\.rs\b",
        "go": r"\bgolang\b|\.go\b|\bgo test\b|\bpackage pactcomponent\b|(?-i:\bGo\b)",
        "javascript": r"\bjavascript\b|\.js\b",
        "typescript": r"\btypescript\b|\.ts\b",
    }
    matches = [name for name, pattern in cues.items() if re.search(pattern, request, re.I)]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"Cannot identify a single target from the native-content request: {matches}")
