"""Run Pact's public CLI with only the external model provider substituted."""

import json
import re
import sys
from pathlib import Path


CASES = [
    {"id": "negative", "description": "twice(-3) equals -6", "function": "twice",
     "category": "edge_case"},
    {"id": "zero", "description": "twice(0) equals 0", "function": "twice",
     "category": "edge_case"},
    {"id": "positive", "description": "twice(7) equals 14", "function": "twice",
     "category": "happy_path"},
]

RUBY_SOURCE = "def twice(n)\n  n * 2\nend\n"


def ruby_tests(component):
    return f'''require "minitest/autorun"
require_relative "../../src/{component}/twice"

class TwiceTest < Minitest::Test
  def test_negative
    assert_equal(-6, twice(-3))
  end

  def test_zero
    assert_equal(0, twice(0))
  end

  def test_positive
    assert_equal(14, twice(7))
  end
end
'''


class CalculationModel:
    def __init__(self, project, events):
        self.project = project
        self.events = events

    def set_model(self, model):
        pass

    async def close(self):
        pass

    async def assess(self, schema, prompt, system, max_tokens=32768):
        description = schema.model_json_schema()
        fields = description.get("properties", {})
        request = f"{system}\n{prompt}"
        with self.events.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"schema": description.get("title"), "fields": list(fields),
                                     "request": request}) + "\n")
        if self.project is None:
            raise AssertionError("A configuration-only command requested model work")
        if "components" in fields and "is_trivial" in fields:
            payload = {
                "components": [{"id": "arithmetic", "name": "Arithmetic",
                                "description": "Compute twice", "children": [], "dependencies": []}],
                "decisions": [], "is_trivial": True,
            }
        elif "questions" in fields and "acceptance_criteria" in fields:
            payload = {"questions": [], "acceptance_criteria": [case["description"] for case in CASES]}
        elif "functions" in fields and "component_id" in fields:
            payload = {
                "component_id": "arithmetic", "name": "Arithmetic", "description": "Compute twice",
                "functions": [{"name": "twice", "description": "Return twice the integer n.",
                               "inputs": [{"name": "n", "type_ref": "int"}], "output_type": "int"}],
            }
        elif "generated_code" in fields and "test_cases" in fields:
            [artifact] = (self.project / "contracts").glob("*/interface.json")
            component = artifact.parent.name
            contract = json.loads(artifact.read_text(encoding="utf-8"))
            self.require_ruby_request(request)
            payload = {
                "component_id": component, "contract_version": contract.get("version", 1),
                "test_language": "ruby", "generated_code": ruby_tests(component),
                "test_cases": CASES,
            }
        elif "files" in fields:
            self.require_ruby_request(request)
            payload = {"files": {"twice.rb": RUBY_SOURCE}}
        else:
            payload = {}

        # For auxiliary responses, only use declared defaults or empty collections.
        # Surface a new required decision to the Validator with the boundary schema.
        for name in description.get("required", []):
            if name in payload:
                continue
            field = fields[name]
            if "default" in field:
                payload[name] = field["default"]
            elif field.get("type") == "array" and not field.get("minItems"):
                payload[name] = []
            else:
                raise AssertionError(f"Unspecified provider response field {name!r}: {description}")
        return schema.model_validate(payload), 1, 1

    @staticmethod
    def require_ruby_request(request):
        # The synthetic task and component name contain no target-language hint.
        if not re.search(r"\bruby\b|\bminitest\b|\.rb\b", request, flags=re.I):
            raise AssertionError("Native content requested without a Ruby language or runtime cue")


def run_cli():
    from pact import backends

    project_arg, events, *args = sys.argv[1:]
    project = Path(project_arg) if project_arg else None

    def offline_provider(name, budget, model, repo_path=None):
        return CalculationModel(project, Path(events))

    # Install at the documented provider factory before loading the CLI.
    backends.create_backend = offline_provider
    from pact.cli import main

    sys.argv = ["pact", *args]
    return main()


if __name__ == "__main__":
    sys.exit(run_cli())
