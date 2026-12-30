"""Run Pact's public CLI with only the external model provider substituted."""

import json
import sys
from pathlib import Path

import language_target_composition as composition
from language_target_fixtures import EXTENSIONS, render, requested_target


CASES = [
    {"id": "negative", "description": "twice(-3) equals -6", "function": "twice",
     "category": "edge_case"},
    {"id": "zero", "description": "twice(0) equals 0", "function": "twice",
     "category": "edge_case"},
    {"id": "positive", "description": "twice(7) equals 14", "function": "twice",
     "category": "happy_path"},
]

CALCULATION_SUMMARY = "Compute twice(n) for an integer n by multiplying it by two."
CALCULATION_PLAN = "Implement the integer calculation and check negative, zero, and positive inputs."


def composition_payload(description, request, project):
    fields = description["properties"]
    if "components" in fields and "is_trivial" in fields:
        return composition.decomposition()
    if "questions" in fields and "acceptance_criteria" in fields:
        return {"questions": [], "acceptance_criteria": [
            case["description"] for part in (composition.PARENT, composition.CHILD)
            for case in composition.cases(part)
        ]}
    if description.get("title") == "ResearchReport":
        payload = {"task_summary": composition.TASK}
        if "recommended_approach" in fields:
            payload["recommended_approach"] = composition.PARENT.description
        return payload
    if description.get("title") == "PlanEvaluation":
        return {"plan_summary": composition.TASK, "decision": "proceed"}
    if "functions" in fields and "component_id" in fields:
        part = composition.requested_component(request)
        return {
            "component_id": part.id, "name": part.name, "description": part.description,
            "functions": [{"name": part.function, "description": part.description,
                           "inputs": [{"name": "n", "type_ref": "int"}], "output_type": "int"}],
        }
    if "generated_code" in fields and "test_cases" in fields:
        part = composition.requested_component(request, suite=True)
        interface = project / "contracts" / part.id / "interface.json"
        contract = json.loads(interface.read_text(encoding="utf-8"))
        target = requested_target(request)
        assert target == "ruby", f"Composed Ruby suite requested as {target}"
        return {"component_id": part.id, "contract_version": contract.get("version", 1),
                "test_language": target, "generated_code": composition.ruby_suite(part),
                "test_cases": composition.cases(part)}
    if "files" in fields or "glue_code" in fields:
        target = requested_target(request)
        assert target == "ruby", f"Composed Ruby implementation requested as {target}"
        if "glue_code" in fields:
            return {"glue_code": composition.ruby_source(composition.PARENT)}
        child = composition.CHILD
        return {"files": {f"{child.module}.rb": composition.ruby_source(child)}}
    return None


class CalculationModel:
    def __init__(self, project, events, implementation_response, scenario="single"):
        self.project = project
        self.events = events
        self.implementation_response = implementation_response
        self.scenario = scenario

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
        composed = None
        if self.scenario == "composition":
            composed = composition_payload(description, request, self.project)
        if composed is not None:
            payload = composed
        elif "components" in fields and "is_trivial" in fields:
            payload = {
                "components": [{"id": "arithmetic", "name": "Arithmetic",
                                "description": "Compute twice", "children": [], "dependencies": []}],
                "decisions": [], "is_trivial": True,
            }
        elif "questions" in fields and "acceptance_criteria" in fields:
            payload = {"questions": [], "acceptance_criteria": [case["description"] for case in CASES]}
        elif description.get("title") == "ResearchReport":
            payload = {"task_summary": CALCULATION_SUMMARY}
            if "recommended_approach" in fields:
                payload["recommended_approach"] = CALCULATION_PLAN
        elif description.get("title") == "PlanEvaluation":
            payload = {"plan_summary": CALCULATION_PLAN, "decision": "proceed"}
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
            target = requested_target(request)
            payload = {
                "component_id": component, "contract_version": contract.get("version", 1),
                "test_language": target, "generated_code": render("suite", target, component),
                "test_cases": CASES,
            }
        elif "files" in fields:
            [artifact] = (self.project / "contracts").glob("*/interface.json")
            component = artifact.parent.name
            target = requested_target(request)
            if self.implementation_response == "wrong-language":
                target = "python"
            filename = f"{component.replace('-', '_')}.{EXTENSIONS[target]}"
            code = render("source", target, component)
            if self.implementation_response == "wrong-result":
                code = code.replace("* 2", "* 2 + 1")
            payload = {"files": {filename: code}}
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
            elif "const" in field:
                payload[name] = field["const"]
            elif name in {"register", "processing_register"}:
                # This is the choice explicitly supplied by the synthetic build spec.
                payload[name] = "pragmatic-implementation"
            elif field.get("type") == "array" and not field.get("minItems"):
                payload[name] = []
            else:
                raise AssertionError(f"Unspecified provider response field {name!r}: {description}")
        response = schema.model_validate(payload)
        if "files" in payload:
            with self.events.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"delivery": self.implementation_response,
                                         "files": list(payload["files"])}) + "\n")
        return response, 1, 1


def run_cli():
    from pact import backends

    project_arg, events, implementation_response, scenario, *args = sys.argv[1:]
    project = Path(project_arg) if project_arg else None

    def offline_provider(name, budget, model, repo_path=None):
        return CalculationModel(project, Path(events), implementation_response, scenario)

    # Install at the documented provider factory before loading the CLI.
    backends.create_backend = offline_provider
    from pact.cli import main

    sys.argv = ["pact", *args]
    return main()


if __name__ == "__main__":
    sys.exit(run_cli())
