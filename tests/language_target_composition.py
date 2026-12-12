"""The Ruby handoff for a parent that adds one to its child's result."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Component:
    id: str
    name: str
    function: str
    description: str
    expression: str
    expected: tuple[int, int, int]

    @property
    def module(self):
        return self.id.replace("-", "_")


CHILD = Component("double-value", "DoubleValue", "twice", "Multiply n by two.",
                  "n * 2", (-6, 0, 14))
PARENT = Component("double-plus-one", "DoublePlusOne", "calculate",
                   "Call the doubling child with n, then add one.",
                   "DoubleValue.twice(n) + 1", (-5, 1, 15))
TASK = "Implement a parent that adds one to a child component's double of an integer."
INPUTS = (-3, 0, 7)
CASE_IDS = ("negative", "zero", "positive")


def decomposition(schema):
    """Encode the same two-node tree in the representation the public schema requests."""
    def node(component):
        return {"id": component.id, "name": component.name, "description": component.description,
                "children": [], "dependencies": []}

    def resolve(field):
        if "$ref" in field:
            return schema["$defs"][field["$ref"].rsplit("/", 1)[-1]]
        return field

    component_fields = resolve(schema["properties"]["components"]["items"])["properties"]
    child_type = resolve(component_fields["children"]["items"])["type"]
    parent, child = node(PARENT), node(CHILD)
    parent["dependencies"] = [CHILD.id]
    if "parent_id" in component_fields:
        child["parent_id"] = PARENT.id
    if child_type == "string":
        parent["children"] = [CHILD.id]
        components = [parent, child]
    elif child_type == "object":
        parent["children"] = [child]
        components = [parent]
    else:
        raise ValueError(f"Unrecognized decomposition child schema: {component_fields['children']}")
    return {"components": components, "decisions": [], "is_trivial": False}


def requested_component(prompt):
    """Identify the requested component at the model boundary, including JSON contracts."""
    labels = {label.casefold(): component for component in (PARENT, CHILD)
              for label in (component.id, component.name, component.module)}
    names = "|".join(map(re.escape, labels))
    for prefix in (r"\bcomponent(?:[_ ]id)?[\"'\s:=#`]+", r"\b"):
        found = {labels[label.casefold()] for label in re.findall(prefix + rf"({names})\b", prompt, re.I)}
        if len(found) == 1:
            return found.pop()
    raise ValueError("Cannot distinguish the requested parent or child in the provider request")


def cases(component):
    return [{"id": name, "description": f"{component.function}({n}) equals {value}",
             "function": component.function, "category": "happy_path" if n > 0 else "edge_case"}
            for name, n, value in zip(CASE_IDS, INPUTS, component.expected)]


def ruby_suite(component):
    methods = [
        f"  def test_{name}\n    assert_equal({value}, {component.name}.{component.function}({n}))\n  end"
        for name, n, value in zip(CASE_IDS, INPUTS, component.expected)
    ]
    return (f'require "minitest/autorun"\nrequire_relative "{component.module}"\n\n'
            f'class {component.name}Test < Minitest::Test\n' + "\n\n".join(methods) + "\nend\n")


def ruby_source(component):
    imports = 'require "json"\n'
    if component == PARENT:
        imports += f'require_relative "{CHILD.module}"\n'
    return imports + f'''
module {component.name}
  def self.record(event)
    path = ENV["PACT_EVENT_LOG"]
    return unless path

    File.open(path, "a") do |stream|
      stream.puts JSON.generate(event: event, pact_key: "PACT:{component.id}:{component.function}")
    end
  end

  def self.{component.function}(n)
    record("invoked")
    result = {component.expression}
    record("completed")
    result
  end
end

def {component.function}(n)
  {component.name}.{component.function}(n)
end
'''
