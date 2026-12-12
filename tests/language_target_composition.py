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


def decomposition():
    """Public decomposition responses use flat records with child and dependency IDs."""
    return {
        "components": [
            {"id": PARENT.id, "name": PARENT.name, "description": PARENT.description,
             "dependencies": [CHILD.id], "children": [CHILD.id]},
            {"id": CHILD.id, "name": CHILD.name, "description": CHILD.description,
             "dependencies": [], "children": []},
        ],
        "decisions": [],
        "is_trivial": False,
    }


def requested_component(prompt, *, suite=False):
    """Identify the requested component at the model boundary, including JSON contracts."""
    labels = {label.casefold(): component for component in (PARENT, CHILD)
              for label in (component.id, component.name, component.module)}
    names = "|".join(map(re.escape, labels))

    def identify(text, prefix=r"\b"):
        return {labels[label.casefold()] for label in re.findall(prefix + rf"({names})\b", text, re.I)}

    if suite:
        subject = re.search(r"""\bContractTestSuite\s+for\s+[`'"]?([\w-]+)""", prompt, re.I)
        if subject:
            name = subject.group(1).casefold()
            if name not in labels:
                raise ValueError(f"Unknown requested suite subject: {name}")
            return labels[name]
        imports = identify(prompt, r"""\brequire_relative\s+['"](?:\./)?""")
        if len(imports) == 1:
            return imports.pop()

    targets, components = set(), set()
    for section in re.split(r"(?m)^[ \t]*#{1,6}[ \t]+", prompt)[1:]:
        heading, _, body = section.partition("\n")
        if re.match(r"target\s+component\b", heading, re.I):
            targets.update(identify(heading) or identify(body))
        elif re.match(r"component\b", heading, re.I):
            components.update(identify(heading) or identify(body))
    for found in (targets, components, identify(prompt, r"\bcomponent(?:[_ ]id)?[\"'\s:=#`]+"),
                  identify(prompt)):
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
