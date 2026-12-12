"""Native assertions over the structured events emitted while exercising the visible suite."""

import json

from pact.languages import validate_language


def observed_keys(records: str) -> str:
    """Expose only keys with both an invocation and a subsequent terminal event."""
    invoked = set()
    completed = set()
    for line in records.splitlines():
        record = json.loads(line)
        if not isinstance(record, dict) or not isinstance(
            key := record.get("pact_key"), str
        ):
            raise ValueError(
                "PACT_EVENT_LOG contains an event without a string pact_key"
            )
        if record.get("event") in ("started", "invoked"):
            invoked.add(key)
        elif record.get("event") in ("completed", "error") and key in invoked:
            completed.add(key)
    return "\n".join(sorted(completed))


def render_emission_suite(cid: str, methods: list[str], language: str) -> str:
    validate_language(language)
    keys = ", ".join(
        json.dumps(f"PACT:{cid}:{method}", ensure_ascii=False) for method in methods
    )
    if language in ("typescript", "javascript"):
        return f"""import test from 'node:test';
import assert from 'node:assert/strict';
test('component emits expected events', () => {{
  const observed = process.env.PACT_OBSERVED_KEYS.split('\\n');
  for (const key of [{keys}]) assert.ok(observed.includes(key), key);
}});
"""
    if language == "ruby":
        return f"""require 'minitest/autorun'
class EmissionTest < Minitest::Test
  def test_emission
    observed = ENV.fetch('PACT_OBSERVED_KEYS').lines.map(&:chomp)
    [{keys}].each {{ |key| assert_includes observed, key }}
  end
end
"""
    if language == "php":
        return f"""<?php
function test_emission() {{
    $observed = explode("\\n", getenv("PACT_OBSERVED_KEYS"));
    foreach ([{keys}] as $key) {{
        if (!in_array($key, $observed, true)) throw new RuntimeException("Missing event: " . $key);
    }}
}}
"""
    if language == "go":
        return f"""package pactcomponent
import ("os"; "strings"; "testing")
func TestEmission(t *testing.T) {{
    observed := map[string]bool{{}}
    for _, key := range strings.Split(os.Getenv("PACT_OBSERVED_KEYS"), "\\n") {{ observed[key] = true }}
    for _, key := range []string{{{keys}}} {{ if !observed[key] {{ t.Error("missing event", key) }} }}
}}
"""
    if language == "rust":
        return f"""#[test]
fn emission() {{
    let observed = std::env::var("PACT_OBSERVED_KEYS").unwrap();
    let keys: &[&str] = &[{keys}];
    for key in keys {{ assert!(observed.lines().any(|line| line == *key), "missing event {{key}}"); }}
}}
"""
    raise ValueError(f"No native emission template for {language}")
