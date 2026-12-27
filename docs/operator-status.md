# Read Pact's recorded project status

For a local, read-only snapshot that a dashboard can consume, use:

```sh
pact status my-project --json
```

The `pact-status/1` JSON object distinguishes missing run, interview, or
decomposition artifacts (`null`) from recorded entries. Run fields include the
recorded phase, status and timestamps, along with per-component task state and
attempt count. The decomposition lists recorded implementation status and,
when available, test result counts and timestamps. A missing test result is
`null`, including an empty persisted results object. Individually omitted counters are
`null`; an explicitly recorded zero remains zero. Older full result objects
serialized by `save_tree` without a test timestamp may contain default zero
counters rather than observations. In that ambiguous fully populated shape,
zero counters remain unknown, while nonzero counters are retained; a timestamped
result or sparsely recorded explicit zero preserves its observed zero.

The recorded PID existence check is not proof of worker identity or current
progress. State may be stale or updated between reads. No certification,
acceptance, release, or delivery is inferred; the command never starts a
worker or runs tests. Interview text/answers, pause and error strings, and test
failure contents are not emitted. `pact components my-project --json` remains
available for detailed component inventory, and ordinary `pact status` output
is unchanged. `--json` is project-level only.
