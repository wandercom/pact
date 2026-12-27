# Read Pact's recorded project status

For a local, read-only snapshot that a dashboard can consume, use:

```sh
pact status my-project --json
```

The `pact-status/1` JSON object distinguishes missing run, interview, or
decomposition artifacts (`null`) from recorded entries. Run fields include the
recorded phase, status and timestamps, along with per-component task state and
attempt count. Omitted phase, run or task status, attempt count, decomposition
implementation status and interview approval are `null`, not model defaults.
Explicit zero attempts remain zero. The decomposition lists recorded implementation status and,
when available, test result counts and timestamps. A missing test result is
`null`, including an empty persisted results object. Individually omitted counters are
`null`; an explicitly recorded zero remains zero. New `save_tree` writes
preserve supplied observational fields, including explicit zero counters, and
always preserve failure diagnostics for subsequent owner reads. Such diagnostics
are not included in the status report. A legacy
fully populated object without the presence marker is ambiguous even if it
has a timestamp; default-looking zero counts stay unknown, while nonzero
counts and the recorded timestamp are retained. A timestamp alone is not
count evidence. Loading and re-saving a legacy tree does not convert its
ambiguous counters into observations.

JSON status validates only recorded PID metadata: `recorded_pid_valid` is
`null` if absent, `false` if unusable, and `true` for a positive representable
PID (up to 2^31−1). It does not probe a process or process group.
`recorded_pid_alive` is `false` when no PID is recorded and otherwise `null`;
worker identity and progress are not established. FIFO presence is metadata only.
Malformed state, interview or decomposition artifacts return fixed
artifact-specific diagnostics without exposing input content. State may be
stale or updated between reads. No certification,
acceptance, release, or delivery is inferred; the command never starts a
worker or runs tests. Interview text/answers, pause and error strings, and test
failure contents are not emitted. `pact components my-project --json` remains
available for detailed component inventory, and ordinary `pact status` output
is unchanged. `--json` is project-level only.
