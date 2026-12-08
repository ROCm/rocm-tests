# Generic PR Review Skill (rocm-tests)

Use this before opening a PR and again before merge to avoid repeated review comments.

## 1) Open-source safety gate

- No internal-only repo names, ticket IDs, customer names, hostnames, or local machine paths.
- No secrets/credentials/tokens/keys/passwords in code, logs, fixtures, docs, or comments.
- No internal URLs/artifacts references unless explicitly public and stable.
- Keep error strings generic and technical; avoid internal incident wording.

## 2) Framework-convention gate

- Follow existing plugin/fixture architecture; do not duplicate framework logic in tests.
- Keep marker dimensions valid and complete (`hw.*`, `ci.*`, `layer.*` required).
- Add new marker values to `framework/markers/taxonomy.py` before using them.
- When using `os.both`, verify profile injection does not still inject `os.linux` into the same test.
- Keep test data/constants in test helpers or test files, not taxonomy.
- Use `target_executor` for GPU tests, `cpu_executor` for compile/CPU-only workflows.
- Use `pytest.fail(...)` in fixtures for hard setup requirements; avoid bare `assert` checks.
- Guard required config values (for example `rock_dir`) before path construction.

## 3) Cross-platform gate

- If behavior differs by OS, use framework fixtures/markers (`platform_name`, `os.*`) rather than ad-hoc checks.
- Ensure path/command quoting is platform-safe.
- Quote all shell-interpolated values, including non-path values such as arch strings.
- Use correct null sinks and shell semantics per OS when compiling/running commands.
- Explicitly mark Linux-only/Windows-only/both behavior.

## 4) Quality and maintainability gate

- Keep changes surgical and scoped to the task.
- Reuse existing helpers/fixtures before adding new utilities.
- Avoid flaky assumptions (timing-only checks, unstable output matching).
- Prefer precise error signatures; avoid overly broad substrings that can create false positives.
- Add concise comments only for non-obvious intent.
- Keep docs and test docstrings aligned with actual behavior.

## 5) Validation gate (minimum)

Run the smallest checks that prove correctness:

1. Collection check (`--collect-only`) for changed test areas.
2. Marker lint for changed test files.
3. Targeted test execution (no-gpu or gpu path as applicable).
4. Any area-specific lints/type checks touched by the change.

Escalate to broader suites only when targeted checks are insufficient.

## 6) PR-readiness gate

Before creating/updating PR:

- Confirm no unrelated file churn.
- Confirm reviewer-facing description matches the actual diff.
- Include behavior changes, risk notes, and validation commands run.
- Add migration/compat notes if marker/taxonomy/framework contracts changed.

## 7) Repeat-comment prevention checklist

Reject PR update until all are true:

1. No internal/sensitive leakage.
2. Marker/taxonomy compliance is clean.
3. OS behavior is explicit and intentional.
4. Validation evidence is included and reproducible.
5. Test intent, pass/fail criteria, and failure diagnostics are clear.
6. No reviewer has to infer hidden assumptions from code.

## 8) Current review comment tracker (2026-12-08)

- **Resolved in this branch:** `.github/workflows/e2e-tests.yml` merge conflict resolution must keep both:
  - manual runner resolution flow (`resolve_manual` + `fromJSON(needs.resolve_manual.outputs.config || toJSON(inputs))`)
  - dynamic job timeout (`timeout-minutes: ${{ inputs.pytest_job_timeout_mins || 200 }}`)
- **Why this is enforced:** prevents regressing manual `workflow_dispatch` runner selection while also preserving PR/nightly timeout controls.
