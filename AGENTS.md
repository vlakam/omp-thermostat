# AGENTS.md

Notes for coding agents working on this repository.

1. **Docs first, not the local install.** Verify any omp API capability against the official docs (`github.com/can1357/oh-my-pi` → `docs/extensions.md`, `docs/settings.md`, `docs/tools/ask.md`) *before* inspecting the local omp bundle; the installed `dist/types/**.d.ts` and `examples/` are a version-matched cross-check used only after the docs.
2. `sampling:` blocks in `models.yml` are the single source of overrides — no separate override file, no in-memory-only state that survives restart as source of truth.
3. Never register or shadow the built-in `/sampling`; this extension's command is `/thermostat`.
4. Injection must intersect with `compat.samplingParameters` when present; never inject penalties or `min_p` by default.
5. Back up `models.yml` before the first edit; keep the code provider-agnostic (no Strata-specific logic, no hardcoded model ids).
6. Run `bun test` (unit suite plus the end-to-end wire test in `test/e2e.test.ts`) and report results before claiming done.