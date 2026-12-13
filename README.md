# omp-thermostat

Per-model sampling parameter overrides for [oh-my-pi](https://github.com/can1357/oh-my-pi) (omp): provider-agnostic, persisted in `models.yml`.

## Motivation

qwen4 — the local model family this setup runs — produces materially different output quality depending on whether reasoning is **enabled or disabled**, and the two modes want **different sampling parameters** — per the model's own docs (2026-12): thinking mode `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`; non-thinking mode `temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0`. The deltas when reasoning is off: `temperature` 1.0→0.7, `top_p` 0.95→0.80, `presence_penalty` 0.0→1.5.

omp has no per-model sampling configuration of its own: it sends sampling parameters from its global settings layer, and with no `settings.yml` present it omits the fields entirely, leaving the provider's defaults in charge. The built-in `/sampling` overrides are per-session only and vanish when the session ends. Expressing the difference above therefore means either two model entries each carrying its own sampling block, or re-typing overrides every session.

`omp-thermostat` does the former: a `sampling:` block per model entry in `~/.omp/agent/models.yml`, injected into every outgoing provider request via the `before_provider_request` hook, editable mid-session with `/thermostat`, and persistent across restarts because it lives in the config file. No mode logic, no provider-specific code, no hardcoded model ids.

## Install

```sh
git clone https://github.com/vlakam/omp-thermostat.git ~/.omp/agent/extensions/omp-thermostat
```

Restart omp. omp installs extensions by cloning into `~/.omp/agent/extensions/`; there is no npm step.

## Local build / testing

From a checkout of this repo, `./install-local-testing.sh` rsyncs the working tree into the extensions dir (`omp config path`, fallback `~/.omp/agent`) and is idempotent — use it to test uncommitted edits against a live omp. `bun test` covers the working tree. Released-version updates stay a plain `git -C ~/.omp/agent/extensions/omp-thermostat pull`.

## Usage

```
/thermostat show [model]          # list all overrides, or one model's
/thermostat <model> key=value …   # set overrides (applies immediately, persists)
/thermostat reset <model>         # remove a model's overrides
/thermostat configure <model>     # interactive form (TUI / ACP)
/thermostat budget <model> <preset|tokens|clear>
                                  # thinking-token cap (config preset, any positive count, or clear)
```

In headless contexts (no interactive UI) `configure` prints the `key=value` grammar instead of opening a form.

Overrides take effect on the next request and survive omp restarts, because they are written into `models.yml`. A backup of the file is kept next to it (`models.yml.bak`) before the first write.

## Configuration

Overrides live under a `sampling:` block on the model entry in `~/.omp/agent/models.yml`:

```yaml
providers:
  myprovider:
    baseUrl: http://127.0.0.1:8000/v1
    api: openai-completions
    models:
      - id: some-model
        sampling:
          temperature: 0.7
          top_p: 0.80
          top_k: 20
```

Allowed keys: `temperature`, `top_p`, `top_k`, `seed`. Penalties and `min_p` are never injected. Values that are not finite numbers are ignored with a debug log entry, never fatal.

If a model entry declares `compat.samplingParameters`, the injected keys are intersected with that whitelist — a provider that rejects `top_k` simply never receives it. The declared list is a server-capability statement: it may include keys the extension never injects on its own (`min_p` and the penalties stay documentation-only unless opted in via `samplingAllowedKeys`), while omp's native sampling shaping omits anything the list excludes:

```yaml
        compat:
          samplingParameters: [temperature, top_p]
```

A complete provider block — a reasoning profile and a non-reasoning profile of one family, including the wire-level thinking-off pin — is in [model.example.yaml](model.example.yaml); the matching role-level budget setup is in [config.example.yaml](config.example.yaml). Copy it under `providers:` in your `models.yml` and adjust the ids and `baseUrl` to the aliases your server serves.

### Thinking budget (optional)

A per-model `thinkingBudget:` cap is injected as top-level `thinking_budget` whenever a request actually engages thinking. The three strategy names are fixed — `tight`, `balanced`, `complex` — and each model entry sets the caps that fit it under a `thinkingBudgetPresets:` block, so a small model carries smaller caps than a strong one; a model with no block falls back to the built-ins (2000 / 4000 / 8000), and unknown names are ignored (logged):

```yaml
      - id: some-model
        thinkingBudgetPresets:
          tight: 500
          balanced: 1000
          complex: 2000
```

Set a cap with the command — a preset name, any positive token count, or `clear` to remove the selection:

```
/thermostat budget some-model balanced
```

A preset name is stored as the name, so its number lives only in the presets block; a count is stored literally. The selection lands in the extension's own state file (`thermostat.json` next to `models.yml` in the agent directory), not in `models.yml`; `show` echoes it as `tight (500) [selected]`.

A model entry may also declare a default cap in `models.yml` (`thinkingBudget: balanced`, or a positive count); it is injected while no selection exists and `show` tags it `[models.yml]`. `thinkingBudget:` accepts a preset name in the file too — injection resolves the name against the entry's presets, so a role entry can declare `thinkingBudget: tight` with no duplicated number.

It is a separate knob from the thinking level: omp's native `thinkingBudgets` setting has no effect on `openai-completions` request bodies, and none of omp's `thinkingFormat` dialects emit a budget field, so the extension stamps it itself. Verified against a Qwen4 vLLM deployment: the template honors top-level `thinking_budget` (overshooting it slightly) and ignores `chat_template_kwargs.thinking_budget`. `--thinking off` sends no budget; an explicit `thinking_budget` already in the request wins; models without `thinkingBudget:` are untouched.

### Subagent budget markers (optional)

A subagent role's model spec may carry a budget marker — `^presetName` or `^count` — wherever you assign it: `task.agentModelOverrides` in `config.yml`, an agent definition's `model` frontmatter (custom roles included), or a `modelRoles` value:

```yaml
task:
  agentModelOverrides:
    scout: myprovider/qwen4-reasoning^tight          # budget preset only
    reviewer: myprovider/qwen4-reasoning:xhigh^8000  # native effort + custom cap
```

The marker is `^`, not `:`: omp owns `:` for its native `:thinkingLevel` (`low`…`max`) and `:speed` suffixes, so a `:tight` spec would collide with omp's parser — and with any user-defined budget preset that happens to share an effort name. With `^`, effort and budget compose without ambiguity: the extension strips only the `^tail`, and omp routes the head — `:xhigh` included — natively.

When a child spawns with such a spec, the extension sees it at `before_subagent_spawn` — before omp resolves the model — strips the marker so routing uses the plain selector, and records the resolved cap for the child's requests. Every request of that subagent session (`ctx.agent.name`) on the mapped wire model then gets the marker's cap instead of the model entry's. Re-spawning without the marker clears the recorded cap. `/thermostat show` echoes the recorded caps. A spec whose model is unmapped in `models.yml` keeps the marker and fails omp's resolution loudly — no silent passthrough.

Keep the marker on the role, not on a per-call model: omp refuses a per-call `model` that conflicts with an `agentModelOverrides` entry for the same role (and per-call selectors only accept omp's own `:level` grammar anyway).

A complete role setup — as a named preset or as `task.agentModelOverrides` — lives in [config.example.yaml](config.example.yaml).

## Tests

`bun test` runs the unit suite plus an end-to-end wire test: a local echo server stands in for the provider, a throwaway agent directory (`PI_CODING_AGENT_DIR`) points omp at it, and a headless `omp -p` run asserts the injected parameters arrive in the real request body. The wire test skips automatically when `omp` is not on PATH.

## Requirements

- omp ≥ 19.5 (the `before_provider_request` hook and extension command API used here)
- Any OpenAI-compatible provider

## License

MIT — see [LICENSE](LICENSE).