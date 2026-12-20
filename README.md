# omp-thermostat

Per-model sampling parameter overrides for [oh-my-pi](https://github.com/can1357/oh-my-pi) (omp): provider-agnostic, persisted in `models.yml`.

## Motivation

qwen4 — the local model family this setup runs — produces materially different output quality depending on whether reasoning is **enabled or disabled**, and the two modes want **different sampling parameters** — per the model's own docs (2026-12): thinking mode `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`; non-thinking mode `temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0`. The deltas when reasoning is off: `temperature` 1.0→0.7, `top_p` 0.95→0.80, `presence_penalty` 0.0→1.5.

omp has no per-model sampling configuration of its own: it sends sampling parameters from its global settings layer, and with no `settings.yml` present it omits the fields entirely, leaving the provider's defaults in charge. The built-in `/sampling` overrides apply to subsequent turns and survive resuming the session, but they are one global session value, not per-model; when both set the same field, omp-thermostat's payload merge wins. Expressing the difference above therefore means either two model entries each carrying its own sampling block, or re-typing overrides every session.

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
/budget                           # show the current model's effective cap and its source
/budget <preset|count>            # set this session branch's cap for the current model
/budget clear                     # remove this branch's override; the model's models.yml default applies
/budget <model> <preset|count>    # same as above, for an explicit model
/budget <model> clear             # remove that model's override on this branch
/thermostat budget …              # alias for /budget (same handler, backward compatible)
/thermostat show [model]          # list all overrides, or one model's
/thermostat <model> key=value …   # set overrides (applies immediately, persists)
/thermostat reset <model>         # remove a model's overrides
/thermostat configure [model]     # interactive form (TUI / ACP); bare form uses the session model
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

Set a cap with `/budget` — a preset name, any positive token count, or `clear` to remove the selection:

```
/budget some-model balanced
/budget 500
```

Selecting a preset records its resolved token count for the active session branch. Set the preset again after changing its count in `models.yml`. Thermostat restores the branch’s selection when reopening the session or navigating its history. When upgrading from global selections in `thermostat.json`, set the desired budget with `/budget` on each branch that needs an override. `/thermostat budget <model>` shows that model’s effective value.

A model entry may also declare a default cap in `models.yml` (`thinkingBudget: balanced`, or a positive count); it is injected while no selection exists and `show` tags it `[models.yml]`. `thinkingBudget:` accepts a preset name in the file too — injection resolves the name against the entry's presets, so a role entry can declare `thinkingBudget: tight` with no duplicated number.

It is a separate knob from the thinking level: omp's native `thinkingBudgets` setting has no effect on `openai-completions` request bodies, and none of omp's `thinkingFormat` dialects emit a budget field, so the extension stamps it itself. Where the cap lands on the wire is per-engine — see [Thinking budgets by engine](#thinking-budgets-by-engine). Verified against a Qwen4 vLLM deployment: the template honors top-level `thinking_budget` (overshooting it slightly) and ignores `chat_template_kwargs.thinking_budget`. `--thinking off` sends no budget; an explicit `thinking_budget` already in the request wins; models without `thinkingBudget:` are untouched.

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

Subagents do **not** inherit the parent session's `/budget` override: a child's cap comes only from its own role spec's `^marker` or the model entry's `thinkingBudget:` default, exactly as before.

The marker is a dispatch-time mechanism for children: the main session has no spawn event, so a marker on `modelRoles.default` — or on whatever role the main session runs under — is not applied there. For the main session, declare the cap on the model entry (`thinkingBudget:`, see [Configuration](#configuration)) or select one with `/budget`.

Keep the marker on the role, not on a per-call model: omp refuses a per-call `model` that conflicts with an `agentModelOverrides` entry for the same role (and per-call selectors only accept omp's own `:level` grammar anyway).

A complete role setup — as a named preset or as `task.agentModelOverrides` — lives in [config.example.yaml](config.example.yaml).

## Thinking budgets by engine

The budget amount belongs to the model (`thinkingBudget:`); the wire field belongs to the endpoint. A provider-level `thinkingBudgetPath:` says where the cap goes: a list of segments deep-sets it at a nested path (sibling keys preserved, an explicit value already at the path wins), `false` disables budget injection entirely, and absent sends the legacy top-level `thinking_budget`. Every block below is `api: openai-completions`; other transports get omp's native request handling and no extension fields.

### Live-tested

**Strata** — top-level `thinking_budget`; the server also accepts `reasoning_budget_tokens` (highest precedence), `thinking_token_budget`, and `thinking_budget_tokens`, so use one field per request. [Strata config keys](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md#config-keys-strata-modeljson-outside-args). Verified 2026-12-14 against a local Strata at `http://127.0.0.1:47831/v1` (`qwen4-reasoning`): `thinking_budget: 200` kept reasoning short (~230 chars) and the model still ended and answered; 8000 grew reasoning (~530 chars); omitted, reasoning ran naturally. All three runs finished with `stop` and an answer. The server exposes no version endpoint.

```yaml
providers:
  strata:
    baseUrl: http://127.0.0.1:47831/v1 # your Strata endpoint
    api: openai-completions
    thinkingBudgetPath: [thinking_budget]
    models:
      - id: qwen4-reasoning
        thinkingBudget: balanced
```

### Upstream-documented, not live-tested here

**vLLM** — the native cap is `thinking_token_budget`; the serving template needs a reasoning parser (`--reasoning-parser <name>`) so the engine can find the boundary tokens, and a `reasoning` configuration when the parser cannot infer them. [vLLM thinking budget control](https://docs.vllm.ai/en/stable/features/reasoning_outputs/#thinking-budget-control). The older Qwen4 vLLM deployment mentioned above is a separate observation: its template honored top-level `thinking_budget`.

```yaml
providers:
  vllm:
    baseUrl: http://127.0.0.1:8000/v1 # your engine's OpenAI-compatible endpoint
    api: openai-completions
    thinkingBudgetPath: [thinking_token_budget]
    models:
      - id: your-served-model-id
        thinkingBudget: balanced
```

**Basalt** — its OpenAI Chat Completions endpoint accepts top-level `thinking_budget`; thinking toggles with `enable_thinking` or `chat_template_kwargs.enable_thinking`, the top-level toggle winning. The native API uses `thinkingBudget` and the Anthropic endpoint `thinking.budget_tokens` — keep the example on Chat Completions. [Basalt REST API](https://github.com/goodmai/basalt/blob/main/docs/rest-api.md).

```yaml
providers:
  basalt:
    baseUrl: <your Basalt OpenAI-compatible endpoint>
    api: openai-completions
    thinkingBudgetPath: [thinking_budget]
    models:
      - id: your-served-model-id
        thinkingBudget: balanced
```

**llama.cpp, Unsloth GGUF served directly** — the Chat Completions parser accepts `thinking_budget_tokens`; `reasoning_budget_tokens` takes higher priority. The GGUF template must expose a thinking end tag so the server can stop reasoning at the cap. [llama.cpp server request parser](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-common.cpp).

```yaml
providers:
  llama-cpp:
    baseUrl: http://127.0.0.1:8080/v1 # your llama-server endpoint
    api: openai-completions
    thinkingBudgetPath: [thinking_budget_tokens]
    models:
      - id: your-unsloth-gguf-id
        thinkingBudget: balanced
```

**SGLang, strict thinking** — strict-thinking servers read the cap from `custom_params.thinking_budget`; the deep-set preserves other `custom_params` entries. [SGLang thinking budgets](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/thinking_budget.mdx).

```yaml
providers:
  sglang:
    baseUrl: http://127.0.0.1:30000/v1 # your SGLang endpoint
    api: openai-completions
    thinkingBudgetPath: [custom_params, thinking_budget]
    models:
      - id: your-served-model-id
        thinkingBudget: balanced
```

### Unsupported or unverified

- **Unsloth Studio's OpenAI API** — unverified for the exact Studio build: its source forwards the Anthropic request budget to llama-server as `thinking_budget_tokens`, but whether Studio's OpenAI endpoint forwards and enforces a request-level cap is unconfirmed. The server-side option is the GGUF model-load `reasoning_budget` setting. [Studio request models](https://github.com/unslothai/unsloth/blob/main/studio/backend/models/inference.py) · [Studio routes](https://github.com/unslothai/unsloth/blob/main/studio/backend/routes/inference.py). No block published.
- **Ollama** — no documented per-request numeric thinking budget on its Chat Completions endpoint; the `think` toggle is boolean only. No block.
- **LM Studio** — no documented per-request numeric budget on its OpenAI-compatible endpoint. No block.

### Hosted gateways

**Alibaba Cloud Model Studio** — supported Qwen models accept top-level `thinking_budget` on Chat Completions; check the model's rules for combining it with `reasoning_effort`. Upstream-documented. [Alibaba reference](https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions).

```yaml
providers:
  alibaba:
    baseUrl: <Alibaba Model Studio OpenAI-compatible endpoint>
    api: openai-completions
    thinkingBudgetPath: [thinking_budget]
    models:
      - id: your-supported-qwen-id
        thinkingBudget: balanced
```

**OpenRouter (optional)** — routes whose model advertises numeric budget support use `reasoning.max_tokens`; check how the route handles `reasoning.effort`. Upstream-documented. [OpenRouter reasoning tokens](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens).

```yaml
providers:
  openrouter:
    baseUrl: https://openrouter.ai/api/v1
    api: openai-completions
    thinkingBudgetPath: [reasoning, max_tokens]
    models:
      - id: your-route-model-id
        thinkingBudget: balanced
```

## Tests

`bun test` runs the unit suite plus an end-to-end wire test: a local echo server stands in for the provider, a throwaway agent directory (`PI_CODING_AGENT_DIR`) points omp at it, and a headless `omp -p` run asserts the injected parameters arrive in the real request body. The wire test skips automatically when `omp` is not on PATH.

## Requirements

- omp ≥ 19.5 (the `before_provider_request` hook and extension command API used here)
- Any OpenAI-compatible provider

## License

MIT — see [LICENSE](LICENSE).