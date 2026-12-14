# omp-thermostat review findings

At commit `db9c3a0`, omp-thermostat sends per-model sampling and thinking budgets through omp’s provider request hook. The Chat Completions wire test passes with omp 19.6.0. Provider identity, effective compatibility, and the engine’s budget field limit portability across endpoints.

## Findings

1. **High — Model IDs collide across providers.** `index.ts:104`, `:462`, `:640`. The loader keeps the last configured entry for a bare ID, while commands edit the first match. A request to provider A received provider B’s temperature and budget even after editing A. Use the actual request’s provider and model ID together for lookup, commands, and persisted selections. [omp request hook](https://github.com/can1357/oh-my-pi/blob/main/docs/extensions.md#prompt-and-turn-lifecycle)
2. **High — Injection bypasses effective sampling compatibility.** `index.ts:175`, `:325`. Thermostat reads only the model entry’s raw whitelist. A provider-level whitelist permitting only `temperature` still allowed the extension to add `top_k`. Use the effective compatibility settings for the request and gate injection on the supported payload format. [omp model compatibility](https://github.com/can1357/oh-my-pi/blob/main/docs/models.md)
3. **High — Thinking detection misses supported dialects and explicit off signals.** `index.ts:301`. Hook checks produced a budget for `reasoning_effort: "none"` and for `enable_thinking: false` alongside an effort. Top-level `enable_thinking: true` and nested `reasoning.effort` were missed. Handle the effective dialect and explicit off signals for the request. [omp thinking formats](https://github.com/can1357/oh-my-pi/blob/main/docs/provider-compat-reference.md)
4. **High — Subagent caps are scoped to a role name.** `index.ts:648`, `:681`. In a hook check, a second same-role spawn with `^900` overwrote the first spawn’s `^500` before the first child loaded. The hook strips markers from every fallback selector and keeps only the first marked cap. Scope the cap to the child and resolved attempt. [omp subagent lifecycle](https://github.com/can1357/oh-my-pi/blob/main/docs/extensions.md#subagent-lifecycle)

5. **Medium — Budget writes can report success without taking effect.** `index.ts:170`, `:202`, `:788`. A configured model with no sampling, default budget, or valid custom presets is excluded from lookup. A command still saves its selection and reports success, and a role marker on that model stays in the selector. Resolve budget targets against configured models and report unknown selectors before saving.
6. **Medium — Sampling edits can drop values or accept invalid input.** `index.ts:392`, `:505`, `:822`. A single `key=value` edit replaces the entire sampling block. The form drops values outside its editable fields. An empty `temperature=` becomes zero, and the budget parser accepts fractional counts.
7. **Medium — Concurrent sessions can lose changes or send stale values.** `index.ts:480`, `:620`. Writers share a temporary filename and replace a full snapshot of the file. Other running sessions retain their cached values after a write.
8. **Low — The README’s native `/sampling` behavior is out of date.** `README.md:9`. omp documents that native overrides survive session resume. Thermostat’s payload merge takes precedence when both set the same field. [omp sampling settings](https://github.com/can1357/oh-my-pi/blob/main/docs/settings.md#sampling)

## Provider-level thinking budget configuration

Thermostat applies sampling and thinking-budget overrides only when the actual request model uses `api: openai-completions`. Other transports use omp’s native request handling. Scope the examples and functional tests to Chat Completions, with one regression check that another API receives no extension fields.

The budget amount belongs to the model or role. The request field belongs to the endpoint configuration. Use a provider-level JSON field path so the same extension can target a top-level field or a nested field.

### Worker task — Add engine examples to README.md

- [ ] Add a **Thinking budgets by engine** section to [README.md](README.md) once the setting is implemented. Give each supported engine its own copyable `models.yml` block with `api: openai-completions`, the provider-level `thinkingBudgetPath`, and a model-level `thinkingBudget`. Include the endpoint URL or a placeholder, a model ID or placeholder, and required server flags or template settings.
- Cover Strata, vLLM, Basalt, llama.cpp (including Unsloth GGUF served directly), and SGLang. Check Unsloth Studio, Ollama, and LM Studio for a documented per-request numeric budget on their Chat Completions endpoints. Add a YAML block when the field is verified. For the other endpoints, state whether the field is unsupported or unverified.
- Include the hosted Chat Completions examples below where the selected model and endpoint support a numeric budget. Identify the engine version or applicable model requirements and distinguish upstream-documented examples from live-tested examples.

| Endpoint | Proposed `thinkingBudgetPath` | Example notes |
| --- | --- | --- |
| Strata | `[thinking_budget]` | Preserve the field Thermostat sends today. Current Strata also accepts `reasoning_budget_tokens` (highest precedence), `thinking_token_budget`, and `thinking_budget_tokens`. Use one field per request. [Strata configuration](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md#config-keys-strata-modeljson-outside-args) |
| vLLM | `[thinking_token_budget]` | Show the documented native cap and the required reasoning parser. Add a reasoning configuration when the parser cannot infer the boundary tokens. Identify the older Qwen deployment described in the current README as a separate observation. [vLLM thinking budget control](https://docs.vllm.ai/en/stable/features/reasoning_outputs/#thinking-budget-control) |
| Basalt | `[thinking_budget]` | Its OpenAI endpoints accept this top-level field. Chat Completions uses `enable_thinking` or `chat_template_kwargs.enable_thinking`, with the top-level toggle taking precedence. The native API uses `thinkingBudget` and the Anthropic endpoint uses `thinking.budget_tokens`. Keep the example on Chat Completions. [Basalt REST API](https://github.com/goodmai/basalt/blob/main/docs/rest-api.md) |
| Unsloth GGUF served directly by llama.cpp | `[thinking_budget_tokens]` | Use this when omp connects directly to a compatible `llama-server` build. Its Chat Completions parser also accepts `reasoning_budget_tokens` with higher priority. The template must expose a thinking end tag. [llama.cpp request parser](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-common.cpp) |
| Unsloth Studio’s OpenAI API | Pending verification for the exact Studio build and backend | Show the GGUF model-load `reasoning_budget` setting as the server-side option. Studio source also forwards the Anthropic request budget to llama-server as `thinking_budget_tokens`. Verify that Studio’s OpenAI endpoint forwards and enforces a request-level cap before publishing a path for that endpoint. [Studio request models](https://github.com/unslothai/unsloth/blob/main/studio/backend/models/inference.py) · [Studio routes](https://github.com/unslothai/unsloth/blob/main/studio/backend/routes/inference.py) |
| SGLang strict Chat Completions | `[custom_params, thinking_budget]` | Show the strict-thinking server setup and preserve other entries in `custom_params`. [SGLang thinking budgets](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/thinking_budget.mdx) |

### Example provider block

An example of the proposed configuration in `models.yml`

```yaml
providers:
  local:
    # Existing baseUrl and credentials go here.
    api: openai-completions
    thinkingBudgetPath: [thinking_token_budget]
    models:
      - id: my-reasoning-model
        thinkingBudget: balanced
```

Resolve the path from the actual request provider. Preserve any explicit value already at that path and any sibling keys in nested objects. Apply the resolved budget only when thinking is enabled. Keep top-level `thinking_budget` as the compatibility default for existing configurations and expose an explicit disabled value for unsupported endpoints. These keys describe a proposal for the extension.

## Hosted Chat Completions examples

Use `api: openai-completions` for these examples. For hosted gateways, confirm that omp resolves the selected model to that transport and that the selected model supports a numeric budget.

- **Alibaba Cloud Model Studio.** For supported Qwen models on its Chat Completions endpoint, use `thinkingBudgetPath: [thinking_budget]`. Check the model’s rules for combining it with `reasoning_effort`. [Alibaba Chat Completions reference](https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions)
- **OpenRouter, optional.** For a Chat Completions route whose selected model advertises numeric budget support, use `thinkingBudgetPath: [reasoning, max_tokens]`. Check how the selected route handles `reasoning.effort`. [OpenRouter reasoning controls](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens)

## Verification

`bun test` with omp 19.6.0 passed all 23 tests, including the local echo-server wire test. Direct hook checks reproduced the identity collision, inherited-whitelist bypass, incorrect thinking detection, same-role cap overwrite, and the ineffective budget on a configured model. Live-engine budget enforcement remains unverified.

## Acceptance criteria

- Requests for the same model ID on two providers use the correct sampling overrides and budget. Editing or resetting one provider’s entry leaves the other provider’s entry intact. Existing unambiguous bare-ID usage remains supported.

- Requests using any API other than `openai-completions` receive no extension fields. On Chat Completions, sampling injection respects an empty whitelist, inherits provider-level limits, and uses the effective request-model compatibility. Penalties and `min_p` stay opt-in.

- The provider path handles both top-level and nested fields. A pre-existing value at the target path and sibling keys survive injection. Legacy configurations retain the existing default. Explicit opt-out and thinking-off requests omit the extension’s budget. Positive token counts are integers.

- Parallel same-role children receive their own caps. A fallback attempt receives the cap associated with that attempt’s selector. A configured model with no sampling block can receive a budget, and commands reject unknown targets before persisting a selection.

- Single-key edits preserve unrelated sampling settings. Invalid input leaves the file intact. Concurrent updates preserve independent edits and write a consistent file. Verify the backup before the first write to `models.yml`.

- Run `bun test` with `omp` on `PATH`. Extend the wire coverage to assert provider identity, inherited whitelists, nested budget paths, and an off request. For engine support claims, verify actual cap enforcement on the named engine and version.
- Review the example YAML against the exact engine release and API endpoint. With thinking enabled, compare the same prompt at a low budget and at a higher or omitted budget. Check that the engine ends reasoning and still produces an answer. Label examples based on upstream documentation separately from live-verified examples.
