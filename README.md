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

## Usage

```
/thermostat show [model]          # list all overrides, or one model's
/thermostat <model> key=value …   # set overrides (applies immediately, persists)
/thermostat reset <model>         # remove a model's overrides
/thermostat configure <model>     # interactive form (TUI / ACP)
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

A complete two-model provider block — a reasoning profile and a non-reasoning profile of one family, including the wire-level thinking-off pin — is in [model.example.yaml](model.example.yaml). Copy it under `providers:` in your `models.yml` and adjust the ids and `baseUrl` to the aliases your server serves.

## Tests

`bun test` runs the unit suite plus an end-to-end wire test: a local echo server stands in for the provider, a throwaway agent directory (`PI_CODING_AGENT_DIR`) points omp at it, and a headless `omp -p` run asserts the injected parameters arrive in the real request body. The wire test skips automatically when `omp` is not on PATH.

## Requirements

- omp ≥ 19.5 (the `before_provider_request` hook and extension command API used here)
- Any OpenAI-compatible provider

## License

MIT — see [LICENSE](LICENSE).