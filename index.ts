/**
 * omp-thermostat — per-model sampling parameter overrides for oh-my-pi.
 *
 * Reads per-model `sampling:` blocks from `~/.omp/agent/models.yml`, injects
 * them into outgoing OpenAI-compatible provider requests via the
 * `before_provider_request` hook, and exposes `/thermostat` for mid-session,
 * file-persistent edits (show / set / reset / configure). Selected thinking
 * budgets live in the extension's own `thermostat.json` (same directory as
 * models.yml), not in models.yml; a `^presetName` or `^count` budget marker
 * on a subagent role's model spec is resolved at `before_subagent_spawn` and
 * caps that subagent's requests.
 *
 * Provider-agnostic: injects only standard OpenAI-compatible sampling field
 * names, only keys present in config, intersected with the model's native
 * `compat.samplingParameters` whitelist when the entry declares one.
 * Unknown keys are never forwarded.
 */
import {
	chmodSync,
	closeSync,
	copyFileSync,
	existsSync,
	openSync,
	readFileSync,
	renameSync,
	rmSync,
	statSync,
	writeFileSync,
} from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, join } from "node:path";
import { isMap, isScalar, isSeq, parse, parseDocument } from "yaml";
import type { Document, YAMLMap } from "yaml";
import type { ExtensionAPI, ExtensionCommandContext } from "@oh-my-pi/pi-coding-agent";

/** Keys the extension injects without any per-deployment opt-in. */
export const DEFAULT_SAMPLING_KEYS = ["temperature", "top_p", "top_k", "seed"] as const;

/**
 * Every standard OpenAI-compatible sampling key the extension knows.
 * A top-level `samplingAllowedKeys: [...]` in models.yml extends injection
 * beyond DEFAULT_SAMPLING_KEYS (per-deployment opt-in, plan §4).
 */
export const KNOWN_SAMPLING_KEYS: readonly string[] = [
	...DEFAULT_SAMPLING_KEYS,
	"min_p",
	"presence_penalty",
	"repetition_penalty",
];

export interface ModelSampling {
	/** Provider name the entry lives under (models.yml `providers:` key). */
	provider: string;
	/** Effective wire api (`model.api` ?? `provider.api`); undefined means the `openai-completions` default. */
	api?: string;
	/** Parsed `sampling:` values for one model entry. */
	values: Record<string, number>;
	/** `compat.samplingParameters` when the model entry declares it; null otherwise. */
	whitelist: string[] | null;
	/** Per-model thinking-token cap from `thinkingBudget:`; null when undeclared or malformed. */
	budget: number | null;
	/** Provider `thinkingBudgetPath:` — where the cap rides on the wire. `false` disables budget injection; undefined sends top-level `thinking_budget`. */
	budgetPath?: readonly string[] | false;
	/** Preset name when `thinkingBudget:` declared one, so `show` can echo it. */
	budgetName?: string;
	/** Where the active cap came from: a selected state entry or the declared default. */
	budgetSource?: "selected" | "default";
	/** Caps for the three fixed strategies (tight/balanced/complex): built-ins overridden by the entry's `thinkingBudgetPresets:` block. */
	presets?: Record<string, number>;
}

export interface SubagentBudget {
	/** Wire model id the override applies to (provider prefix stripped). */
	model: string;
	/** Resolved cap in tokens. */
	budget: number;
	/** Preset name when the cap named one, echoed by `show`. */
	name?: string;
}

export interface TableResult {
	table: Map<string, ModelSampling>;
	allowed: Set<string>;
}

export type LogFn = (msg: string, meta?: Record<string, unknown>) => void;

/** Form field ranges per key (plan §4); step 1 = integer-ish field. */
const KEY_RANGES: Record<string, { min?: number; max?: number; step: number }> = {
	temperature: { min: 0, max: 2, step: 0.1 },
	top_p: { min: 0, max: 1, step: 0.05 },
	top_k: { min: 0, max: 200, step: 1 },
	seed: { min: 0, step: 1 },
	min_p: { min: 0, max: 1, step: 0.01 },
	presence_penalty: { min: -2, max: 2, step: 0.1 },
	repetition_penalty: { min: 0, max: 2, step: 0.01 },
};

/**
 * Build the injection table and allowed-key set from models.yml text.
 * Pure: no host dependencies. `log` is optional (used by the extension at load).
 */
export function buildTable(yamlText: string, log?: LogFn): TableResult {
	const doc = parse(yamlText);
	const providers = doc?.providers;
	const table = new Map<string, ModelSampling>();

	const allowedExtra = Array.isArray(doc?.samplingAllowedKeys)
		? (doc.samplingAllowedKeys as unknown[]).filter((k): k is string => typeof k === "string")
		: [];
	const allowed = new Set<string>([...DEFAULT_SAMPLING_KEYS, ...allowedExtra]);

	if (providers && typeof providers === "object") {
		for (const [providerName, providerCfg] of Object.entries(providers)) {
			const providerObj = (providerCfg && typeof providerCfg === "object" ? providerCfg : {}) as Record<string, unknown>;
			const providerApi = typeof providerObj.api === "string" ? providerObj.api : undefined;
			const providerCompat = providerObj.compat;
			const providerWhitelistRaw =
				providerCompat && typeof providerCompat === "object" ? (providerCompat as Record<string, unknown>).samplingParameters : undefined;
			// Where the thinking cap goes on the wire: a nested path, or `false`
			// to disable budget injection entirely. Absent -> legacy top-level.
			const rawBudgetPath = providerObj.thinkingBudgetPath;
			let budgetPath: readonly string[] | false | undefined;
			if (rawBudgetPath === false) {
				budgetPath = false;
			} else if (
				Array.isArray(rawBudgetPath) &&
				rawBudgetPath.length > 0 &&
				rawBudgetPath.every((s): s is string => typeof s === "string" && s !== "")
			) {
				budgetPath = rawBudgetPath;
			} else if (rawBudgetPath !== undefined) {
				log?.("thermostat: ignoring malformed thinkingBudgetPath", { provider: providerName, value: rawBudgetPath });
			}
			const models = providerObj.models;
			if (!Array.isArray(models)) continue;
			for (const model of models) {
				if (!model || typeof model !== "object") continue;
				const entry = model as Record<string, unknown>;
				const id = entry.id;
				if (typeof id !== "string") continue;
				const sampling = entry.sampling;
				const values: Record<string, number> = {};
				if (sampling && typeof sampling === "object") {
					for (const [key, value] of Object.entries(sampling as Record<string, unknown>)) {
						if (!KNOWN_SAMPLING_KEYS.includes(key)) {
							log?.("thermostat: ignoring unknown sampling key", { model: id, key });
							continue;
						}
						if (typeof value === "number" && Number.isFinite(value)) {
							values[key] = value;
						} else {
							log?.("thermostat: ignoring malformed sampling value", { model: id, key, value });
						}
					}
				}

				// Per-model caps for the three fixed budget strategies; unknown
				// names are logged and skipped.
				const presets: Record<string, number> = { ...BUDGET_PRESETS };
				const rawPresets = entry.thinkingBudgetPresets;
				if (rawPresets !== undefined) {
					if (rawPresets && typeof rawPresets === "object" && !Array.isArray(rawPresets)) {
						for (const [name, value] of Object.entries(rawPresets as Record<string, unknown>)) {
							if (name in BUDGET_PRESETS && typeof value === "number" && Number.isFinite(value) && value > 0) {
								presets[name] = value;
							} else {
								log?.("thermostat: ignoring unknown or malformed thinkingBudgetPresets entry", { model: id, name, value });
							}
						}
					} else {
						log?.("thermostat: ignoring malformed thinkingBudgetPresets", { model: id, value: rawPresets });
					}
				}

				// Per-model thinking-token cap, independent of the selected thinking
				// level; sent as top-level `thinking_budget` when thinking engages.
				// Either a positive count or the name of one of the entry's presets —
				// a name resolves here so its number lives in exactly one place.
				let budget: number | null = null;
				let budgetName: string | undefined;
				let budgetSource: "selected" | "default" | undefined;
				if (entry.thinkingBudget !== undefined) {
					const raw = entry.thinkingBudget;
					if (typeof raw === "number" && Number.isFinite(raw) && raw > 0) {
						budget = raw;
						budgetSource = "default";
					} else if (typeof raw === "string" && presets[raw] !== undefined) {
						budget = presets[raw];
						budgetName = raw;
						budgetSource = "default";
					} else {
						log?.("thermostat: ignoring malformed thinkingBudget", { model: id, value: raw });
					}
				}

				// Effective whitelist: model-level compat wins, then provider-level,
				// else null (unrestricted). An empty array stays empty and injects
				// nothing.
				const modelCompat = entry.compat;
				const modelWhitelistRaw =
					modelCompat && typeof modelCompat === "object" ? (modelCompat as Record<string, unknown>).samplingParameters : undefined;
				const whitelistRaw = modelWhitelistRaw !== undefined ? modelWhitelistRaw : providerWhitelistRaw;
				const whitelist = Array.isArray(whitelistRaw)
					? whitelistRaw.filter((v): v is string => typeof v === "string")
					: null;
				const api = (typeof entry.api === "string" ? entry.api : undefined) ?? providerApi;

				table.set(`${providerName}/${id}`, { provider: providerName, api, values, whitelist, budget, budgetName, budgetSource, presets, budgetPath });
			}
		}
	}

	return { table, allowed };
}

/**
 * Resolve a lookup of `model` (bare wire id or canonical `provider/id`) to a
 * table key: an exact canonical key wins, then `provider/model`, then a bare
 * id when exactly one entry carries it. Undefined when ambiguous or unknown.
 * Pure.
 */
export function resolveModelKey(
	table: Map<string, ModelSampling>,
	provider: string | undefined,
	model: string,
): string | undefined {
	if (table.has(model)) return model;
	if (provider !== undefined) {
		const qualified = `${provider}/${model}`;
		if (table.has(qualified)) return qualified;
	}
	let found: string | undefined;
	let count = 0;
	for (const key of table.keys()) {
		if (key.endsWith(`/${model}`)) {
			count++;
			found = key;
		}
	}
	return count === 1 ? found : undefined;
}

/**
 * Apply selected budget caps (from the extension state file) onto a built
 * table: a preset name resolves against the entry's presets, a positive count
 * applies literally; unmapped models and malformed values are logged and
 * skipped. Mutates `table`; touched entries are tagged as selected.
 */
export function applySelections(
	table: Map<string, ModelSampling>,
	selections: Record<string, string | number>,
	log?: LogFn,
): void {
	for (const [model, raw] of Object.entries(selections)) {
		const key = resolveModelKey(table, undefined, model);
		const entry = key !== undefined ? table.get(key) : undefined;
		if (!entry) {
			log?.("thermostat: ignoring selected budget for an unmapped model", { model });
			continue;
		}
		const presets = entry.presets ?? BUDGET_PRESETS;
		if (typeof raw === "number" && Number.isFinite(raw) && raw > 0) {
			entry.budget = raw;
			entry.budgetName = undefined;
			entry.budgetSource = "selected";
			continue;
		}
		if (typeof raw === "string" && presets[raw] !== undefined) {
			entry.budget = presets[raw];
			entry.budgetName = raw;
			entry.budgetSource = "selected";
			continue;
		}
		log?.("thermostat: ignoring malformed selected budget", { model, value: raw });
	}
}

export interface BudgetSuffix {
	/** Wire model id (provider prefix stripped). */
	model: string;
	/** Resolved cap in tokens; null when the tail named neither preset nor count (the marker is stripped so the model still resolves). */
	budget: number | null;
	/** Preset name when the suffix named one. */
	name?: string;
	/** The selector with the `^suffix` removed — what omp routes on (native `:effort`/`:speed` suffixes preserved). */
	stripped: string;
}

/**
 * A `^suffix` on a model selector naming a thinking-budget preset or a
 * positive count for the selector's model entry, e.g.
 * `provider/qwen4-reasoning:xhigh^8000`. The budget marker is `^` — never
 * `:`, which omp owns for `:thinkingLevel`/`:speed` — so effort and budget
 * compose without ambiguity. Pure; undefined when the selector carries no
 * marker or the model is unmapped. When the model maps but the tail is
 * neither preset nor count, the result carries `budget: null` so the caller
 * strips the marker and the model still resolves.
 */
export function resolveBudgetSuffix(pattern: string, table: Map<string, ModelSampling>): BudgetSuffix | undefined {
	const cut = pattern.lastIndexOf("^");
	if (cut <= 0 || cut === pattern.length - 1) return undefined;

	const head = pattern.slice(0, cut);
	const tail = pattern.slice(cut + 1);
	// The head may carry omp-native `:effort`/`:speed` suffixes (and model ids
	// may contain colons, e.g. `qwen3:8b`): try the longest table-key match
	// first, including a unique bare id. `stripped` keeps the head untouched
	// for omp routing.
	let key = head;
	for (;;) {
		const canonical = table.get(key) !== undefined ? key : resolveModelKey(table, undefined, key);
		if (canonical !== undefined) {
			const slash = canonical.indexOf("/");
			return resolveTail(table.get(canonical)!, slash === -1 ? canonical : canonical.slice(slash + 1), tail, head);
		}
		const colon = key.lastIndexOf(":");
		if (colon <= 0) return undefined;
		key = key.slice(0, colon);
	}
}

/** Resolve a marker tail (preset name or positive count) against a table entry. */
function resolveTail(
	entry: ModelSampling,
	model: string,
	tail: string,
	stripped: string,
): BudgetSuffix {
	const presets = entry.presets ?? BUDGET_PRESETS;
	if (presets[tail] !== undefined) return { model, budget: presets[tail], name: tail, stripped };
	const num = Number(tail);
	if (Number.isInteger(num) && num > 0) return { model, budget: num, stripped };
	return { model, budget: null, stripped };
}

/**
 * Compute the sampling parameters to inject for a model: config values
 * filtered to allowed keys, then intersected with the native whitelist
 * when the model entry declares one. Pure.
 */
export function computeInjection(entry: ModelSampling, allowed: Set<string>): Record<string, number> {
	const out: Record<string, number> = {};
	for (const [key, value] of Object.entries(entry.values)) {
		if (!allowed.has(key)) continue;
		if (entry.whitelist && !entry.whitelist.includes(key)) continue;
		out[key] = value;
	}
	return out;
}

/**
 * Thinking-token budget for a request body, from the model's `thinkingBudget:`
 * cap. Defined only when the request actually engages thinking (chat-template
 * kwargs or a top-level effort) and carries no explicit budget already; the
 * caller sends it where the provider puts it (`thinkingBudgetPath:`, default
 * top-level `thinking_budget`). `override` (a cap recorded at subagent spawn)
 * replaces the entry cap for one request.
 * Off and unmapped requests get undefined. Pure.
 */
export function computeThinkingBudget(
	entry: ModelSampling,
	body: Record<string, unknown>,
	override?: number,
): number | undefined {
	const cap = override ?? entry.budget;
	if (cap === null) return undefined;
	// Provider disabled budget injection entirely.
	if (entry.budgetPath === false) return undefined;
	// An explicit budget already on the wire wins, wherever the provider puts it.
	const existing =
		entry.budgetPath === undefined
			? (typeof body.thinking_budget === "number" ? body.thinking_budget : undefined)
			: getBudgetAt(body, entry.budgetPath);
	if (existing !== undefined) return undefined;
	const ctk = body.chat_template_kwargs;
	const kwargs =
		ctk && typeof ctk === "object" && !Array.isArray(ctk) ? (ctk as Record<string, unknown>) : undefined;
	const reasoning =
		body.reasoning && typeof body.reasoning === "object" && !Array.isArray(body.reasoning)
			? (body.reasoning as Record<string, unknown>)
			: undefined;
	// Engagement dialects across engines: top-level and chat-template kwargs
	// effort/boolean switches, plus nested `reasoning.effort`. An explicit off
	// signal ("none", false) wins over any positive one in any position.
	const onOff = (v: unknown): "on" | "off" | undefined => (v === true ? "on" : v === false ? "off" : undefined);
	const effort = (v: unknown): "on" | "off" | undefined =>
		typeof v === "string" ? (v === "none" ? "off" : "on") : undefined;
	const signals = [
		effort(body.reasoning_effort),
		effort(kwargs?.reasoning_effort),
		effort(reasoning?.effort),
		onOff(body.enable_thinking),
		onOff(kwargs?.enable_thinking),
		onOff(body.thinking),
		onOff(kwargs?.thinking),
	];
	if (signals.includes("off") || !signals.includes("on")) return undefined;
	return cap;
}

/**
 * Reads the number at a nested path in a request body; undefined when the
 * path is absent or its leaf is not a number. Pure.
 */
export function getBudgetAt(body: Record<string, unknown>, path: readonly string[]): number | undefined {
	let cur = body;
	for (const seg of path.slice(0, -1)) {
		const next = cur[seg];
		if (!next || typeof next !== "object" || Array.isArray(next)) return undefined;
		// Narrowed above to a non-array object; unknown needs the structural cast.
		cur = next as Record<string, unknown>;
	}
	const leaf = cur[path[path.length - 1]];
	return typeof leaf === "number" ? leaf : undefined;
}

/**
 * Deep-sets `value` at `path` in a copy of the body, preserving sibling keys
 * and any pre-existing intermediate objects; the explicit value wins at the
 * leaf. Pure.
 */
export function setBudgetAt(body: Record<string, unknown>, path: readonly string[], value: number): Record<string, unknown> {
	const out: Record<string, unknown> = { ...body };
	let cur = out;
	for (const seg of path.slice(0, -1)) {
		const next = cur[seg];
		if (next && typeof next === "object" && !Array.isArray(next)) {
			// Narrowed above to a non-array object; unknown needs the structural cast.
			const cloned: Record<string, unknown> = { ...(next as Record<string, unknown>) };
			cur[seg] = cloned;
			cur = cloned;
		} else {
			const made: Record<string, unknown> = {};
			cur[seg] = made;
			cur = made;
		}
	}
	cur[path[path.length - 1]] = value;
	return out;
}

/**
 * Copy semantics: returns a new body object with injected params merged in,
 * or undefined when nothing is injected (caller returns the original payload).
 * Pure.
 */
export function applyToBody(
	body: unknown,
	entry: ModelSampling | undefined,
	allowed: Set<string>,
): Record<string, unknown> | undefined {
	if (!body || typeof body !== "object" || Array.isArray(body)) return undefined;
	if (typeof (body as Record<string, unknown>).model !== "string") return undefined;
	if (!entry) return undefined;
	if (entry.api !== undefined && entry.api !== "openai-completions") return undefined;
	const injection = computeInjection(entry, allowed);
	if (Object.keys(injection).length === 0) return undefined;
	return { ...(body as Record<string, unknown>), ...injection };
}

export type CommandAction =
	| { action: "show"; model?: string }
	| { action: "set"; model: string; values: Record<string, number> }
	| { action: "reset"; model: string }
	| { action: "configure"; model?: string }
	| { action: "budgetShow"; model?: string }
	| { action: "budget"; model: string; value: string }
	| { action: "error"; message: string };

/**
 * Built-in thinking-budget presets for `/thermostat budget`; a per-model
 * `thinkingBudgetPresets:` block on a model entry overrides or extends them.
 * Any positive token count also works as a value.
 */
export const BUDGET_PRESETS: Readonly<Record<string, number>> = {
	tight: 2000,
	balanced: 4000,
	complex: 8000,
};

const USAGE =
	"/thermostat show [model] | <model> key=value … | reset <model> | configure [model] | budget [model] [preset|tokens|clear]";

/**
 * Parse `/thermostat` arguments. Pure.
 *   "" or "show"             -> show
 *   "show <model>"           -> show <model>
 *   "reset <model>"          -> reset
 *   "configure <model>"      -> configure
 *   "budget <model> <value>" -> budget; value = preset name, positive count, or "clear"
 *   "<model> key=value …"    -> set (every pair must be a known key with a numeric value)
 * Anything malformed        -> error with a usage message.
 */
export function parseCommandArgs(args: string): CommandAction {
	const trimmed = args.trim();
	if (trimmed === "" || trimmed === "show") return { action: "show" };
	if (trimmed.startsWith("show ")) {
		const rest = trimmed.slice("show ".length).trim();
		if (rest === "") return { action: "show" };
		if (rest.includes(" ")) return { action: "error", message: `show takes at most one model. ${USAGE}` };
		return { action: "show", model: rest };
	}
	const parts = trimmed.split(/\s+/);
	const head = parts[0];
	if (head === "reset") {
		if (parts.length !== 2) return { action: "error", message: `reset takes exactly one model. ${USAGE}` };
		return { action: "reset", model: parts[1] };
	}
	if (head === "configure") {
		// Bare `configure` targets the session's current model (resolved by the handler).
		if (parts.length === 1) return { action: "configure" };
		if (parts.length !== 2) return { action: "error", message: `configure takes at most one model. ${USAGE}` };
		return { action: "configure", model: parts[1] };
	}
	if (head === "budget") {
		// No value: show the cap for the named or current model; one value: set it.
		if (parts.length <= 2) return { action: "budgetShow", model: parts[1] };
		if (parts.length !== 3) {
			return { action: "error", message: `budget takes a model and a preset, a token count, or "clear". ${USAGE}` };
		}
		return { action: "budget", model: parts[1], value: parts[2] };
	}
	if (parts.length < 2) return { action: "error", message: `model with no key=value pairs. ${USAGE}` };
	const values: Record<string, number> = {};
	for (const part of parts.slice(1)) {
		const eq = part.indexOf("=");
		if (eq <= 0) return { action: "error", message: `malformed pair "${part}". ${USAGE}` };
		const key = part.slice(0, eq);
		if (!KNOWN_SAMPLING_KEYS.includes(key)) {
			return { action: "error", message: `unknown sampling key "${key}". ${USAGE}` };
		}
		const raw = part.slice(eq + 1);
		if (raw === "") {
			return { action: "error", message: `"${key}=" is empty; set a number or use reset. ${USAGE}` };
		}
		const num = Number(raw);
		if (!Number.isFinite(num)) {
			return { action: "error", message: `"${key}=${raw}" is not a number. ${USAGE}` };
		}
		const range = KEY_RANGES[key];
		if (range) {
			if (range.min !== undefined && num < range.min) {
				return { action: "error", message: `"${key}=${raw}" is below the minimum (${range.min}). ${USAGE}` };
			}
			if (range.max !== undefined && num > range.max) {
				return { action: "error", message: `"${key}=${raw}" is above the maximum (${range.max}). ${USAGE}` };
			}
			if (range.step === 1 && !Number.isInteger(num)) {
				return { action: "error", message: `"${key}=${raw}" is not an integer. ${USAGE}` };
			}
		}
		values[key] = num;
	}
	return { action: "set", model: head, values };
}

/**
 * Resolve a `/thermostat budget` value against a model's presets: "clear" ->
 * null, a preset name -> that name (the cap stays in the presets block), a
 * positive integer token count -> the count; undefined when neither. Pure.
 */
export function resolveBudgetValue(
	value: string,
	presets: Readonly<Record<string, number>>,
): string | number | null | undefined {
	if (value === "clear") return null;
	if (presets[value] !== undefined) return value;
	const num = Number(value);
	if (Number.isInteger(num) && num > 0) return num;
	return undefined;
}

function escapeHtml(value: string): string {
	return value.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

/**
 * Build the configure dialog form HTML (plan §4): a number input per allowed
 * sampling key plus any key already present in the current values, prefilled
 * from current values; empty submission removes/leaves unset. Pure.
 */
export function buildFormHtml(
	model: string,
	current: Record<string, number>,
	allowed: readonly string[],
): string {
	const modelEsc = escapeHtml(model);
	const keys = [...allowed];
	for (const key of Object.keys(current)) {
		if (!keys.includes(key)) keys.push(key);
	}
	const fields = keys.map(key => {
		const range = KEY_RANGES[key];
		const attrs = [
			`type="number"`,
			`name="${key}"`,
			`value="${current[key] !== undefined ? current[key] : ""}"`,
			`step="${range ? range.step : 0.01}"`,
			range?.min !== undefined ? `min="${range.min}"` : "",
			range?.max !== undefined ? `max="${range.max}"` : "",
		].filter(Boolean).join(" ");
		return `<p><label>${key}<br><input ${attrs}></label></p>`;
	}).join("\n");

	return [
		`<form>`,
		`  <p>Sampling overrides for ${modelEsc} (empty = remove / leave unset)</p>`,
		fields,
		`</form>`,
	].join("\n");
}

/**
 * Locate the model entry map for the bare `model` inside a parsed models.yml
 * document. With `provider` given, only that provider's section matches;
 * without it, the match must be unique across providers (ambiguous bare ids
 * return undefined).
 */
function findModelItem(doc: Document, model: string, provider?: string): YAMLMap | undefined {
	const providers = doc.get("providers");
	if (!isMap(providers)) return undefined;
	let found: YAMLMap | undefined;
	let count = 0;
	for (const pair of providers.items) {
		const providerNode = pair.value;
		if (!isMap(providerNode)) continue;
		if (provider !== undefined) {
			const name = isScalar(pair.key) ? pair.key.value : undefined;
			if (name !== provider) continue;
		}
		const models = providerNode.get("models");
		if (!isSeq(models)) continue;
		for (const entry of models.items) {
			if (!isMap(entry)) continue;
			const idNode = entry.get("id");
			const id = isScalar(idNode) ? idNode.value : idNode;
			if (id === model) {
				count++;
				found = entry;
			}
		}
	}
	return provider !== undefined ? found : count === 1 ? found : undefined;
}

/** Split a target into provider name and bare id: canonical `provider/id` splits at the first slash; a bare id has no provider. */
function splitTarget(model: string): { provider?: string; id: string } {
	const slash = model.indexOf("/");
	return slash === -1 ? { id: model } : { provider: model.slice(0, slash), id: model.slice(slash + 1) };
}

/**
 * Serialize read-modify-write access to `path` across processes: an O_EXCL
 * lockfile beside it; a lock older than 30s (crashed holder) is stolen.
 */
export function withLock<T>(path: string, fn: () => T): T {
	const lockPath = `${path}.lock`;
	const deadline = Date.now() + 5000;
	for (;;) {
		try {
			closeSync(openSync(lockPath, "wx"));
			break;
		} catch (e) {
			// Node errno objects carry `code`; catch yields unknown.
			const err = e as NodeJS.ErrnoException;
			if (err.code !== "EEXIST") throw e;
			try {
				if (Date.now() - statSync(lockPath).mtimeMs > 30_000) rmSync(lockPath, { force: true });
			} catch {
				/* lock vanished between stat and retry: loop retries the create */
			}
			if (Date.now() > deadline) throw new Error(`timed out waiting for lock ${lockPath}`);
			Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 50);
		}
	}
	try {
		return fn();
	} finally {
		rmSync(lockPath, { force: true });
	}
}

/** Last-write mtime of `path` in ms; 0 when the file is missing. Pure stat. */
export function fileMtime(path: string): number {
	try {
		return statSync(path).mtimeMs;
	} catch {
		return 0;
	}
}

let tmpCounter = 0;

/**
 * Write content to `path` atomically: keep a .bak of the original content
 * (first write only, so it survives repeated edits), then temp+rename. The
 * temp name carries pid+counter so parallel writers never share one.
 */
function atomicWrite(path: string, content: string): void {
	const bak = path + ".bak";
	if (existsSync(path) && !existsSync(bak)) copyFileSync(path, bak);
	const tmp = `${dirname(path)}/.${basename(path)}.${process.pid}.${tmpCounter++}.tmp`;
	writeFileSync(tmp, content);
	// writeFileSync would create the temp with umask defaults (often 0644);
	// models.yml can hold provider apiKeys, so carry the original mode over.
	try {
		chmodSync(tmp, statSync(path).mode);
	} catch {
		/* unstatable original: keep the temp's default mode */
	}
	renameSync(tmp, path);
}


/**
 * Merge into a model's `sampling:` block in a models.yml file: keys absent
 * from `values` survive, the rest of the document is preserved (comments
 * included, via the yaml document API). Throws when the model is not found.
 */
export function setSamplingInFile(path: string, model: string, values: Record<string, number>): void {
	withLock(path, () => {
		const doc = parseDocument(readFileSync(path, "utf8"));
		const { provider, id } = splitTarget(model);
		const item = findModelItem(doc, id, provider);
		if (!item) throw new Error(`model "${model}" not found in ${path}`);
		const merged: Record<string, number> = {};
		const existing = item.get("sampling");
		if (isMap(existing)) {
			for (const pair of existing.items) {
				const key = isScalar(pair.key) ? pair.key.value : undefined;
				const val = isScalar(pair.value) ? pair.value.value : undefined;
				if (typeof key === "string" && typeof val === "number" && Number.isFinite(val)) {
					merged[key] = val;
				}
			}
		}
		Object.assign(merged, values);
		item.set("sampling", doc.createNode(merged));
		atomicWrite(path, doc.toString());
	});
}

/**
 * Remove a model's `sampling:` block. Returns false when the model had no
 * block; throws when the model is not found.
 */
export function resetSamplingInFile(path: string, model: string): boolean {
	return withLock(path, () => {
		const doc = parseDocument(readFileSync(path, "utf8"));
		const { provider, id } = splitTarget(model);
		const item = findModelItem(doc, id, provider);
		if (!item) throw new Error(`model "${model}" not found in ${path}`);
		if (!item.has("sampling")) return false;
		item.delete("sampling");
		atomicWrite(path, doc.toString());
		return true;
	});
}

/** Extension state: selected budgets and caps recorded at subagent spawn. */
export interface ThermostatState {
	/** Model id → selected cap: preset name or positive count. */
	models: Record<string, string | number>;
	/**
	 * Agent-definition name → cap recorded from a spawn model-spec suffix. The
	 * marker lives in the role's model spec, so every child of a marked role
	 * shares that role's cap; an unmarked re-spawn clears it.
	 */
	subagents: Record<string, SubagentBudget>;
}

/** Read the state file; missing or malformed reads as empty. */
export function readState(path: string): ThermostatState {
	try {
		const doc = JSON.parse(readFileSync(path, "utf8")) as Record<string, unknown>;
		const models: Record<string, string | number> = {};
		if (doc.models && typeof doc.models === "object") {
			for (const [k, v] of Object.entries(doc.models as Record<string, unknown>)) {
				if (typeof v === "string" || typeof v === "number") models[k] = v;
			}
		}
		const subagents: Record<string, SubagentBudget> = {};
		if (doc.subagents && typeof doc.subagents === "object") {
			for (const [k, v] of Object.entries(doc.subagents as Record<string, unknown>)) {
				const e = v as Record<string, unknown>;
				if (e && typeof e.model === "string" && typeof e.budget === "number") {
					subagents[k] =
						typeof e.name === "string"
							? { model: e.model, budget: e.budget, name: e.name }
							: { model: e.model, budget: e.budget };
				}
			}
		}
		return { models, subagents };
	} catch {
		return { models: {}, subagents: {} };
	}
}

/** Persist the state file atomically (backup kept on first write). */
export function writeState(path: string, state: ThermostatState): void {
	atomicWrite(path, `${JSON.stringify(state, null, 2)}\n`);
}

/**
 * Set or clear a model's selected thinking budget — a preset name or a
 * positive count — in the state file. Returns false when clearing an absent
 * selection.
 */
export function setBudgetSelection(path: string, model: string, budget: string | number | null): boolean {
	return withLock(path, () => {
		const state = readState(path);
		if (budget === null) {
			if (state.models[model] === undefined) return false;
			delete state.models[model];
		} else {
			state.models[model] = budget;
		}
		writeState(path, state);
		return true;
	});
}

/**
 * Record or clear the thinking-budget cap for one agent definition in the
 * state file. Returns false when clearing an absent cap.
 */
export function setSubagentBudget(path: string, agent: string, entry: SubagentBudget | null): boolean {
	return withLock(path, () => {
		const state = readState(path);
		if (entry === null) {
			if (state.subagents[agent] === undefined) return false;
			delete state.subagents[agent];
		} else {
			state.subagents[agent] = entry;
		}
		writeState(path, state);
		return true;
	});
}

/** models.yml location: the agent-directory override omp itself honors (PI_CODING_AGENT_DIR), else the default profile. */
const modelsPath = () =>
	join(process.env.PI_CODING_AGENT_DIR || join(homedir(), ".omp", "agent"), "models.yml");

/** Extension state (selected budgets, spawn-recorded caps): next to models.yml. */
const statePath = () => join(dirname(modelsPath()), "thermostat.json");

export default function (pi: ExtensionAPI) {
	let state: TableResult = { table: new Map(), allowed: new Set(DEFAULT_SAMPLING_KEYS) };
	let subs = new Map<string, SubagentBudget>();
	let cacheStamp = { models: 0, state: 0 };

	const log: LogFn = (msg, meta) => {
		try {
			pi.logger.debug(msg, meta);
		} catch {
			/* host logger unavailable */
		}
	};

	const reload = () => {
		try {
			const built = buildTable(readFileSync(modelsPath(), "utf8"), log);
			const recorded = readState(statePath());
			applySelections(built.table, recorded.models, log);
			state = built;
			subs = new Map(Object.entries(recorded.subagents));
			log("thermostat: loaded sampling table", {
				models: [...state.table.keys()],
				allowedKeys: [...state.allowed],
				subagentCaps: [...subs.keys()],
			});
		} catch (e) {
			state = { table: new Map(), allowed: new Set(DEFAULT_SAMPLING_KEYS) };
			subs = new Map();
			log("thermostat: could not read models.yml; injection disabled", { error: String(e) });
		}
		cacheStamp = { models: fileMtime(modelsPath()), state: fileMtime(statePath()) };
	};
	/** Reload when models.yml or the state file changed outside this process. */
	const refresh = () => {
		const models = fileMtime(modelsPath());
		const state_ = fileMtime(statePath());
		if (models !== cacheStamp.models || state_ !== cacheStamp.state) reload();
	};
	reload();

	pi.on("before_provider_request", (event, ctx) => {
		refresh();
		try {
			const body = event.payload;
			if (!body || typeof body !== "object" || Array.isArray(body)) return;
			const model = (body as Record<string, unknown>).model;
			if (typeof model !== "string") return;
			const provider = (ctx.model as { provider?: string } | undefined)?.provider;
			const key = resolveModelKey(state.table, provider, model);
			const entry = key !== undefined ? state.table.get(key) : undefined;
			if (!entry) return;
			// Extension fields (sampling params, thinking_budget) are openai-completions
			// wire shapes; other apis get the payload untouched.
			if (entry.api !== undefined && entry.api !== "openai-completions") return;
			// Cap recorded at spawn under the agent-definition name; the model part
			// guards against a mis-routed request. Children run in their own process
			// and read the recorded cap when their extension loads.
			const agentName = (ctx as { agent?: { name?: string } } | undefined)?.agent?.name;
			const sub = agentName !== undefined ? subs.get(agentName) : undefined;
			if (sub && sub.model !== model) {
				log("thermostat: subagent budget skipped; model mismatch", { agent: agentName, mapped: sub.model, model });
			}
			const override = sub && sub.model === model ? sub.budget : undefined;
			const out = applyToBody(body, entry, state.allowed);
			const budget = computeThinkingBudget(entry, body as Record<string, unknown>, override);
			if (out === undefined && budget === undefined) return;
			const base = out ?? { ...(body as Record<string, unknown>) };
			if (budget === undefined) {
				const keys = Object.keys(computeInjection(entry, state.allowed));
				log("thermostat: injected sampling params", { model, keys });
				return base;
			}
			const path = entry.budgetPath;
			const result = path !== false && path !== undefined ? setBudgetAt(base, path, budget) : { ...base, thinking_budget: budget };
			log("thermostat: injected thinking budget", {
				model,
				thinking_budget: budget,
				path: path !== false && path !== undefined ? path.join(".") : "thinking_budget",
			});
			return result;
		} catch (e) {
			log("thermostat: injection skipped after error", { error: String(e) });
			return;
		}
	});

	// Subagent budget markers: a role's model spec (task.agentModelOverrides
	// or agent frontmatter) may carry `^presetName` or `^count`. This runs at
	// dispatch, before the child resolves its model: strip the marker so omp
	// routes the head (native `:effort`/`:speed` suffixes included), and record
	// the resolved cap for the child's process. Re-spawning without a marker
	// clears a stale cap. Caps are keyed by role name: patterns expand from the
	// role definition, so concurrent same-role spawns record the same cap; a
	// refresh or clear only happens when the role spec changes between spawns.
	pi.on("before_subagent_spawn", (event) => {
		refresh();
		try {
			const patterns = event.patterns;
			let stripped: string[] | undefined;
			let cap: SubagentBudget | undefined;
			for (let i = 0; i < patterns.length; i++) {
				const r = resolveBudgetSuffix(patterns[i], state.table);
				if (!r) continue;
				if (!stripped) stripped = [...patterns];
				stripped[i] = r.stripped;
				if (r.budget === null) {
					log("thermostat: unknown budget marker, stripped so the model resolves", { pattern: patterns[i], model: r.model });
				} else if (!cap) {
					cap = { model: r.model, budget: r.budget, name: r.name };
				}
			}
			const agentName = event.agent;
			if (agentName !== undefined) {
				const cur = readState(statePath()).subagents[agentName];
				if (cap && (!cur || cur.model !== cap.model || cur.budget !== cap.budget || cur.name !== cap.name)) {
					setSubagentBudget(statePath(), agentName, cap);
					log("thermostat: subagent budget cap recorded", { agent: agentName, model: cap.model, budget: cap.budget });
					reload();
				} else if (!cap && cur) {
					setSubagentBudget(statePath(), agentName, null);
					log("thermostat: cleared stale subagent budget cap", { agent: agentName });
					reload();
				}
			}
			if (stripped) {
				return cap ? { model: stripped, note: `thinking budget ${cap.name ?? cap.budget}` } : { model: stripped };
			}
			return;
		} catch (e) {
			log("thermostat: spawn suffix handling skipped after error", { error: String(e) });
			return;
		}
	});

	const fmtValues = (values: Record<string, number>): string =>
		Object.entries(values)
			.map(([k, v]) => `${k}=${v}`)
			.join(", ") || "(none)";

	const describeEntry = (id: string, entry: ModelSampling): string =>
		`${id}: ${fmtValues(entry.values)}${entry.whitelist ? ` | whitelist: ${entry.whitelist.join(", ")}` : ""}${
			entry.budget !== null
				? ` | thinking budget: ${entry.budgetName ? `${entry.budgetName} (${entry.budget})` : entry.budget}${
						entry.budgetSource === "selected" ? " [selected]" : entry.budgetSource === "default" ? " [models.yml]" : ""
					}`
				: ""
		}`;

	const notifyError = (ctx: ExtensionCommandContext, e: unknown) => {
		ctx.ui.notify(`thermostat: ${e instanceof Error ? e.message : String(e)}`, "error");
	};

	const notifyUnknown = (ctx: ExtensionCommandContext, model: string | undefined) => {
		ctx.ui.notify(
			model !== undefined
				? `thermostat: "${model}" is unknown or ambiguous; use provider/model`
				: "thermostat: the current session model is not mapped in models.yml",
			"error",
		);
	};

	const budgetLine = (entry: ModelSampling): string =>
		entry.budget !== null
			? `${entry.budgetName ? `${entry.budgetName} (${entry.budget})` : entry.budget}${
					entry.budgetSource === "selected" ? " [selected]" : entry.budgetSource === "default" ? " [models.yml]" : ""
				}`
			: "none declared";

	const doShow = (ctx: ExtensionCommandContext, model?: string) => {
		const lines: string[] = [
			`thermostat — per-model sampling (source: ${modelsPath()}, budgets: ${statePath()})`,
			`allowed keys: ${[...state.allowed].join(", ")}`,
		];
		if (model) {
			const key = resolveModelKey(state.table, undefined, model);
			const entry = key !== undefined ? state.table.get(key) : undefined;
			lines.push(entry ? describeEntry(key!, entry) : `${model}: no sampling values mapped`);
			if (entry) {
				lines.push(
					`presets: ${Object.entries(entry.presets ?? BUDGET_PRESETS)
						.map(([name, value]) => `${name}=${value}`)
						.join(", ")}`,
				);
			}
		} else {
			if (state.table.size === 0) lines.push("(no models mapped)");
			for (const [id, entry] of state.table) lines.push(describeEntry(id, entry));
			for (const [agent, sub] of subs) {
				lines.push(
					`subagent ${agent}: ${sub.model} thinking budget: ${sub.name ? `${sub.name} (${sub.budget})` : sub.budget}`,
				);
			}
		}
		ctx.ui.notify(lines.join("\n"), "info");
	};

	const doSet = async (ctx: ExtensionCommandContext, model: string, values: Record<string, number>) => {
		try {
			setSamplingInFile(modelsPath(), model, values);
			reload();
			log("thermostat: wrote sampling block", { model, values });
			ctx.ui.notify(`thermostat: ${model} → ${fmtValues(values)} (written to models.yml)`, "info");
		} catch (e) {
			notifyError(ctx, e);
		}
	};

	const doReset = async (ctx: ExtensionCommandContext, model: string) => {
		try {
			const removed = resetSamplingInFile(modelsPath(), model);
			reload();
			log("thermostat: reset sampling block", { model, removed });
			ctx.ui.notify(
				removed
					? `thermostat: removed sampling block for ${model}`
					: `thermostat: ${model} had no sampling block`,
				"info",
			);
		} catch (e) {
			notifyError(ctx, e);
		}
	};

	const doBudget = async (ctx: ExtensionCommandContext, model: string, budget: string | number | null) => {
		try {
			setBudgetSelection(statePath(), model, budget);
			reload();
			log("thermostat: wrote budget selection", { model, budget });
			ctx.ui.notify(
				budget === null
					? `thermostat: removed selected thinking budget for ${model}`
					: typeof budget === "string"
						? `thermostat: ${model} thinking budget → preset "${budget}" (written to ${statePath()})`
						: `thermostat: ${model} thinking_budget → ${budget} (written to ${statePath()})`,
				"info",
			);
		} catch (e) {
			notifyError(ctx, e);
		}
	};

	const writeConfigured = async (ctx: ExtensionCommandContext, model: string, values: Record<string, number>) => {
		try {
			if (Object.keys(values).length === 0) {
				resetSamplingInFile(modelsPath(), model);
				log("thermostat: removed sampling block (configure emptied it)", { model });
			} else {
				setSamplingInFile(modelsPath(), model, values);
				log("thermostat: wrote sampling block from form", { model, values });
			}
			reload();
			ctx.ui.notify(`thermostat: ${model} updated (written to models.yml)`, "info");
		} catch (e) {
			notifyError(ctx, e);
		}
	};

	const doConfigure = async (ctx: ExtensionCommandContext, model: string) => {
		const entry = state.table.get(model);
		const current = entry?.values ?? {};
		const allowed = [...state.allowed];

		if (!ctx.hasUI) {
			ctx.ui.notify(
				`thermostat: no interactive UI here. Use: /thermostat ${model} key=value … (see /thermostat show)`,
				"info",
			);
			return;
		}

		if (typeof ctx.ui.formDialog === "function") {
			const res = await ctx.ui.formDialog(buildFormHtml(model, current, allowed));
			if (res === undefined) {
				ctx.ui.notify("thermostat: configure cancelled", "info");
				return;
			}
			const values: Record<string, number> = {};
			for (const key of allowed) {
				const raw = res.data[key];
				if (raw === undefined || raw === null || raw === "") continue;
				const num = typeof raw === "number" ? raw : Number(raw);
				if (Number.isFinite(num)) {
					values[key] = num;
				} else {
					ctx.ui.notify(`thermostat: ignoring non-numeric ${key}="${String(raw)}"`, "warning");
				}
			}
			await writeConfigured(ctx, model, values);
			return;
		}

		// Documented fallback walk: editor for prefilled inputs, input for empty ones.
		const values: Record<string, number> = {};
		for (const key of allowed) {
			const cur = current[key];
			const title = `thermostat ${key}${cur !== undefined ? ` (current: ${cur}; empty = remove)` : " (empty = skip)"}`;
			const raw =
				cur !== undefined
					? await ctx.ui.editor(title, String(cur))
					: await ctx.ui.input(title, "number, empty = skip");
			if (raw === undefined) {
				ctx.ui.notify("thermostat: configure cancelled", "info");
				return;
			}
			const text = raw.trim();
			if (text === "") continue; // empty = remove / skip
			const num = Number(text);
			if (!Number.isFinite(num)) {
				ctx.ui.notify(`thermostat: ignoring non-numeric ${key}="${text}"`, "warning");
				continue;
			}
			values[key] = num;
		}
		await writeConfigured(ctx, model, values);
	};

	pi.registerCommand("thermostat", {
		description:
			"Per-model sampling (models.yml) and selected thinking budgets (thermostat.json): show [model] | <model> key=value … | reset <model> | configure [model] | budget [model] [preset|tokens|clear]",
		handler: async (args: string, ctx: ExtensionCommandContext) => {
			refresh();
			const action = parseCommandArgs(args);
			const target = (model: string): string | undefined => resolveModelKey(state.table, undefined, model);
			// Bare `configure`/`budget` fall back to the session's current model.
			const targetOrDefault = (model: string | undefined): string | undefined => {
				if (model !== undefined) return target(model);
				const cur = ctx.models.current();
				return cur !== undefined ? resolveModelKey(state.table, cur.provider, cur.id) : undefined;
			};
			switch (action.action) {
				case "show":
					doShow(ctx, action.model);
					return;
				case "set": {
					const key = target(action.model);
					if (!key) return notifyUnknown(ctx, action.model);
					await doSet(ctx, key, action.values);
					return;
				}
				case "reset": {
					const key = target(action.model);
					if (!key) return notifyUnknown(ctx, action.model);
					await doReset(ctx, key);
					return;
				}
				case "configure": {
					const key = targetOrDefault(action.model);
					if (!key) return notifyUnknown(ctx, action.model);
					await doConfigure(ctx, key);
					return;
				}
				case "budgetShow": {
					const key = targetOrDefault(action.model);
					if (!key) return notifyUnknown(ctx, action.model);
					const entry = state.table.get(key);
					if (!entry) return notifyUnknown(ctx, action.model);
					const presets = Object.entries(entry.presets ?? BUDGET_PRESETS)
						.map(([name, value]) => `${name}=${value}`)
						.join(", ");
					ctx.ui.notify(`thermostat: ${key} thinking budget: ${budgetLine(entry)}\npresets: ${presets}`, "info");
					return;
				}
				case "budget": {
					const key = target(action.model);
					if (!key) return notifyUnknown(ctx, action.model);
					const presets = state.table.get(key)?.presets ?? BUDGET_PRESETS;
					const budget = resolveBudgetValue(action.value, presets);
					if (budget === undefined) {
						ctx.ui.notify(
							`thermostat: budget "${action.value}" is not a preset (${Object.keys(presets).join("|")}), a positive token count, or "clear".`,
							"error",
						);
						return;
					}
					await doBudget(ctx, key, budget);
					return;
				}
				case "error":
					ctx.ui.notify(`thermostat: ${action.message}`, "error");
					return;
			}
		},
	});
}