/**
 * omp-thermostat — per-model sampling parameter overrides for oh-my-pi.
 *
 * Reads per-model `sampling:` blocks from `~/.omp/agent/models.yml`, injects
 * them into outgoing OpenAI-compatible provider requests via the
 * `before_provider_request` hook, and exposes `/thermostat` for mid-session,
 * file-persistent edits (show / set / reset / configure).
 *
 * Provider-agnostic: injects only standard OpenAI-compatible sampling field
 * names, only keys present in config, intersected with the model's native
 * `compat.samplingParameters` whitelist when the entry declares one.
 * Unknown keys are never forwarded.
 */
import { copyFileSync, existsSync, readFileSync, renameSync, writeFileSync } from "node:fs";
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
	/** Parsed `sampling:` values for one model entry. */
	values: Record<string, number>;
	/** `compat.samplingParameters` when the model entry declares it; null otherwise. */
	whitelist: string[] | null;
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
		for (const provider of Object.values(providers)) {
			const models = provider && typeof provider === "object" ? (provider as Record<string, unknown>).models : undefined;
			if (!Array.isArray(models)) continue;
			for (const model of models) {
				if (!model || typeof model !== "object") continue;
				const entry = model as Record<string, unknown>;
				const id = entry.id;
				if (typeof id !== "string") continue;
				const sampling = entry.sampling;
				if (!sampling || typeof sampling !== "object") continue;

				const values: Record<string, number> = {};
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
				if (Object.keys(values).length === 0) {
					log?.("thermostat: no valid sampling values; model excluded", { model: id });
					continue;
				}

				const compat = entry.compat;
				const whitelistRaw =
					compat && typeof compat === "object" ? (compat as Record<string, unknown>).samplingParameters : undefined;
				const whitelist = Array.isArray(whitelistRaw)
					? whitelistRaw.filter((v): v is string => typeof v === "string")
					: null;

				table.set(id, { values, whitelist });
			}
		}
	}

	return { table, allowed };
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
	const injection = computeInjection(entry, allowed);
	if (Object.keys(injection).length === 0) return undefined;
	return { ...(body as Record<string, unknown>), ...injection };
}

export type CommandAction =
	| { action: "show"; model?: string }
	| { action: "set"; model: string; values: Record<string, number> }
	| { action: "reset"; model: string }
	| { action: "configure"; model: string }
	| { action: "error"; message: string };

const USAGE = "/thermostat show [model] | <model> key=value … | reset <model> | configure <model>";

/**
 * Parse `/thermostat` arguments. Pure.
 *   "" or "show"             -> show
 *   "show <model>"           -> show <model>
 *   "reset <model>"          -> reset
 *   "configure <model>"      -> configure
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
	if (head === "reset" || head === "configure") {
		if (parts.length !== 2) return { action: "error", message: `${head} takes exactly one model. ${USAGE}` };
		return { action: head, model: parts[1] };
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
		const num = Number(part.slice(eq + 1));
		if (!Number.isFinite(num)) {
			return { action: "error", message: `"${key}=${part.slice(eq + 1)}" is not a number. ${USAGE}` };
		}
		values[key] = num;
	}
	return { action: "set", model: head, values };
}

function escapeHtml(value: string): string {
	return value.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

/**
 * Build the configure dialog form HTML (plan §4): a number input per allowed
 * sampling key, prefilled from current values; empty submission removes/leaves
 * unset. Pure.
 */
export function buildFormHtml(
	model: string,
	current: Record<string, number>,
	allowed: readonly string[],
): string {
	const modelEsc = escapeHtml(model);
	const fields = allowed.map(key => {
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

/** Locate the model entry map for `model` inside a parsed models.yml document. */
function findModelItem(doc: Document, model: string): YAMLMap | undefined {
	const providers = doc.get("providers");
	if (!isMap(providers)) return undefined;
	for (const pair of providers.items) {
		const provider = pair.value;
		if (!isMap(provider)) continue;
		const models = provider.get("models");
		if (!isSeq(models)) continue;
		for (const entry of models.items) {
			if (!isMap(entry)) continue;
			const idNode = entry.get("id");
			const id = isScalar(idNode) ? idNode.value : idNode;
			if (id === model) return entry;
		}
	}
	return undefined;
}

/**
 * Write content to `path` atomically: keep a .bak of the original content
 * (first write only, so it survives repeated edits), then temp+rename.
 */
function atomicWrite(path: string, content: string): void {
	const bak = path + ".bak";
	if (!existsSync(bak)) copyFileSync(path, bak);
	const tmp = `${dirname(path)}/.${basename(path)}.tmp`;
	writeFileSync(tmp, content);
	renameSync(tmp, path);
}


/**
 * Set (replace) a model's `sampling:` block in a models.yml file, preserving
 * the rest of the document (comments included, via the yaml document API).
 * Throws when the model is not found.
 */
export function setSamplingInFile(path: string, model: string, values: Record<string, number>): void {
	const doc = parseDocument(readFileSync(path, "utf8"));
	const item = findModelItem(doc, model);
	if (!item) throw new Error(`model "${model}" not found in ${path}`);
	item.set("sampling", doc.createNode(values));
	atomicWrite(path, doc.toString());
}

/**
 * Remove a model's `sampling:` block. Returns false when the model had no
 * block; throws when the model is not found.
 */
export function resetSamplingInFile(path: string, model: string): boolean {
	const doc = parseDocument(readFileSync(path, "utf8"));
	const item = findModelItem(doc, model);
	if (!item) throw new Error(`model "${model}" not found in ${path}`);
	if (!item.has("sampling")) return false;
	item.delete("sampling");
	atomicWrite(path, doc.toString());
	return true;
}

/** models.yml location: the agent-directory override omp itself honors (PI_CODING_AGENT_DIR), else the default profile. */
const modelsPath = () =>
	join(process.env.PI_CODING_AGENT_DIR || join(homedir(), ".omp", "agent"), "models.yml");

export default function (pi: ExtensionAPI) {
	let state: TableResult = { table: new Map(), allowed: new Set(DEFAULT_SAMPLING_KEYS) };

	const log: LogFn = (msg, meta) => {
		try {
			pi.logger.debug(msg, meta);
		} catch {
			/* host logger unavailable */
		}
	};

	const reload = () => {
		try {
			state = buildTable(readFileSync(modelsPath(), "utf8"), log);
			log("thermostat: loaded sampling table", {
				models: [...state.table.keys()],
				allowedKeys: [...state.allowed],
			});
		} catch (e) {
			state = { table: new Map(), allowed: new Set(DEFAULT_SAMPLING_KEYS) };
			log("thermostat: could not read models.yml; injection disabled", { error: String(e) });
		}
	};
	reload();

	pi.on("before_provider_request", event => {
		try {
			const body = event.payload;
			if (!body || typeof body !== "object" || Array.isArray(body)) return;
			const model = (body as Record<string, unknown>).model;
			if (typeof model !== "string") return;
			const entry = state.table.get(model);
			if (!entry) return;
			const out = applyToBody(body, entry, state.allowed);
			if (!out) return;
			const keys = Object.keys(computeInjection(entry, state.allowed));
			log("thermostat: injected sampling params", { model, keys });
			return out;
		} catch (e) {
			log("thermostat: injection skipped after error", { error: String(e) });
			return;
		}
	});

	const fmtValues = (values: Record<string, number>): string =>
		Object.entries(values)
			.map(([k, v]) => `${k}=${v}`)
			.join(", ") || "(none)";

	const describeEntry = (id: string, entry: ModelSampling): string =>
		`${id}: ${fmtValues(entry.values)}${entry.whitelist ? ` | whitelist: ${entry.whitelist.join(", ")}` : ""}`;

	const notifyError = (ctx: ExtensionCommandContext, e: unknown) => {
		ctx.ui.notify(`thermostat: ${e instanceof Error ? e.message : String(e)}`, "error");
	};

	const doShow = (ctx: ExtensionCommandContext, model?: string) => {
		const lines: string[] = [
			`thermostat — per-model sampling (source: ${modelsPath()})`,
			`allowed keys: ${[...state.allowed].join(", ")}`,
		];
		if (model) {
			const entry = state.table.get(model);
			lines.push(entry ? describeEntry(model, entry) : `${model}: no sampling values mapped`);
		} else {
			if (state.table.size === 0) lines.push("(no models have a sampling: block)");
			for (const [id, entry] of state.table) lines.push(describeEntry(id, entry));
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
			"Per-model sampling overrides (models.yml): show [model] | <model> key=value … | reset <model> | configure <model>",
		handler: async (args: string, ctx: ExtensionCommandContext) => {
			const action = parseCommandArgs(args);
			switch (action.action) {
				case "show":
					doShow(ctx, action.model);
					return;
				case "set":
					await doSet(ctx, action.model, action.values);
					return;
				case "reset":
					await doReset(ctx, action.model);
					return;
				case "configure":
					await doConfigure(ctx, action.model);
					return;
				case "error":
					ctx.ui.notify(`thermostat: ${action.message}`, "error");
					return;
			}
		},
	});
}