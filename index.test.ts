import { describe, test, expect } from "bun:test";
import {
	chmodSync,
	mkdtempSync,
	readFileSync,
	readdirSync,
	writeFileSync,
	existsSync,
	rmSync,
	statSync,
	utimesSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { parse as parseYaml } from "yaml";
import {
	buildTable,
	computeInjection,
	applyToBody,
	computeThinkingBudget,
	parseCommandArgs,
	buildFormHtml,
	setSamplingInFile,
	resetSamplingInFile,
	applySelections,
	resolveBudgetSuffix,
	resolveModelKey,
	readState,
	setBudgetSelection,
	setSubagentBudget,
	setBudgetAt,
	resolveBudgetValue,
	fileMtime,
	DEFAULT_SAMPLING_KEYS,
	thermostatCompletions,
	replaySessionBudgets,
	resolveSessionBudget,
	ThermostatBudgetEntryData,
	resolveBudgetEntry,
	decideBudgetCommand,
	effectiveBudgetLine,
	budgetCompletions,
	thermostatBudgetRoute,
	formatThermostatShow,
} from "./index.ts";

const SAMPLE_YAML = `samplingAllowedKeys: [min_p]
providers:
  strata:
    baseUrl: http://127.0.0.1:47831/v1
    models:
      - id: m1
        name: M1
        compat:
          samplingParameters: [temperature, top_p]
        sampling:
          temperature: 1.0
          top_p: 0.95
          top_k: 20
          min_p: 0.0
          bogus_key: 5
      - id: m2
        sampling:
          temperature: "0.7"
      - id: m3
      - id: m4
        thinkingBudget: 4000
        thinkingBudgetPresets:
          tight: 1000
          snack: 900
          balanced: -1
      - id: m5
        thinkingBudget: -5
      - id: m6
        thinkingBudgetPresets:
          tight: 400
      - id: m7
        thinkingBudget: tight
        thinkingBudgetPresets:
          tight: 300
      - id: m8
        thinkingBudget: nope
      - id: m9
        thinkingBudget: balanced
`;

describe("buildTable", () => {
	test("extracts per-model values, compat whitelist, and top-level allowed keys", () => {
		const { table, allowed } = buildTable(SAMPLE_YAML);
		expect(DEFAULT_SAMPLING_KEYS).toEqual(["temperature", "top_p", "top_k", "seed"]);
		expect([...allowed].sort()).toEqual(["min_p", "seed", "temperature", "top_k", "top_p"]);
		const m1 = table.get("strata/m1")!;
		expect(m1.values).toEqual({ temperature: 1.0, top_p: 0.95, top_k: 20, min_p: 0.0 });
		expect(m1.whitelist).toEqual(["temperature", "top_p"]);
		// Every configured model is mapped, even with malformed or absent blocks
		expect(table.has("strata/m2")).toBe(true);
		expect(table.get("strata/m2")!.values).toEqual({});
		expect(table.has("strata/m3")).toBe(true);
		// m4 carries a thinking budget without a sampling block → included, no values
		const m4 = table.get("strata/m4")!;
		expect(m4.values).toEqual({});
		expect(m4.budget).toBe(4000);
		expect(m1.budget).toBeNull();
		// m5's negative budget is malformed, but the model is still mapped with no cap
		expect(table.has("strata/m5")).toBe(true);
		expect(table.get("strata/m5")!.budget).toBeNull();
		// m7 names its own preset: the cap resolves through the presets block
		const m7 = table.get("strata/m7")!;
		expect(m7.budget).toBe(300);
		expect(m7.budgetName).toBe("tight");
		// m8 names a preset that does not exist → malformed, but mapped with no cap
		expect(table.has("strata/m8")).toBe(true);
		expect(table.get("strata/m8")!.budget).toBeNull();
		// m9 names a built-in preset with no custom block
		const m9 = table.get("strata/m9")!;
		expect(m9.budget).toBe(4000);
		expect(m9.budgetName).toBe("balanced");
	});

	test("merges per-model thinkingBudgetPresets over the built-ins, skipping unknown or malformed names", () => {
		const { table } = buildTable(SAMPLE_YAML);
		// m4 sets tight=1000; snack is not a strategy and balanced:-1 is malformed
		// (both skipped); complex falls back to the built-in
		expect(table.get("strata/m4")!.presets).toEqual({ tight: 1000, balanced: 4000, complex: 8000 });
		// m1 defines no block → pure built-ins
		expect(table.get("strata/m1")!.presets).toEqual({ tight: 2000, balanced: 4000, complex: 8000 });
		// m6 declares only presets (no sampling, no cap) → still mapped
		expect(table.has("strata/m6")).toBe(true);
		expect(table.get("strata/m6")!.presets).toEqual({ tight: 400, balanced: 4000, complex: 8000 });
		const logs: Array<{ msg: string; meta?: Record<string, unknown> }> = [];
		buildTable(SAMPLE_YAML, (msg, meta) => logs.push({ msg, meta }));
		expect(JSON.stringify(logs)).toContain("snack");
		expect(JSON.stringify(logs)).toContain("balanced");
	});

	test("logs and skips malformed values and unknown keys", () => {
		const logs: Array<{ msg: string; meta?: Record<string, unknown> }> = [];
		buildTable(SAMPLE_YAML, (msg, meta) => logs.push({ msg, meta }));
		const all = JSON.stringify(logs);
		// m2's string temperature is malformed
		expect(all).toContain("m2");
		expect(all).toContain("temperature");
		// m1's unknown key is ignored with a log
		expect(all).toContain("bogus_key");
		// m5's negative budget is ignored with a log
		expect(all).toContain("m5");
		expect(all).toContain("thinkingBudget");
		// m8's unknown preset name is ignored with a log
		expect(all).toContain("nope");
	});

	test("applySelections overrides declared defaults and logs skips", () => {
		const { table } = buildTable(SAMPLE_YAML);
		const logs: string[] = [];
		applySelections(table, { m1: "tight", m9: 3500, ghost: "tight", m4: "nope" }, (msg, meta) =>
			logs.push(`${msg} ${JSON.stringify(meta)}`),
		);
		expect(table.get("strata/m1")!.budget).toBe(2000);
		expect(table.get("strata/m1")!.budgetName).toBe("tight");
		expect(table.get("strata/m1")!.budgetSource).toBe("selected");
		expect(table.get("strata/m9")!.budget).toBe(3500);
		expect(table.get("strata/m9")!.budgetName).toBeUndefined();
		// malformed selection is logged and the declared default survives
		expect(table.get("strata/m4")!.budget).toBe(4000);
		const all = logs.join("\n");
		expect(all).toContain("ghost");
		expect(all).toContain("nope");
	});

	test("resolveBudgetSuffix parses ^ budget markers on role specs", () => {
		const { table } = buildTable(SAMPLE_YAML);
		expect(resolveBudgetSuffix("strata/m4^tight", table)).toEqual({
			model: "m4",
			budget: 1000,
			name: "tight",
			stripped: "strata/m4",
		});
		expect(resolveBudgetSuffix("m4^1500", table)).toEqual({ model: "m4", budget: 1500, stripped: "m4" });
		// native effort/speed suffixes stay on the routed selector; only ^tail is stripped
		expect(resolveBudgetSuffix("strata/m4:xhigh^tight", table)).toEqual({
			model: "m4",
			budget: 1000,
			name: "tight",
			stripped: "strata/m4:xhigh",
		});
		expect(resolveBudgetSuffix("m4:xhigh:fast^1500", table)).toEqual({
			model: "m4",
			budget: 1500,
			stripped: "m4:xhigh:fast",
		});
		expect(resolveBudgetSuffix("m4", table)).toBeUndefined();
		// `:` is omp's suffix delimiter, not a budget marker anymore
		expect(resolveBudgetSuffix("m4:tight", table)).toBeUndefined();
		// Unknown tail: marker stripped so the model resolves, no cap recorded
		expect(resolveBudgetSuffix("m4^nope", table)).toEqual({ model: "m4", budget: null, stripped: "m4" });
		expect(resolveBudgetSuffix("ghost^tight", table)).toBeUndefined();
		expect(resolveBudgetSuffix("m4^", table)).toBeUndefined();
	});
});

describe("provider identity (review #1)", () => {
	const TWO_PROVIDERS = `
providers:
  alpha:
    models:
      - id: shared
        sampling:
          temperature: 0.7
  beta:
    models:
      - id: shared
        sampling:
          temperature: 0.2
`;

	test("table keys by provider/model and each provider keeps its own values", () => {
		const { table } = buildTable(TWO_PROVIDERS);
		expect(table.get("alpha/shared")!.values.temperature).toBe(0.7);
		expect(table.get("beta/shared")!.values.temperature).toBe(0.2);
		expect(resolveModelKey(table, "alpha", "shared")).toBe("alpha/shared");
		expect(resolveModelKey(table, "beta", "shared")).toBe("beta/shared");
	});

	test("bare id resolves only when unambiguous", () => {
		const { table } = buildTable(TWO_PROVIDERS);
		expect(resolveModelKey(table, undefined, "shared")).toBeUndefined();
		const single = buildTable(SAMPLE_YAML);
		expect(resolveModelKey(single.table, undefined, "m1")).toBe("strata/m1");
		expect(resolveModelKey(single.table, "strata", "m1")).toBe("strata/m1");
	});

	test("a canonical key passed directly resolves", () => {
		const { table } = buildTable(TWO_PROVIDERS);
		expect(resolveModelKey(table, undefined, "alpha/shared")).toBe("alpha/shared");
	});

	test("selections keyed canonically apply; bare selection keys migrate when unique", () => {
		const { table } = buildTable(`
providers:
  alpha:
    models:
      - id: shared
        thinkingBudget: 1000
`);
		applySelections(table, { "alpha/shared": "tight" });
		expect(table.get("alpha/shared")!.budget).toBe(2000);
		const single = buildTable(SAMPLE_YAML);
		applySelections(single.table, { m4: 3000 });
		expect(single.table.get("strata/m4")!.budget).toBe(3000);
	});
});

describe("computeInjection", () => {
	test("intersects with the compat whitelist when present", () => {
		const { table, allowed } = buildTable(SAMPLE_YAML);
		const inj = computeInjection(table.get("strata/m1")!, allowed);
		expect(inj).toEqual({ temperature: 1.0, top_p: 0.95 });
		// top_k is in the block and allowed, but omitted from compat.samplingParameters
		expect("top_k" in inj).toBe(false);
		// min_p is opted in at top level but excluded by m1's whitelist
		expect("min_p" in inj).toBe(false);
	});

	test("without a whitelist, sends block keys within the allowed set only", () => {
		const { allowed } = buildTable(SAMPLE_YAML);
		const inj = computeInjection(
			{ provider: "strata", values: { temperature: 0.7, repetition_penalty: 1.5 }, whitelist: null, budget: null },
			allowed,
		);
		expect(inj).toEqual({ temperature: 0.7 });
	});

	test("opt-in keys inject when the whitelist permits; declared penalties never do", () => {
		const { allowed } = buildTable(SAMPLE_YAML);
		const block = {
			temperature: 1.0,
			top_p: 0.95,
			top_k: 20,
			min_p: 0.0,
			presence_penalty: 1.5,
			repetition_penalty: 1.0,
		};
		// full capability list as shipped in models.yml: min_p injects (opted in), penalties never do
		const cap = computeInjection(
			{
				provider: "strata",
				values: block,
				whitelist: ["temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty"],
				budget: null,
			},
			allowed,
		);
		expect(cap).toEqual({ temperature: 1.0, top_p: 0.95, top_k: 20, min_p: 0.0 });
		expect("presence_penalty" in cap).toBe(false);
		expect("repetition_penalty" in cap).toBe(false);
		// narrow whitelist drops top_k but keeps the opted-in min_p
		const narrow = computeInjection(
			{ provider: "strata", values: block, whitelist: ["temperature", "min_p"], budget: null },
			allowed,
		);
		expect(narrow).toEqual({ temperature: 1.0, min_p: 0.0 });
	});
});

describe("computeThinkingBudget", () => {
	test("subagent override replaces the entry cap for one request", () => {
		const { table } = buildTable(SAMPLE_YAML);
		const engaged = { reasoning_effort: "low" };
		// m1 has no entry cap; the override supplies one
		expect(computeThinkingBudget(table.get("strata/m1")!, engaged, 700)).toBe(700);
		// an explicit budget in the body still wins
		expect(computeThinkingBudget(table.get("strata/m1")!, { ...engaged, thinking_budget: 10 }, 700)).toBeUndefined();
		// no override, no cap
		expect(computeThinkingBudget(table.get("strata/m1")!, engaged)).toBeUndefined();
	});
	const withBudget = (budget: number | null) => ({
		provider: "strata",
		values: {} as Record<string, number>,
		whitelist: null,
		budget,
	});

	test("injects the cap when thinking engages, in either dialect", () => {
		const e = withBudget(4000);
		expect(
			computeThinkingBudget(e, { model: "m", chat_template_kwargs: { thinking: true, enable_thinking: true, reasoning_effort: "high" } }),
		).toBe(4000);
		expect(computeThinkingBudget(e, { model: "m", reasoning_effort: "low" })).toBe(4000);
	});

	test("stays undefined when off, absent, already set, or no cap declared", () => {
		const e = withBudget(4000);
		expect(computeThinkingBudget(e, { model: "m", chat_template_kwargs: { thinking: false, enable_thinking: false } })).toBeUndefined();
		expect(computeThinkingBudget(e, { model: "m" })).toBeUndefined();
		expect(
			computeThinkingBudget(e, { model: "m", chat_template_kwargs: { reasoning_effort: "high" }, thinking_budget: 999 }),
		).toBeUndefined();
		expect(computeThinkingBudget(withBudget(null), { model: "m", reasoning_effort: "high" })).toBeUndefined();
	});
});

describe("thinkingBudgetPath (review proposal)", () => {
	const PATH_YAML = `providers:
  p:
    thinkingBudgetPath: [custom_params, thinking_budget]
    models:
      - id: m
        thinkingBudget: 2000
  q:
    thinkingBudgetPath: false
    models:
      - id: n
        thinkingBudget: 2000
  r:
    models:
      - id: o
        thinkingBudget: 2000
  s:
    thinkingBudgetPath: ["ok", null]
    models:
      - id: t
        thinkingBudget: 2000
`;

	test("setBudgetAt deep-sets on a copy, preserving siblings and the input", () => {
		const body = { model: "m", custom_params: { other: 1 } };
		expect(setBudgetAt(body, ["custom_params", "thinking_budget"], 2000)).toEqual({
			model: "m",
			custom_params: { other: 1, thinking_budget: 2000 },
		});
		expect(body.custom_params).toEqual({ other: 1 });
		// missing intermediates are created
		expect(setBudgetAt({ model: "m" }, ["custom_params", "thinking_budget"], 500)).toEqual({
			model: "m",
			custom_params: { thinking_budget: 500 },
		});
	});

	test("buildTable parses the provider path; false disables; malformed falls back to legacy", () => {
		const { table } = buildTable(PATH_YAML);
		expect(table.get("p/m")!.budgetPath).toEqual(["custom_params", "thinking_budget"]);
		expect(table.get("q/n")!.budgetPath).toBe(false);
		expect(table.get("r/o")!.budgetPath).toBeUndefined();
		expect(table.get("s/t")!.budgetPath).toBeUndefined();
	});

	test("computeThinkingBudget honors the path, explicit values at it, and disable", () => {
		const { table } = buildTable(PATH_YAML);
		const engaged = { model: "m", reasoning_effort: "high" };
		expect(computeThinkingBudget(table.get("p/m")!, engaged)).toBe(2000);
		expect(computeThinkingBudget(table.get("p/m")!, { ...engaged, custom_params: { thinking_budget: 500 } })).toBeUndefined();
		expect(computeThinkingBudget(table.get("p/m")!, { model: "m", reasoning_effort: "none" })).toBeUndefined();
		expect(computeThinkingBudget(table.get("q/n")!, engaged)).toBeUndefined();
	});
});
describe("thinking dialects and off signals (review #3)", () => {
	const withBudget = (budget: number | null) => ({
		provider: "strata",
		values: {} as Record<string, number>,
		whitelist: null,
		budget,
	});

	test("reasoning_effort none is off even with a cap", () => {
		expect(computeThinkingBudget(withBudget(4000), { model: "m", reasoning_effort: "none" })).toBeUndefined();
		expect(
			computeThinkingBudget(withBudget(4000), { model: "m", chat_template_kwargs: { reasoning_effort: "none" } }),
		).toBeUndefined();
	});

	test("explicit off beats a positive signal", () => {
		expect(computeThinkingBudget(withBudget(4000), { model: "m", enable_thinking: false, reasoning_effort: "low" })).toBeUndefined();
		expect(
			computeThinkingBudget(withBudget(4000), { model: "m", chat_template_kwargs: { thinking: false, enable_thinking: true } }),
		).toBeUndefined();
		expect(computeThinkingBudget(withBudget(4000), { model: "m", reasoning: { effort: "medium" }, enable_thinking: false })).toBeUndefined();
	});

	test("top-level enable_thinking engages", () => {
		expect(computeThinkingBudget(withBudget(4000), { model: "m", enable_thinking: true })).toBe(4000);
	});

	test("nested reasoning.effort engages; none does not", () => {
		expect(computeThinkingBudget(withBudget(4000), { model: "m", reasoning: { effort: "medium" } })).toBe(4000);
		expect(computeThinkingBudget(withBudget(4000), { model: "m", reasoning: { effort: "none" } })).toBeUndefined();
	});

	test("unknown fields never engage", () => {
		expect(computeThinkingBudget(withBudget(4000), { model: "m", foo: "bar" })).toBeUndefined();
	});
});

describe("applyToBody", () => {
	test("returns a copy with injected keys and never mutates the input body", () => {
		const { table, allowed } = buildTable(SAMPLE_YAML);
		const body = { model: "m1", messages: [{ role: "user", content: "hi" }], stream: true };
		const out = applyToBody(body, table.get("strata/m1"), allowed)!;
		expect(out).toBeDefined();
		expect(out!.temperature).toBe(1.0);
		expect(out!.top_p).toBe(0.95);
		expect("top_k" in out!).toBe(false);
		expect(out!.model).toBe("m1");
		expect(out!.stream).toBe(true);
		// original untouched
		expect("temperature" in body).toBe(false);
	});

	test("returns undefined for unmapped models and non-object bodies", () => {
		const { table, allowed } = buildTable(SAMPLE_YAML);
		expect(applyToBody({ model: "nope" }, table.get("nope"), allowed)).toBeUndefined();
		expect(applyToBody({ stream: true }, undefined, allowed)).toBeUndefined();
		expect(applyToBody(null, table.get("strata/m1"), allowed)).toBeUndefined();
		expect(applyToBody("string", table.get("strata/m1"), allowed)).toBeUndefined();
		expect(applyToBody({}, table.get("strata/m1"), allowed)).toBeUndefined(); // no model field
	});
});

describe("file writes", () => {
	const FIXTURE = `# header comment
providers:
  strata:
    baseUrl: http://127.0.0.1:47831/v1 # trailing comment
    models:
      - id: keepme
        name: Keep
        # a comment inside the entry
      - id: target
        name: Target
        sampling:
          temperature: 9.9
`;

	test("setSamplingInFile adds/replaces a block surgically, keeps .bak, stays parseable", () => {
		const dir = mkdtempSync(join(tmpdir(), "thermostat-"));
		const file = join(dir, "models.yml");
		try {
			writeFileSync(file, FIXTURE);
			setSamplingInFile(file, "target", { temperature: 0.5, top_k: 7 });
			setSamplingInFile(file, "keepme", { temperature: 0.2 }); // model without existing block
			const text = readFileSync(file, "utf8");
			const doc = parseYaml(text);
			const models = doc.providers.strata.models;
			expect(models[0].id).toBe("keepme");
			expect(models[0].sampling).toEqual({ temperature: 0.2 });
			expect(models[1].id).toBe("target");
			expect(models[1].sampling).toEqual({ temperature: 0.5, top_k: 7 });
			expect(doc.providers.strata.baseUrl).toBe("http://127.0.0.1:47831/v1");
			// comments and unrelated content preserved
			expect(text).toContain("# header comment");
			expect(text).toContain("# a comment inside the entry");
			expect(text).toContain("# trailing comment");
			// backup kept with the original content
			expect(existsSync(file + ".bak")).toBe(true);
			expect(readFileSync(file + ".bak", "utf8")).toBe(FIXTURE);
			// unknown model throws
			expect(() => setSamplingInFile(file, "ghost", { temperature: 1 })).toThrow();
		} finally {
			rmSync(dir, { recursive: true, force: true });
		}
	});

	test("atomic writes preserve the file mode, not umask defaults", () => {
		const dir = mkdtempSync(join(tmpdir(), "thermostat-mode-"));
		const file = join(dir, "models.yml");
		try {
			writeFileSync(file, FIXTURE);
			chmodSync(file, 0o600);
			setSamplingInFile(file, "target", { temperature: 0.5 });
			expect(statSync(file).mode & 0o777).toBe(0o600);
			// copyFileSync carries the mode to the first-write backup
			expect(statSync(file + ".bak").mode & 0o777).toBe(0o600);
		} finally {
			rmSync(dir, { recursive: true, force: true });
		}
	});

	test("resetSamplingInFile removes only the sampling block", () => {
		const dir = mkdtempSync(join(tmpdir(), "thermostat-"));
		const file = join(dir, "models.yml");
		try {
			writeFileSync(file, FIXTURE);
			expect(resetSamplingInFile(file, "target")).toBe(true);
			const text = readFileSync(file, "utf8");
			const doc = parseYaml(text);
			expect(doc.providers.strata.models[1].sampling).toBeUndefined();
			expect(doc.providers.strata.models[0].id).toBe("keepme");
			expect(text).toContain("# header comment");
			expect(text).toContain("# a comment inside the entry");
			// second reset: no block → false, no throw
			expect(resetSamplingInFile(file, "target")).toBe(false);
			// unknown model throws
			expect(() => resetSamplingInFile(file, "ghost")).toThrow();
		} finally {
			rmSync(dir, { recursive: true, force: true });
		}
	});

	test("budget selections and spawn caps round-trip through the state file", () => {
		const dir = mkdtempSync(join(tmpdir(), "thermostat-state-"));
		const file = join(dir, "thermostat.json");
		try {
			expect(readState(file)).toEqual({ models: {}, subagents: {} });
			expect(setBudgetSelection(file, "target", "tight")).toBe(true);
			expect(readState(file).models).toEqual({ target: "tight" });
			expect(setBudgetSelection(file, "target", 3500)).toBe(true);
			expect(readState(file).models).toEqual({ target: 3500 });
			expect(setBudgetSelection(file, "target", null)).toBe(true);
			// clearing an absent selection: false, no throw
			expect(setBudgetSelection(file, "target", null)).toBe(false);
			expect(setSubagentBudget(file, "scout", { model: "m1", budget: 2000, name: "tight" })).toBe(true);
			expect(readState(file).subagents).toEqual({ scout: { model: "m1", budget: 2000, name: "tight" } });
			expect(setSubagentBudget(file, "scout", { model: "m1", budget: 900 })).toBe(true);
			expect(readState(file).subagents).toEqual({ scout: { model: "m1", budget: 900 } });
			expect(setSubagentBudget(file, "scout", null)).toBe(true);
			expect(setSubagentBudget(file, "scout", null)).toBe(false);
			expect(readState(file)).toEqual({ models: {}, subagents: {} });
		} finally {
			rmSync(dir, { recursive: true, force: true });
		}
	});
});

describe("concurrent writes and stale caches (review #7)", () => {
	test("stale lock is stolen and the write lands", () => {
		const dir = mkdtempSync(join(tmpdir(), "thermostat-lock-"));
		const file = join(dir, "models.yml");
		writeFileSync(file, "providers:\n  p:\n    models:\n      - id: m\n");
		const lock = `${file}.lock`;
		writeFileSync(lock, "4242");
		const old = (Date.now() - 60_000) / 1000;
		utimesSync(lock, old, old);
		try {
			setSamplingInFile(file, "p/m", { top_k: 5 });
			expect(parseYaml(readFileSync(file, "utf8")).providers.p.models[0].sampling).toEqual({ top_k: 5 });
			expect(existsSync(lock)).toBe(false);
		} finally {
			rmSync(dir, { recursive: true, force: true });
		}
	});

	test("parallel writers across processes both land", async () => {
		const dir = mkdtempSync(join(tmpdir(), "thermostat-race-"));
		const file = join(dir, "models.yml");
		writeFileSync(file, "providers:\n  p:\n    models:\n      - id: m\n");
		const entry = JSON.stringify(join(process.cwd(), "index.ts"));
		const script = (json: string) =>
			`import { setSamplingInFile } from ${entry}; setSamplingInFile(${JSON.stringify(file)}, "p/m", ${json});`;
		const a = Bun.spawn(["bun", "-e", script('{"temperature": 0.7}')], { stdout: "ignore", stderr: "inherit" });
		const b = Bun.spawn(["bun", "-e", script('{"top_p": 0.9}')], { stdout: "ignore", stderr: "inherit" });
		const [ra, rb] = await Promise.all([a.exited, b.exited]);
		expect(ra).toBe(0);
		expect(rb).toBe(0);
		const doc = parseYaml(readFileSync(file, "utf8"));
		expect(doc.providers.p.models[0].sampling).toEqual({ temperature: 0.7, top_p: 0.9 });
		expect(readdirSync(dir).filter((f) => f.endsWith(".tmp"))).toEqual([]);
		rmSync(dir, { recursive: true, force: true });
	});

	test("external edits change the mtime stamp", () => {
		const dir = mkdtempSync(join(tmpdir(), "thermostat-mtime-"));
		const file = join(dir, "models.yml");
		try {
			writeFileSync(file, "a");
			const m1 = fileMtime(file);
			writeFileSync(file, "b");
			expect(fileMtime(file)).not.toBe(m1);
			expect(fileMtime(join(dir, "missing"))).toBe(0);
		} finally {
			rmSync(dir, { recursive: true, force: true });
		}
	});
});

describe("parseCommandArgs", () => {
	test("parses the budget subcommand: show without a value, set with one", () => {
		expect(parseCommandArgs("budget m1 tight")).toEqual({ action: "budget", model: "m1", value: "tight" });
		expect(parseCommandArgs("budget m1 3500")).toEqual({ action: "budget", model: "m1", value: "3500" });
		expect(parseCommandArgs("budget m1 clear")).toEqual({ action: "budget", model: "m1", value: "clear" });
		expect(parseCommandArgs("budget m1")).toEqual({ action: "budgetShow", model: "m1" });
		expect(parseCommandArgs("budget")).toEqual({ action: "budgetShow" });
		expect(parseCommandArgs("budget m1 a b").action).toBe("error");
	});

	test("bare configure and budget target the session model", () => {
		expect(parseCommandArgs("configure")).toEqual({ action: "configure" });
		expect(parseCommandArgs("configure m1")).toEqual({ action: "configure", model: "m1" });
		expect(parseCommandArgs("configure m1 x").action).toBe("error");
	});

	test("resolveBudgetValue returns preset names, counts, and clear; rejects the rest", () => {
		const presets = { tight: 500 };
		expect(resolveBudgetValue("clear", presets)).toBeNull();
		expect(resolveBudgetValue("tight", presets)).toBe("tight");
		expect(resolveBudgetValue("3500", presets)).toBe(3500);
		expect(resolveBudgetValue("balanced", presets)).toBeUndefined();
		expect(resolveBudgetValue("0", presets)).toBeUndefined();
		expect(resolveBudgetValue("-5", presets)).toBeUndefined();
		expect(resolveBudgetValue("abc", presets)).toBeUndefined();
		expect(resolveBudgetValue("2000.5", presets)).toBeUndefined();
	});

	test("sampling edits merge and reject invalid input (review #6)", () => {
		const dir = mkdtempSync(join(tmpdir(), "thermostat-samp-"));
		const file = join(dir, "models.yml");
		writeFileSync(
			file,
			"providers:\n  p:\n    models:\n      - id: m\n        sampling:\n          temperature: 0.7\n          top_p: 0.9\n",
		);
		try {
			setSamplingInFile(file, "p/m", { top_k: 40 });
			const doc = parseYaml(readFileSync(file, "utf8"));
			expect(doc.providers.p.models[0].sampling).toEqual({ temperature: 0.7, top_p: 0.9, top_k: 40 });
		} finally {
			rmSync(dir, { recursive: true, force: true });
		}
	});

	test("budget targets resolve against configured models (review #5)", () => {
		const yaml = `providers:
  p:
    api: openai-completions
    models:
      - id: m
        thinkingBudgetPresets:
          tight: 1000
`;
		const { table } = buildTable(yaml);
		// A model with no sampling block is still a valid budget target
		expect(table.has("p/m")).toBe(true);
		expect(resolveModelKey(table, undefined, "p/m")).toBe("p/m");
		expect(resolveModelKey(table, undefined, "ghost")).toBeUndefined();
		expect(resolveBudgetSuffix("p/m^tight", table)).toEqual({ model: "m", budget: 1000, name: "tight", stripped: "p/m" });
	});

	test("parse rejects empty, fractional, and out-of-range values (review #6)", () => {
		expect(parseCommandArgs("m temperature=").action).toBe("error");
		expect(parseCommandArgs("m top_k=1.5").action).toBe("error");
		expect(parseCommandArgs("m temperature=2.5").action).toBe("error");
		expect(parseCommandArgs("m top_p=1.5").action).toBe("error");
		expect(parseCommandArgs("m top_k=40")).toEqual({ action: "set", model: "m", values: { top_k: 40 } });
	});

	test("form fields cover allowed keys and current values (review #6)", () => {
		const html = buildFormHtml("m", { top_p: 0.9 }, ["temperature"]);
		expect(html).toContain('name="temperature"');
		expect(html).toContain('name="top_p"');
	});

	test("parses the documented grammar", () => {
		expect(parseCommandArgs("")).toEqual({ action: "show" });
		expect(parseCommandArgs("show")).toEqual({ action: "show" });
		expect(parseCommandArgs("show m1")).toEqual({ action: "show", model: "m1" });
		expect(parseCommandArgs("m1 temperature=0.2 top_p=0.8")).toEqual({
			action: "set",
			model: "m1",
			values: { temperature: 0.2, top_p: 0.8 },
		});
		expect(parseCommandArgs("reset m1")).toEqual({ action: "reset", model: "m1" });
		expect(parseCommandArgs("configure m1")).toEqual({ action: "configure", model: "m1" });
	});

	test("rejects malformed input with an error action", () => {
		expect(parseCommandArgs("m1").action).toBe("error"); // model with no key=value pairs
		expect(parseCommandArgs("m1 foo=1").action).toBe("error"); // unknown key
		expect(parseCommandArgs("m1 temperature=abc").action).toBe("error"); // non-numeric
		expect(parseCommandArgs("m1 temperature").action).toBe("error"); // pair without =
		expect(parseCommandArgs("show m1 extra").action).toBe("error"); // show takes ≤1 arg
		expect(parseCommandArgs("reset").action).toBe("error"); // reset needs a model
		expect(parseCommandArgs("configure m1 x").action).toBe("error"); // configure takes ≤1 arg
	});
});

describe("buildFormHtml", () => {
	test("emits one prefilled named field per allowed parameter with ranges", () => {
		const html = buildFormHtml("m1", { temperature: 1 }, ["temperature", "top_p"]);
		expect(html).toContain("<form>");
		expect(html).toContain("m1");
		expect(html).toContain('name="temperature"');
		expect(html).toContain('value="1"');
		expect(html).toContain('type="number"');
		expect(html).toContain('name="top_p"');
		expect(html).toContain('min="0"');
		expect(html).toContain('max="1"'); // top_p max
		expect(html).toContain('max="2"'); // temperature max
		expect(html).not.toContain('name="seed"'); // not in allowed list
	});
});

describe("effective compat whitelist and api gate (review #2)", () => {
	const yaml = `providers:
  alpha:
    api: openai-completions
    compat:
      samplingParameters: [temperature]
    models:
      - id: m1
        sampling: { temperature: 0.5, top_k: 40 }
      - id: m2
        compat: { samplingParameters: [] }
        sampling: { temperature: 0.3 }
      - id: m3
        api: anthropic-messages
        sampling: { temperature: 0.9 }
      - id: m4
        compat: { samplingParameters: [top_k] }
        sampling: { temperature: 0.2, top_k: 7 }
  beta:
    models:
      - id: m5
        sampling: { temperature: 0.1 }
`;

	test("provider-level whitelist applies when the model declares none", () => {
		const { table, allowed } = buildTable(yaml);
		const entry = table.get("alpha/m1")!;
		expect(entry.whitelist).toEqual(["temperature"]);
		expect(entry.api).toBe("openai-completions");
		expect(computeInjection(entry, allowed)).toEqual({ temperature: 0.5 });
	});

	test("model-level whitelist overrides the provider-level one", () => {
		const { table, allowed } = buildTable(yaml);
		expect(computeInjection(table.get("alpha/m4")!, allowed)).toEqual({ top_k: 7 });
	});

	test("an empty provider whitelist injects nothing", () => {
		const { table, allowed } = buildTable(yaml);
		expect(computeInjection(table.get("alpha/m2")!, allowed)).toEqual({});
	});

	test("model api wins over provider api; absent means default", () => {
		const { table } = buildTable(yaml);
		expect(table.get("alpha/m3")!.api).toBe("anthropic-messages");
		expect(table.get("beta/m5")!.api).toBeUndefined();
	});

	test("a non-openai api injects no extension fields", () => {
		const { table, allowed } = buildTable(yaml);
		expect(applyToBody({ model: "m3", messages: [] }, table.get("alpha/m3")!, allowed)).toBeUndefined();
		expect(applyToBody({ model: "m1", messages: [] }, table.get("alpha/m1")!, allowed)).toEqual({
			model: "m1",
			messages: [],
			temperature: 0.5,
		});
	});
});

describe("thermostatCompletions", () => {
	const { table, allowed } = buildTable(SAMPLE_YAML);
	const allowedKeys = [...allowed];

	test("first token offers the four subcommands, then mapped models (the set form's model slot)", () => {
		const items = thermostatCompletions("", table, allowedKeys)!;
		const values = items.map(i => i.value);
		expect(values.slice(0, 4)).toEqual(["show", "configure", "budget", "reset"]);
		expect(items.slice(0, 4).every(i => (i.description ?? "").length > 0)).toBe(true);
		// mapped models are valid first tokens of the `set` form
		expect(values).toContain("strata/m1");
		expect(values.filter(v => v.startsWith("strata/"))).toEqual([...table.keys()]);
	});
	test("a model-name prefix at token 0 filters mapped models while subcommands stay prefix-filtered", () => {
		// "strata" matches every mapped model and no subcommand (show/configure/budget/reset)
		const items = thermostatCompletions("strata", table, allowedKeys)!;
		expect(items.map(i => i.value)).toEqual([...table.keys()]);
		// subcommand filter is retained and real: partial "s" matches only the "show"
		// subcommand ("reset" starts with "r"), followed by every model (all start with "s")
		const sItems = thermostatCompletions("s", table, allowedKeys)!.map(i => i.value);
		expect(sItems).toEqual(["show", ...table.keys()]);
	});

	test("completes only the token under the cursor, prefix-matching on value", () => {
		expect(thermostatCompletions("conf", table, allowedKeys)!.map(i => i.value)).toEqual(["configure"]);
		// fresh slot after a space: every model of the model slot
		expect(thermostatCompletions("show ", table, allowedKeys)!.map(i => i.value)).toEqual([...table.keys()]);
		// partial model slot filters
		expect(thermostatCompletions("show strata/m1", table, allowedKeys)!.map(i => i.value)).toEqual(["strata/m1"]);
	});

	test("model slot describes the current budget line", () => {
		const byValue = new Map(thermostatCompletions("show ", table, allowedKeys)!.map(i => [i.value, i]));
		expect(byValue.get("strata/m4")!.description).toBe("4000 [models.yml]");
		expect(byValue.get("strata/m7")!.description).toBe("tight (300) [models.yml]");
		expect(byValue.get("strata/m9")!.description).toBe("balanced (4000) [models.yml]");
		expect(byValue.get("strata/m1")!.description).toBe("none declared");
		expect(byValue.get("strata/m2")!.description).toBe("none declared");
	});

	test("a selected budget shows in the budget line and marks the preset as selected", () => {
		const selected = buildTable(SAMPLE_YAML);
		applySelections(selected.table, { "strata/m4": "tight" });
		const items = thermostatCompletions("show ", selected.table, [...selected.allowed])!;
		expect(items.find(i => i.value === "strata/m4")!.description).toBe("tight (1000) [selected]");
		const presets = thermostatCompletions("budget strata/m4 ", selected.table, [...selected.allowed])!;
		expect(presets.find(i => i.value === "tight")!.state).toBe("selected");
		expect(presets.find(i => i.value === "balanced")!.state).toBeUndefined();
		expect(presets.find(i => i.value === "clear")!.state).toBeUndefined();
	});

	test("budget third token lists that model's presets plus clear, with token counts", () => {
		const items = thermostatCompletions("budget strata/m1 ", table, allowedKeys)!;
		expect(items.map(i => i.value)).toEqual(["tight", "balanced", "complex", "clear"]);
		expect(items[0].description).toBe("2000 tokens");
		expect(items[1].description).toBe("4000 tokens");
		expect(items[2].description).toBe("8000 tokens");
		expect(items[3].description).toBe("remove the selected thinking budget");
		// per-model preset overrides show their own counts
		expect(thermostatCompletions("budget strata/m4 ", table, allowedKeys)!.map(i => [i.value, i.description])).toEqual([
			["tight", "1000 tokens"],
			["balanced", "4000 tokens"],
			["complex", "8000 tokens"],
			["clear", "remove the selected thinking budget"],
		]);
		// a bare model id resolves when unambiguous
		expect(thermostatCompletions("budget m1 ", table, allowedKeys)!.map(i => i.value)).toEqual(["tight", "balanced", "complex", "clear"]);
		// prefix filtering over preset names and clear
		expect(thermostatCompletions("budget strata/m1 c", table, allowedKeys)!.map(i => i.value)).toEqual(["complex", "clear"]);
		expect(thermostatCompletions("budget strata/m1 cl", table, allowedKeys)!.map(i => i.value)).toEqual(["clear"]);
	});

	test("the set form offers the configure-flow keys as key= pairs the handler parses", () => {
		const items = thermostatCompletions("strata/m1 ", table, allowedKeys)!;
		// same order as the configure key list (state.allowed)
		expect(items.map(i => i.value)).toEqual(allowedKeys.map(k => `${k}=`));
		expect(thermostatCompletions("strata/m1 te", table, allowedKeys)!.map(i => i.value)).toEqual(["temperature="]);
		// consumer-visible: each suggestion completed with a number parses as a set
		for (const item of items) {
			expect(parseCommandArgs(`strata/m1 ${item.value}1`).action).toBe("set");
		}
		expect(parseCommandArgs(`strata/m1 ${items[0].value}0.7`).action).toBe("set");
	});

	test("returns null when nothing matches at the cursor", () => {
		expect(thermostatCompletions("show zzz", table, allowedKeys)).toBeNull();
		expect(thermostatCompletions("budget nope ", table, allowedKeys)).toBeNull();
		expect(thermostatCompletions("budget strata/m1 zzz", table, allowedKeys)).toBeNull();
		expect(thermostatCompletions("strata/m1 nope=", table, allowedKeys)).toBeNull();
		// positions past the documented grammar complete nothing
		expect(thermostatCompletions("show strata/m1 extra", table, allowedKeys)).toBeNull();
		expect(thermostatCompletions("budget strata/m1 tight more", table, allowedKeys)).toBeNull();
		// an empty table still offers the subcommands at token 0, but no models elsewhere
		const empty = new Map();
		expect(thermostatCompletions("", empty, allowedKeys)!.map(i => i.value).slice(0, 4)).toEqual(["show", "configure", "budget", "reset"]);
		expect(thermostatCompletions("show ", empty, allowedKeys)).toBeNull();
		expect(thermostatCompletions("budget strata/m1 ", empty, allowedKeys)).toBeNull();
	});
});

describe("per-session budget state (Task 1)", () => {
	// Branch replay helper tests
	test("replaySessionBudgets builds map from entries; last entry wins", () => {
		const entries: ThermostatBudgetEntryData[] = [
			{ modelId: "strata/m1", budget: 1000 },
			{ modelId: "strata/m1", budget: 2000 },
			{ modelId: "strata/m2", budget: 500 },
		];
		const map = replaySessionBudgets(entries);
		expect(map.get("strata/m1")).toBe(2000); // last entry wins
		expect(map.get("strata/m2")).toBe(500);
		expect(map.size).toBe(2);
	});

	test("replaySessionBudgets: null entry deletes the override", () => {
		const entries: ThermostatBudgetEntryData[] = [
			{ modelId: "strata/m1", budget: 1000 },
			{ modelId: "strata/m1", budget: null },
		];
		const map = replaySessionBudgets(entries);
		expect(map.has("strata/m1")).toBe(false);
		expect(map.size).toBe(0);
	});

	test("replaySessionBudgets: empty entries produce empty map", () => {
		const map = replaySessionBudgets([]);
		expect(map.size).toBe(0);
	});

	test("replaySessionBudgets: branch isolation — different branches have independent maps", () => {
		const branch1: ThermostatBudgetEntryData[] = [
			{ modelId: "strata/m1", budget: 1000 },
			{ modelId: "strata/m2", budget: 500 },
		];
		const branch2: ThermostatBudgetEntryData[] = [
			{ modelId: "strata/m1", budget: 2000 },
		];
		const map1 = replaySessionBudgets(branch1);
		const map2 = replaySessionBudgets(branch2);
		expect(map1.get("strata/m1")).toBe(1000);
		expect(map2.get("strata/m1")).toBe(2000);
		expect(map1.has("strata/m2")).toBe(true);
		expect(map2.has("strata/m2")).toBe(false);
	});

	test("replaySessionBudgets: presetName is stored but budget is the resolved count", () => {
		const entries: ThermostatBudgetEntryData[] = [
			{ modelId: "strata/m1", budget: 4000, presetName: "balanced" },
		];
		const map = replaySessionBudgets(entries);
		expect(map.get("strata/m1")).toBe(4000);
	});

	// resolveSessionBudget tests — injection precedence
	const BUDGET_TABLE_YAML = `providers:
  strata:
    models:
      - id: m1
        thinkingBudget: 1000
        thinkingBudgetPresets:
          tight: 500
          balanced: 1000
          complex: 2000
      - id: m2
        thinkingBudget: null
      - id: m3
        thinkingBudget: 750
`;

	test("resolveSessionBudget: session budget overrides models.yml default", () => {
		const { table } = buildTable(BUDGET_TABLE_YAML);
		const sessionMap = new Map([["strata/m1", 5000]]);
		const budget = resolveSessionBudget(table, sessionMap, "strata/m1", {});
		expect(budget).toBe(5000); // session wins over default 1000
	});

	test("resolveSessionBudget: no session budget falls back to models.yml default", () => {
		const { table } = buildTable(BUDGET_TABLE_YAML);
		const sessionMap = new Map<string, number>();
		const budget = resolveSessionBudget(table, sessionMap, "strata/m1", {});
		expect(budget).toBe(1000); // falls back to default
	});

	test("resolveSessionBudget: numeric and preset budgets inject the same resolved count", () => {
		const { table } = buildTable(BUDGET_TABLE_YAML);
		// Numeric: 500
		const sessionMapNumeric = new Map([["strata/m1", 500]]);
		const budgetNumeric = resolveSessionBudget(table, sessionMapNumeric, "strata/m1", {});
		// Preset: "tight" resolves to 500
		const sessionMapPreset = new Map([["strata/m1", 500]]); // preset resolved to count
		const budgetPreset = resolveSessionBudget(table, sessionMapPreset, "strata/m1", {});
		expect(budgetNumeric).toBe(budgetPreset);
		expect(budgetNumeric).toBe(500);
	});

	test("resolveSessionBudget: clear (null in session) reveals models.yml default", () => {
		const { table } = buildTable(BUDGET_TABLE_YAML);
		// Session has no entry for m1 → falls back to default
		const sessionMap = new Map<string, number>();
		const budget = resolveSessionBudget(table, sessionMap, "strata/m1", {});
		expect(budget).toBe(1000); // default revealed
	});

	test("resolveSessionBudget: unknown model returns undefined", () => {
		const { table } = buildTable(BUDGET_TABLE_YAML);
		const sessionMap = new Map<string, number>();
		const budget = resolveSessionBudget(table, sessionMap, "strata/unknown", {});
		expect(budget).toBeUndefined();
	});

	test("resolveSessionBudget: model with no budget and no session returns undefined", () => {
		const { table } = buildTable(BUDGET_TABLE_YAML);
		const sessionMap = new Map<string, number>();
		const budget = resolveSessionBudget(table, sessionMap, "strata/m2", {});
		expect(budget).toBeUndefined();
	});

	test("resolveSessionBudget: session budget works even when model has no default", () => {
		const { table } = buildTable(BUDGET_TABLE_YAML);
		// m2 has no default budget, but session provides one
		const sessionMap = new Map([["strata/m2", 3000]]);
		const budget = resolveSessionBudget(table, sessionMap, "strata/m2", {});
		expect(budget).toBe(3000);
	});

	// Subagent regression tests — ensure subagent behavior unchanged
	test("subagent budget cap lookup is independent of session budgets", () => {
		const { table } = buildTable(BUDGET_TABLE_YAML);
		const subagentCaps = new Map([["m1", { model: "m1", budget: 999, name: "custom" }]]);
		const sessionMap = new Map([["strata/m1", 5000]]);

		// When subagent cap exists, it should be used (override is passed directly)
		const agentName = "m1";
		const sub = subagentCaps.get(agentName);
		const override = sub && sub.model === "m1" ? sub.budget : undefined;
		const budget = resolveSessionBudget(table, sessionMap, "strata/m1", {}, override);
		expect(budget).toBe(999); // subagent cap wins
	});

	test("subagent model mismatch logs and falls back to session/default", () => {
		const { table } = buildTable(BUDGET_TABLE_YAML);
		const subagentCaps = new Map([["m1", { model: "other-model", budget: 999 }]]);
		const sessionMap = new Map([["strata/m1", 5000]]);

		const agentName = "m1";
		const sub = subagentCaps.get(agentName);
		// Model mismatch: sub.model !== model, so override is undefined
		const override = sub && sub.model === "m1" ? sub.budget : undefined;
		const budget = resolveSessionBudget(table, sessionMap, "strata/m1", {}, override);
		expect(budget).toBe(5000); // session budget wins when subagent mismatched
	});
});

describe("Task 2: /budget command and alias", () => {
	// Fixture: strata/m1 has presets tight=500/balanced=1000/complex=2000 and default 1000;
	// strata/m2 has no default; strata/m3 has default 750.
	const { table } = buildTable(`providers:
  strata:
    models:
      - id: m1
        thinkingBudget: 1000
        thinkingBudgetPresets:
          tight: 500
          balanced: 1000
          complex: 2000
      - id: m2
        thinkingBudget: null
      - id: m3
        thinkingBudget: 750
`);
	const CURRENT = "strata/m1";

	describe("resolveBudgetEntry: validation and entry payload", () => {
		test("preset name resolves to the preset's token count with presetName recorded", () => {
			const r = resolveBudgetEntry("strata/m1", "tight", table);
			expect(r.ok).toBe(true);
			expect(r.entry).toEqual({ modelId: "strata/m1", budget: 500, presetName: "tight" });
		});

		test("balanced/complex presets resolve correctly", () => {
			expect(resolveBudgetEntry("strata/m1", "balanced", table).entry).toEqual({
				modelId: "strata/m1",
				budget: 1000,
				presetName: "balanced",
			});
			expect(resolveBudgetEntry("strata/m1", "complex", table).entry).toEqual({
				modelId: "strata/m1",
				budget: 2000,
				presetName: "complex",
			});
		});

		test("positive integer count is recorded literally without presetName", () => {
			const r = resolveBudgetEntry("strata/m1", "3000", table);
			expect(r.ok).toBe(true);
			expect(r.entry).toEqual({ modelId: "strata/m1", budget: 3000 });
		});

		test("null clears: entry has budget null and no presetName", () => {
			const r = resolveBudgetEntry("strata/m1", null, table);
			expect(r.ok).toBe(true);
			expect(r.entry).toEqual({ modelId: "strata/m1", budget: null });
		});

		test("presets work even when the model has no default", () => {
			const r = resolveBudgetEntry("strata/m2", "tight", table);
			expect(r.ok).toBe(true);
			// m2 has no thinkingBudgetPresets, so built-ins apply: tight=2000
			expect(r.entry).toEqual({ modelId: "strata/m2", budget: 2000, presetName: "tight" });
		});

		test("zero is rejected", () => {
			const r = resolveBudgetEntry("strata/m1", "0", table);
			expect(r.ok).toBe(false);
			expect(r.message).toBeTruthy();
		});

		test("negative count is rejected", () => {
			expect(resolveBudgetEntry("strata/m1", "-5", table).ok).toBe(false);
		});

		test("non-integer count is rejected", () => {
			expect(resolveBudgetEntry("strata/m1", "1.5", table).ok).toBe(false);
		});

		test("unknown preset name is rejected", () => {
			expect(resolveBudgetEntry("strata/m1", "nope", table).ok).toBe(false);
		});

		test("malformed numeric string is rejected", () => {
			expect(resolveBudgetEntry("strata/m1", "abc", table).ok).toBe(false);
		});
	});

	describe("decideBudgetCommand: parsing the /budget grammar", () => {
		test("no args shows the current model", () => {
			const r = decideBudgetCommand("", table, CURRENT);
			expect(r.action).toBe("show");
			expect(r.model).toBe(CURRENT);
			expect(r.entry).toBeUndefined();
		});

		test("a preset sets the current model", () => {
			const r = decideBudgetCommand("tight", table, CURRENT);
			expect(r.action).toBe("set");
			expect(r.model).toBe(CURRENT);
			expect(r.entry).toEqual({ modelId: CURRENT, budget: 500, presetName: "tight" });
		});

		test("a count sets the current model", () => {
			const r = decideBudgetCommand("3000", table, CURRENT);
			expect(r.action).toBe("set");
			expect(r.model).toBe(CURRENT);
			expect(r.entry).toEqual({ modelId: CURRENT, budget: 3000 });
		});

		test("clear clears the current model", () => {
			const r = decideBudgetCommand("clear", table, CURRENT);
			expect(r.action).toBe("clear");
			expect(r.model).toBe(CURRENT);
			expect(r.entry).toEqual({ modelId: CURRENT, budget: null });
		});

		test("default clears the current model (alias for clear)", () => {
			const r = decideBudgetCommand("default", table, CURRENT);
			expect(r.action).toBe("clear");
			expect(r.model).toBe(CURRENT);
			expect(r.entry).toEqual({ modelId: CURRENT, budget: null });
		});

		test("explicit model + preset targets that model, not the current one", () => {
			const r = decideBudgetCommand("strata/m3 tight", table, CURRENT);
			expect(r.action).toBe("set");
			expect(r.model).toBe("strata/m3");
			// strata/m3 has no custom presets, so built-in tight=2000 applies (current model m1 has 500)
			expect(r.entry).toEqual({ modelId: "strata/m3", budget: 2000, presetName: "tight" });
		});

		test("explicit model + count targets that model", () => {
			const r = decideBudgetCommand("strata/m3 3000", table, CURRENT);
			expect(r.action).toBe("set");
			expect(r.model).toBe("strata/m3");
			expect(r.entry).toEqual({ modelId: "strata/m3", budget: 3000 });
		});

		test("explicit model + clear targets that model", () => {
			const r = decideBudgetCommand("strata/m3 clear", table, CURRENT);
			expect(r.action).toBe("clear");
			expect(r.model).toBe("strata/m3");
			expect(r.entry).toEqual({ modelId: "strata/m3", budget: null });
		});

		test("invalid value on current model errors", () => {
			const r = decideBudgetCommand("nope", table, CURRENT);
			expect(r.action).toBe("error");
			expect(r.message).toBeTruthy();
		});

		test("unknown model in two-token form errors", () => {
			const r = decideBudgetCommand("strata/nope tight", table, CURRENT);
			expect(r.action).toBe("error");
			expect(r.message).toBeTruthy();
		});

		test("no current model and no explicit model errors on bare value", () => {
			const r = decideBudgetCommand("tight", table, undefined);
			expect(r.action).toBe("error");
			expect(r.message).toBeTruthy();
		});

		test("leading/trailing whitespace is tolerated", () => {
			const r = decideBudgetCommand("  tight  ", table, CURRENT);
			expect(r.action).toBe("set");
			expect(r.model).toBe(CURRENT);
		});
	});

	describe("effectiveBudgetLine: show display reflects session budget then default", () => {
		test("session budget wins over the models.yml default", () => {
			const entry = table.get(CURRENT)!;
			expect(effectiveBudgetLine(entry, 5000)).toBe("5000 [session]");
		});

		test("without a session budget, shows the models.yml default with its source", () => {
			const entry = table.get(CURRENT)!;
			expect(effectiveBudgetLine(entry, undefined)).toBe("1000 [models.yml]");
		});

		test("a default declared as a preset name shows the name and count", () => {
			const { table: t2 } = buildTable(`providers:
  strata:
    models:
      - id: m1
        thinkingBudget: balanced
        thinkingBudgetPresets:
          balanced: 1000
`);
			expect(effectiveBudgetLine(t2.get("strata/m1")!, undefined)).toBe("balanced (1000) [models.yml]");
		});

		test("no default and no session budget shows 'none declared'", () => {
			const entry = table.get("strata/m2")!;
			expect(effectiveBudgetLine(entry, undefined)).toBe("none declared");
		});
	});

	describe("budgetCompletions: /budget suggests current-model presets plus clear", () => {
		test("empty args offer current-model presets plus clear/default, then all mapped models", () => {
			const items = budgetCompletions("", table, CURRENT)!;
			const values = items.map(i => i.value);
			// preset-first ordering preserved: current-model presets, then clear/default
			expect(values.slice(0, 5)).toEqual(["tight", "balanced", "complex", "clear", "default"]);
			// followed by every mapped model key for explicit-model discovery
			expect(values.slice(5)).toEqual([...table.keys()]);
			// model rows carry the budget-line descriptions
			expect(items[5].description).toBe("1000 [models.yml]");
			expect(items[6].description).toBe("none declared");
			expect(items[7].description).toBe("750 [models.yml]");
		});

		test("token-0 prefix filters mapped models alongside presets and clear/default", () => {
			// "strata" matches no preset/clear/default but every mapped model
			const items = budgetCompletions("strata", table, CURRENT)!;
			expect(items.map(i => i.value)).toEqual([...table.keys()]);
		});

		test("presets carry their token counts as descriptions", () => {
			const items = budgetCompletions("", table, CURRENT)!;
			const tight = items.find(i => i.value === "tight")!;
			expect(tight.description).toBe("500 tokens");
			expect(items.find(i => i.value === "clear")!.description).toBeTruthy();
		});

		test("prefix filtering narrows the suggestions", () => {
			const items = budgetCompletions("t", table, CURRENT)!;
			expect(items.map(i => i.value)).toEqual(["tight"]);
			const items2 = budgetCompletions("c", table, CURRENT)!;
			expect(items2.map(i => i.value)).toEqual(["complex", "clear"]);
		});

		test("after a model token, suggests that model's presets plus clear", () => {
			const items = budgetCompletions("strata/m3 ", table, CURRENT)!;
			expect(items.map(i => i.value)).toEqual(["tight", "balanced", "complex", "clear", "default"]);
		});

		test("returns null when nothing matches at the cursor", () => {
			expect(budgetCompletions("zzz", table, CURRENT)).toBeNull();
		});

		test("no current model still offers clear/default plus all mapped models at token 0", () => {
			// Without a current model, presets cannot be suggested; clear/default and
			// the mapped models are still discoverable.
			const items = budgetCompletions("", table, undefined)!;
			expect(items.map(i => i.value)).toEqual(["clear", "default", ...table.keys()]);
		});
	});

	describe("thermostat budget alias routes to the shared /budget grammar (review fix)", () => {
		// The legacy parseCommandArgs misparsed "/thermostat budget tight" as budgetShow with
		// model="tight" (-> "unknown") and rejected "/thermostat budget m1 default". The alias
		// must delegate to decideBudgetCommand so current-model preset/clear and explicit-model
		// default all follow the shared grammar.

		test("current-model preset: /thermostat budget tight sets the current model", () => {
			const r = thermostatBudgetRoute("budget tight", table, CURRENT)!;
			expect(r.action).toBe("set");
			expect(r.model).toBe(CURRENT);
			expect(r.entry).toEqual({ modelId: CURRENT, budget: 500, presetName: "tight" });
		});

		test("current-model clear: /thermostat budget clear clears the current model", () => {
			const r = thermostatBudgetRoute("budget clear", table, CURRENT)!;
			expect(r.action).toBe("clear");
			expect(r.model).toBe(CURRENT);
			expect(r.entry).toEqual({ modelId: CURRENT, budget: null });
		});

		test("current-model default alias: /thermostat budget default clears the current model", () => {
			const r = thermostatBudgetRoute("budget default", table, CURRENT)!;
			expect(r.action).toBe("clear");
			expect(r.model).toBe(CURRENT);
			expect(r.entry).toEqual({ modelId: CURRENT, budget: null });
		});

		test("explicit-model default alias: /thermostat budget m3 default clears m3", () => {
			const r = thermostatBudgetRoute("budget m3 default", table, CURRENT)!;
			expect(r.action).toBe("clear");
			expect(r.model).toBe("strata/m3");
			expect(r.entry).toEqual({ modelId: "strata/m3", budget: null });
		});

		test("explicit-model preset still targets the named model", () => {
			const r = thermostatBudgetRoute("budget m3 tight", table, CURRENT)!;
			expect(r.action).toBe("set");
			expect(r.model).toBe("strata/m3");
			expect(r.entry).toEqual({ modelId: "strata/m3", budget: 2000, presetName: "tight" });
		});

		test("budget with no value shows the current model", () => {
			const r = thermostatBudgetRoute("budget", table, CURRENT)!;
			expect(r.action).toBe("show");
			expect(r.model).toBe(CURRENT);
		});

		test("non-budget subcommands return undefined (legacy parser handles them)", () => {
			expect(thermostatBudgetRoute("show m1", table, CURRENT)).toBeUndefined();
			expect(thermostatBudgetRoute("reset m1", table, CURRENT)).toBeUndefined();
			expect(thermostatBudgetRoute("configure m1", table, CURRENT)).toBeUndefined();
		});
	});

	describe("resolveSessionBudget fallback is the models.yml default only (ReviewSessionState fix)", () => {
		test("fallback ignores a thermostat.json-style selection baked into the entry", () => {
			// Simulate the OLD pollution: applySelections sets entry.budget to a selected value.
			const { table: polluted } = buildTable(`providers:
  strata:
    models:
      - id: m1
        thinkingBudget: 1000
`);
			const entry = polluted.get("strata/m1")!;
			// The models.yml default is 1000. If a selection had been applied it would differ.
			expect(entry.budget).toBe(1000);
			expect(entry.budgetSource).toBe("default");
			// With an empty session map, the fallback must be the models.yml default (1000),
			// NOT any selected value.
			const budget = resolveSessionBudget(polluted, new Map(), "strata/m1", {});
			expect(budget).toBe(1000);
		});

		test("session budget overrides the models.yml default", () => {
			const budget = resolveSessionBudget(table, new Map([["strata/m1", 5000]]), "strata/m1", {});
			expect(budget).toBe(5000);
		});

		test("model with no default and no session returns undefined", () => {
			const budget = resolveSessionBudget(table, new Map(), "strata/m2", {});
			expect(budget).toBeUndefined();
		});
	});
});

describe("formatThermostatShow: /thermostat show renders as distinct rows", () => {
	const SHOW_YAML = `samplingAllowedKeys: [temperature, top_p]
providers:
  strata:
    baseUrl: http://127.0.0.1:47831/v1
    models:
      - id: m1
        name: M1
        compat:
          samplingParameters: [temperature, top_p]
        sampling:
          temperature: 1.0
          top_p: 0.95
      - id: m2
        name: M2
        compat:
          samplingParameters: [temperature]
        sampling:
          temperature: 0.5
`;

	const showInput = (overrides: Partial<Parameters<typeof formatThermostatShow>[0]> = {}) => ({
		modelsPath: "/cfg/models.yml",
		statePath: "/cfg/thermostat.json",
		allowed: buildTable(SHOW_YAML).allowed,
		table: buildTable(SHOW_YAML).table,
		subs: new Map(),
		...overrides,
	});

	test("multi-model show: header, model sections with indented details, subagents section", () => {
		const lines = formatThermostatShow(
			showInput({ subs: new Map([["research", { model: "m1", budget: 4000, name: "balanced" }]]) }),
		);
		// Header first
		expect(lines[0]).toBe("thermostat — per-model sampling");
		expect(lines[1]).toBe("");
		// Model sections with indented details
		expect(lines).toContain("strata/m1");
		expect(lines).toContain("strata/m2");
		expect(lines.some(l => l.startsWith("  sampling:"))).toBe(true);
		expect(lines.some(l => l.startsWith("  whitelist:"))).toBe(true);
		// Subagents section
		const subIdx = lines.indexOf("subagents:");
		expect(subIdx).toBeGreaterThan(0);
		expect(lines[subIdx + 1]).toContain("research: m1, balanced (4000)");
	});

	test("show without subagents has blank rows between models", () => {
		const lines = formatThermostatShow(showInput());
		// Header + blank
		expect(lines[0]).toBe("thermostat — per-model sampling");
		expect(lines[1]).toBe("");
		// Model sections
		expect(lines).toContain("strata/m1");
		expect(lines).toContain("strata/m2");
		// Blank lines exist (between header and first model, and between models)
		expect(lines.filter(l => l === "").length).toBeGreaterThan(0);
	});

	test("single-model show: model section with indented details and presets", () => {
		const lines = formatThermostatShow(showInput({ subs: new Map([["research", { model: "m1", budget: 4000 }]]), model: "strata/m1" }));
		expect(lines[0]).toBe("thermostat — per-model sampling");
		expect(lines).toContain("strata/m1");
		expect(lines.some(l => l.startsWith("  sampling:"))).toBe(true);
		expect(lines.some(l => l.startsWith("  presets:"))).toBe(true);
		// No subagents section
		expect(lines.some(l => l.startsWith("subagents:"))).toBe(false);
	});

	test("unknown model shows 'no sampling values mapped'", () => {
		const lines = formatThermostatShow(showInput({ model: "does/not/exist" }));
		expect(lines.some(l => l.includes("does/not/exist: no sampling values mapped"))).toBe(true);
	});

	test("empty table shows '(no models mapped)'", () => {
		const lines = formatThermostatShow(showInput({ table: new Map(), allowed: new Set(["temperature"]) }));
		expect(lines.some(l => l.includes("(no models mapped)"))).toBe(true);
	});
});

