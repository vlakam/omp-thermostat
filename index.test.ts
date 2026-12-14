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