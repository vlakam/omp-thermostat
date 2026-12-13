import { describe, test, expect } from "bun:test";
import {
	chmodSync,
	mkdtempSync,
	readFileSync,
	writeFileSync,
	existsSync,
	rmSync,
	statSync,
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
	readState,
	setBudgetSelection,
	setSubagentBudget,
	resolveBudgetValue,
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
		const m1 = table.get("m1")!;
		expect(m1.values).toEqual({ temperature: 1.0, top_p: 0.95, top_k: 20, min_p: 0.0 });
		expect(m1.whitelist).toEqual(["temperature", "top_p"]);
		// m2 has only a malformed value → excluded; m3 has neither block → excluded
		expect(table.has("m2")).toBe(false);
		expect(table.has("m3")).toBe(false);
		// m4 carries a thinking budget without a sampling block → included, no values
		const m4 = table.get("m4")!;
		expect(m4.values).toEqual({});
		expect(m4.budget).toBe(4000);
		expect(m1.budget).toBeNull();
		// m5's negative budget is malformed and it has no sampling block → excluded
		expect(table.has("m5")).toBe(false);
		// m7 names its own preset: the cap resolves through the presets block
		const m7 = table.get("m7")!;
		expect(m7.budget).toBe(300);
		expect(m7.budgetName).toBe("tight");
		// m8 names a preset that does not exist → malformed → excluded
		expect(table.has("m8")).toBe(false);
		// m9 names a built-in preset with no custom block
		const m9 = table.get("m9")!;
		expect(m9.budget).toBe(4000);
		expect(m9.budgetName).toBe("balanced");
	});

	test("merges per-model thinkingBudgetPresets over the built-ins, skipping unknown or malformed names", () => {
		const { table } = buildTable(SAMPLE_YAML);
		// m4 sets tight=1000; snack is not a strategy and balanced:-1 is malformed
		// (both skipped); complex falls back to the built-in
		expect(table.get("m4")!.presets).toEqual({ tight: 1000, balanced: 4000, complex: 8000 });
		// m1 defines no block → pure built-ins
		expect(table.get("m1")!.presets).toEqual({ tight: 2000, balanced: 4000, complex: 8000 });
		// m6 declares only presets (no sampling, no cap) → still mapped
		expect(table.has("m6")).toBe(true);
		expect(table.get("m6")!.presets).toEqual({ tight: 400, balanced: 4000, complex: 8000 });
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
		expect(table.get("m1")!.budget).toBe(2000);
		expect(table.get("m1")!.budgetName).toBe("tight");
		expect(table.get("m1")!.budgetSource).toBe("selected");
		expect(table.get("m9")!.budget).toBe(3500);
		expect(table.get("m9")!.budgetName).toBeUndefined();
		// malformed selection is logged and the declared default survives
		expect(table.get("m4")!.budget).toBe(4000);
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
		expect(resolveBudgetSuffix("m4^nope", table)).toBeUndefined();
		expect(resolveBudgetSuffix("ghost^tight", table)).toBeUndefined();
		expect(resolveBudgetSuffix("m4^", table)).toBeUndefined();
	});
});

describe("computeInjection", () => {
	test("intersects with the compat whitelist when present", () => {
		const { table, allowed } = buildTable(SAMPLE_YAML);
		const inj = computeInjection(table.get("m1")!, allowed);
		expect(inj).toEqual({ temperature: 1.0, top_p: 0.95 });
		// top_k is in the block and allowed, but omitted from compat.samplingParameters
		expect("top_k" in inj).toBe(false);
		// min_p is opted in at top level but excluded by m1's whitelist
		expect("min_p" in inj).toBe(false);
	});

	test("without a whitelist, sends block keys within the allowed set only", () => {
		const { allowed } = buildTable(SAMPLE_YAML);
		const inj = computeInjection(
			{ values: { temperature: 0.7, repetition_penalty: 1.5 }, whitelist: null, budget: null },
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
			{ values: block, whitelist: ["temperature", "min_p"], budget: null },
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
		expect(computeThinkingBudget(table.get("m1")!, engaged, 700)).toBe(700);
		// an explicit budget in the body still wins
		expect(computeThinkingBudget(table.get("m1")!, { ...engaged, thinking_budget: 10 }, 700)).toBeUndefined();
		// no override, no cap
		expect(computeThinkingBudget(table.get("m1")!, engaged)).toBeUndefined();
	});
	const withBudget = (budget: number | null) => ({ values: {} as Record<string, number>, whitelist: null, budget });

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

describe("applyToBody", () => {
	test("returns a copy with injected keys and never mutates the input body", () => {
		const { table, allowed } = buildTable(SAMPLE_YAML);
		const body = { model: "m1", messages: [{ role: "user", content: "hi" }], stream: true };
		const out = applyToBody(body, table.get("m1"), allowed)!;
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
		expect(applyToBody(null, table.get("m1"), allowed)).toBeUndefined();
		expect(applyToBody("string", table.get("m1"), allowed)).toBeUndefined();
		expect(applyToBody({}, table.get("m1"), allowed)).toBeUndefined(); // no model field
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
			expect(setSubagentBudget(file, "scout", null)).toBe(true);
			expect(setSubagentBudget(file, "scout", null)).toBe(false);
			expect(readState(file)).toEqual({ models: {}, subagents: {} });
		} finally {
			rmSync(dir, { recursive: true, force: true });
		}
	});
});

describe("parseCommandArgs", () => {
	test("parses the budget subcommand: model plus raw value, and errors", () => {
		expect(parseCommandArgs("budget m1 tight")).toEqual({ action: "budget", model: "m1", value: "tight" });
		expect(parseCommandArgs("budget m1 3500")).toEqual({ action: "budget", model: "m1", value: "3500" });
		expect(parseCommandArgs("budget m1 clear")).toEqual({ action: "budget", model: "m1", value: "clear" });
		expect(parseCommandArgs("budget m1").action).toBe("error");
		expect(parseCommandArgs("budget m1 a b").action).toBe("error");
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
		expect(parseCommandArgs("configure").action).toBe("error"); // configure needs a model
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