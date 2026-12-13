import { describe, test, expect } from "bun:test";
import { mkdtempSync, readFileSync, writeFileSync, existsSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { parse as parseYaml } from "yaml";
import {
	buildTable,
	computeInjection,
	applyToBody,
	parseCommandArgs,
	buildFormHtml,
	setSamplingInFile,
	resetSamplingInFile,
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
`;

describe("buildTable", () => {
	test("extracts per-model values, compat whitelist, and top-level allowed keys", () => {
		const { table, allowed } = buildTable(SAMPLE_YAML);
		expect(DEFAULT_SAMPLING_KEYS).toEqual(["temperature", "top_p", "top_k", "seed"]);
		expect([...allowed].sort()).toEqual(["min_p", "seed", "temperature", "top_k", "top_p"]);
		const m1 = table.get("m1")!;
		expect(m1.values).toEqual({ temperature: 1.0, top_p: 0.95, top_k: 20, min_p: 0.0 });
		expect(m1.whitelist).toEqual(["temperature", "top_p"]);
		// m2 has only a malformed value → excluded; m3 has no sampling block → excluded
		expect(table.has("m2")).toBe(false);
		expect(table.has("m3")).toBe(false);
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
			{ values: { temperature: 0.7, repetition_penalty: 1.5 }, whitelist: null },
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
			},
			allowed,
		);
		expect(cap).toEqual({ temperature: 1.0, top_p: 0.95, top_k: 20, min_p: 0.0 });
		expect("presence_penalty" in cap).toBe(false);
		expect("repetition_penalty" in cap).toBe(false);
		// narrow whitelist drops top_k but keeps the opted-in min_p
		const narrow = computeInjection({ values: block, whitelist: ["temperature", "min_p"] }, allowed);
		expect(narrow).toEqual({ temperature: 1.0, min_p: 0.0 });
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
});

describe("parseCommandArgs", () => {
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