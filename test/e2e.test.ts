/**
 * End-to-end wire test: a throwaway omp agent directory (PI_CODING_AGENT_DIR)
 * points a provider at the local echo server, the extension is loaded from a
 * symlink of this repo, and a headless `omp -p` run must deliver the model's
 * `sampling:` block in the actual request body. Skipped when omp is not on PATH.
 */
import { describe, test, expect, beforeAll, afterAll } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startEchoServer, type EchoServer } from "./echo-server.ts";

const HAS_OMP = Boolean(Bun.which("omp"));
const maybe = HAS_OMP ? test : test.skip;
const REPO_ROOT = join(import.meta.dir, "..");

describe("end-to-end injection over the wire", () => {
	let srv: EchoServer;
	let dir: string;

	beforeAll(async () => {
		srv = await startEchoServer();
		dir = mkdtempSync(join(tmpdir(), "thermostat-e2e-"));
		const agent = join(dir, "agent");
		mkdirSync(join(agent, "extensions"), { recursive: true });
		symlinkSync(REPO_ROOT, join(agent, "extensions", "omp-thermostat"));
		writeFileSync(
			join(agent, "models.yml"),
			`providers:
  echo:
    baseUrl: ${srv.url}
    apiKey: test
    api: openai-completions
    models:
      - id: e2e-m
        name: Echo E2E
        input: [text]
        contextWindow: 8192
        maxTokens: 64
        reasoning: true
        thinking:
          mode: effort
          efforts: [low, high]
          defaultLevel: low
          requiresEffort: false
        compat:
          supportsDeveloperRole: false
          supportsReasoningEffort: true
          thinkingFormat: chat-template
          reasoningDisableMode: chat-template-thinking-false
          samplingParameters: [temperature, top_p, top_k]
        sampling:
          temperature: 0.42
          top_p: 0.77
          top_k: 11
        thinkingBudget: 2000
`,
		);
	});

	afterAll(async () => {
		await srv.close();
		rmSync(dir, { recursive: true, force: true });
	});

	maybe("injects the model's sampling block into the real request body", async () => {
		const proc = Bun.spawn(["omp", "-p", "--model", "echo/e2e-m", "reply ok"], {
			cwd: dir,
			env: { ...process.env, PI_CODING_AGENT_DIR: join(dir, "agent") },
			stdout: "pipe",
			stderr: "pipe",
		});
		const stdout = await new Response(proc.stdout).text();
		const exitCode = await proc.exited;

		// omp sends capability probes first; the injected request is the last one
		const sent = srv.bodies.filter(b => Array.isArray(b.messages));
		expect(sent.length).toBeGreaterThan(0);
		const body = sent.at(-1)!;
		expect(body.temperature).toBe(0.42);
		expect(body.top_p).toBe(0.77);
		expect(body.top_k).toBe(11);
		expect("min_p" in body).toBe(false);
		// thinking engaged at the default level → the model's cap rides along
		expect(body.chat_template_kwargs).toMatchObject({ reasoning_effort: "low" });
		expect(body.thinking_budget).toBe(2000);
		expect(exitCode).toBe(0);
		expect(stdout).toContain("ok");
	}, 120_000);
});