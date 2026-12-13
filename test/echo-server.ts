/**
 * Minimal OpenAI-compatible mock used by the end-to-end wire test.
 * Records every request body it receives and answers both streaming and
 * non-streaming chat completions so a real omp run can be pointed at it.
 */
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";

export interface EchoServer {
	/** baseUrl to use as a provider's `baseUrl` (includes `/v1`). */
	url: string;
	port: number;
	/** Parsed request bodies, in arrival order. */
	bodies: Array<Record<string, unknown>>;
	close(): Promise<void>;
}

export async function startEchoServer(): Promise<EchoServer> {
	const bodies: Array<Record<string, unknown>> = [];
	const server: Server = createServer((req, res) => {
		let raw = "";
		req.on("data", chunk => (raw += chunk));
		req.on("end", () => {
			let body: Record<string, unknown> = {};
			try {
				body = JSON.parse(raw) as Record<string, unknown>;
			} catch {
				/* unparseable: recorded as {} */
			}
			bodies.push(body);
			if (body.stream) {
				res.writeHead(200, { "content-type": "text/event-stream" });
				const chunk = (delta: object, finish: string | null) =>
					`data: ${JSON.stringify({
						id: "chatcmpl-echo",
						object: "chat.completion.chunk",
						created: 0,
						model: body.model,
						choices: [{ index: 0, delta, finish_reason: finish }],
					})}\n\n`;
				res.write(chunk({ role: "assistant", content: "ok" }, null));
				res.write(chunk({}, "stop"));
				res.end("data: [DONE]\n\n");
			} else {
				res.writeHead(200, { "content-type": "application/json" });
				res.end(
					JSON.stringify({
						id: "chatcmpl-echo",
						object: "chat.completion",
						created: 0,
						model: body.model,
						choices: [
							{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" },
						],
						usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
					}),
				);
			}
		});
	});
	const listening = Promise.withResolvers<void>();
	server.listen(0, "127.0.0.1", () => listening.resolve());
	await listening.promise;
	const port = (server.address() as AddressInfo).port;
	return {
		url: `http://127.0.0.1:${port}/v1`,
		port,
		bodies,
		close: () => {
			const done = Promise.withResolvers<void>();
			server.close(() => done.resolve());
			return done.promise;
		},
	};
}