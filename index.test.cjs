#!/usr/bin/env node
// Test suite for the pi-llama-swap extension.
// Run:  node index.test.cjs
//
// Covers: /v1/models catalog handling (llama-swap entry shape, non-chat model
// filtering), /running-based load states, /props enrichment ONLY for ready
// models (never triggers loads of unloaded ones), reasoning metadata
// conventions, active probing (observed reasoning / no content / errors),
// manual override precedence, capability caching (reuse, invalidation,
// pruning, no secrets), the /login llamaswap auth interface
// (login/check/resolve), preserved provider behavior (URL normalization,
// refresh lifecycle), and verification of the actual outgoing request for
// the chat-template thinking mechanism.

const assert = require("node:assert");
const http = require("node:http");
const path = require("node:path");
const { createJiti } = require("/Users/levent/.nvm/versions/node/v25.9.0/lib/node_modules/@earendil-works/pi-coding-agent/node_modules/jiti");

const PIAI_DIST =
  "/Users/levent/.nvm/versions/node/v25.9.0/lib/node_modules/@earendil-works/pi-coding-agent/node_modules/@earendil-works/pi-ai/dist";

const jiti = createJiti(__filename, {
  alias: {
    "@earendil-works/pi-ai/compat": path.join(PIAI_DIST, "compat.js"),
    "@earendil-works/pi-ai": path.join(PIAI_DIST, "index.js"),
  },
});

const mod = jiti(path.join(__dirname, "index.ts"));
const factory = typeof mod === "function" ? mod : mod.default;
const {
  parseReasoningMetadata,
  parsePropsFacts,
  isChatModel,
  modelState,
  resolveCapability,
  buildThinkingLevelMap,
  buildCompat,
  toModel,
  discoverCatalog,
  normalizeUrl,
  resetCapabilityCache,
  capabilityCacheSnapshot,
  MODEL_OVERRIDES,
} = mod;
assert.ok(typeof factory === "function", "extension factory must be a function");

// ---------------------------------------------------------------------------
// tiny test runner
// ---------------------------------------------------------------------------
let passed = 0;
const failures = [];
async function test(name, fn) {
  try {
    await fn();
    passed++;
    console.log(`  ok    ${name}`);
  } catch (e) {
    failures.push({ name, e });
    console.error(
      `  FAIL  ${name}\n        ${String(e && e.stack ? e.stack : e).split("\n").slice(0, 4).join("\n        ")}`,
    );
  }
}

// ---------------------------------------------------------------------------
// mock llama-swap server
// ---------------------------------------------------------------------------
async function startMock() {
  const state = {
    modelsStatus: 200,
    modelsPayload: { object: "list", data: [] },
    runningStatus: 200,
    runningPayload: { running: [] },
    propsStatus: 200,
    propsByModel: {}, // modelId -> props document
    completions: [], // scripted responses for /v1/chat/completions
    noUpstream: false, // simulate an older llama-swap without the passthrough route
    nativePropsStatus: 200, // status for the native /props?model= route
    upstreamModels: {}, // modelId -> upstream /v1/models entry (strata-style)
    requests: [],
    authHeader: undefined, // when set, require this exact Authorization header
  };
  const server = http.createServer((req, res) => {
    let raw = "";
    req.on("data", (c) => (raw += c));
    req.on("end", () => {
      let body;
      try {
        body = raw ? JSON.parse(raw) : undefined;
      } catch {
        body = undefined;
      }
      state.requests.push({ method: req.method, url: req.url, body, auth: req.headers.authorization });

      if (state.authHeader && req.headers.authorization !== state.authHeader) {
        res.writeHead(401, { "content-type": "application/json" });
        res.end(JSON.stringify({ error: { message: "unauthorized" } }));
        return;
      }

      if (req.url === "/v1/models") {
        res.writeHead(state.modelsStatus, { "content-type": "application/json" });
        res.end(JSON.stringify(state.modelsPayload));
        return;
      }
      if (req.url === "/running") {
        res.writeHead(state.runningStatus, { "content-type": "application/json" });
        res.end(JSON.stringify(state.runningPayload));
        return;
      }
      if (req.url.startsWith("/props?model=")) {
        const params = new URL(req.url, "http://mock").searchParams;
        const id = params.get("model") ?? "";
        const doc = state.nativePropsStatus === 200 ? state.propsByModel[id] : undefined;
        if (doc === undefined) {
          // Like a real llama-swap: props for an unloaded model is an error
          // (409 with autoload=false, 500 without).
          const code = params.get("autoload") === "false" ? 409 : 500;
          res.writeHead(code, { "content-type": "application/json" });
          res.end(JSON.stringify({ src: "llama-swap", error: { message: "group: model unloaded" } }));
          return;
        }
        res.writeHead(state.nativePropsStatus, { "content-type": "application/json" });
        res.end(JSON.stringify(doc));
        return;
      }
      if (req.url.startsWith("/upstream/") && req.url.endsWith("/v1/models")) {
        // llama-swap passthrough: /upstream/{model}/v1/models (engine listing)
        const id = decodeURIComponent(req.url.slice("/upstream/".length, -"/v1/models".length));
        const entry = state.upstreamModels[id];
        if (entry === undefined) {
          res.writeHead(404, { "content-type": "application/json" });
          res.end(JSON.stringify({ error: { message: "not found" } }));
          return;
        }
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ object: "list", data: [entry] }));
        return;
      }
      if (req.url.startsWith("/upstream/") && req.url.endsWith("/props")) {
        // llama-swap passthrough: /upstream/{model}/props
        const id = decodeURIComponent(req.url.slice("/upstream/".length, -"/props".length));
        const doc = state.noUpstream ? undefined : state.propsByModel[id];
        if (doc === undefined) {
          res.writeHead(404, { "content-type": "application/json" });
          res.end(JSON.stringify({ error: { message: "model not found" } }));
          return;
        }
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify(doc));
        return;
      }
      if (req.url === "/v1/chat/completions" && req.method === "POST") {
        const next = state.completions.shift();
        if (!next) {
          res.writeHead(500, { "content-type": "application/json" });
          res.end(JSON.stringify({ error: { message: "no scripted response" } }));
          return;
        }
        if (next.stream) {
          res.writeHead(200, { "content-type": "text/event-stream" });
          res.write(
            `data: ${JSON.stringify({
              id: "c1",
              object: "chat.completion.chunk",
              created: 1,
              model: body.model,
              choices: [{ index: 0, delta: { content: "hi" }, finish_reason: null }],
            })}\n\n`,
          );
          res.write(
            `data: ${JSON.stringify({
              id: "c1",
              object: "chat.completion.chunk",
              created: 1,
              model: body.model,
              choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
              usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
            })}\n\n`,
          );
          res.write("data: [DONE]\n\n");
          res.end();
          return;
        }
        res.writeHead(next.status ?? 200, { "content-type": "application/json" });
        res.end(JSON.stringify(next.body));
        return;
      }
      res.writeHead(404).end("not found");
    });
  });
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", resolve);
  });
  const base = `http://127.0.0.1:${server.address().port}/v1`;
  return {
    state,
    base,
    close: () => new Promise((r) => server.close(r)),
  };
}

const swapEntry = (id, extra = {}) => ({
  id,
  object: "model",
  created: 1796405146,
  owned_by: "llama-swap",
  meta: { llamaswap: { type: "model" } },
  status: { value: "unloaded" },
  ...extra,
});

const PROPS_THINKING = {
  default_generation_settings: { n_ctx: 85504 },
  model_alias: "T:\\AI\\Models\\lfm3\\LFM3-1.7B-Q8_0.gguf",
  modalities: { vision: false, video: false, audio: false },
  chat_template:
    "{%- set enable_thinking = enable_thinking | default(true) -%}{{ enable_thinking }}",
};

const PROPS_PLAIN_VISION = {
  default_generation_settings: { n_ctx: 4096 },
  modalities: { vision: true },
  chat_template: "{{ messages }}",
};

// Qwen4-style: template enumerates reasoning_effort values, caps block present.
const PROPS_EFFORT_TEMPLATE = {
  default_generation_settings: { n_ctx: 320000 },
  model_alias: "qwen4-35b-a3b",
  modalities: { vision: true },
  chat_template:
    "{%- set reasoning_effort = reasoning_effort | default(none) -%}\n" +
    "{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}\n" +
    "{{- raise_exception('Unexpected reasoning effort') -}}\n" +
    "{%- endif -%}\n{{ messages }}",
  chat_template_caps: { supports_preserve_reasoning: true },
};

function clearOverrides() {
  for (const k of Object.keys(MODEL_OVERRIDES)) delete MODEL_OVERRIDES[k];
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------
(async () => {
  // --- T1: /v1/models metadata conventions ----------------------------------
  await test("T1a: bare `reasoning: true` boolean is detected", () => {
    const m = parseReasoningMetadata({ id: "m", reasoning: true });
    assert.strictEqual(m.enabled, true);
    assert.strictEqual(m.disabled, undefined);
    assert.ok(m.notes.includes("reasoning"));
  });

  await test("T1b: `supports_reasoning` and nested `capabilities.*` are detected", () => {
    assert.strictEqual(parseReasoningMetadata({ supports_reasoning: true }).enabled, true);
    const b = parseReasoningMetadata({
      capabilities: { reasoning: true, reasoning_efforts: ["low", "medium"] },
    });
    assert.strictEqual(b.enabled, true);
    assert.deepStrictEqual(b.efforts, ["low", "medium"]);
  });

  await test("T1c: top-level `supported_reasoning_efforts` implies support", () => {
    const m = parseReasoningMetadata({ supported_reasoning_efforts: ["low", "high"] });
    assert.strictEqual(m.enabled, true);
    assert.deepStrictEqual(m.efforts, ["low", "high"]);
  });

  await test("T1d: thinking-toggle hints select the chat-template mechanism", () => {
    assert.strictEqual(parseReasoningMetadata({ enable_thinking: true }).mechanism, "chat-template");
    assert.strictEqual(
      parseReasoningMetadata({ chat_template_kwargs: { enable_thinking: true } }).mechanism,
      "chat-template",
    );
  });

  await test("T1e: non-conforming metadata is ignored, never assumed", () => {
    assert.deepStrictEqual(
      { ...parseReasoningMetadata({ id: "x", reasoning: "yes", supported_reasoning_efforts: "low" }) },
      { notes: [] },
    );
  });

  // --- T2: effort list -> thinking level map ---------------------------------
  await test("T2a: known efforts [low, medium, high] expose only those levels", () => {
    const map = buildThinkingLevelMap({
      enabled: true,
      known: true,
      valuesKnown: true,
      efforts: ["low", "medium", "high"],
      mechanism: "reasoning_effort",
    });
    assert.deepStrictEqual(map, {
      off: null,
      minimal: null,
      low: "low",
      medium: "medium",
      high: "high",
      xhigh: null,
      max: null,
    });
  });

  await test("T2b: toggle mechanisms map every selectable level to `on`", () => {
    const map = buildThinkingLevelMap({
      enabled: true,
      known: true,
      valuesKnown: false,
      mechanism: "chat-template",
    });
    assert.strictEqual(map.low, "on");
    assert.strictEqual(map.max, "on");
    assert.strictEqual(map.off, null);
  });

  await test("T2c: enabled but values unknown -> no map (pi defaults pass through)", () => {
    const map = buildThinkingLevelMap({
      enabled: true,
      known: true,
      valuesKnown: false,
      mechanism: "reasoning_effort",
    });
    assert.strictEqual(map, undefined);
  });

  // --- T3: llama-swap entry filtering ------------------------------------------
  await test("T3a: non-chat model types (sd/audio/...) are filtered out", () => {
    assert.strictEqual(isChatModel(swapEntry("llm")), true);
    assert.strictEqual(isChatModel(swapEntry("x", { meta: { llamaswap: { type: "sd" } } })), false);
    assert.strictEqual(
      isChatModel(swapEntry("x", { meta: { llamaswap: { type: "audio" } } })),
      false,
    );
    // Unknown/missing meta passes (defensive).
    assert.strictEqual(isChatModel({ id: "legacy" }), true);
  });

  await test("T3b: discoverCatalog drops non-chat entries end to end", async () => {
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [
        swapEntry("llm"),
        swapEntry("artist", { meta: { llamaswap: { type: "sd" } } }),
      ];
      const { models } = await discoverCatalog(mock.base, undefined, {});
      assert.deepStrictEqual(models.map((m) => m.id), ["llm"]);
    } finally {
      await mock.close();
    }
  });

  await test("T3c: modelState prefers /running, falls back to entry status", () => {
    const running = new Map([["a", "ready"]]);
    assert.strictEqual(modelState(swapEntry("a"), running), "ready");
    assert.strictEqual(modelState(swapEntry("b", { status: { value: "loading" } }), running), "loading");
    assert.strictEqual(modelState({ id: "c" }, undefined), "unknown");
  });

  // --- T4: /props enrichment (ready models only) --------------------------------
  await test("T4a: props of a ready model set context window, vision, mechanism", async () => {
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [swapEntry("lfm3"), swapEntry("idle")];
      mock.state.runningPayload = { running: [{ model: "lfm3", state: "ready" }] };
      mock.state.propsByModel.lfm3 = PROPS_THINKING;
      const { models, capabilities } = await discoverCatalog(mock.base, undefined, {});
      const lfm = models.find((m) => m.id === "lfm3");
      assert.strictEqual(lfm.contextWindow, 85504, "n_ctx from /props wins");
      assert.deepStrictEqual(lfm.input, ["text"]);
      assert.strictEqual(lfm.reasoning, true);
      assert.strictEqual(lfm.compat.thinkingFormat, "chat-template");
      assert.deepStrictEqual(lfm.compat.chatTemplateKwargs, {
        enable_thinking: { $var: "thinking.enabled" },
      });
      assert.strictEqual(capabilities.get("lfm3").source, "props");
      assert.strictEqual(models.find((m) => m.id === "idle").contextWindow, 16384, "default for unloaded");
    } finally {
      await mock.close();
    }
  });

  await test("T4b: /props is NEVER queried for models that are not ready", async () => {
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [swapEntry("lfm3"), swapEntry("idle")];
      mock.state.runningPayload = { running: [{ model: "lfm3", state: "ready" }] };
      mock.state.propsByModel.lfm3 = PROPS_THINKING;
      await discoverCatalog(mock.base, undefined, {});
      const propUrls = mock.state.requests
        .filter((r) => r.url.startsWith("/props") || r.url.startsWith("/upstream/"))
        .map((r) => r.url);
      assert.deepStrictEqual(propUrls, [
        "/props?model=lfm3&autoload=false",
        "/upstream/lfm3/v1/models",
      ]);
    } finally {
      await mock.close();
    }
  });

  await test("T4c: props for a model still loading are skipped (state != ready)", async () => {
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [swapEntry("m")];
      mock.state.runningPayload = { running: [{ model: "m", state: "loading" }] };
      mock.state.propsByModel.m = PROPS_THINKING;
      const { models } = await discoverCatalog(mock.base, undefined, {});
      assert.ok(!mock.state.requests.some((r) => r.url.startsWith("/props")));
      assert.strictEqual(models[0].reasoning, false, "unknown stays unknown while loading");
    } finally {
      await mock.close();
    }
  });

  await test("T4d: vision modality from props enables image input", async () => {
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [swapEntry("vlm")];
      mock.state.runningPayload = { running: [{ model: "vlm", state: "ready" }] };
      mock.state.propsByModel.vlm = PROPS_PLAIN_VISION;
      const { models } = await discoverCatalog(mock.base, undefined, {});
      assert.deepStrictEqual(models[0].input, ["text", "image"]);
      assert.strictEqual(models[0].contextWindow, 4096);
      assert.strictEqual(models[0].reasoning, false, "no template hint, no reasoning claim");
    } finally {
      await mock.close();
    }
  });

  await test("T4g2: native /props failure falls back to /upstream/{model}/props", async () => {
    const mock = await startMock();
    try {
      // Native route error (e.g. old llama-swap quirk): the passthrough still
      // serves the document.
      mock.state.nativePropsStatus = 500;
      mock.state.modelsPayload.data = [swapEntry("m")];
      mock.state.runningPayload = { running: [{ model: "m", state: "ready" }] };
      mock.state.propsByModel.m = PROPS_THINKING;
      const { models } = await discoverCatalog(mock.base, undefined, {});
      assert.strictEqual(models.length, 1);
      assert.strictEqual(models[0].contextWindow, 85504, "/upstream fallback served the doc");
      assert.strictEqual(models[0].reasoning, true);
      const urls = mock.state.requests.map((r) => r.url);
      assert.ok(urls[urls.findIndex((u) => u.startsWith("/props"))] === "/props?model=m&autoload=false");
      assert.ok(urls.includes("/upstream/m/props"), "passthrough used as fallback");
    } finally {
      await mock.close();
    }
  });

  await test("T4g3: both props routes fail -> catalog survives, no crash", async () => {
    const mock = await startMock();
    try {
      mock.state.nativePropsStatus = 500;
      mock.state.noUpstream = true;
      mock.state.modelsPayload.data = [swapEntry("m")];
      mock.state.runningPayload = { running: [{ model: "m", state: "ready" }] };
      const { models } = await discoverCatalog(mock.base, undefined, {});
      assert.strictEqual(models.length, 1, "props failure never blocks the catalog");
      assert.strictEqual(models[0].reasoning, false);
      assert.strictEqual(models[0].contextWindow, 16384);
    } finally {
      await mock.close();
    }
  });

  await test("T4g4: capabilities.context from /v1/models is used; props still win", async () => {
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [
        // hand-configured capabilities.context in the llama-swap config
        swapEntry("cfg", { capabilities: { context: 65536 } }),
        // generated fields only
        swapEntry("gen", { context_window: 256000 }),
      ];
      let { models } = await discoverCatalog(mock.base, undefined, {});
      let byId = Object.fromEntries(models.map((m) => [m.id, m]));
      assert.strictEqual(byId.cfg.contextWindow, 65536);
      assert.strictEqual(byId.gen.contextWindow, 256000);

      // live props beat capabilities.context
      mock.state.modelsPayload.data = [swapEntry("cfg", { capabilities: { context: 65536 } })];
      mock.state.runningPayload = { running: [{ model: "cfg", state: "ready" }] };
      mock.state.propsByModel.cfg = { default_generation_settings: { n_ctx: 131072 } };
      ({ models } = await discoverCatalog(mock.base, undefined, {}));
      assert.strictEqual(models[0].contextWindow, 131072, "props win over capabilities.context");
    } finally {
      await mock.close();
    }
  });

  await test("T4g5: capabilities.in reports image input", async () => {
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [
        swapEntry("vl", { capabilities: { in: ["text", "image"] } }),
      ];
      const { models } = await discoverCatalog(mock.base, undefined, {});
      assert.deepStrictEqual(models[0].input, ["text", "image"]);
    } finally {
      await mock.close();
    }
  });

  await test("T4j: template-enumerated efforts -> chat-template-effort mechanism", async () => {
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [swapEntry("polystrata")];
      mock.state.runningPayload = { running: [{ model: "polystrata", state: "ready" }] };
      mock.state.propsByModel.polystrata = PROPS_EFFORT_TEMPLATE;
      const { models, capabilities } = await discoverCatalog(mock.base, undefined, {});
      const m = models[0];
      const cap = capabilities.get("polystrata");
      assert.strictEqual(cap.source, "props");
      assert.strictEqual(cap.mechanism, "chat-template-effort");
      assert.deepStrictEqual(cap.efforts, ["xhigh", "high", "low", "off"]);
      assert.strictEqual(m.reasoning, true);
      assert.deepStrictEqual(m.thinkingLevelMap, {
        off: "off",
        minimal: null,
        low: "low",
        medium: null,
        high: "high",
        xhigh: "xhigh",
        max: null,
      });
      assert.strictEqual(m.compat.thinkingFormat, "chat-template");
      assert.deepStrictEqual(m.compat.chatTemplateKwargs, {
        reasoning_effort: { $var: "thinking.effort" },
      });
      // vision from props beats the (wrong) architecture block
      assert.deepStrictEqual(m.input, ["text", "image"]);
      assert.strictEqual(m.contextWindow, 320000);
    } finally {
      await mock.close();
    }
  });

  await test("T4k: chat-template-effort wire behavior (mapped effort, off value)", async () => {
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [swapEntry("polystrata")];
      mock.state.runningPayload = { running: [{ model: "polystrata", state: "ready" }] };
      mock.state.propsByModel.polystrata = PROPS_EFFORT_TEMPLATE;
      const { models } = await discoverCatalog(mock.base, undefined, {});
      const model = models[0];
      const { openAICompletionsApi } = jiti(path.join(PIAI_DIST, "compat.js"));

      mock.state.completions.push({ stream: true });
      await openAICompletionsApi()
        .stream(model, { messages: [{ role: "user", content: "hi" }] }, { apiKey: "k", reasoningEffort: "high" })
        .result();
      let req = mock.state.requests.filter((r) => r.url === "/v1/chat/completions").pop();
      assert.deepStrictEqual(req.body.chat_template_kwargs, { reasoning_effort: "high" });
      assert.strictEqual(req.body.enable_thinking, undefined, "never send conflicting enable_thinking");

      mock.state.completions.push({ stream: true });
      await openAICompletionsApi()
        .stream(model, { messages: [{ role: "user", content: "hi" }] }, { apiKey: "k", reasoningEffort: "off" })
        .result();
      req = mock.state.requests.filter((r) => r.url === "/v1/chat/completions").pop();
      assert.deepStrictEqual(req.body.chat_template_kwargs, { reasoning_effort: "off" });
    } finally {
      await mock.close();
    }
  });

  await test("T4l: extractTemplateEfforts parses real Qwen4 template fragments", () => {
    const { extractTemplateEfforts } = mod;
    assert.deepStrictEqual(
      extractTemplateEfforts("reasoning_effort not in ('xhigh', 'high', 'low', 'off')"),
      ["xhigh", "high", "low", "off"],
    );
    assert.deepStrictEqual(extractTemplateEfforts('reasoning_effort in ("minimal", "xhigh")'), ["minimal", "xhigh"]);
    assert.strictEqual(extractTemplateEfforts("no efforts here"), undefined);
    assert.strictEqual(extractTemplateEfforts("reasoning_effort in ('single')"), undefined, "needs >= 2");
    assert.strictEqual(extractTemplateEfforts("reasoning_effort in (my_var, other)"), undefined, "quoted only");
  });

  await test("T4e: /running failure is non-fatal; no props, catalog survives", async () => {
    const mock = await startMock();
    try {
      mock.state.runningStatus = 404;
      mock.state.modelsPayload.data = [swapEntry("m")];
      const { models, running } = await discoverCatalog(mock.base, undefined, {});
      assert.strictEqual(running, undefined);
      assert.ok(!mock.state.requests.some((r) => r.url.startsWith("/props")));
      assert.strictEqual(models.length, 1);
      assert.strictEqual(models[0].reasoning, false);
    } finally {
      await mock.close();
    }
  });

  await test("T4g: context_window reported on /v1/models is used for ALL models", async () => {
    const mock = await startMock();
    try {
      // Recent llama-swap reports context_window / meta.n_ctx without needing /props.
      mock.state.modelsPayload.data = [
        swapEntry("lfm3", { context_window: 256000, context_length: 256000, meta: { llamaswap: { type: "model" }, n_ctx: 256000 } }),
        swapEntry("minicpm5", { context_length: 400000 }),
        swapEntry("polystrata", { meta: { llamaswap: { type: "model" }, n_ctx: 320000 } }),
        swapEntry("bare"),
      ];
      const { models } = await discoverCatalog(mock.base, undefined, {});
      const byId = Object.fromEntries(models.map((m) => [m.id, m]));
      assert.strictEqual(byId.lfm3.contextWindow, 256000);
      assert.strictEqual(byId.minicpm5.contextWindow, 400000);
      assert.strictEqual(byId.polystrata.contextWindow, 320000);
      assert.strictEqual(byId.bare.contextWindow, 16384, "no signals -> default");
      // No model was ready -> no /props requests at all.
      assert.ok(!mock.state.requests.some((r) => r.url.startsWith("/props")));
    } finally {
      await mock.close();
    }
  });

  await test("T4h: props n_ctx still wins over the reported context_window", async () => {
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [swapEntry("m", { context_window: 8192 })];
      mock.state.runningPayload = { running: [{ model: "m", state: "ready" }] };
      mock.state.propsByModel.m = { default_generation_settings: { n_ctx: 32768 } };
      const { models } = await discoverCatalog(mock.base, undefined, {});
      assert.strictEqual(models[0].contextWindow, 32768);
    } finally {
      await mock.close();
    }
  });

  await test("T4i: architecture block reports modality (polystrata-style)", async () => {
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [
        swapEntry("text-only", { architecture: { input_modalities: ["text"], modality: "text->text" } }),
        swapEntry("some-vl", { architecture: { input_modalities: ["text", "image"] } }),
        swapEntry("vl", { architecture: { modality: "image->text" } }),
        swapEntry("qwen-vl"), // no architecture: id heuristic applies
      ];
      const { models } = await discoverCatalog(mock.base, undefined, {});
      const byId = Object.fromEntries(models.map((m) => [m.id, m]));
      assert.deepStrictEqual(byId["text-only"].input, ["text"]);
      assert.deepStrictEqual(byId["some-vl"].input, ["text", "image"]);
      assert.deepStrictEqual(byId.vl.input, ["text", "image"]);
      assert.deepStrictEqual(byId["qwen-vl"].input, ["text", "image"], "id heuristic when server reports nothing");
    } finally {
      await mock.close();
    }
  });

  await test("T4f: parsePropsFacts is defensive about shapes", () => {
    assert.deepStrictEqual(parsePropsFacts(undefined), {});
    assert.deepStrictEqual(parsePropsFacts({ n_ctx: "big" }), {});
    assert.deepStrictEqual(parsePropsFacts({ default_generation_settings: { n_ctx: 32768 } }), {
      contextWindow: 32768,
    });
    assert.deepStrictEqual(parsePropsFacts({ n_ctx: 8192 }), { contextWindow: 8192 });
  });

  await test("T4n: llama-swap `metadata` block (meta.llamaswap) configures reasoning pre-load", async () => {
    const mock = await startMock();
    try {
      // What the user writes in config.yaml under `metadata:` — surfaced by
      // llama-swap under meta.llamaswap. Model is unloaded: no props.
      mock.state.modelsPayload.data = [
        swapEntry("polystrata", {
          meta: {
            llamaswap: {
              type: "model",
              reasoning: {
                enabled: true,
                mechanism: "chat-template-effort",
                efforts: ["low", "high", "xhigh", "off"],
              },
            },
          },
        }),
      ];
      const { models, capabilities } = await discoverCatalog(mock.base, undefined, {});
      const m = models[0];
      assert.strictEqual(capabilities.get("polystrata").source, "metadata");
      assert.strictEqual(m.reasoning, true);
      assert.deepStrictEqual(m.thinkingLevelMap, {
        off: "off",
        minimal: null,
        low: "low",
        medium: null,
        high: "high",
        xhigh: "xhigh",
        max: null,
      });
      assert.deepStrictEqual(m.compat, {
        thinkingFormat: "chat-template",
        chatTemplateKwargs: { reasoning_effort: { $var: "thinking.effort" } },
      });
    } finally {
      await mock.close();
    }
  });

  await test("T4o: live props detection OVERWRITES hardcoded config metadata once loaded", async () => {
    const mock = await startMock();
    try {
      // Stale/wrong hardcoded metadata: says plain toggle.
      const entry = swapEntry("m", {
        meta: { llamaswap: { type: "model", enable_thinking: true } },
      });
      mock.state.modelsPayload.data = [entry];
      let { capabilities } = await discoverCatalog(mock.base, undefined, {});
      assert.strictEqual(capabilities.get("m").mechanism, "chat-template", "metadata baseline");
      assert.strictEqual(capabilities.get("m").source, "metadata");

      // Model gets loaded; the template actually enumerates efforts.
      mock.state.runningPayload = { running: [{ model: "m", state: "ready" }] };
      mock.state.propsByModel.m = PROPS_EFFORT_TEMPLATE;
      ({ capabilities } = await discoverCatalog(mock.base, undefined, {}));
      const cap = capabilities.get("m");
      assert.strictEqual(cap.source, "props", "props detection wins over hardcoded metadata");
      assert.strictEqual(cap.mechanism, "chat-template-effort");
      assert.deepStrictEqual(cap.efforts, ["xhigh", "high", "low", "off"]);
    } finally {
      await mock.close();
    }
  });

  await test("T4p: top-level and capabilities.* metadata fields are also recognized", () => {
    assert.strictEqual(
      parseReasoningMetadata({ id: "m", capabilities: { supported_reasoning_efforts: ["low", "high"] } }).enabled,
      true,
    );
    assert.strictEqual(
      parseReasoningMetadata({ id: "m", meta: { llamaswap: { type: "model", supports_reasoning: true } } }).enabled,
      true,
    );
  });

  await test("T4q: upstream /v1/models limit.output becomes maxTokens (strata-style)", async () => {
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [swapEntry("strata")];
      mock.state.runningPayload = { running: [{ model: "strata", state: "ready" }] };
      mock.state.propsByModel.strata = PROPS_EFFORT_TEMPLATE;
      mock.state.upstreamModels.strata = {
        id: "qwen4-35b-a3b",
        max_model_len: 262144,
        context_length: 262144,
        limit: { context: 262144, output: 262136 },
      };
      const { models } = await discoverCatalog(mock.base, undefined, {});
      assert.strictEqual(models[0].contextWindow, 320000, "props n_ctx still the context window");
      assert.strictEqual(models[0].maxTokens, 262136, "upstream limit.output wins over default");
    } finally {
      await mock.close();
    }
  });

  await test("T4r: upstream limits absent -> default maxTokens; never blocks catalog", async () => {
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [swapEntry("m")];
      mock.state.runningPayload = { running: [{ model: "m", state: "ready" }] };
      mock.state.propsByModel.m = PROPS_THINKING; // upstream /v1/models 404s (no entry)
      const { models } = await discoverCatalog(mock.base, undefined, {});
      assert.strictEqual(models.length, 1);
      assert.strictEqual(models[0].maxTokens, Math.min(8192, 85504));
    } finally {
      await mock.close();
    }
  });

  // --- T5: unknown stays unknown -------------------------------------------------
  await test("T5: model with no signals is unknown; no reasoning offered", async () => {
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [swapEntry("plain")];
      const { capabilities, models } = await discoverCatalog(mock.base, undefined, {});
      const cap = capabilities.get("plain");
      assert.strictEqual(cap.known, false);
      assert.strictEqual(cap.enabled, false);
      assert.strictEqual(cap.source, "none");
      assert.strictEqual(models[0].reasoning, false);
      assert.ok(!models[0].compat);
      assert.ok(!models[0].thinkingLevelMap);
    } finally {
      await mock.close();
    }
  });

  await test("T5b: explicit `reasoning: false` metadata is known-and-disabled", async () => {
    const cap = await resolveCapability("http://h/v1", { id: "m", reasoning: false }, undefined, {
      probe: false,
    });
    assert.strictEqual(cap.enabled, false);
    assert.strictEqual(cap.known, true);
    assert.strictEqual(cap.source, "metadata");
  });

  // --- T6: active probing ----------------------------------------------------------
  await test("T6a: probe observing reasoning_content confirms reasoning", async () => {
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [swapEntry("m")];
      mock.state.completions.push({
        status: 200,
        body: { choices: [{ message: { role: "assistant", content: null, reasoning_content: "hmm..." } }] },
      });
      const { capabilities } = await discoverCatalog(mock.base, undefined, { probe: true });
      const cap = capabilities.get("m");
      assert.strictEqual(cap.known, true);
      assert.strictEqual(cap.enabled, true);
      assert.strictEqual(cap.source, "probe");
      assert.strictEqual(cap.mechanism, "chat-template", "llama.cpp convention: enable_thinking");
      const req = mock.state.requests.find((r) => r.url === "/v1/chat/completions");
      assert.strictEqual(req.body.max_tokens, 1, "probe is a 1-token request");
      assert.strictEqual(req.body.reasoning_effort, undefined, "no extra params sent");
    } finally {
      await mock.close();
    }
  });

  await test("T6b: probe 200 without reasoning content proves nothing", async () => {
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [swapEntry("m")];
      mock.state.completions.push({
        status: 200,
        body: { choices: [{ message: { role: "assistant", content: "pong" } }] },
      });
      const { capabilities } = await discoverCatalog(mock.base, undefined, { probe: true });
      const cap = capabilities.get("m");
      assert.strictEqual(cap.known, false);
      assert.match(cap.detail, /inconclusive/);
    } finally {
      await mock.close();
    }
  });

  await test("T6c: probe 500 is non-fatal; model stays registered, capability unknown", async () => {
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [swapEntry("m")];
      mock.state.completions.push({ status: 500, body: { error: { message: "boom" } } });
      const { capabilities, models } = await discoverCatalog(mock.base, undefined, { probe: true });
      assert.strictEqual(models.length, 1);
      assert.strictEqual(capabilities.get("m").known, false);
      assert.match(capabilities.get("m").detail, /probe inconclusive/);
    } finally {
      await mock.close();
    }
  });

  await test("T6d: probing is OFF by default (no inference requests)", async () => {
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [swapEntry("m")];
      await discoverCatalog(mock.base, undefined, {});
      assert.ok(!mock.state.requests.some((r) => r.url === "/v1/chat/completions"));
    } finally {
      await mock.close();
    }
  });

  // --- T7: manual overrides ------------------------------------------------------------
  await test("T7a: override disables a props-enabled model", async () => {
    clearOverrides();
    MODEL_OVERRIDES.m = { reasoning: false };
    try {
      const cap = await resolveCapability(
        "http://h/v1",
        { id: "m" },
        { contextWindow: 4096, templateThinking: true },
        { probe: false },
      );
      assert.strictEqual(cap.enabled, false);
      assert.strictEqual(cap.known, true);
      assert.strictEqual(cap.source, "override");
    } finally {
      clearOverrides();
    }
  });

  await test("T7b: override enables reasoning on a model with no signals", async () => {
    clearOverrides();
    MODEL_OVERRIDES.m = { reasoning: true };
    try {
      const cap = await resolveCapability("http://h/v1", { id: "m" }, undefined, { probe: false });
      assert.strictEqual(cap.enabled, true);
      assert.strictEqual(cap.known, true);
      assert.ok(toModel({ id: "m" }, "http://h/v1", cap).reasoning);
    } finally {
      clearOverrides();
    }
  });

  await test("T7c: chat-template override kwargs are translated (enable_thinking defaulted)", async () => {
    clearOverrides();
    MODEL_OVERRIDES.m = {
      reasoning: { enabled: true, mechanism: "chat-template", kwargs: { custom: "x" } },
    };
    try {
      const cap = await resolveCapability("http://h/v1", { id: "m" }, undefined, { probe: false });
      const compat = buildCompat(cap, MODEL_OVERRIDES.m);
      assert.strictEqual(compat.thinkingFormat, "chat-template");
      assert.deepStrictEqual(compat.chatTemplateKwargs, {
        custom: "x",
        enable_thinking: { $var: "thinking.enabled" },
      });
    } finally {
      clearOverrides();
    }
  });

  // --- T8: capability cache ------------------------------------------------------------
  await test("T8a: probe results are cached per (server, model, entry+props)", async () => {
    resetCapabilityCache();
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [swapEntry("m")];
      mock.state.completions.push({
        status: 200,
        body: { choices: [{ message: { role: "assistant", content: "ok" } }] },
      });
      await discoverCatalog(mock.base, undefined, { probe: true });
      const first = mock.state.requests.filter((r) => r.url === "/v1/chat/completions").length;
      assert.strictEqual(first, 1);
      await discoverCatalog(mock.base, undefined, { probe: true });
      const second = mock.state.requests.filter((r) => r.url === "/v1/chat/completions").length;
      assert.strictEqual(second, 1, "unchanged entry must not re-probe");
    } finally {
      resetCapabilityCache();
      await mock.close();
    }
  });

  await test("T8b: props change invalidates the cache entry (re-probe)", async () => {
    resetCapabilityCache();
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [swapEntry("m")];
      mock.state.runningPayload = { running: [{ model: "m", state: "ready" }] };
      mock.state.propsByModel.m = { default_generation_settings: { n_ctx: 4096 }, chat_template: "{{ }}" };
      for (let i = 0; i < 2; i++) {
        mock.state.completions.push({
          status: 200,
          body: { choices: [{ message: { role: "assistant", content: "ok" } }] },
        });
      }
      await discoverCatalog(mock.base, undefined, { probe: true });
      // Reload with a different context window -> new props hash.
      mock.state.propsByModel.m = { default_generation_settings: { n_ctx: 8192 }, chat_template: "{{ }}" };
      await discoverCatalog(mock.base, undefined, { probe: true });
      const count = mock.state.requests.filter((r) => r.url === "/v1/chat/completions").length;
      assert.strictEqual(count, 2, "changed props force a re-probe");
    } finally {
      resetCapabilityCache();
      await mock.close();
    }
  });

  await test("T8c: models removed from the catalog are pruned from the cache", async () => {
    resetCapabilityCache();
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [swapEntry("gone")];
      mock.state.completions.push({
        status: 200,
        body: { choices: [{ message: { role: "assistant", content: "ok" } }] },
      });
      await discoverCatalog(mock.base, undefined, { probe: true });
      assert.ok(Object.keys(capabilityCacheSnapshot()).length >= 1);
      mock.state.modelsPayload.data = [];
      await discoverCatalog(mock.base, undefined, { probe: true });
      assert.ok(!Object.keys(capabilityCacheSnapshot()).some((k) => k.includes("gone")));
    } finally {
      resetCapabilityCache();
      await mock.close();
    }
  });

  await test("T8d: cache entries contain no secrets", async () => {
    resetCapabilityCache();
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [swapEntry("m")];
      mock.state.completions.push({
        status: 200,
        body: { choices: [{ message: { role: "assistant", content: "ok" } }] },
      });
      await discoverCatalog(mock.base, "sk-secret-should-not-appear", { probe: true });
      const serialized = JSON.stringify(capabilityCacheSnapshot());
      assert.ok(!serialized.includes("sk-secret-should-not-appear"), "apiKey must never enter the cache");
    } finally {
      resetCapabilityCache();
      await mock.close();
    }
  });

  // --- T9: outgoing request for the chat-template mechanism --------------------------
  await test("T9a: thinking level selected -> enable_thinking: true on the wire", async () => {
    const mock = await startMock();
    try {
      clearOverrides();
      MODEL_OVERRIDES["qwen3"] = { reasoning: { enabled: true, mechanism: "chat-template" } };
      const cap = await resolveCapability(mock.base, { id: "qwen3" }, undefined, { probe: false });
      const model = toModel({ id: "qwen3" }, mock.base, cap);
      mock.state.completions.push({ stream: true });
      const { openAICompletionsApi } = jiti(path.join(PIAI_DIST, "compat.js"));
      await openAICompletionsApi()
        .stream(model, { messages: [{ role: "user", content: "hello" }] }, { apiKey: "k", reasoningEffort: "high" })
        .result();
      const req = mock.state.requests.find((r) => r.url === "/v1/chat/completions");
      assert.deepStrictEqual(req.body.chat_template_kwargs, { enable_thinking: true });
      assert.strictEqual(req.body.reasoning_effort, undefined);
    } finally {
      clearOverrides();
      await mock.close();
    }
  });

  await test("T9b: thinking off -> enable_thinking: false on the wire", async () => {
    const mock = await startMock();
    try {
      clearOverrides();
      MODEL_OVERRIDES["qwen3"] = { reasoning: { enabled: true, mechanism: "chat-template" } };
      const cap = await resolveCapability(mock.base, { id: "qwen3" }, undefined, { probe: false });
      const model = toModel({ id: "qwen3" }, mock.base, cap);
      mock.state.completions.push({ stream: true });
      const { openAICompletionsApi } = jiti(path.join(PIAI_DIST, "compat.js"));
      await openAICompletionsApi()
        .stream(model, { messages: [{ role: "user", content: "hello" }] }, { apiKey: "k" })
        .result();
      const req = mock.state.requests.find((r) => r.url === "/v1/chat/completions");
      assert.deepStrictEqual(req.body.chat_template_kwargs, { enable_thinking: false });
    } finally {
      clearOverrides();
      await mock.close();
    }
  });

  // --- T10: provider behavior -------------------------------------------------------------
  await test("T10a: URL normalization (trailing slash, /v1, placeholder, non-http)", () => {
    assert.strictEqual(normalizeUrl("http://host:8081/"), "http://host:8081/v1");
    assert.strictEqual(normalizeUrl("http://host:8081/v1"), "http://host:8081/v1");
    assert.strictEqual(normalizeUrl("http://host:8081/v1/"), "http://host:8081/v1");
    assert.strictEqual(normalizeUrl("https://host:1234"), "https://host:1234/v1");
    assert.strictEqual(normalizeUrl("http://YOUR-LLAMA-SWAP-HOST:8080"), undefined);
    assert.strictEqual(normalizeUrl("not a url"), undefined);
    assert.strictEqual(normalizeUrl(""), undefined);
  });

  await test("T10b: vision heuristic applies to unloaded models only", async () => {
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [swapEntry("qwen-vl"), swapEntry("plain")];
      const { models } = await discoverCatalog(mock.base, undefined, {});
      assert.ok(models[0].input.includes("image"), "id heuristic when props unavailable");
      assert.deepStrictEqual(models[1].input, ["text"]);
      assert.strictEqual(models[0].cost.input, 0, "local inference: zero cost");
    } finally {
      await mock.close();
    }
  });

  await test("T10c: /login llamaswap validates the endpoint and returns the credential", async () => {
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [swapEntry("m")];
      const registered = [];
      factory({
        registerProvider: (p) => registered.push(p),
        registerCommand: () => {},
        on: () => {},
      });
      const provider = registered.find((p) => p.id === "llamaswap");
      assert.ok(provider, "provider registered");
      let secretPromptSeen = false;
      const interaction = {
        signal: new AbortController().signal,
        async prompt(p) {
          if (p.type === "secret") {
            secretPromptSeen = true;
            return "sekret";
          }
          return mock.base;
        },
        notify: () => {},
      };
      const credential = await provider.auth.apiKey.login(interaction);
      assert.strictEqual(credential.type, "api_key");
      assert.strictEqual(credential.key, "sekret");
      assert.strictEqual(credential.env.LLAMASWAP_BASE_URL, mock.base);
      assert.ok(secretPromptSeen);

      // invalid URL must fail before anything is returned
      const badInteraction = {
        signal: interaction.signal,
        async prompt() {
          return "definitely not a url";
        },
        notify: () => {},
      };
      await assert.rejects(() => provider.auth.apiKey.login(badInteraction), /Not a valid llama-swap server URL/);

      // wrong API key must fail (401) before it can become a credential
      mock.state.authHeader = "Bearer right-key";
      const wrongKeyInteraction = {
        signal: interaction.signal,
        async prompt(p) {
          return p.type === "secret" ? "wrong" : mock.base;
        },
        notify: () => {},
      };
      await assert.rejects(() => provider.auth.apiKey.login(wrongKeyInteraction), /HTTP 401/);
      mock.state.authHeader = undefined;

      // broken endpoint must fail before it can become a credential
      mock.state.modelsStatus = 500;
      const brokenInteraction = {
        signal: interaction.signal,
        async prompt(p) {
          return p.type === "secret" ? "" : mock.base;
        },
        notify: () => {},
      };
      await assert.rejects(() => provider.auth.apiKey.login(brokenInteraction), /HTTP 500/);
    } finally {
      await mock.close();
    }
  });

  await test("T10d: check/resolve precedence (credential > env > none)", async () => {
    const auth = (() => {
      const registered = [];
      factory({
        registerProvider: (p) => registered.push(p),
        registerCommand: () => {},
        on: () => {},
      });
      return registered.find((p) => p.id === "llamaswap").auth.apiKey;
    })();

    const ctxFor = (env) => ({ env: async (name) => env[name] });
    const signal = new AbortController().signal;

    // stored credential wins
    const cred = { type: "api_key", key: "k", env: { LLAMASWAP_BASE_URL: "http://srv:8081" } };
    const check = await auth.check({ ctx: ctxFor({}), credential: cred, signal });
    assert.strictEqual(check.type, "api_key");
    assert.match(check.source, /auth\.json/);
    const res = await auth.resolve({ ctx: ctxFor({}), credential: cred, signal });
    assert.strictEqual(res.auth.baseUrl, "http://srv:8081/v1");
    assert.strictEqual(res.auth.apiKey, "k");

    // env var fallback
    const envRes = await auth.resolve({
      ctx: ctxFor({ LLAMASWAP_BASE_URL: "http://envhost:9000", LLAMASWAP_API_KEY: "envkey" }),
      signal,
    });
    assert.strictEqual(envRes.auth.baseUrl, "http://envhost:9000/v1");
    assert.strictEqual(envRes.auth.apiKey, "envkey");
    const envCheck = await auth.check({ ctx: ctxFor({ LLAMASWAP_BASE_URL: "http://envhost:9000" }), signal });
    assert.strictEqual(envCheck.type, "api_key");
    assert.match(envCheck.source, /LLAMASWAP_BASE_URL/);
    // nothing configured: the placeholder default does not count
    assert.strictEqual(await auth.resolve({ ctx: ctxFor({}), signal }), undefined);
  });

  await test("T10e: refresh lifecycle — offline, online update, failure keeps list", async () => {
    const mock = await startMock();
    try {
      mock.state.modelsPayload.data = [swapEntry("m")];
      mock.state.runningPayload = { running: [{ model: "m", state: "ready" }] };
      mock.state.propsByModel.m = { default_generation_settings: { n_ctx: 32768 }, chat_template: "{{ }}" };
      const registered = [];
      factory({
        registerProvider: (p) => registered.push(p),
        registerCommand: () => {},
        on: () => {},
      });
      const provider = registered.find((p) => p.id === "llamaswap");
      const credential = { type: "api_key", env: { LLAMASWAP_BASE_URL: mock.base } };
      const mkCtx = (over = {}) => ({
        credential,
        stored: undefined,
        // Mimic the real Models store: run the provider's synchronous update.
        publish: async (publication) => {
          publication?.update?.();
          return true;
        },
        allowNetwork: true,
        signal: new AbortController().signal,
        ...over,
      });

      // offline with nothing stored: no network, no models, no throw
      await provider.refreshModels(mkCtx({ allowNetwork: false }));
      assert.deepStrictEqual(provider.getModels(), []);

      // online: fetches the catalog (props-enriched context window)
      await provider.refreshModels(mkCtx());
      assert.strictEqual(provider.getModels().length, 1);
      assert.strictEqual(provider.getModels()[0].id, "m");
      assert.strictEqual(provider.getModels()[0].contextWindow, 32768);

      // failure: previous list is kept
      mock.state.modelsStatus = 500;
      try {
        await provider.refreshModels(mkCtx());
      } catch {
        /* wrapper may propagate; list must survive either way */
      }
      assert.strictEqual(provider.getModels().length, 1);
      assert.strictEqual(provider.getModels()[0].id, "m");
    } finally {
      await mock.close();
    }
  });

  await test("T10f: outgoing request carries the API key as a Bearer token", async () => {
    const mock = await startMock();
    try {
      mock.state.authHeader = "Bearer test-key";
      mock.state.modelsPayload.data = [swapEntry("m")];
      const credential = { type: "api_key", key: "test-key", env: { LLAMASWAP_BASE_URL: mock.base } };
      const registered = [];
      factory({
        registerProvider: (p) => registered.push(p),
        registerCommand: () => {},
        on: () => {},
      });
      const provider = registered.find((p) => p.id === "llamaswap");
      await provider.refreshModels({
        credential,
        stored: undefined,
        publish: async (pub) => {
          pub?.update?.();
          return true;
        },
        allowNetwork: true,
        signal: new AbortController().signal,
      });
      const req = mock.state.requests.find((r) => r.url === "/v1/models");
      assert.strictEqual(req.auth, "Bearer test-key");
    } finally {
      await mock.close();
    }
  });

  // --- summary ------------------------------------------------------------------------
  console.log(`\n${passed} passed, ${failures.length} failed`);
  if (failures.length > 0) {
    for (const f of failures) console.error(`  failed: ${f.name}: ${f.e.message}`);
    process.exitCode = 1;
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});