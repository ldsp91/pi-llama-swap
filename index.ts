/**
 * pi-llama-swap — llama-swap provider with /login, live model discovery, and
 * automatic reasoning-capability discovery.
 *
 * Registers a `llamaswap` provider that discovers its models live from the
 * llama-swap server's OpenAI-compatible /v1/models endpoint, so nothing has
 * to be hardcoded in ~/.pi/agent/models.json.
 * See https://github.com/mostlygeek/llama-swap
 *
 * Configuration (any one, in this priority order):
 *   1. /login llamaswap — interactive: asks for the server URL and an
 *      optional API key (llama-swap `apiKeys` / LLAMASWAP_API_KEYS),
 *      validates the connection, stores the credential (URL + key) in
 *      ~/.pi/agent/auth.json. Remove with /logout llamaswap.
 *   2. LLAMASWAP_BASE_URL (+ optional LLAMASWAP_API_KEY) environment vars.
 *   3. DEFAULT_BASE_URL below (edit it for a permanent hardcoded URL).
 *
 * Catalog behavior:
 *   - Fetched at pi startup (network allowed) and whenever /model is opened.
 *   - Context window priority: manual override > /props n_ctx (queried with
 *     autoload=false so nothing is ever loaded) > the fields llama-swap
 *     reports on /v1/models (capabilities.context, context_window,
 *     context_length, meta.n_ctx) > DEFAULT_CONTEXT_WINDOW fallback.
 *     Note: llama-swap only fills those /v1/models fields after a model has
 *     been loaded once (discovery caches the answer); set `capabilities:
 *     context: N` in the llama-swap config, or load each model once, for a
 *     value while unloaded.
 *   - Entries whose meta.llamaswap.type is present and not "model"
 *     (stable-diffusion, audio, whisper, ...) are filtered out.
 *   - The last successful catalog is persisted by pi, so `pi --list-models`
 *     and offline startup still show the last known models.
 *   - If the server is unreachable, the last known catalog is kept.
 *
 * IMPORTANT — on-demand loading: llama-swap hot-swaps models on inference
 * requests, and even read-only passthroughs like /props?model=X attempt to
 * load the target model. This extension therefore only ever queries /props
 * for models that GET /running already reports as "ready". Nothing this
 * extension does on startup/refresh loads or swaps a model.
 *
 * Reasoning capability discovery (per model, per server), highest first:
 *   1. Manual override  — MODEL_OVERRIDES below (always wins).
 *   2. /props detection — the live chat template of a LOADED model is the
 *      truth and overrides hardcoded config metadata (3), so config values
 *      only serve as the pre-load baseline.
 *   3. /v1/models metadata — declare it in the llama-swap config via the
 *      model's `metadata:` block (surfaced verbatim under meta.llamaswap)
 *      or top-level/capabilities fields. Recognized conventions:
 *        reasoning / supports_reasoning            (boolean)
 *        reasoning: {enabled, mechanism, efforts} (object form)
 *        supported_reasoning_efforts /
 *        reasoning_efforts                         (string[] of values)
 *        supported_parameters                      (contains "reasoning_effort")
 *        enable_thinking / chat_template_kwargs   (thinking-toggle hint)
 *      Missing metadata => "unknown" (never assumed supported).
 *   3. /props enrichment (loaded models only) — fetched via the
 *      /upstream/{model}/props passthrough route (works for both llama.cpp
 *      and openai-compatible upstreams; falls back to /props?model= on
 *      older llama-swap versions). Exposes:
 *        default_generation_settings.n_ctx  -> context window
 *        modalities.vision                 -> image input
 *        chat template enumerating         -> chat-template-effort mechanism
 *          reasoning_effort values           (kwargs $var thinking.effort)
 *        chat template with               -> chat-template toggle mechanism
 *          "enable_thinking"                 (kwargs $var thinking.enabled)
 *        chat_template_caps.supports_preserve_reasoning -> toggle hint
 *   4. Active probing — OPTIONAL and OFF by default (PROBE_ON_REFRESH).
 *      `/llamaswap --probe` runs it on demand: ONE minimal request per
 *      model (max_tokens: 1, "ping"). WARNING: this loads/swap-triggers the
 *      model on llama-swap (it may take a while and evicts other models).
 *      A reply carrying reasoning_content proves the model reasons with
 *      default settings; a 200 without it proves nothing.
 *
 * Discovered capabilities are mapped into Pi's native metadata:
 *   reasoning, thinkingLevelMap, and OpenAI-completions compat
 *   (thinkingFormat "chat-template" with enable_thinking chat_template_kwargs).
 *
 * Commands:
 *   /llamaswap          — check the connection, re-fetch the catalog, print
 *                         each model's load state and how its reasoning
 *                         capability was determined.
 *   /llamaswap --probe  — additionally probe models whose reasoning
 *                         capability is unknown (loads each model!).
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import {
	type ApiKeyAuth,
	type Model,
	type OpenAICompletionsCompat,
	type ThinkingLevelMap,
	createProvider,
	openAICompletionsApi,
} from "@earendil-works/pi-ai/compat";

// ===========================================================================
// Configuration
// ===========================================================================

const PROVIDER_ID = "llamaswap";

/** Permanent fallback URL, used when no credential or env var is set.
 *  Edit to your llama-swap server, e.g. http://192.168.0.93:8081 (a
 *  trailing /v1 is added automatically). Leave as-is to require
 *  /login llamaswap or LLAMASWAP_BASE_URL. */
const DEFAULT_BASE_URL = "http://YOUR-LLAMA-SWAP-HOST:8080";

/** Sentinel key for servers that need no authentication. */
const NO_AUTH_KEY = "llamaswap";

/** Fallback context window for models that are not loaded (no /props data).
 *  Once llama-swap has the model loaded, the real n_ctx from /props wins. */
const DEFAULT_CONTEXT_WINDOW = 16384;

/** llama-swap does not report max output tokens. */
const DEFAULT_MAX_OUTPUT_TOKENS = 8192;

const TIMEOUT_MS = 15_000;
const RUNNING_TIMEOUT_MS = 8_000;
const PROPS_TIMEOUT_MS = 10_000;
/** Probing loads models through llama-swap's swap logic; be patient. */
const PROBE_TIMEOUT_MS = 120_000;

/** When true, catalog refreshes automatically probe models whose reasoning
 *  capability is unknown. Each probe loads the model (evicting whatever is
 *  loaded) and consumes a token of inference — default stays false; use
 *  `/llamaswap --probe` explicitly. */
const PROBE_ON_REFRESH = false;

/** Manual capability overrides, keyed by the exact model id that
 *  /v1/models (i.e. your llama-swap config key) reports.
 *
 *  `reasoning` accepts a boolean (true = enabled, values unknown) or an
 *  object:
 *    {
 *      enabled: true,
 *      mechanism: "reasoning_effort" | "qwen" | "qwen-chat-template" |
 *                 "chat-template" | "chat-template-effort",
 *      efforts: ["low", "medium", "high"],     // provider-specific values
 *      levelMap: { off: "none", low: "low" },  // explicit pi-level -> value
 *      kwargs: { enable_thinking: "$thinking.enabled" }, // chat-template kwargs
 *    }
 *
 *  Examples (adapt ids to your llama-swap config):
 *
 *   "qwen3": {
 *     reasoning: { enabled: true, mechanism: "chat-template" },
 *   },
 *   "deepseek-r1": {
 *     reasoning: { enabled: true, mechanism: "reasoning_effort",
 *                 efforts: ["low", "medium", "high"] },
 *   },
 */
export const MODEL_OVERRIDES: Record<string, ModelOverride> = {};

// ===========================================================================
// Types
// ===========================================================================

type ThinkingLevelName = "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max";
const PI_LEVELS: readonly ThinkingLevelName[] = [
	"off",
	"minimal",
	"low",
	"medium",
	"high",
	"xhigh",
	"max",
];
const SELECTABLE_LEVELS: readonly ThinkingLevelName[] = PI_LEVELS.filter((l) => l !== "off");

type ThinkingMechanism =
	| "reasoning_effort"
	| "qwen"
	| "qwen-chat-template"
	| "chat-template"
	/** chat-template kwargs carrying $var thinking.effort (template enumerates
	 *  the accepted reasoning_effort values — Qwen4-style templates). */
	| "chat-template-effort";

/** A friendly kwarg value: literals pass through, "$thinking.enabled" etc.
 *  become the native $var objects Pi's chat-template implementation uses. */
type FriendlyKwargValue =
	| string
	| number
	| boolean
	| null
	| { $var: "thinking.enabled" | "thinking.effort" | "thinking.budget"; omitWhenOff?: boolean };

interface ReasoningOverride {
	enabled: boolean;
	/** How thinking is controlled on the wire. Default: "reasoning_effort". */
	mechanism?: ThinkingMechanism;
	/** Provider-specific effort values this model accepts (for effort mechanisms). */
	efforts?: string[];
	/** Explicit pi-level -> provider-value map; null = level not offered. */
	levelMap?: Partial<Record<ThinkingLevelName, string | null>>;
	/** chat_template_kwargs for the "chat-template" mechanism. */
	kwargs?: Record<string, FriendlyKwargValue>;
}

interface ModelOverride {
	name?: string;
	/** boolean kept for brevity; object for full control. */
	reasoning?: boolean | ReasoningOverride;
	input?: ("text" | "image")[];
	contextWindow?: number;
	maxTokens?: number;
	thinkingLevelMap?: ThinkingLevelMap;
	compat?: OpenAICompletionsCompat;
	samplingParams?: Record<string, unknown>;
}

/** A /v1/models entry as produced by llama-swap: id, owned_by,
 *  meta.llamaswap.{type}, status.value. Recent versions also report
 *  context_window / context_length / meta.n_ctx and architecture. */
interface SwapModelEntry {
	id?: string;
	object?: string;
	created?: number;
	owned_by?: string;
	context_window?: unknown;
	context_length?: unknown;
	architecture?: unknown;
	capabilities?: unknown;
	meta?: {
		llamaswap?: { type?: string; upstream?: string };
		n_ctx?: unknown;
		[field: string]: unknown;
	};
	status?: { value?: string };
	[field: string]: unknown;
}

/** Facts extracted from an upstream /props document (loaded models only). */
interface PropsFacts {
	/** default_generation_settings.n_ctx (or equivalents). */
	contextWindow?: number;
	/** modalities.vision === true. */
	vision?: boolean;
	/** chat_template mentions enable_thinking (thinking-toggle hint). */
	templateThinking?: boolean;
	/** reasoning_effort values enumerated by the chat template. */
	templateEfforts?: string[];
	/** chat_template_caps.supports_preserve_reasoning === true. */
	preserveReasoning?: boolean;
	/** model_alias as reported by the upstream server (diagnostics). */
	alias?: string;
	/** limit.output / max_output_tokens from the upstream's /v1/models. */
	maxOutputTokens?: number;
}

/** How a model's reasoning capability was determined. */
interface ReasoningCapability {
	/** true only when support is confirmed by override, metadata, props, or probe. */
	enabled: boolean;
	/** false = unknown (no reliable information; never assume supported). */
	known: boolean;
	/** How thinking is controlled on the wire (when known). */
	mechanism?: ThinkingMechanism;
	/** Provider-specific effort values (when known). */
	efforts?: string[];
	valuesKnown: boolean;
	/** The server's chat-completions API accepts the reasoning_effort parameter. */
	parameterSupported: boolean;
	/** /props-derived facts retained with the capability (context window etc.). */
	props?: PropsFacts;
	/** How this was determined — surfaced in /llamaswap diagnostics. */
	source: "override" | "metadata" | "props" | "probe" | "none";
	detail: string;
	/** Probe result retained in the capability cache (no secrets). */
	probed?: ProbeResult;
}

interface ProbeResult {
	outcome: "observed_reasoning" | "no_reasoning_content" | "error" | "rejected";
	/** The 1-token reply carried reasoning content. */
	modelReasons?: boolean;
	detail: string;
}

// ===========================================================================
// Validation helpers (defensive: every value is type-checked before use)
// ===========================================================================

function isRecord(v: unknown): v is Record<string, unknown> {
	return typeof v === "object" && v !== null && !Array.isArray(v);
}

function asBool(v: unknown): boolean | undefined {
	return typeof v === "boolean" ? v : undefined;
}

/** Accept only finite positive numbers. */
function asPositiveNumber(v: unknown): number | undefined {
	return typeof v === "number" && Number.isFinite(v) && v > 0 ? Math.floor(v) : undefined;
}

/** Context window as reported by llama-swap on /v1/models — available
 *  without loading, but only after the model has been loaded once (or set
 *  by hand as `capabilities.context` in the llama-swap config). Priority:
 *  hand-configured capabilities.context > generated context_window /
 *  context_length > meta.n_ctx. Always below the live /props value. */
export function entryContextWindow(entry: SwapModelEntry): number | undefined {
	const caps = isRecord(entry.capabilities) ? entry.capabilities : undefined;
	return (
		asPositiveNumber(caps ? caps.context : undefined) ??
		asPositiveNumber(entry.context_window) ??
		asPositiveNumber(entry.context_length) ??
		asPositiveNumber(isRecord(entry.meta) ? entry.meta.n_ctx : undefined)
	);
}

/** Vision modality as reported in the entry's `architecture` block
 *  (input_modalities / modality string like "image->text"). Returns
 *  undefined when nothing is reported. */
export function entryVision(entry: SwapModelEntry): boolean | undefined {
	// Hand-configured capabilities.in wins over the discovered architecture.
	if (isRecord(entry.capabilities)) {
		const inMods = entry.capabilities.in;
		if (Array.isArray(inMods)) {
			return inMods.some((m) => typeof m === "string" && /image|vision/i.test(m));
		}
	}
	if (!isRecord(entry.architecture)) return undefined;
	const inputs = entry.architecture.input_modalities;
	if (Array.isArray(inputs)) {
		return inputs.some((m) => typeof m === "string" && /image|vision/i.test(m));
	}
	const modality = entry.architecture.modality;
	if (typeof modality === "string" && modality.includes("->")) {
		return /image|vision/i.test(modality.split("->")[0]);
	}
	return undefined;
}

/** Accept only non-empty arrays of non-empty strings; dedupe, trim. */
function asStringArray(v: unknown): string[] | undefined {
	if (!Array.isArray(v)) return undefined;
	const out: string[] = [];
	for (const item of v) {
		if (typeof item === "string" && item.trim() && !out.includes(item.trim())) {
			out.push(item.trim());
		}
	}
	return out.length > 0 ? out : undefined;
}

function asMechanism(v: unknown): ThinkingMechanism | undefined {
	return (
		v === "reasoning_effort" ||
		v === "qwen" ||
		v === "qwen-chat-template" ||
		v === "chat-template" ||
		v === "chat-template-effort"
			? v
			: undefined
	);
}

/** djb2 — good enough for cache invalidation, not security. */
function hashString(s: string): string {
	let h = 5381;
	for (let i = 0; i < s.length; i++) h = ((h << 5) + h + s.charCodeAt(i)) >>> 0;
	return h.toString(16);
}

// ===========================================================================
// URL handling
// ===========================================================================

/** Normalize a server URL: trim, require http(s), drop query/hash, ensure /v1.
 *  Returns undefined for empty/placeholder values. */
export function normalizeUrl(raw?: string): string | undefined {
	if (!raw) return undefined;
	const trimmed = raw.trim();
	if (!trimmed || trimmed.includes("YOUR-LLAMA-SWAP-HOST")) return undefined;
	let url: URL;
	try {
		url = new URL(trimmed);
	} catch {
		return undefined;
	}
	if (url.protocol !== "http:" && url.protocol !== "https:") return undefined;
	url.hash = "";
	url.search = "";
	let path = url.pathname.replace(/\/+$/u, "");
	if (path !== "/v1" && !path.endsWith("/v1")) path += "/v1";
	url.pathname = path;
	return url.toString().replace(/\/$/u, "");
}

function serverRoot(baseUrl: string): string {
	return baseUrl.replace(/\/v1$/u, "") || baseUrl;
}

function authHeader(apiKey?: string): Record<string, string> {
	return apiKey && apiKey !== NO_AUTH_KEY ? { Authorization: `Bearer ${apiKey}` } : {};
}

function withTimeout(signal: AbortSignal | undefined, ms: number): AbortSignal {
	return signal ? AbortSignal.any([signal, AbortSignal.timeout(ms)]) : AbortSignal.timeout(ms);
}

function errMsg(e: unknown): string {
	const message = e instanceof Error ? e.message : String(e);
	// Never leak credentials into diagnostics.
	return message.replace(/Bearer [A-Za-z0-9._\-]+/gu, "Bearer <redacted>");
}

// ===========================================================================
// /v1/models and /running
// ===========================================================================

export async function fetchModelEntries(
	baseUrl: string,
	apiKey?: string,
	signal?: AbortSignal,
): Promise<SwapModelEntry[]> {
	const response = await fetch(`${baseUrl}/models`, {
		signal: withTimeout(signal, TIMEOUT_MS),
		headers: authHeader(apiKey),
	});
	if (!response.ok) {
		const hint = response.status === 401 ? " (check the API key)" : "";
		throw new Error(`HTTP ${response.status}${hint} from ${baseUrl}/models`);
	}
	const payload = (await response.json()) as { data?: SwapModelEntry[] };
	if (!Array.isArray(payload.data)) throw new Error("unexpected /v1/models response shape");
	return payload.data;
}

/** Keep only chat-capable models: llama-swap tags non-LLM entries (sd,
 *  audio, whisper, ...) via meta.llamaswap.type. Unknown types pass. */
export function isChatModel(entry: SwapModelEntry): boolean {
	const type = entry.meta?.llamaswap?.type;
	return typeof type !== "string" || type === "model" || type === "";
}

/** Map of model id -> running state ("loading" | "ready" | ...) from /running.
 *  Returns undefined when the endpoint is unavailable (older llama-swap or
 *  auth restriction) — enrichment then simply does not run. */
export async function fetchRunningStates(
	baseUrl: string,
	apiKey?: string,
	signal?: AbortSignal,
): Promise<Map<string, string> | undefined> {
	try {
		const response = await fetch(`${serverRoot(baseUrl)}/running`, {
			signal: withTimeout(signal, RUNNING_TIMEOUT_MS),
			headers: authHeader(apiKey),
		});
		if (!response.ok) return undefined;
		const payload = (await response.json()) as { running?: { model?: string; state?: string }[] };
		if (!Array.isArray(payload.running)) return undefined;
		const states = new Map<string, string>();
		for (const item of payload.running) {
			if (typeof item?.model === "string" && typeof item.state === "string") {
				states.set(item.model, item.state);
			}
		}
		return states;
	} catch {
		return undefined;
	}
}

// ===========================================================================
// /props enrichment (ONLY for models /running reports as ready)
// ===========================================================================

/** Upstream /props document — only the fields this extension uses. */
interface PropsDocument {
	default_generation_settings?: { n_ctx?: unknown; params?: unknown };
	generation_settings?: { n_ctx?: unknown };
	n_ctx?: unknown;
	model_alias?: unknown;
	modalities?: { vision?: unknown };
	chat_template?: unknown;
	chat_template_caps?: { supports_preserve_reasoning?: unknown };
	[field: string]: unknown;
}

/** Query /props for one model. The caller MUST only invoke this for models
 *  that /running reports as ready — on an unloaded model llama-swap tries
 *  to load it (autoload), which this extension never wants implicitly.
 *  Tries the native /props?model=X&autoload=false first — llama-swap answers
 *  with 409 instead of loading an unloaded model, so this can never swap
 *  anything in — then the /upstream/{model}/props passthrough (needed for
 *  openai-compatible upstreams; the ready-model gate in discoverCatalog
 *  keeps that one load-free too).
 *  `autoload=false` is honored by /props only (values other than true/1). */
export async function fetchProps(
	baseUrl: string,
	modelId: string,
	apiKey?: string,
	signal?: AbortSignal,
): Promise<PropsDocument | undefined> {
	const root = serverRoot(baseUrl);
	const enc = encodeURIComponent(modelId);
	const attempts = [
		`${root}/props?model=${enc}&autoload=false`,
		`${root}/upstream/${enc}/props`,
	];
	for (const url of attempts) {
		try {
			const response = await fetch(url, {
				signal: withTimeout(signal, PROPS_TIMEOUT_MS),
				headers: authHeader(apiKey),
			});
			if (!response.ok) continue;
			const doc = (await response.json()) as PropsDocument;
			if (isRecord(doc) && (doc.chat_template !== undefined || doc.n_ctx !== undefined ||
				doc.modalities !== undefined || doc.default_generation_settings !== undefined)) {
				return doc;
			}
		} catch {
			/* try the next route */
		}
	}
	return undefined;
}

/** Read the upstream engine's /v1/models listing for a loaded model through
 *  the passthrough route: engines like Strata report the real usable limits
 *  (limit.output / limit.context / max_model_len) there, which the
 *  llama-swap listing does not carry. Best-effort; ready models only. */
export async function fetchUpstreamModelInfo(
	baseUrl: string,
	modelId: string,
	apiKey?: string,
	signal?: AbortSignal,
): Promise<Record<string, unknown> | undefined> {
	const url = `${serverRoot(baseUrl)}/upstream/${encodeURIComponent(modelId)}/v1/models`;
	try {
		const response = await fetch(url, {
			signal: withTimeout(signal, RUNNING_TIMEOUT_MS),
			headers: authHeader(apiKey),
		});
		if (!response.ok) return undefined;
		const payload = (await response.json()) as { data?: unknown[] };
		const first = Array.isArray(payload.data) ? payload.data[0] : undefined;
		return isRecord(first) ? first : undefined;
	} catch {
		return undefined;
	}
}

/** Extract the output-token limit an upstream reports on its /v1/models. */
export function parseUpstreamLimits(entry: Record<string, unknown> | undefined): {
	maxOutputTokens?: number;
} {
	if (!entry) return {};
	const limit = isRecord(entry.limit) ? entry.limit : undefined;
	const out =
		asPositiveNumber(limit ? limit.output : undefined) ??
		asPositiveNumber(entry.max_output_tokens) ??
		asPositiveNumber(entry.max_output_tokens);
	return out ? { maxOutputTokens: out } : {};
}

/** Extract the reasoning_effort values a llama.cpp chat template accepts,
 *  e.g. Qwen4-style: `reasoning_effort not in ('xhigh', 'high', 'low', 'off')`.
 *  Only returns a list when at least two plausible values were found. */
export function extractTemplateEfforts(template: string): string[] | undefined {
	const match = /reasoning_effort[^()]{0,60}?in\s*\(([^)]*)\)/iu.exec(template);
	if (!match) return undefined;
	const values: string[] = [];
	for (const raw of match[1].split(",")) {
		const quoted = /^["']([^"']+)["']$/.exec(raw.trim());
		const value = quoted ? quoted[1].toLowerCase() : "";
		if (value && /^[a-z][a-z0-9_-]*$/u.test(value) && !values.includes(value)) {
			values.push(value);
		}
	}
	return values.length >= 2 ? values : undefined;
}

/** Defensively extract context window, vision, and template-thinking facts. */
export function parsePropsFacts(doc: PropsDocument | undefined): PropsFacts {
	const facts: PropsFacts = {};
	if (!doc) return facts;

	const nCtx =
		typeof doc.default_generation_settings?.n_ctx === "number"
			? doc.default_generation_settings.n_ctx
			: typeof doc.n_ctx === "number"
				? doc.n_ctx
				: typeof doc.generation_settings?.n_ctx === "number"
					? doc.generation_settings.n_ctx
					: undefined;
	if (nCtx !== undefined && nCtx > 0) facts.contextWindow = Math.floor(nCtx);

	if (asBool(doc.modalities?.vision) === true) facts.vision = true;

	if (typeof doc.chat_template === "string") {
		if (/enable_thinking/u.test(doc.chat_template)) facts.templateThinking = true;
		const efforts = extractTemplateEfforts(doc.chat_template);
		if (efforts) facts.templateEfforts = efforts;
	}

	if (
		isRecord(doc.chat_template_caps) &&
		asBool(doc.chat_template_caps.supports_preserve_reasoning) === true
	) {
		facts.preserveReasoning = true;
	}

	if (typeof doc.model_alias === "string" && doc.model_alias.trim()) {
		facts.alias = doc.model_alias.trim();
	}
	return facts;
}

// ===========================================================================
// /v1/models metadata (defensive; gateways/proxies may add fields)
// ===========================================================================

interface MetadataReasoning {
	enabled?: boolean;
	disabled?: boolean;
	efforts?: string[];
	mechanism?: ThinkingMechanism;
	parameter?: boolean;
	notes: string[];
}

/** Look up a field on the entry itself, under `capabilities`, or in the
 *  user's llama-swap `metadata` block (surfaced under meta.llamaswap). */
function pickField(entry: SwapModelEntry, ...keys: string[]): unknown {
	const metaLl =
		isRecord(entry.meta) && isRecord(entry.meta.llamaswap)
			? (entry.meta.llamaswap as Record<string, unknown>)
			: undefined;
	for (const key of keys) {
		if (entry[key] !== undefined) return entry[key];
		const caps = entry.capabilities;
		if (isRecord(caps) && caps[key] !== undefined) return caps[key];
		if (metaLl && metaLl[key] !== undefined) return metaLl[key];
	}
	return undefined;
}

/** Defensively parse any reasoning metadata conventions present on the
 *  /v1/models entry. Returns no signal at all when nothing is present. */
export function parseReasoningMetadata(entry: SwapModelEntry): MetadataReasoning {
	const out: MetadataReasoning = { notes: [] };

	const setEnabled = (value: unknown, label: string) => {
		const b = asBool(value);
		if (b === true && out.enabled === undefined) {
			out.enabled = true;
			out.notes.push(label);
		} else if (b === false && out.enabled === undefined && out.disabled === undefined) {
			out.disabled = true;
			out.notes.push(label);
		}
	};

	const reasoning = pickField(entry, "reasoning");
	if (isRecord(reasoning)) {
		setEnabled(reasoning.enabled ?? reasoning.supported, "reasoning.enabled");
		const efforts = asStringArray(
			reasoning.efforts ?? reasoning.supported_reasoning_efforts,
		);
		if (efforts) {
			out.efforts = efforts;
			out.notes.push("reasoning.efforts");
		}
		if (out.enabled === undefined && out.disabled === undefined && efforts) {
			out.enabled = true; // an efforts list implies the model reasons
		}
		out.mechanism = asMechanism(reasoning.mechanism);
		const params = asStringArray(reasoning.supported_parameters);
		if (params?.includes("reasoning_effort")) out.parameter = true;
	} else if (reasoning !== undefined) {
		setEnabled(reasoning, "reasoning");
	}

	setEnabled(pickField(entry, "supports_reasoning"), "supports_reasoning");

	if (out.efforts === undefined) {
		const values = asStringArray(
			pickField(entry, "supported_reasoning_efforts", "reasoning_efforts"),
		);
		if (values) {
			out.efforts = values;
			out.notes.push(`${values.length} effort value(s)`);
			if (out.enabled === undefined && out.disabled === undefined) out.enabled = true;
		}
	}

	const supportedParams = asStringArray(pickField(entry, "supported_parameters"));
	if (supportedParams?.includes("reasoning_effort")) {
		out.parameter = true;
		out.notes.push("parameter reasoning_effort");
	}

	// Thinking-toggle hints: the template is driven by chat_template_kwargs
	// (Qwen3-style llama.cpp templates) rather than an effort dial.
	const hasToggleHint =
		isRecord(pickField(entry, "chat_template_kwargs")) ||
		asBool(pickField(entry, "enable_thinking")) === true ||
		asBool(pickField(entry, "thinking")) === true;
	if (hasToggleHint) {
		out.mechanism = out.mechanism ?? "chat-template";
		if (out.enabled === undefined && out.disabled === undefined) {
			out.enabled = true;
			out.notes.push("thinking toggle hint");
		}
	}

	return out;
}

// ===========================================================================
// Optional active probing (loads models — off by default)
// ===========================================================================

/** ONE minimal chat-completions request (max_tokens: 1) with no extra
 *  parameters. On llama-swap this loads the target model (evicting others),
 *  so it is only run via `/llamaswap --probe` (or PROBE_ON_REFRESH).
 *  `modelReasons` is true only when the reply actually carries reasoning
 *  content — a plain 200 proves nothing. */
export async function probeReasoning(
	baseUrl: string,
	apiKey: string | undefined,
	modelId: string,
	signal?: AbortSignal,
): Promise<ProbeResult> {
	let response: Response;
	try {
		response = await fetch(`${baseUrl}/chat/completions`, {
			method: "POST",
			signal: withTimeout(signal, PROBE_TIMEOUT_MS),
			headers: { "content-type": "application/json", ...authHeader(apiKey) },
			body: JSON.stringify({
				model: modelId,
				messages: [{ role: "user", content: "ping" }],
				stream: false,
				max_tokens: 1,
			}),
		});
	} catch (e) {
		return { outcome: "error", detail: `probe request failed: ${errMsg(e)}` };
	}

	if (response.ok) {
		let modelReasons = false;
		try {
			const json = (await response.json()) as {
				choices?: { message?: { reasoning_content?: unknown; reasoning?: unknown } }[];
			};
			const msg = json.choices?.[0]?.message;
			const rc = msg?.reasoning_content ?? msg?.reasoning;
			if (typeof rc === "string" && rc.trim() !== "") modelReasons = true;
			else if (isRecord(rc)) modelReasons = true;
		} catch {
			// unparseable body: no evidence either way
		}
		return {
			outcome: modelReasons ? "observed_reasoning" : "no_reasoning_content",
			modelReasons,
			detail: modelReasons
				? "probe: 1-token reply carried reasoning content"
				: "probe: accepted, but no reasoning content in the 1-token reply (inconclusive)",
		};
	}

	let message = `HTTP ${response.status}`;
	try {
		const text = await response.text();
		const json = JSON.parse(text) as { error?: { message?: string } };
		message = json.error?.message ?? text.slice(0, 300);
	} catch {
		/* non-JSON body */
	}
	if (response.status === 400 || response.status === 422) {
		return {
			outcome: "rejected",
			detail: `probe request rejected (HTTP ${response.status}): ${message.slice(0, 200)}`,
		};
	}
	return {
		outcome: "error",
		detail: `probe inconclusive (HTTP ${response.status}): ${message.slice(0, 200)}`,
	};
}

// ===========================================================================
// Capability cache (per server URL + model id + entry/props hash; no secrets)
// ===========================================================================

const capabilityCache = new Map<string, ReasoningCapability>();

function capabilityKey(baseUrl: string, entry: SwapModelEntry, facts?: PropsFacts): string {
	return `${baseUrl}\u0000${entry.id}\u0000${hashString(
		JSON.stringify([entry, facts ?? null]),
	)}`;
}

/** Drop cached capabilities for a server that no longer lists a model. */
export function pruneCapabilityCache(baseUrl: string, currentKeys: Set<string>): void {
	const prefix = `${baseUrl}\u0000`;
	for (const key of capabilityCache.keys()) {
		if (key.startsWith(prefix) && !currentKeys.has(key)) capabilityCache.delete(key);
	}
}

export function resetCapabilityCache(): void {
	capabilityCache.clear();
}

/** Test/diagnostics view of the cache (values carry no secrets). */
export function capabilityCacheSnapshot(): Record<string, ReasoningCapability> {
	return Object.fromEntries(capabilityCache.entries());
}

// ===========================================================================
// Discovery orchestration
// ===========================================================================

/** Manual override -> capability. Manual configuration always wins. */
function overrideToCapability(ov: ReasoningOverride): ReasoningCapability {
	const cap: ReasoningCapability = {
		enabled: ov.enabled,
		known: true,
		valuesKnown: Array.isArray(ov.efforts) && ov.efforts.length > 0,
		parameterSupported: false,
		source: "override",
		mechanism: ov.mechanism ?? "reasoning_effort",
		efforts: ov.efforts,
		detail: `manual override (${ov.enabled ? "enabled" : "disabled"}${ov.mechanism ? `, mechanism ${ov.mechanism}` : ""})`,
	};
	if (!ov.enabled) {
		cap.mechanism = undefined;
		cap.efforts = undefined;
		cap.detail = "reasoning explicitly disabled by manual override";
	}
	return cap;
}

/**
 * Determine a model's reasoning capability:
 * manual override > /v1/models metadata > /props template hint >
 * cached probe > (optional) live probe.
 */
export async function resolveCapability(
	baseUrl: string,
	entry: SwapModelEntry,
	facts: PropsFacts | undefined,
	opts: { probe: boolean; apiKey?: string; signal?: AbortSignal },
): Promise<ReasoningCapability> {
	const key = capabilityKey(baseUrl, entry, facts);
	const cached = capabilityCache.get(key);

	// 1. Manual override wins over everything discovered.
	const override = MODEL_OVERRIDES[entry.id ?? ""]?.reasoning;
	if (override !== undefined) {
		const cap = overrideToCapability(
			typeof override === "boolean" ? { enabled: override } : override,
		);
		cap.props = facts;
		if (cached?.probed) cap.probed = cached.probed;
		capabilityCache.set(key, cap);
		return cap;
	}

	// 2. /props detection (loaded models only) takes priority over static
	//    metadata: values declared in the llama-swap config are the
	//    pre-load baseline; the live chat template is the truth once the
	//    model is loaded and it wins whenever it exposes signals.
	const meta = parseReasoningMetadata(entry);
	let cap: ReasoningCapability | undefined;
	if (facts?.templateEfforts?.length) {
		cap = {
			enabled: true,
			known: true,
			mechanism: "chat-template-effort",
			efforts: facts.templateEfforts,
			valuesKnown: true,
			parameterSupported: false,
			source: "props",
			detail: `reasoning enabled: chat template enumerates reasoning_effort values ${facts.templateEfforts.join("/")} (/props)`,
		};
	} else if (facts?.templateThinking) {
		cap = {
			enabled: true,
			known: true,
			mechanism: "chat-template",
			valuesKnown: false,
			parameterSupported: false,
			source: "props",
			detail:
				"reasoning enabled: upstream chat template exposes an enable_thinking toggle (/props)",
		};
	} else if (facts?.preserveReasoning) {
		cap = {
			enabled: true,
			known: true,
			mechanism: "chat-template",
			valuesKnown: false,
			parameterSupported: false,
			source: "props",
			detail:
				"reasoning enabled: chat_template_caps.supports_preserve_reasoning (/props)",
		};
	}

	// 3. /v1/models metadata (validated; absence means unknown, not
	//    unsupported). Recognized on the entry itself, under `capabilities`,
	//    or in the model's llama-swap `metadata` block (meta.llamaswap).
	if (!cap) {
		if (meta.disabled === true) {
			cap = {
				enabled: false,
				known: true,
				valuesKnown: false,
				parameterSupported: !!meta.parameter,
				source: "metadata",
				detail: `reasoning disabled in /v1/models metadata (${meta.notes.join(", ")})`,
			};
		} else if (meta.enabled === true) {
			cap = {
				enabled: true,
				known: true,
				mechanism: meta.mechanism ?? (meta.parameter ? "reasoning_effort" : undefined),
				efforts: meta.efforts,
				valuesKnown: !!meta.efforts?.length,
				parameterSupported: !!meta.parameter,
				source: "metadata",
				detail: `reasoning enabled by /v1/models metadata (${meta.notes.join(", ") || "flag only"})`,
			};
		} else {
			cap = {
				enabled: false,
				known: false,
				valuesKnown: false,
				parameterSupported: false,
				source: "none",
				detail: "no reasoning metadata in /v1/models (capability unknown)",
			};
		}
	}
	cap.props = facts;

	// 4. Probe results: reuse a cached probe for an unchanged entry+props.
	if (cached?.probed) {
		applyProbe(cap, cached.probed);
		capabilityCache.set(key, cap);
		return cap;
	}

	// 5. Optional live probe (off by default; /llamaswap --probe triggers it).
	if (opts.probe && cap.known === false) {
		const result = await probeReasoning(baseUrl, opts.apiKey, entry.id ?? "", opts.signal);
		applyProbe(cap, result);
		cap.probed = result;
		if (result.modelReasons) {
			cap.source = "probe";
		}
		cap.detail += `; ${result.detail}`;
	}

	capabilityCache.set(key, cap);
	return cap;
}

/** Fold a probe result into a capability. Only observed reasoning content
 *  confirms model-level support; a bare 200 or an error proves nothing. */
function applyProbe(cap: ReasoningCapability, result: ProbeResult): void {
	if (result.outcome === "observed_reasoning" && !cap.known) {
		cap.known = true;
		cap.enabled = true;
		cap.mechanism = cap.mechanism ?? "chat-template";
		cap.detail =
			"reasoning confirmed by probe (1-token reply carried reasoning content)" +
			(cap.mechanism === "chat-template"
				? "; assuming the enable_thinking chat-template toggle"
				: "");
	}
}

// ===========================================================================
// Mapping to Pi's native model metadata
// ===========================================================================

/** pi-level -> provider-value map. Only levels the model actually supports
 *  are exposed; unsupported levels are null (not offered by the UI). */
export function buildThinkingLevelMap(
	cap: ReasoningCapability,
	overrideMap?: Partial<Record<ThinkingLevelName, string | null>>,
): ThinkingLevelMap | undefined {
	if (!cap.enabled || !cap.known) return undefined;

	const effortStyle =
		cap.mechanism === "reasoning_effort" || cap.mechanism === "chat-template-effort";
	if (cap.mechanism && !effortStyle) {
		// Toggle-style mechanisms: any selected level just enables thinking.
		const map: ThinkingLevelMap = { off: null };
		for (const level of SELECTABLE_LEVELS) map[level] = "on";
		applyOverrideMap(map, overrideMap);
		return map;
	}

	if (!cap.valuesKnown) return undefined; // pi defaults: raw level names

	const map: ThinkingLevelMap = {};
	for (const level of PI_LEVELS) map[level] = null;
	for (const level of SELECTABLE_LEVELS) {
		const match = (cap.efforts ?? []).find((e) => e.toLowerCase() === level);
		if (match) map[level] = match;
	}
	const off = (cap.efforts ?? []).find((e) => e.toLowerCase() === "none" || e.toLowerCase() === "off");
	if (off) map.off = off;
	applyOverrideMap(map, overrideMap);
	return map;
}

function applyOverrideMap(
	map: ThinkingLevelMap,
	overrideMap?: Partial<Record<ThinkingLevelName, string | null>>,
): void {
	if (!overrideMap) return;
	for (const [level, value] of Object.entries(overrideMap) as [
		ThinkingLevelName,
		string | null | undefined,
	][]) {
		if (value !== undefined && value !== null) map[level] = value;
		else if (value === null && (PI_LEVELS as string[]).includes(level)) map[level] = null;
	}
}

/** Build the OpenAI-completions compat block from a capability. */
export function buildCompat(
	cap: ReasoningCapability,
	override: ModelOverride | undefined,
): OpenAICompletionsCompat | undefined {
	const compat: OpenAICompletionsCompat = {};
	const userCompat = override?.compat;
	const reasoningOverride =
		override?.reasoning && typeof override.reasoning === "object" ? override.reasoning : undefined;

	if (cap.enabled && cap.known && cap.mechanism) {
		switch (cap.mechanism) {
			case "reasoning_effort":
				// Only claim the parameter when metadata/probe confirmed it.
				if (cap.parameterSupported || cap.valuesKnown) compat.supportsReasoningEffort = true;
				break;
			case "qwen":
				compat.thinkingFormat = "qwen";
				break;
			case "qwen-chat-template":
				compat.thinkingFormat = "qwen-chat-template";
				break;
			case "chat-template":
				compat.thinkingFormat = "chat-template";
				compat.chatTemplateKwargs = buildKwargs(reasoningOverride?.kwargs);
				break;
			case "chat-template-effort":
				// The template consumes a reasoning_effort variable directly;
				// sending enable_thinking alongside it would conflict, so only
				// the mapped effort value goes on the wire (omitted for levels
				// the template does not accept).
				compat.thinkingFormat = "chat-template";
				compat.chatTemplateKwargs = reasoningOverride?.kwargs
					? buildKwargs(reasoningOverride.kwargs)
					: { reasoning_effort: { $var: "thinking.effort" } };
				break;
		}
	}

	if (userCompat) {
		for (const [key, value] of Object.entries(userCompat)) {
			if (value !== undefined) (compat as Record<string, unknown>)[key] = value;
		}
	}
	return Object.keys(compat).length > 0 ? compat : undefined;
}

function buildKwargs(
	kwargss?: Record<string, FriendlyKwargValue>,
): NonNullable<OpenAICompletionsCompat["chatTemplateKwargs"]> {
	const out: NonNullable<OpenAICompletionsCompat["chatTemplateKwargs"]> = {};
	if (kwargss) {
		for (const [key, value] of Object.entries(kwargss)) {
			out[key] = friendlyToKwargValue(value);
		}
	}
	// llama.cpp's jinja convention for thinking toggles (Qwen3 & friends).
	if (!("enable_thinking" in out)) {
		out.enable_thinking = { $var: "thinking.enabled" };
	}
	return out;
}

function friendlyToKwargValue(
	v: FriendlyKwargValue,
): NonNullable<OpenAICompletionsCompat["chatTemplateKwargs"]>[string] {
	if (typeof v === "string" && v.startsWith("$")) {
		const name = v.slice(1);
		if (
			name === "thinking.enabled" ||
			name === "thinking.effort" ||
			name === "thinking.budget"
		) {
			return { $var: name };
		}
	}
	return v as NonNullable<OpenAICompletionsCompat["chatTemplateKwargs"]>[string];
}

function looksVision(id: string): boolean {
	return /(?:^|[^a-z])vl(?:[^a-z]|$)/i.test(id) || /vision/i.test(id);
}

function mergeDefined<T extends object>(base: T, override?: Partial<T>): T {
	if (!override) return base;
	const out: Record<string, unknown> = {};
	for (const [key, value] of Object.entries(base)) out[key] = value;
	for (const [key, value] of Object.entries(override)) {
		if (value !== undefined) out[key] = value;
	}
	return out as T;
}

/** Context window resolution shared by model mapping and /llamaswap output:
 *  override > /props (loaded llama.cpp) > /v1/models reported fields > default. */
export function resolveContextWindow(
	entry: SwapModelEntry,
	facts: PropsFacts | undefined,
	override?: ModelOverride,
): number {
	return (
		override?.contextWindow ??
		(facts?.contextWindow && facts.contextWindow > 0 ? facts.contextWindow : undefined) ??
		entryContextWindow(entry) ??
		DEFAULT_CONTEXT_WINDOW
	);
}

/** Build the Pi model object for one /v1/models entry. */
export function toModel(
	entry: SwapModelEntry,
	baseUrl: string,
	cap: ReasoningCapability,
): Model<"openai-completions"> {
	const id = entry.id as string;
	const override = MODEL_OVERRIDES[id];
	const facts = cap.props;
	const contextWindow = resolveContextWindow(entry, facts, override);
	// Vision priority: override > /props (runtime truth) > architecture
	// block reported on /v1/models > id heuristic (only when the server
	// reports nothing at all).
	const reportedVision = entryVision(entry);
	let vision = override?.input?.includes("image");
	if (vision === undefined) vision = facts?.vision === true ? true : undefined;
	if (vision === undefined) vision = reportedVision;
	if (vision === undefined) vision = reportedVision === undefined && !facts && looksVision(id);
	const base: Model<"openai-completions"> = {
		type: "chat",
		id,
		name: override?.name ?? id,
		api: "openai-completions",
		provider: PROVIDER_ID,
		baseUrl,
		// Never assume: unknown capability means reasoning is not offered.
		reasoning: cap.enabled && cap.known,
		input: override?.input ?? (vision ? ["text", "image"] : ["text"]),
		// Local inference: no cost accounting.
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow,
		maxTokens:
			override?.maxTokens ??
			(facts?.maxOutputTokens !== undefined
				? Math.min(facts.maxOutputTokens, contextWindow)
				: Math.min(DEFAULT_MAX_OUTPUT_TOKENS, contextWindow)),
	};

	const levelMap = buildThinkingLevelMap(
		cap,
		override?.reasoning && typeof override.reasoning === "object"
			? override.reasoning.levelMap
			: undefined,
	);
	if (levelMap) base.thinkingLevelMap = levelMap;
	const compat = buildCompat(cap, override);
	if (compat) base.compat = compat;

	return mergeDefined(base, { samplingParams: override?.samplingParams } as Partial<typeof base>);
}

// ---------------------------------------------------------------------------
// Catalog refresh (shared by fetchModels and /llamaswap)
// ---------------------------------------------------------------------------

export interface DiscoveredCatalog {
	entries: SwapModelEntry[];
	/** model id -> running state from /running (undefined if unavailable). */
	running: Map<string, string> | undefined;
	runningError?: string;
	/** model id -> /props facts (only for models that were ready). */
	props: Map<string, PropsFacts>;
	capabilities: Map<string, ReasoningCapability>;
	models: Model<"openai-completions">[];
}

/** Best-effort load state for display: /running first, then the status
 *  llama-swap puts on the /v1/models entry. */
export function modelState(
	entry: SwapModelEntry,
	running: Map<string, string> | undefined,
): string {
	const id = entry.id ?? "";
	const state = running?.get(id) ?? entry.status?.value;
	return typeof state === "string" && state ? state : "unknown";
}

/** Fetch the catalog and resolve per-model reasoning capabilities.
 *  `probe` runs active probes for still-unknown models (opt-in — probes
 *  load models through llama-swap's swap logic). */
export async function discoverCatalog(
	baseUrl: string,
	apiKey: string | undefined,
	opts: { probe?: boolean; signal?: AbortSignal },
): Promise<DiscoveredCatalog> {
	const allEntries = await fetchModelEntries(baseUrl, apiKey, opts.signal);
	const entries = allEntries.filter(
		(entry) => typeof entry?.id === "string" && isChatModel(entry),
	);

	// Load state is best-effort: enrichment and diagnostics degrade quietly.
	const running = await fetchRunningStates(baseUrl, apiKey, opts.signal);

	// /props ONLY for models /running reports as ready — querying props of
	// an unloaded model makes llama-swap load it, which never happens here.
	const props = new Map<string, PropsFacts>();
	const readyIds = entries
		.map((e) => e.id as string)
		.filter((id) => running?.get(id) === "ready");
	await Promise.all(
		readyIds.map(async (id) => {
			const [doc, upstreamEntry] = await Promise.all([
				fetchProps(baseUrl, id, apiKey, opts.signal),
				fetchUpstreamModelInfo(baseUrl, id, apiKey, opts.signal),
			]);
			const facts = parsePropsFacts(doc);
			const limits = parseUpstreamLimits(upstreamEntry);
			if (limits.maxOutputTokens !== undefined) facts.maxOutputTokens = limits.maxOutputTokens;
			if (Object.keys(facts).length > 0) {
				props.set(id, facts);
			}
		}),
	);

	const capabilities = new Map<string, ReasoningCapability>();
	const models: Model<"openai-completions">[] = [];
	const keys = new Set<string>();
	for (const entry of entries) {
		const cap = await resolveCapability(baseUrl, entry, props.get(entry.id as string), {
			probe: !!opts.probe,
			apiKey,
			signal: opts.signal,
		});
		capabilities.set(entry.id as string, cap);
		keys.add(capabilityKey(baseUrl, entry, props.get(entry.id as string)));
		models.push(toModel(entry, baseUrl, cap));
	}
	pruneCapabilityCache(baseUrl, keys);
	return { entries, running, props, capabilities, models };
}

// ---------------------------------------------------------------------------
// Standard provider auth: /login llamaswap
// ---------------------------------------------------------------------------

const apiKeyAuth: ApiKeyAuth = {
	name: "llama-swap server",

	async login(interaction) {
		const placeholder =
			process.env.LLAMASWAP_BASE_URL?.trim() || "http://192.168.0.93:8081";
		const entered = await interaction.prompt({
			type: "text",
			message: "llama-swap server URL",
			placeholder,
		});
		const url = normalizeUrl(entered.trim() || placeholder);
		if (!url) throw new Error(`Not a valid llama-swap server URL: "${entered.trim()}"`);
		const key = (
			await interaction.prompt({
				type: "secret",
				message: "API key (leave empty if the server needs none)",
			})
		).trim();
		// Validate before storing so a broken endpoint never becomes the credential.
		const entries = await fetchModelEntries(url, key || undefined, interaction.signal);
		interaction.notify({
			type: "info",
			message: `Connected to ${url} — ${entries.length} model(s) available`,
		});
		return { type: "api_key", key: key || undefined, env: { LLAMASWAP_BASE_URL: url } };
	},

	async check({ ctx, credential }) {
		if (credential && normalizeUrl(credential.env?.LLAMASWAP_BASE_URL)) {
			return { type: "api_key", source: "/login llamaswap (auth.json)" };
		}
		if (normalizeUrl(await ctx.env("LLAMASWAP_BASE_URL"))) {
			return { type: "api_key", source: "LLAMASWAP_BASE_URL" };
		}
		if (normalizeUrl(DEFAULT_BASE_URL)) {
			return { type: "api_key", source: "pi-llama-swap default" };
		}
		return undefined;
	},

	async resolve({ ctx, credential }) {
		const url =
			normalizeUrl(credential?.env?.LLAMASWAP_BASE_URL) ??
			normalizeUrl(await ctx.env("LLAMASWAP_BASE_URL")) ??
			normalizeUrl(DEFAULT_BASE_URL);
		if (!url) return undefined;
		const key =
			credential?.key || (await ctx.env("LLAMASWAP_API_KEY"))?.trim() || NO_AUTH_KEY;
		return {
			auth: { apiKey: key, baseUrl: url },
			env: { ...(credential?.env ?? {}), LLAMASWAP_BASE_URL: url },
			source: credential?.env?.LLAMASWAP_BASE_URL
				? "/login llamaswap (auth.json)"
				: (await ctx.env("LLAMASWAP_BASE_URL"))
					? "LLAMASWAP_BASE_URL"
					: "pi-llama-swap default",
		};
	},
};

// ---------------------------------------------------------------------------
// Provider
// ---------------------------------------------------------------------------

const provider = createProvider({
	id: PROVIDER_ID,
	name: "llama-swap",
	baseUrl: normalizeUrl(DEFAULT_BASE_URL) ?? "http://localhost:8080/v1",
	auth: { apiKey: apiKeyAuth },
	// Purely dynamic catalog: everything comes from /v1/models.
	models: [],
	async fetchModels(context) {
		const credential = context.credential;
		const url =
			normalizeUrl(
				credential?.type === "api_key" ? credential.env?.LLAMASWAP_BASE_URL : undefined,
			) ??
			normalizeUrl(context.baseUrl);
		if (!url) return [];
		// Throwing on failure keeps the last known catalog (createProvider only
		// replaces it with a successful fetch); Models records the error.
		const { models } = await discoverCatalog(
			url,
			credential?.type === "api_key" ? credential.key : undefined,
			{
				probe: PROBE_ON_REFRESH,
				signal: context.signal,
			},
		);
		return models;
	},
	api: openAICompletionsApi(),
});

// ---------------------------------------------------------------------------
// Extension entry point
// ---------------------------------------------------------------------------

export default function (pi: ExtensionAPI) {
	pi.registerProvider(provider);

	pi.registerCommand("llamaswap", {
		description:
			"Check the llama-swap connection and re-fetch its model catalog; --probe runs capability probes (loads models!)",
		handler: async (args, ctx) => {
			const probe = /\b--?probe\b/iu.test(args ?? "");
			const resolved = await ctx.modelRegistry.getProviderAuth(PROVIDER_ID);
			const url = normalizeUrl(resolved?.auth.baseUrl);
			if (!url) {
				ctx.ui.notify(
					"llama-swap not configured: run /login llamaswap, set LLAMASWAP_BASE_URL, or edit pi-llama-swap",
					"error",
				);
				return;
			}
			try {
				const catalog = await discoverCatalog(url, resolved?.auth.apiKey, {
					probe,
					signal: ctx.signal,
				});
				await ctx.modelRegistry.refresh({ providers: [PROVIDER_ID], force: true });
				const loaded = catalog.entries.filter(
					(e) => modelState(e, catalog.running) === "ready",
				).length;
				const lines = [
					`llama-swap ${url} (${resolved?.source ?? "configured"}): ` +
						`${catalog.models.length} model(s), ${loaded} loaded`,
				];
				for (const entry of catalog.entries) {
					const id = entry.id as string;
					const cap = catalog.capabilities.get(id);
					const facts = catalog.props.get(id);
					const state = modelState(entry, catalog.running);
					const context = resolveContextWindow(entry, facts, MODEL_OVERRIDES[id]);
					const alias = facts?.alias ? ` — ${facts.alias}` : "";
					lines.push(
						`  ${id} [${state}, ctx ${context}${alias}]: reasoning ${
							cap?.enabled ? "enabled" : cap?.known ? "disabled" : "unknown"
						} — ${cap?.detail ?? "n/a"}`,
					);
				}
				ctx.ui.notify(lines.join("\n"), "info");
			} catch (error) {
				ctx.ui.notify(
					`llama-swap refresh failed: ${error instanceof Error ? error.message : String(error)}`,
					"error",
				);
			}
		},
	});
}