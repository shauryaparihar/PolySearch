import { ApiError, BAD_RESPONSE } from "./errors";
import type {
  AnswerResponse,
  Citation,
  ClickResponse,
  Language,
  Mode,
  ResultItem,
  ResultPage,
  SearchResponse,
  SourceAttribution,
  Suggestion,
} from "./types";

/** Runtime checks: the UI never trusts the shape of a network response. */
const bad = (what: string): never => {
  throw new ApiError(BAD_RESPONSE, `Unexpected response: ${what}`);
};

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);
const str = (v: unknown, what: string): string => (typeof v === "string" ? v : bad(what));
const num = (v: unknown, what: string): number =>
  typeof v === "number" && Number.isFinite(v) ? v : bad(what);
const optNum = (v: unknown, what: string): number | null =>
  v === null || v === undefined ? null : num(v, what);
const optStr = (v: unknown, what: string): string | null =>
  v === null || v === undefined ? null : str(v, what);
const lang = (v: unknown, what: string): Language =>
  v === "en" || v === "es" || v === "fr" ? v : bad(what);
const mode = (v: unknown): Mode =>
  v === "dense" || v === "lexical" || v === "hybrid" ? v : bad("mode");

function parseResult(raw: unknown): ResultItem {
  if (!isRecord(raw)) return bad("result");
  return {
    rank: num(raw.rank, "rank"),
    document_id: str(raw.document_id, "document_id"),
    title: str(raw.title, "title"),
    snippet: str(raw.snippet, "snippet"),
    language: lang(raw.language, "language"),
    source: str(raw.source, "source"),
    source_url: str(raw.source_url, "source_url"),
    source_revision: optStr(raw.source_revision, "source_revision"),
    score: num(raw.score, "score"),
    dense_rank: optNum(raw.dense_rank, "dense_rank"),
    lexical_rank: optNum(raw.lexical_rank, "lexical_rank"),
  };
}

function parseAttribution(raw: unknown): Record<string, SourceAttribution> {
  if (!isRecord(raw)) return bad("attribution");
  const out: Record<string, SourceAttribution> = {};
  for (const [key, value] of Object.entries(raw)) {
    if (!isRecord(value)) return bad("attribution entry");
    out[key] = {
      name: str(value.name, "attribution.name"),
      licence_name: str(value.licence_name, "attribution.licence_name"),
      licence_url: str(value.licence_url, "attribution.licence_url"),
      attribution_text: str(value.attribution_text, "attribution.attribution_text"),
    };
  }
  return out;
}

export function parseResultPage(raw: unknown): ResultPage {
  if (!isRecord(raw) || !Array.isArray(raw.results)) return bad("result page");
  return {
    search_id: str(raw.search_id, "search_id"),
    results: raw.results.map(parseResult),
    next_cursor: optStr(raw.next_cursor, "next_cursor"),
    total_results: num(raw.total_results, "total_results"),
    attribution: parseAttribution(raw.attribution),
  };
}

export function parseSearchResponse(raw: unknown): SearchResponse {
  const page = parseResultPage(raw);
  const r = raw as Record<string, unknown>;
  if (typeof r.cache_hit !== "boolean") bad("cache_hit");
  return {
    ...page,
    index_version: str(r.index_version, "index_version"),
    mode: mode(r.mode),
    cache_hit: r.cache_hit as boolean,
    latency_ms: num(r.latency_ms, "latency_ms"),
  };
}

export function parseSuggestions(raw: unknown): Suggestion[] {
  if (!isRecord(raw) || !Array.isArray(raw.suggestions)) return bad("suggestions");
  return raw.suggestions.map((s) => {
    if (!isRecord(s) || !Array.isArray(s.languages)) return bad("suggestion");
    return { text: str(s.text, "suggestion.text"), languages: s.languages.map((l) => lang(l, "language")) };
  });
}

export function parseClick(raw: unknown): ClickResponse {
  if (!isRecord(raw) || typeof raw.duplicate !== "boolean") return bad("click");
  return {
    click_id: str(raw.click_id, "click_id"),
    rank: num(raw.rank, "rank"),
    duplicate: raw.duplicate,
  };
}

// ------------------------------------------------------------------ answer mode
const bool = (v: unknown, what: string): boolean => (typeof v === "boolean" ? v : bad(what));
const httpUrl = (v: unknown, what: string): string => {
  const s = str(v, what);
  return /^https?:\/\//i.test(s) ? s : bad(what);
};

function parseCitation(raw: unknown): Citation {
  if (!isRecord(raw)) return bad("citation");
  return {
    label: str(raw.label, "citation.label"),
    passage_id: str(raw.passage_id, "citation.passage_id"),
    document_id: str(raw.document_id, "citation.document_id"),
    title: str(raw.title, "citation.title"),
    language: lang(raw.language, "citation.language"),
    source_url: httpUrl(raw.source_url, "citation.source_url"),
    excerpt: str(raw.excerpt, "citation.excerpt"),
  };
}

/** Checks the same promises the server makes, so a broken response is never shown as an answer:
 * an answer needs claims, every claim needs known citations, and an abstention or fallback never
 * carries answer text. */
export function parseAnswer(raw: unknown): AnswerResponse {
  if (!isRecord(raw) || !Array.isArray(raw.claims) || !Array.isArray(raw.citations)) return bad("answer");
  const versions = isRecord(raw.versions) ? raw.versions : bad("versions");
  const latency = isRecord(raw.latency) ? raw.latency : bad("latency");
  const usage = raw.token_usage;
  const cache = raw.cache_status;
  const response: AnswerResponse = {
    run_id: str(raw.run_id, "run_id"),
    answer: optStr(raw.answer, "answer"),
    claims: raw.claims.map((c) => {
      if (!isRecord(c) || !Array.isArray(c.citation_labels)) return bad("claim");
      return { text: str(c.text, "claim.text"), citation_labels: c.citation_labels.map((l) => str(l, "label")) };
    }),
    citations: raw.citations.map(parseCitation),
    abstained: bool(raw.abstained, "abstained"),
    abstention_reason: optStr(raw.abstention_reason, "abstention_reason"),
    fallback_used: bool(raw.fallback_used, "fallback_used"),
    fallback_reason: optStr(raw.fallback_reason, "fallback_reason"),
    versions: {
      index_version: optStr(versions.index_version, "index_version"),
      passage_artifact_version: optStr(versions.passage_artifact_version, "passage_artifact_version"),
      prompt_version: str(versions.prompt_version, "prompt_version"),
      context_builder_version: str(versions.context_builder_version, "context_builder_version"),
      provider: optStr(versions.provider, "provider"),
      model: optStr(versions.model, "model"),
    },
    total_ms: num(latency.total_ms, "total_ms"),
    token_usage: isRecord(usage)
      ? {
          input_tokens: num(usage.input_tokens, "input_tokens"),
          output_tokens: num(usage.output_tokens, "output_tokens"),
          total_tokens: num(usage.total_tokens, "total_tokens"),
        }
      : null,
    cache_status: cache === "hit" || cache === "miss" || cache === "bypass" ? cache : bad("cache_status"),
  };
  if (response.abstained && response.fallback_used) bad("abstained and fallback");
  if (response.abstained !== (response.abstention_reason !== null)) bad("abstention_reason");
  if (response.fallback_used !== (response.fallback_reason !== null)) bad("fallback_reason");
  const answered = !response.abstained && !response.fallback_used;
  if (!answered && (response.answer || response.claims.length)) bad("text with abstention");
  if (answered) {
    if (!response.answer || response.claims.length === 0) bad("empty answer");
    const labels = new Set(response.citations.map((c) => c.label));
    for (const claim of response.claims) {
      if (claim.citation_labels.length === 0 || claim.citation_labels.some((l) => !labels.has(l))) {
        bad("claim without a known citation");
      }
    }
  }
  return response;
}
