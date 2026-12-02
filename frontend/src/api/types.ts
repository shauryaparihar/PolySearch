export type Language = "en" | "es" | "fr";
export type Mode = "dense" | "lexical" | "hybrid";

export const LANGUAGES: readonly Language[] = ["en", "es", "fr"];
export const LANGUAGE_NAMES: Record<Language, string> = {
  en: "English",
  es: "Español",
  fr: "Français",
};

export interface SearchParams {
  query: string;
  queryLanguage: Language;
  targetLanguages: Language[];
  mode: Mode | null; // null = the index's evidence-selected default
  pageSize: number;
}

export interface SourceAttribution {
  name: string;
  licence_name: string;
  licence_url: string;
  attribution_text: string;
}

export interface ResultItem {
  rank: number;
  document_id: string;
  title: string;
  snippet: string; // plain text: always rendered as text, never as HTML
  language: Language;
  source: string;
  source_url: string;
  source_revision: string | null;
  score: number;
  dense_rank: number | null;
  lexical_rank: number | null;
}

export interface ResultPage {
  search_id: string;
  results: ResultItem[];
  next_cursor: string | null;
  total_results: number;
  attribution: Record<string, SourceAttribution>;
}

export interface SearchResponse extends ResultPage {
  index_version: string;
  mode: Mode;
  cache_hit: boolean;
  latency_ms: number;
}

export interface Suggestion {
  text: string;
  languages: Language[];
}

export interface ClickResponse {
  click_id: string;
  rank: number;
  duplicate: boolean;
}

export type FeedbackLabel = "relevant" | "not_relevant";

// ------------------------------------------------------------------ answer mode (opt-in)
export interface AnswerParams {
  question: string;
  languages: Language[];
  retrievalMode: Mode | null;
}

export interface Citation {
  label: string; // local label such as "P1"
  passage_id: string;
  document_id: string;
  title: string;
  language: Language;
  source_url: string; // http(s) only, checked when parsed
  excerpt: string; // the exact stored passage text: plain text, never HTML
}

export interface AnswerClaim {
  text: string;
  citation_labels: string[];
}

export interface AnswerVersions {
  index_version: string | null;
  passage_artifact_version: string | null;
  prompt_version: string;
  context_builder_version: string;
  provider: string | null;
  model: string | null;
}

export interface TokenUsage {
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
}

export interface AnswerResponse {
  run_id: string;
  answer: string | null;
  claims: AnswerClaim[];
  citations: Citation[];
  abstained: boolean;
  abstention_reason: string | null; // a code; unknown codes get a generic message
  fallback_used: boolean;
  fallback_reason: string | null;
  versions: AnswerVersions;
  total_ms: number;
  token_usage: TokenUsage | null;
  cache_status: "hit" | "miss" | "bypass";
}

export type AnswerRating = "helpful" | "not_helpful";
export type AnswerComplaint = "inaccurate" | "missing_citation" | "unclear" | "other";
