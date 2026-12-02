import { useId, useRef, useState } from "react";
import type { ApiClient } from "../api/client";
import { LANGUAGE_NAMES, type AnswerComplaint, type AnswerRating, type AnswerResponse, type Citation } from "../api/types";

export type AnswerState =
  | { kind: "loading" }
  | { kind: "error"; message: string }
  | { kind: "done"; response: AnswerResponse };

const ABSTENTION: Record<string, string> = {
  INSUFFICIENT_EVIDENCE: "The sources found do not contain enough to answer this question.",
  CONFLICTING_EVIDENCE: "The sources found disagree, so no single answer is given.",
  MODEL_ABSTAINED: "The AI could not answer this from the sources found.",
};
const NOT_ENABLED = "AI answers are not turned on for this service.";
const FALLBACK: Record<string, string> = {
  RAG_DISABLED: NOT_ENABLED,
  LLM_NOT_CONFIGURED: NOT_ENABLED,
  RAG_UNAVAILABLE: NOT_ENABLED,
  PROVIDER_TIMEOUT: "The AI service took too long to reply.",
  PROVIDER_RATE_LIMITED: "The AI service is rate limited right now.",
  PROVIDER_ERROR: "The AI service could not be reached.",
  INVALID_OUTPUT: "The AI reply could not be checked against the sources, so it is not shown.",
  INVALID_CITATION: "The AI reply cited something that was not in the sources, so it is not shown.",
  BUDGET_EXHAUSTED: "The daily AI answer limit has been reached.",
  BUSY: "AI answers are busy right now.",
};

export const isHttpUrl = (value: string): boolean => /^https?:\/\//i.test(value);

interface Props {
  state: AnswerState;
  client: ApiClient;
  onCancel: () => void;
}

export function AnswerPanel({ state, client, onCancel }: Props) {
  if (state.kind === "loading") {
    return (
      <section aria-label="AI answer" className="answer">
        <p role="status" className="message info">
          Writing a cited answer… The search results below are already available.{" "}
          <button type="button" className="link-button" onClick={onCancel}>
            Cancel
          </button>
        </p>
      </section>
    );
  }
  if (state.kind === "error") {
    return (
      <section aria-label="AI answer" className="answer">
        <p role="alert" className="message error">
          AI answer unavailable. {state.message} The search results below still work.
        </p>
      </section>
    );
  }
  const { response } = state;
  if (response.fallback_used) {
    return (
      <section aria-label="AI answer" className="answer">
        <p role="status" className="message info">
          <strong>AI answer unavailable.</strong> {FALLBACK[response.fallback_reason ?? ""] ?? "The AI answer could not be produced."}{" "}
          The search results below are unaffected.
        </p>
      </section>
    );
  }
  if (response.abstained) {
    return (
      <section aria-label="AI answer" className="answer">
        <p role="status" className="message info">
          <strong>No answer.</strong> {ABSTENTION[response.abstention_reason ?? ""] ?? "No answer could be given from the sources found."}{" "}
          Try the search results below.
        </p>
      </section>
    );
  }
  return <AnsweredPanel response={response} client={client} />;
}

function AnsweredPanel({ response, client }: { response: AnswerResponse; client: ApiClient }) {
  const base = useId();
  const [open, setOpen] = useState<Set<string>>(new Set());
  const toggles = useRef<Record<string, HTMLButtonElement | null>>({});
  const number = new Map(response.citations.map((c, i) => [c.label, i + 1]));

  function toggle(label: string) {
    setOpen((current) => {
      const next = new Set(current);
      if (!next.delete(label)) next.add(label);
      return next;
    });
  }

  /** A marker opens its source and moves focus there, so keyboard users land on the evidence. */
  function reveal(label: string) {
    setOpen((current) => new Set(current).add(label));
    queueMicrotask(() => toggles.current[label]?.focus());
  }

  const { versions } = response;
  return (
    <section aria-label="AI answer" className="answer">
      <h2>AI answer</h2>
      {versions.provider?.startsWith("mock") ? (
        <p className="notice demo">
          Demo mode: this text is copied from the sources by a simple program, not written by an AI model, and it may not answer your question.
        </p>
      ) : (
        <p className="notice">Generated from the sources listed below. Check them before relying on it.</p>
      )}
      <div className="claims">
        {response.claims.map((claim, i) => (
          <p key={i} className="claim">
            {claim.text}{" "}
            {claim.citation_labels.map((label) => {
              const n = number.get(label);
              const source = response.citations.find((c) => c.label === label);
              if (!n || !source) return null;
              return (
                <button
                  key={label}
                  type="button"
                  className="cite"
                  aria-label={`Source ${n}: ${source.title}`}
                  aria-controls={`${base}-src-${label}`}
                  aria-expanded={open.has(label)}
                  onClick={() => reveal(label)}
                >
                  [{n}]
                </button>
              );
            })}
          </p>
        ))}
      </div>

      <h3>Sources</h3>
      <ol className="sources">
        {response.citations.map((c, i) => (
          <SourceCard
            key={c.label}
            citation={c}
            n={i + 1}
            id={`${base}-src-${c.label}`}
            open={open.has(c.label)}
            onToggle={() => toggle(c.label)}
            buttonRef={(el) => (toggles.current[c.label] = el)}
          />
        ))}
      </ol>

      <details className="details">
        <summary>Answer details</summary>
        <dl>
          <dt>Model</dt>
          <dd>{[versions.provider, versions.model].filter(Boolean).join(" / ") || "not reported"}</dd>
          <dt>Search index</dt>
          <dd>{versions.index_version ?? "not reported"}</dd>
          <dt>Prompt</dt>
          <dd>{versions.prompt_version}</dd>
          <dt>Time</dt>
          <dd>{Math.round(response.total_ms)} ms</dd>
          <dt>Tokens</dt>
          <dd>
            {response.token_usage
              ? `${response.token_usage.input_tokens} in / ${response.token_usage.output_tokens} out`
              : "not reported"}
          </dd>
          <dt>Cache</dt>
          <dd>{response.cache_status === "hit" ? "served from cache" : response.cache_status === "miss" ? "generated now" : "not cached"}</dd>
        </dl>
      </details>

      <AnswerFeedback runId={response.run_id} client={client} />
    </section>
  );
}

function SourceCard(props: {
  citation: Citation;
  n: number;
  id: string;
  open: boolean;
  onToggle: () => void;
  buttonRef: (el: HTMLButtonElement | null) => void;
}) {
  const { citation: c, n, id, open, onToggle, buttonRef } = props;
  return (
    <li className="source">
      <button
        type="button"
        ref={buttonRef}
        className="source-toggle"
        aria-expanded={open}
        aria-controls={id}
        onClick={onToggle}
      >
        Source {n}: {c.title} ({LANGUAGE_NAMES[c.language]})
      </button>
      <div id={id} hidden={!open} className="source-body">
        <blockquote lang={c.language}>{c.excerpt}</blockquote>
        {isHttpUrl(c.source_url) && (
          <a href={c.source_url} target="_blank" rel="noopener noreferrer">
            Open on Wikipedia
          </a>
        )}
      </div>
    </li>
  );
}

const COMPLAINTS: [AnswerComplaint, string][] = [
  ["inaccurate", "Inaccurate"],
  ["missing_citation", "Missing citation"],
  ["unclear", "Unclear"],
  ["other", "Other"],
];

function AnswerFeedback({ runId, client }: { runId: string; client: ApiClient }) {
  const [rating, setRating] = useState<AnswerRating | null>(null);
  const [status, setStatus] = useState<"idle" | "saved" | "failed">("idle");
  const [busy, setBusy] = useState(false);

  async function send(next: AnswerRating, reason?: AnswerComplaint) {
    if (busy) return;
    setBusy(true);
    try {
      await client.answerFeedback(runId, next, reason);
      setRating(next);
      setStatus("saved");
    } catch {
      setStatus("failed"); // the answer stays usable; only the rating was lost
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="answer-feedback">
      <span id={`fb-${runId}`}>Was this answer helpful?</span>{" "}
      <span role="group" aria-labelledby={`fb-${runId}`}>
        <button type="button" aria-pressed={rating === "helpful"} onClick={() => send("helpful")}>
          Helpful
        </button>{" "}
        <button type="button" aria-pressed={rating === "not_helpful"} onClick={() => send("not_helpful")}>
          Not helpful
        </button>
      </span>
      {rating === "not_helpful" && (
        <label className="complaint">
          What was wrong?{" "}
          <select defaultValue="" onChange={(e) => e.target.value && send("not_helpful", e.target.value as AnswerComplaint)}>
            <option value="">Choose (optional)</option>
            {COMPLAINTS.map(([value, label]) => (
              <option key={value} value={value}>
                {label}
              </option>
            ))}
          </select>
        </label>
      )}
      <span role="status" className="muted">
        {status === "saved" ? " Thanks, your rating was saved." : status === "failed" ? " Could not save your rating." : ""}
      </span>
    </div>
  );
}
