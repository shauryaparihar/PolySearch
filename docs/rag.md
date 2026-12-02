# Answer mode: how it works, how it is checked, how it fails

Answer mode is optional. Search is complete without it, and nothing in answer mode can change a
search result.

## Request path

1. `POST /api/v1/answers` with `question` and `languages`. The normal retriever picks candidate
   articles; stored **passages** of those articles (about 10.9k, built per index version) are
   ranked and trimmed to a token-aware context.
2. If the best evidence score is below `RAG_MIN_EVIDENCE_SCORE`, the system abstains **without
   calling the model** (`INSUFFICIENT_EVIDENCE`).
3. Otherwise one model call. The prompt fences each passage and the question as data. The model
   must return JSON: claims, each with passage labels. One repair attempt is allowed for
   malformed JSON.
4. **Validation:** every label must be a supplied passage, every claim must cite at least one, and
   a claim's quoted support must appear in a cited passage. Failures fall back; they are never
   shown.
5. The response is rebuilt on the server: the answer text is the join of verified claim texts
   (the model's free text is ignored), and citations carry the **stored** excerpt, title,
   language and Wikipedia URL, never model-written ones.
6. One row per run is stored (hashes, versions, latency, tokens, status). Prompts, raw provider
   payloads and the key are never stored or logged. The question text is stored only with an
   explicit debug setting.

## Outcomes

| Outcome | Meaning | User sees |
|---|---|---|
| Answered | Verified claims with citations | Answer, numbered sources with exact excerpts |
| Abstained | Weak or conflicting evidence, or the model declined | "No answer." plus a reason; search results remain |
| Fallback | Off, not configured, provider timeout/rate limit/error, bad output, bad citation, budget spent, busy | "AI answer unavailable." plus a reason; search results remain |

Abstained and fallback are never both set, and neither carries answer text.

## Providers and cost

`LLM_PROVIDER`: `openai-compatible`, `anthropic`, or `mock` (free, local, not an AI model, refused
in production). A daily token budget is reserved before each call and reconciled after. Reservations
expire so a crash cannot lock the budget. Per-client rate limits, a bounded number of concurrent
provider calls and an answer cache apply. The cache, limiter and concurrency gate live in one
process; several replicas would need shared state.

## Evaluation (read the caveats)

`benchmark/rag/v1` and `v2` hold constructed questions (answerable, cross-language, multi-source,
unanswerable) written by the person who built the system. `backend/scripts/run_rag_eval.py` runs
them against a mock or, with `--llm live --approved-paid-run`, a real model (it prints the
request and token ceiling first and refuses without the flag).

- Retrieval, measured with the mock: passage recall@6 was 87.0% on v2; dense and hybrid tied.
- The mock answered 6 of 14 unanswerable questions, so the evidence-score gate alone does **not**
  reliably catch questions that are merely near a topic. A real model's abstention behaviour has
  **not** been measured.
- Citation correctness is checked for existence only. The human-review columns in the generated
  `review.md` and `cases.csv` are still blank.

## Known failure modes

- A misleading claim that cites a real passage that does not support it.
- Wrong language or off-topic passages (the mock demo shows this plainly).
- Wikipedia intro summaries only, so many questions have no good passage.
- Prompt injection inside Wikipedia text: reduced by fencing and by the validation above, not
  eliminated. The tests include a model that obeys an injected instruction.
- Token counts before a call are estimates (about 2.5 characters per token); the budget is
  reconciled with real usage after.

## Try it

Free, local, no key: set `RAG_ENABLED=true` and `LLM_PROVIDER=mock`, restart the API, open the
page and press **Answer with AI**. The panel states it is demo mode. `GET /readyz/rag` shows the
state of every prerequisite.

Real model: put `RAG_ENABLED`, `LLM_PROVIDER=anthropic`, `LLM_API_KEY`, `LLM_MODEL` in the git-
ignored `.env`. Run the evaluation dry run first to see the request count and token ceiling.
