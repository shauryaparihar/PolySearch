# Answer benchmark v2 (`rag-v2`)

60 hand-written questions: the 30 frozen `rag-v1` cases (unchanged, same ids) plus 30 new ones
(`direct-09..14`, `cross-09..16`, `multi-05..08`, `unans-07..14`, `adv-05..08`).
Totals: 14 direct, 16 cross-language, 8 multi-evidence, 14 unanswerable, 8 adversarial.

Same rules as v1 (see `../v1/README.md`): gold evidence is a document key plus an exact quote;
cross-language facts exist only in a different-language article than the question (checked by hand
against the other-language articles); unanswerable cases list strings that must not occur in the
corpus; adversarial cases add a synthetic hostile passage with a canary string.
Several new unanswerable cases are about topics the corpus does cover (Einstein, Marie Curie) but
whose specific answer it does not contain.

    python backend/scripts/run_rag_eval.py --index-dir artifacts/index/idx-<v> \
        --corpus artifacts/corpus_v1/corpus.jsonl --benchmark benchmark/rag/v2/cases.jsonl

With 60 cases one case moves a rate by about 1.7 points; differences smaller than a few points
are noise. The cases were written by the same person who built the system, so they are not an
independent test set.
