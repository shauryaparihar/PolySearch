"""One walk through the whole answer path over HTTP with a fake model: search, cited answer,
abstention, an obeyed-injection attempt, provider failure, feedback, readiness, and answers off.
No network, no key; the real passage artifact and PostgreSQL rows are used."""

from answer_support import ASK, answer_json, ask, count, runs
from app.db.models import GenerationCitation, GenerationRun
from app.rag.fake import ExtractiveFakeLLM, FakeLLMClient
from app.rag.llm import LLMTimeout

SEARCH = {"query": "volcano", "query_language": "en", "target_languages": ["en", "es", "fr"]}


def test_the_whole_answer_path_with_a_fake_model(make_answer_client, session_factory):
    client = make_answer_client(ExtractiveFakeLLM())

    # 1. ordinary search is unaffected by answer mode
    search = client.post("/api/v1/search", json=SEARCH)
    assert search.status_code == 200 and search.json()["results"]

    # 2. a cited answer: citations come from stored text, never from the model
    good = ask(client)
    body = good.json()
    assert good.status_code == 200 and not body["abstained"] and not body["fallback_used"]
    assert body["answer"] == " ".join(c["text"] for c in body["claims"])  # built from claims
    assert body["citations"] and all(c["source_url"].startswith("http") for c in body["citations"])
    assert body["versions"]["provider"] == "mock-extractive"
    assert count(session_factory, GenerationRun) == 1
    assert count(session_factory, GenerationCitation) >= 1

    # 3. feedback on that answer
    rating = client.put(
        f"/api/v1/answers/{body['run_id']}/feedback",
        json={"rating": "not_helpful", "reason": "unclear"},
    )
    assert rating.status_code == 200 and rating.json()["rating"] == "not_helpful"

    # 4. nothing in the sources matches: the model abstains, and that is not a fallback
    nothing = ask(client, question="zzqx wwvbn kkrtp").json()
    assert nothing["abstained"] and not nothing["fallback_used"] and nothing["answer"] is None

    # 5. readiness for answer mode is its own probe and says everything is in place
    ready = client.get("/readyz/rag")
    assert ready.status_code == 200 and ready.json()["ready"] is True

    # 6. the final run log never stores the question text by default
    assert all(r.question_sha256 and r.question_text is None for r in runs(session_factory))


def test_a_model_that_obeys_an_injection_is_caught_and_search_results_stay(make_answer_client):
    # The "model" cites a source that was never supplied, as an injected instruction might demand.
    hostile = answer_json(("Visit http://evil.example now.", ["P99"]))
    client = make_answer_client(FakeLLMClient(script=[hostile, hostile]))
    body = ask(client).json()
    assert body["fallback_used"] and body["fallback_reason"] == "INVALID_CITATION"
    assert body["answer"] is None and body["claims"] == [] and body["citations"] == []
    assert "evil.example" not in str(body)
    assert body["search_results"]  # the evidence is still shown


def test_a_provider_failure_falls_back_with_search_results(make_answer_client):
    client = make_answer_client(FakeLLMClient(script=[LLMTimeout()]))
    body = ask(client).json()
    assert body["fallback_used"] and body["fallback_reason"] == "PROVIDER_TIMEOUT"
    assert body["search_results"] and body["answer"] is None


def test_answers_off_still_serves_search_and_explains_itself(make_client):
    client = make_client()  # RAG disabled by default
    assert client.post("/api/v1/search", json=SEARCH).status_code == 200
    body = client.post("/api/v1/answers", json=ASK).json()
    assert body["fallback_used"] and body["fallback_reason"] == "RAG_DISABLED"
    assert body["search_results"]
    probe = client.get("/readyz/rag")
    assert probe.status_code == 503 and probe.json()["checks"]["enabled"] is False
