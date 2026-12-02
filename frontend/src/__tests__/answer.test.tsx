import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import App from "../App";
import { parseAnswer } from "../api/parse";
import {
  abstainedBody,
  answerBody,
  apiError,
  bodyOf,
  clientWith,
  fallbackBody,
  json,
  searchResponse,
} from "../testing/fixtures";

type Routes = Parameters<typeof clientWith>[0];

function setup(routes: Routes = {}) {
  const harness = clientWith({
    "GET /api/v1/suggestions": () => json({ prefix: "", suggestions: [] }),
    "POST /api/v1/search": () => json(searchResponse()),
    "POST /api/v1/answers": () => json(answerBody()),
    "PUT /api/v1/answers/:id/feedback": () => json({ run_id: "x", rating: "helpful", reason: null, updated_at: "now" }),
    ...routes,
  });
  const user = userEvent.setup();
  render(<App client={harness.client} />);
  return { ...harness, user };
}

const box = () => screen.getByRole("combobox", { name: "Search query" });
async function ask(user: ReturnType<typeof userEvent.setup>, text = "When did Vesuvius erupt?") {
  await user.clear(box());
  await user.type(box(), text);
  await user.click(screen.getByRole("button", { name: "Answer with AI" }));
}
const answerCalls = (f: ReturnType<typeof clientWith>["fetchImpl"]) =>
  f.mock.calls.filter(([u]) => String(u).endsWith("/answers"));

describe("answer mode is opt-in", () => {
  it("plain Search and the Enter key never call the answer endpoint", async () => {
    const { user, fetchImpl } = setup();
    await user.type(box(), "volcano{enter}");
    await screen.findAllByTestId("result");
    await user.click(screen.getByRole("button", { name: "Search" }));
    expect(answerCalls(fetchImpl)).toHaveLength(0);
    expect(screen.queryByRole("region", { name: "AI answer" })).not.toBeInTheDocument();
  });

  it("Answer with AI sends the question and filters, and keeps the search results visible", async () => {
    const { user, fetchImpl } = setup();
    await ask(user);
    const panel = await screen.findByRole("region", { name: "AI answer" });
    expect(within(panel).getByText("Vesuvius erupted in 79 AD.")).toBeInTheDocument();
    expect(await screen.findAllByTestId("result")).toHaveLength(3);
    const body = bodyOf(answerCalls(fetchImpl)[0][1]!);
    expect(body).toMatchObject({ question: "When did Vesuvius erupt?", languages: ["es", "fr"], include_search_results: false });
    expect(JSON.stringify(body)).not.toMatch(/model|prompt|temperature|api_key/i);
  });
});

describe("answer with citations", () => {
  it("shows claim markers, numbered sources and opens a source with its exact excerpt", async () => {
    const { user } = setup();
    await ask(user);
    const panel = await screen.findByRole("region", { name: "AI answer" });
    const marker = within(panel).getAllByRole("button", { name: "Source 1: Vesuvius" })[0];
    expect(marker).toHaveAttribute("aria-expanded", "false");
    await user.click(marker);
    const toggle = within(panel).getByRole("button", { name: /Source 1: Vesuvius \(English\)/ });
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(toggle).toHaveFocus(); // a marker moves focus to the evidence
    expect(within(panel).getByText("Mount Vesuvius erupted in 79 AD and buried Pompeii.")).toBeVisible();
    const link = within(panel).getAllByRole("link", { name: "Open on Wikipedia" })[0];
    expect(link).toHaveAttribute("href", "https://en.wikipedia.org/wiki/Vesuvius");
    expect(link).toHaveAttribute("rel", expect.stringContaining("noopener"));
  });

  it("works from the keyboard alone", async () => {
    const { user } = setup();
    await ask(user);
    const panel = await screen.findByRole("region", { name: "AI answer" });
    const marker = within(panel).getAllByRole("button", { name: "Source 2: Pompeya" })[0];
    marker.focus();
    await user.keyboard("{Enter}");
    const toggle = within(panel).getByRole("button", { name: /Source 2: Pompeya \(Español\)/ });
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    await user.keyboard(" "); // Space on the focused toggle collapses it
    expect(toggle).toHaveAttribute("aria-expanded", "false");
  });

  it("collapsed sources are hidden from the page until opened", async () => {
    const { user } = setup();
    await ask(user);
    await screen.findByRole("region", { name: "AI answer" });
    expect(screen.queryByText("Pompeya fue destruida por la erupción del Vesubio.")).not.toBeVisible();
  });

  it("renders model and source text as plain text, never as HTML", async () => {
    const evil = '<img src=x onerror="window.__pwned=1"><script>window.__pwned=2</script>';
    const body = answerBody();
    body.claims[0].text = evil;
    body.citations[0].excerpt = evil;
    const { user } = setup({ "POST /api/v1/answers": () => json(body) });
    await ask(user);
    const panel = await screen.findByRole("region", { name: "AI answer" });
    expect(panel.querySelector("img, script")).toBeNull();
    expect(panel.textContent).toContain(evil);
    expect((window as unknown as Record<string, unknown>).__pwned).toBeUndefined();
  });

  it("shows model, index, time, tokens and cache status under a disclosure", async () => {
    const { user } = setup();
    await ask(user);
    const panel = await screen.findByRole("region", { name: "AI answer" });
    await user.click(within(panel).getByText("Answer details"));
    expect(panel).toHaveTextContent("mock-extractive / mock-extractive-v1");
    expect(panel).toHaveTextContent("idx-test");
    expect(panel).toHaveTextContent("42 ms");
    expect(panel).toHaveTextContent("120 in / 30 out");
    expect(panel).toHaveTextContent("generated now");
  });
});

describe("abstention, fallback and failures", () => {
  it("an abstention is stated in words and results stay visible", async () => {
    const { user } = setup({ "POST /api/v1/answers": () => json(abstainedBody()) });
    await ask(user);
    const panel = await screen.findByRole("region", { name: "AI answer" });
    expect(panel).toHaveTextContent("No answer.");
    expect(panel).toHaveTextContent("do not contain enough");
    expect(within(panel).queryByRole("button", { name: /Source/ })).not.toBeInTheDocument();
    expect(await screen.findAllByTestId("result")).toHaveLength(3);
  });

  it("a fallback explains itself and never claims an answer", async () => {
    const { user } = setup({ "POST /api/v1/answers": () => json(fallbackBody("PROVIDER_TIMEOUT")) });
    await ask(user);
    const panel = await screen.findByRole("region", { name: "AI answer" });
    expect(panel).toHaveTextContent("AI answer unavailable.");
    expect(panel).toHaveTextContent("took too long");
    expect(panel).not.toHaveTextContent("Generated from the sources");
    expect(await screen.findAllByTestId("result")).toHaveLength(3);
  });

  it("the provider-disabled state says AI answers are not turned on", async () => {
    const { user } = setup({ "POST /api/v1/answers": () => json(fallbackBody("RAG_DISABLED")) });
    await ask(user);
    expect(await screen.findByText(/AI answers are not turned on/)).toBeInTheDocument();
    expect(await screen.findAllByTestId("result")).toHaveLength(3);
  });

  it("an API error shows a calm message without server text, and search still works", async () => {
    const { user } = setup({ "POST /api/v1/answers": () => apiError(429, "RATE_LIMITED", { "retry-after": "7" }) });
    await ask(user);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("AI answer unavailable.");
    expect(alert).toHaveTextContent("wait 7 seconds");
    expect(alert.textContent).not.toMatch(/server text|req-1/);
    expect(await screen.findAllByTestId("result")).toHaveLength(3);
  });

  it("a response that breaks the server's promises is not shown as an answer", async () => {
    const bad = answerBody();
    bad.claims[0].citation_labels = ["P9"]; // cites something that is not in the sources
    const { user } = setup({ "POST /api/v1/answers": () => json(bad) });
    await ask(user);
    expect(await screen.findByRole("alert")).toHaveTextContent("AI answer unavailable.");
    expect(screen.queryByText("Vesuvius erupted in 79 AD.")).not.toBeInTheDocument();
  });
});

describe("loading, cancelling and stale replies", () => {
  it("shows a loading message with a Cancel button that drops the late reply", async () => {
    let release: (r: Response) => void = () => undefined;
    const gate = new Promise<Response>((resolve) => (release = resolve));
    const { user } = setup({ "POST /api/v1/answers": () => gate });
    await ask(user);
    const status = await screen.findByText(/Writing a cited answer/);
    expect(status.closest("[role=status]")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.queryByText(/Writing a cited answer/)).not.toBeInTheDocument();
    release(json(answerBody()));
    await new Promise((r) => setTimeout(r, 20));
    expect(screen.queryByRole("region", { name: "AI answer" })).not.toBeInTheDocument();
  });

  it("an older answer arriving late never replaces a newer question's answer", async () => {
    const slow = answerBody({ answer: "OLD", claims: [{ text: "OLD ANSWER", citation_labels: ["P1"] }] });
    let release: (r: Response) => void = () => undefined;
    const first = new Promise<Response>((resolve) => (release = resolve));
    let calls = 0;
    const { user } = setup({
      "POST /api/v1/answers": () => (++calls === 1 ? first : json(answerBody({ claims: [{ text: "NEW ANSWER", citation_labels: ["P1"] }] }))),
    });
    await ask(user, "first question");
    await ask(user, "second question");
    expect(await screen.findByText("NEW ANSWER")).toBeInTheDocument();
    release(json(slow));
    await new Promise((r) => setTimeout(r, 20));
    expect(screen.queryByText("OLD ANSWER")).not.toBeInTheDocument();
    expect(screen.getByText("NEW ANSWER")).toBeInTheDocument();
  });

  it("a plain search clears an older answer", async () => {
    const { user } = setup();
    await ask(user);
    await screen.findByRole("region", { name: "AI answer" });
    await user.click(screen.getByRole("button", { name: "Search" }));
    await waitFor(() => expect(screen.queryByRole("region", { name: "AI answer" })).not.toBeInTheDocument());
  });
});

describe("answer feedback", () => {
  it("sends helpful, then a reason for not helpful, and reports the result", async () => {
    const { user, fetchImpl } = setup();
    await ask(user);
    const panel = await screen.findByRole("region", { name: "AI answer" });
    await user.click(within(panel).getByRole("button", { name: "Not helpful" }));
    await waitFor(() => expect(panel).toHaveTextContent("Thanks, your rating was saved."));
    await user.selectOptions(within(panel).getByRole("combobox"), "inaccurate");
    const calls = fetchImpl.mock.calls.filter(([u]) => String(u).includes("/feedback"));
    expect(calls.map(([, i]) => bodyOf(i!))).toEqual([{ rating: "not_helpful" }, { rating: "not_helpful", reason: "inaccurate" }]);
    expect(within(panel).getByRole("button", { name: "Not helpful" })).toHaveAttribute("aria-pressed", "true");
  });

  it("a failed rating is reported and the answer stays", async () => {
    const { user } = setup({ "PUT /api/v1/answers/:id/feedback": () => apiError(500, "INTERNAL_ERROR") });
    await ask(user);
    const panel = await screen.findByRole("region", { name: "AI answer" });
    await user.click(within(panel).getByRole("button", { name: "Helpful" }));
    await waitFor(() => expect(panel).toHaveTextContent("Could not save your rating."));
    expect(within(panel).getByText("Vesuvius erupted in 79 AD.")).toBeInTheDocument();
  });
});

describe("parseAnswer", () => {
  it("accepts a valid answer", () => {
    expect(parseAnswer(answerBody()).claims).toHaveLength(2);
  });

  it.each([
    ["javascript: source link", (b: ReturnType<typeof answerBody>) => (b.citations[0].source_url = "javascript:alert(1)")],
    ["answer with no claims", (b: ReturnType<typeof answerBody>) => (b.claims = [])],
    ["uncited claim", (b: ReturnType<typeof answerBody>) => (b.claims[0].citation_labels = [])],
    ["unknown language", (b: ReturnType<typeof answerBody>) => ((b.citations[0] as { language: string }).language = "de")],
    ["abstained and fallback together", (b: ReturnType<typeof answerBody>) => ((b.abstained = true), (b.abstention_reason = "X"), (b.fallback_used = true), (b.fallback_reason = "Y"))],
    ["bad cache status", (b: ReturnType<typeof answerBody>) => ((b as { cache_status: string }).cache_status = "weird")],
  ])("rejects %s", (_name, mutate) => {
    const body = answerBody();
    mutate(body);
    expect(() => parseAnswer(body)).toThrow();
  });

  it("rejects answer text that accompanies an abstention", () => {
    const body = abstainedBody();
    body.answer = "sneaky";
    expect(() => parseAnswer(body)).toThrow();
  });
});
