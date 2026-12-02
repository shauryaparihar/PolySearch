import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import axe from "axe-core";
import { describe, expect, it } from "vitest";
import App from "../App";
import { abstainedBody, answerBody, apiError, clientWith, fallbackBody, json, searchResponse } from "../testing/fixtures";

/** Automated checks for the rules a script can verify (names, roles, labels, ids, ARIA use).
 * Colour contrast needs real rendering, so it is checked by eye in a browser instead. */
async function violations(container: HTMLElement) {
  const result = await axe.run(container, { rules: { "color-contrast": { enabled: false } } });
  return result.violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(" ")).join(", ")}`);
}

async function open(answer: () => Response | Promise<Response>) {
  const { client } = clientWith({
    "GET /api/v1/suggestions": () => json({ prefix: "", suggestions: [] }),
    "POST /api/v1/search": () => json(searchResponse()),
    "POST /api/v1/answers": answer,
    "PUT /api/v1/answers/:id/feedback": () => json({}),
  });
  const user = userEvent.setup();
  const { container } = render(<App client={client} />);
  await user.type(screen.getByRole("combobox", { name: "Search query" }), "vesuvius eruption");
  await user.click(screen.getByRole("button", { name: "Answer with AI" }));
  await screen.findAllByTestId("result");
  return { container, user };
}

describe("automated accessibility scan", () => {
  it("the search page with the answer button has no violations", async () => {
    const { container } = render(<App client={clientWith({ "GET /api/v1/suggestions": () => json({ prefix: "", suggestions: [] }) }).client} />);
    expect(await violations(container)).toEqual([]);
  });

  it("an answer with citations, one source open and details open has no violations", async () => {
    const { container, user } = await open(() => json(answerBody()));
    await screen.findByRole("region", { name: "AI answer" });
    await user.click(screen.getAllByRole("button", { name: "Source 1: Vesuvius" })[0]);
    await user.click(screen.getByText("Answer details"));
    expect(await violations(container)).toEqual([]);
  });

  it("the answer after a not-helpful rating (with the reason picker) has no violations", async () => {
    const { container, user } = await open(() => json(answerBody()));
    await screen.findByRole("region", { name: "AI answer" });
    await user.click(screen.getByRole("button", { name: "Not helpful" }));
    await screen.findByRole("combobox", { name: /What was wrong/ });
    expect(await violations(container)).toEqual([]);
  });

  it.each([
    ["abstention", () => json(abstainedBody())],
    ["fallback", () => json(fallbackBody("RAG_DISABLED"))],
    ["error", () => apiError(500, "INTERNAL_ERROR")],
  ])("the %s state has no violations", async (_name, answer) => {
    const { container } = await open(answer);
    await screen.findByRole("region", { name: "AI answer" }).catch(() => screen.findByRole("alert"));
    expect(await violations(container)).toEqual([]);
  });

  it("the loading state has no violations", async () => {
    const { container } = await open(() => new Promise<Response>(() => undefined));
    await screen.findByText(/Writing a cited answer/);
    expect(await violations(container)).toEqual([]);
  });

  it("status text is never colour-only: every state names itself in words", async () => {
    for (const [body, words] of [
      [abstainedBody(), "No answer."],
      [fallbackBody("PROVIDER_ERROR"), "AI answer unavailable."],
    ] as const) {
      const { container, user } = await open(() => json(body));
      expect(await screen.findByText(words)).toBeVisible();
      expect(user).toBeDefined();
      container.ownerDocument.body.innerHTML = "";
    }
  });
});
