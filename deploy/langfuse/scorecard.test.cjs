// Run with node --test, using a Playwright browser and a local, built zh-proxy bundle.
// No user profile or live project required. All requests are fulfilled by test fixtures.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
const { chromium } = require("playwright-core");
const base =
  process.env.LANGFUSE_ZH_PROXY ||
  path.join(require("node:os").homedir(), "services/langfuse-local/zh-proxy");
const config = require("../../evaluations/scorecard.json");
const trace = "b".repeat(32);
const project = "test";
const node = "a".repeat(16);
const session = "session1";
const item = (status, score, max = 10) => ({
  status,
  score,
  max,
  earned: score === null ? 0 : (score * max) / 100,
  graded: score === null ? 0 : max,
});
const detail = {
  status: "provisional",
  scope: "partial",
  gate: "pending",
  score: 65,
  coverage: 0.4,
  graded: 40,
  max: 100,
  items: Object.fromEntries(
    config.sections.flatMap((s) =>
      s.subjects.flatMap((a) => a.questions.map((q) => [q.id, item("pending", null, q.weight)])),
    ),
  ),
  subjects: { quality: item("provisional", 65) },
  sections: { business: item("provisional", 65) },
  sessionId: session,
  index: 1,
};
detail.items["quality.correct"] = {
  ...item("graded", 0),
  observation: node,
  observationName: "chat.turn",
  reason: "<img src=x onerror=alert(1)>",
  action: "核验事实",
};
detail.items["intent.main"] = { ...item("graded", 100, 9), observation: node, observationName: "chat.turn" };
detail.items["intent.context"] = item("na", null, 0);
function fixture(isSession, timing) {
  const d = structuredClone(detail);
  if (timing) {
    d.scope = "timing_only";
    d.score = null;
    d.items["intent.main"] = item("pending", null);
    d.items["quality.correct"] = item("pending", null);
    d.items["latency.first"] = { ...item("graded", 100, 3), observation: node, observationName: "chat.turn" };
  }
  if (isSession)
    d.turns = [
      { ...d, id: trace, low: { "quality.correct": 0 } },
      { id: "c".repeat(32), score: null, scope: "timing_only", timing: 98, low: {} },
    ];
  const score = (name, value, metadata = {}) => ({
    source: "API",
    projectId: project,
    ...(isSession ? { sessionId: session } : { traceId: trace }),
    name,
    metadata: isSession ? JSON.stringify(metadata) : metadata,
    ...(typeof value === "number" ? { value } : { stringValue: value }),
  });
  const scores = [
    score("card_status", "provisional", { card_detail_v1: JSON.stringify(d) }),
    score("card_scope", d.scope),
    score("card_gate", "pending"),
    score("card_coverage", d.coverage),
    score("card_total", 99, { card_validity: "historical" }),
    ...(timing
      ? [score("card_timing_pct", 100), score("card_q_latency.first", 100)]
      : [
          score("card_assessed_pct", 65),
          score("card_q_quality.correct", 0),
          score("card_q_intent.main", 100),
        ]),
  ];
  return { result: { data: { json: isSession ? { id: session, projectId: project, scores } : scores } } };
}
test("session, trace, zero scores, timing-only, stale scores and SPA navigation", async (t) => {
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.setDefaultTimeout(5000);
  let calls = 0;
  let timing = false;
  await page.route("**/*", (route) => {
    const url = new URL(route.request().url());
    if (url.origin !== "http://localhost:3000") return route.abort();
    if (url.pathname.startsWith("/api/trpc/")) {
      calls++;
      return route.fulfill({ json: fixture(url.pathname.includes("sessions."), timing) });
    }
    return route.fulfill({
      contentType: "text/html",
      body:
        '<main><header><div aria-label="Entity metrics">+27</div></header>' +
        '<div data-session-trace-id="' +
        trace +
        '"></div><div data-index="0"><button class="peer"><span><span class="truncate" title="chat.turn">chat.turn</span></span></button></div>' +
        '<section><div aria-label="Entity metrics">1ms</div></section></main>',
    });
  });
  await page.goto("http://localhost:3000/project/test/sessions/" + session);
  for (const type of ["css", "js"]) {
    const content = fs.readFileSync(path.join(base, "public", "ui." + type), "utf8");
    if (type === "js") await page.addScriptTag({ content });
    else await page.addStyleTag({ content });
  }
  assert.match(await page.locator(".vq-summary").innerText(), /整场对话/);
  assert.match(await page.locator(".vq-inline").innerText(), /65/);
  assert.match(await page.locator(".vq-inline").getAttribute("href"), /traces\/b{32}$/);
  await page.getByText("1 轮有低分").click();
  assert.match(await page.locator(".vq-turns").innerText(), /内容正确 0/);
  assert.equal(await page.locator(".vq-turns a:visible").count(), 1);
  await page.getByText("只看有低分的轮次").click();
  assert.match(await page.locator(".vq-turns").innerText(), /仅时延 98/);
  await page.keyboard.press("Escape");
  await page.evaluate(
    (next) => {
      history.pushState({}, "", next);
      dispatchEvent(new PopStateEvent("popstate"));
    },
    "/project/test/traces/" + trace + "?observation=" + node,
  );
  await page.locator(".vq-node").waitFor();
  assert.match(await page.locator(".vq-node").innerText(), /内容正确 0/);
  assert.doesNotMatch(await page.locator(".vq-summary").innerText(), /99/);
  await page.locator(".vq-primary").click();
  assert.equal(await page.locator(".vq-row").count(), 26);
  await page.getByText(/低于 80 分/).click();
  assert.equal(await page.locator(".vq-row:visible").count(), 1);
  assert.match(await page.locator(".vq-row:visible").innerText(), /0 \/ 10/);
  assert.equal(await page.locator(".vq-row img").count(), 0);
  await page.keyboard.press("Escape");
  timing = true;
  await page.locator(".vq-controls button").first().click();
  await page.locator(".vq-inline").filter({ hasText: "仅时延" }).waitFor();
  assert.doesNotMatch(await page.locator(".vq-summary").innerText(), /已评部分|总分/);
  assert.equal(calls, 3);
  assert.deepEqual(errors, []);
});
