// Read the active project's native Langfuse scores using the current browser session.
// No user inputs, outputs, authentication material or audio are requested by this view.
(() => {
  "use strict";
  const labels = /* rubric */ {};
  const gates = { pending: "待评", warning: "需复核", pass: "通过", fail: "不通过" };
  const sources = { human: "人工", llm: "模型", rule: "规则", reference: "参考答案" };
  const id = (s) => typeof s === "string" && /^[a-zA-Z0-9_-]{1,128}$/.test(s);
  const num = (x) => (Number.isFinite(x) ? String(+x.toFixed(2)) : "—");
  const pct = (x) => (Number.isFinite(x) ? num(100 * x) + "%" : "—");
  const tone = (x) =>
    !Number.isFinite(x) ? "neutral" : x < 60 ? "bad" : x < 80 ? "low" : x < 90 ? "ok" : "great";
  const read = (value) => {
    try {
      return typeof value === "string" ? JSON.parse(value) : value;
    } catch {
      return null;
    }
  };
  function el(tag, text, css) {
    const item = document.createElement(tag);
    if (text != null) item.textContent = text;
    if (css) item.className = css;
    item.setAttribute("translate", "no");
    return item;
  }
  function button(text, fn, css) {
    const b = el("button", text, css);
    b.type = "button";
    b.onclick = fn;
    return b;
  }
  function link(text, path, css) {
    const a = el("a", text, css);
    a.href = path;
    return a;
  }
  const mark = (n, label) => el("span", label || num(n), "vq-mark vq-" + tone(n));
  const rated = (x) => Number.isFinite(x?.score);
  function grade(x) {
    if (x?.status === "na") return "不适用";
    if (!rated(x)) return x?.scope === "timing_only" ? "仅时延 " + num(x.timing) : "待评";
    return (x.status === "provisional" ? "暂 " : "") + num(x.score);
  }
  function points(x) {
    if (x.status === "na") return "不计分";
    return (
      (rated(x) ? num(x.earned) + " / " + num(x.graded) : "—") +
      (x.max > x.graded ? "　待评 " + num(x.max - x.graded) + " 分" : "")
    );
  }
  const fromMetadata = (r) => read(r.metadata) || {};
  function address() {
    const m = /^\/project\/([\w-]+)\/(traces|sessions|observations)\/?([\w-]*)\/?$/.exec(location.pathname);
    if (!m) return null;
    const q = new URLSearchParams(location.search);
    const session = m[2] === "sessions";
    const key = session ? "sessionId" : "traceId";
    const entity = (m[2] === "observations" ? "" : m[3]) || q.get(key) || q.get("peek");
    if (!id(entity) || (!session && !/^[a-f0-9]{32}$/.test(entity))) return null;
    return {
      project: m[1],
      session,
      entity,
      key,
      root: "/project/" + m[1],
      route: [m[1], key, entity].join("/"),
    };
  }

  let active;
  async function fetchScores(ctx) {
    const { session, project, entity, key } = ctx;
    const method = session ? "sessions.byIdWithScoresFromEvents" : "events.scoresForTrace";
    const input = encodeURIComponent(JSON.stringify({ json: { projectId: project, [key]: entity } }));
    const r = await fetch("/api/trpc/" + method + "?input=" + input, {
      credentials: "same-origin",
      cache: "no-store",
      signal: ctx.controller.signal,
      redirect: "error",
    });
    if (!r.ok) throw Error("scores");
    const data = (await r.json()).result?.data?.json;
    if (session && (data?.projectId !== project || data.id !== entity)) throw Error("scope");
    const rows = session ? data.scores : data;
    if (!Array.isArray(rows)) throw Error("schema");
    return rows.filter(
      (x) =>
        x.projectId === project &&
        x[key] === entity &&
        x.source === "API" &&
        x.name.startsWith("card_") &&
        x.dataType !== "CORRECTION",
    );
  }

  function questionTable(ctx, body, d) {
    const filters = el("div", null, "vq-filters");
    const grid = el("div", null, "vq-grid");
    const list = [];
    for (const [code, q] of Object.entries(d.items || {})) {
      const subject = code.split(".")[0];
      const row = el("div", null, "vq-row");
      const group = el("div");
      group.append(el("small", labels[subject] || subject), el("strong", labels[code] || code));
      const line = el("div");
      line.append(mark(q.score, grade(q)), el("small", points(q)));
      const why = el("div", null, "vq-why");
      why.append(el("div", (sources[q.source] ? sources[q.source] + " · " : "") + (q.reason || "待复核")));
      if (q.action && rated(q) && q.score < 100) why.append(el("small", "建议先" + q.action));
      const digest = fromMetadata(ctx.status || {}).scorecard_digest;
      if (!ctx.session && /^(asr|tts)\./.test(code) && q.status !== "na" && /^[a-f0-9]{64}$/.test(digest)) {
        why.append(el("small", "本轮标注名　v" + digest.slice(0, 10) + "_" + code));
      }
      if (!ctx.session && id(q.observation)) {
        why.append(link("查看节点 ↗", ctx.root + "/traces/" + ctx.entity + "?observation=" + q.observation));
      }
      row.append(group, line, why);
      grid.append(row);
      list.push({ row, q, code });
    }
    const options = [
      ["全部", () => true],
      ["低于 80 分", (q) => rated(q) && q.score < 80],
      ["有扣分", (q) => rated(q) && q.score < 100],
      ["待评", (q) => q.max > q.graded],
      ["真人听评", (q, k) => /^(asr|tts)\./.test(k) && q.status !== "na"],
      ["不适用", (q) => q.status === "na"],
    ];
    for (const [title, test] of options) {
      const n = list.filter(({ q, code }) => test(q, code)).length;
      const b = button(title + " (" + n + ")", () => {
        for (const el of filters.children) el.setAttribute("aria-pressed", String(el === b));
        for (const { row, q, code } of list) row.hidden = !test(q, code);
      });
      b.setAttribute("aria-pressed", String(title === "全部"));
      b.disabled = n === 0;
      filters.append(b);
    }
    body.append(filters, grid);
  }

  function showDetails(ctx, onlyLow = false) {
    const { d, rows, status } = ctx;
    const dlg = el("dialog", null, "vq vq-drawer");
    const header = el("div", null, "vq-head");
    const heading = el("h2", ctx.title + " · 评分明细");
    dlg.setAttribute("aria-label", heading.textContent);
    header.append(
      heading,
      button("关闭 ×", () => dlg.close()),
    );
    const body = el("div", null, "vq-body");
    const sub = el("div", null, "vq-subjects");
    body.append(el("p", status?.comment || "本条记录还没有逐题摘要。"));
    if (d.readiness === "reviewable")
      body.append(el("p", "关键项已齐，覆盖至少九成。可供复核，仍有待评项。"));
    if (d.critical_pending?.length)
      body.append(el("p", "关键项待评 · " + d.critical_pending.map((k) => labels[k] || k).join("、")));
    if (d.turns?.length) {
      const heading = el("h3", "按轮次查看　");
      body.append(heading);
      const links = el("div", null, "vq-turns");
      const lowFilter = button("只看有低分的轮次", () => {
        onlyLow = !onlyLow;
        filterTurns();
      });
      function filterTurns() {
        lowFilter.setAttribute("aria-pressed", String(onlyLow));
        links.querySelectorAll("[data-low='false']").forEach((a) => (a.hidden = onlyLow));
      }
      for (const [i, t] of d.turns.entries())
        if (id(t.id)) {
          const a = link("第 " + (i + 1) + " 轮", ctx.root + "/traces/" + t.id);
          a.dataset.low = String(Object.keys(t.low || {}).length > 0);
          a.append(
            mark(t.score, grade(t)),
            el("small", "覆盖 " + pct(t.coverage) + " · " + (gates[t.gate] || "待评")),
          );
          for (const [k, v] of Object.entries(t.low || {}))
            a.append(el("small", (labels[k] || k) + " " + num(v), "vq-" + tone(v)));
          links.append(a);
        }
      if (links.querySelector("[data-low='true']")) heading.append(lowFilter);
      filterTurns();
      body.append(links);
    }
    if (d.items) {
      body.append(el("h3", "各科得分"), sub);
      for (const [k, x] of Object.entries(d.subjects || {})) {
        const box = el("div", labels[k] || k);
        box.append(mark(x.score, grade(x)), el("small", points(x)));
        sub.append(box);
      }
      body.append(
        el("h3", "逐题核对"),
        el("p", "分数按百分制显示。下方列出实得分 / 已评满分，待评分另列。未发生且不需要的项目不计分。"),
      );
      questionTable(ctx, body, d);
    }
    const raw = el("details");
    raw.append(el("summary", "全部成绩单记录 · " + rows.length + " 条（含节点、复评和历史记录）"));
    for (const x of rows) {
      const row = el("div", null, "vq-record");
      const display = x.stringValue ?? num(x.value);
      row.append(
        el(
          "strong",
          x.name + "　" + display + (fromMetadata(x).card_validity === "historical" ? " · 历史失效" : ""),
        ),
      );
      if (x.comment) row.append(el("div", x.comment));
      if (!ctx.session && id(x.observationId))
        row.append(link("查看节点", ctx.root + "/traces/" + ctx.entity + "?observation=" + x.observationId));
      raw.append(row);
    }
    body.append(raw);
    dlg.append(header, body);
    dlg.onclose = () => dlg.remove();
    document.body.append(dlg);
    dlg.showModal();
  }

  function render(ctx) {
    const { bar, rows, session, root } = ctx;
    const current = rows.filter((x) => fromMetadata(x).card_validity !== "historical");
    const one = (name) => current.find((x) => x.name === name && !x.observationId);
    const status = (ctx.status = one("card_status"));
    const d = (ctx.d = read(fromMetadata(status || {}).card_detail_v1) || {});
    const value = (key) => one(key)?.value;
    const gate = d.gate ?? one("card_gate")?.stringValue;
    const scope = d.scope ?? one("card_scope")?.stringValue;
    const aggregate =
      scope === "complete" ? value("card_total") : scope === "partial" ? value("card_assessed_pct") : null;
    const score = Object.hasOwn(d, "score") ? d.score : aggregate;
    const coverage = d.coverage ?? value("card_coverage");
    ctx.syncing =
      !!d.items &&
      (aggregate !== score ||
        gate !== one("card_gate")?.stringValue ||
        (Number.isFinite(coverage) && coverage !== value("card_coverage")) ||
        (!session &&
          Object.entries(d.items).some(([code, q]) => rated(q) && value("card_q_" + code) !== q.score)));
    const main = el("div", null, "vq-summary");
    ctx.title = session ? "整场对话" : d.index ? "第 " + d.index + " 轮" : "本轮对话";
    const headline = el("strong", ctx.title);
    main.append(headline);
    if (Number.isFinite(score)) {
      main.append(
        el("span", scope === "complete" ? "总分" : "已评部分"),
        el("b", num(score), "vq-big vq-" + tone(score)),
        el("span", "/ 100"),
      );
    } else
      main.append(
        el("b", scope === "timing_only" ? "仅有时延分 " + num(value("card_timing_pct")) : "暂无质量分"),
      );
    if (Number.isFinite(coverage)) main.append(el("span", "覆盖 " + pct(coverage), "vq-cover"));
    main.append(
      el(
        "strong",
        gates[gate] || "待评",
        gate === "fail" ? "vq-bad" : gate === "pass" ? "vq-great" : "vq-low",
      ),
    );
    if (ctx.syncing) main.append(el("span", "记录同步中，当前显示已保存的摘要", "vq-low"));
    if (d.graded < d.max) main.append(el("span", "已评权重 " + num(d.graded) + " / " + num(d.max)));
    if (session && d.turns?.length) main.append(el("span", d.turns.length + " 轮"));
    const trailing = el("div", null, "vq-controls");
    if (!session && id(d.sessionId)) trailing.append(link("整场 ↗", root + "/sessions/" + d.sessionId));
    trailing.append(button("刷新", () => load(ctx, true)));
    const n = Object.keys(d.items || {}).length;
    trailing.append(
      button(
        n ? "看全部 " + n + " 题" : "查看评分 " + rows.length + " 条",
        () => showDetails(ctx),
        "vq-primary",
      ),
    );
    main.append(trailing);
    const parts = el("div", null, "vq-parts");
    for (const [k, x] of Object.entries(d.sections || {})) {
      const timingOnly = k === "voice" && rated(x) && x.graded === d.subjects?.latency?.graded;
      const box = el("span", timingOnly ? "语音仅评时延" : labels[k] || k);
      box.append(mark(x.score, grade(x)));
      box.title = points(x);
      parts.append(box);
    }
    if (d.items) {
      const loss = Object.entries(d.items)
        .filter(([, q]) => rated(q) && q.score < 100)
        .sort(([, a], [, b]) => b.graded - b.earned - (a.graded - a.earned))[0];
      if (loss)
        parts.append(
          el("span", "优先看 " + (labels[loss[0]] || loss[0]) + " " + num(loss[1].score), "vq-focus"),
        );
      const lowest = d.turns
        ?.map((t, i) => ({ ...t, index: i + 1 }))
        .filter((t) => rated(t) && id(t.id))
        .sort((a, b) => a.score - b.score)[0];
      if (lowest && lowest.score < 100)
        parts.append(
          link("最低 · 第 " + lowest.index + " 轮 " + grade(lowest) + " ↗", root + "/traces/" + lowest.id),
        );
      const count = d.turns?.filter((t) => Object.keys(t.low || {}).length).length;
      if (count) parts.append(button(count + " 轮有低分", () => showDetails(ctx, true), "vq-bad"));
      if (d.asrOnlyCount) parts.append(el("span", "另有 " + d.asrOnlyCount + " 次识别未成轮"));
      if (
        !session &&
        Object.entries(d.items).some(([code, q]) => /^(asr|tts)\./.test(code) && q.max > q.graded)
      )
        parts.append(el("span", "语音待真人听评"));
    }
    const state = one("card_judge_status");
    const model = fromMetadata(
      state || current.find((x) => x.name.startsWith("card_q_") && fromMetadata(x).judge_model) || {},
    ).judge_model;
    if (state || model) {
      const label = el("span", "裁判 · " + [model, state?.stringValue].filter(Boolean).join(" · "));
      label.title = state?.comment || "";
      parts.append(label);
    }
    if (!status) parts.append(el("span", "尚未收到成绩单，稍后刷新"));
    bar.replaceChildren(main, parts);
    ctx.byId = new Map(d.turns?.map((t, i) => [t.id, { ...t, index: i + 1 }]) || []);
    ctx.byNode = new Map();
    for (const [code, q] of Object.entries(d.items || {})) {
      if (!id(q.observation) || !q.observationName || q.status === "na") continue;
      const rows = ctx.byNode.get(q.observationName) || [];
      rows.push({ ...q, code });
      ctx.byNode.set(q.observationName, rows);
    }
    clearBadges();
    mount();
  }

  function clearBadges() {
    document.querySelectorAll(".vq-inline,.vq-node").forEach((n) => n.remove());
  }
  function setBadge(container, key, create) {
    const old = container.querySelector(":scope > .vq-inline");
    if (old && key && old.dataset.vqKey === key) return;
    old?.remove();
    if (!key) return;
    const badge = create();
    badge.classList.add("vq-inline");
    badge.dataset.vqKey = key;
    container.append(badge);
  }
  function mount() {
    const c = active;
    if (!c || !c.bar.hasChildNodes()) return;
    const [anchor, selected] = [
      ...document.querySelectorAll('[aria-label="Entity metrics"]:not([inert])'),
    ].filter((e) => e.getClientRects().length && !e.closest("[aria-hidden=true]"));
    if (!anchor) return;
    if (anchor.parentElement !== c.bar.parentElement) anchor.after(c.bar);
    if (!c.d) return;
    const view = anchor.parentElement.parentElement;
    if (c.session) {
      for (const entry of view.querySelectorAll("[data-session-trace-id]")) {
        const row = entry.querySelector('[class~="group/trace-header"]') || entry;
        const tid = entry.dataset.sessionTraceId;
        const t = c.byId.get(tid);
        setBadge(row, t && tid, () =>
          link(
            "第 " + t.index + " 轮 · " + grade(t) + "　覆盖 " + pct(t.coverage) + " ↗",
            c.root + "/traces/" + tid,
            "vq-" + tone(t.score),
          ),
        );
      }
    } else {
      const oid = new URLSearchParams(location.search).get("observation");
      const old = view.querySelector(".vq-node");
      if (old && (old.dataset.id !== oid || old.previousElementSibling !== selected)) old.remove();
      if (selected && view.contains(selected) && id(oid) && !view.querySelector(".vq-node")) {
        const questions = Object.entries(c.d.items || {}).filter(([, q]) => q.observation === oid);
        if (questions.length) {
          const summary = el("div", null, "vq vq-node");
          summary.dataset.id = oid;
          summary.append(el("strong", "节点分项"));
          for (const [k, q] of questions) {
            const item = mark(q.score, (labels[k] || k) + " " + grade(q));
            item.title = points(q) + " · " + q.reason;
            summary.append(item);
          }
          selected.after(summary);
        }
      }
      // v4.84 renders virtual tree labels, not IDs. Only server-verified unique
      // observations are decorated. The detail link always targets the exact ID.
      const labelsInTree = view.querySelectorAll("[data-index] button.peer span.truncate[title]");
      const counts = new Map();
      for (const label of labelsInTree) counts.set(label.title, (counts.get(label.title) || 0) + 1);
      for (const label of labelsInTree) {
        const records = c.byNode.get(label.title);
        const unique =
          records &&
          counts.get(label.title) === 1 &&
          records.every((q) => q.observation === records[0].observation);
        const row = label.parentElement;
        setBadge(row, unique && records[0].observation, () => {
          const graded = records.filter(rated);
          const max = graded.reduce((a, b) => a + b.graded, 0);
          const score = max ? (100 * graded.reduce((a, b) => a + b.earned, 0)) / max : null;
          const timing = max && graded.every((q) => q.code.startsWith("latency."));
          const partial = graded.length < records.length;
          const prefix = timing
            ? "仅时延 "
            : partial
              ? "已评 " + graded.length + "/" + records.length + " · "
              : "";
          const badge = el(
            "span",
            max ? prefix + num(score) + " 分" : "待评",
            "vq-" + tone(timing ? null : score),
          );
          badge.title = records
            .map((q) => (labels[q.code] || q.code) + " " + grade(q) + " · " + points(q))
            .join("\n");
          return badge;
        });
      }
    }
  }
  async function load(ctx, manual = false) {
    if (ctx.loading) return;
    ctx.loading = true;
    try {
      const rows = await fetchScores(ctx);
      if (ctx !== active) return;
      ctx.rows = rows;
      render(ctx);
    } catch {
      if (ctx !== active) return;
      ctx.d = null;
      clearBadges();
      ctx.bar.replaceChildren(
        el("span", "评分读取失败，请核对访问权限或稍后重试。"),
        button("重试", () => load(ctx, true)),
      );
    } finally {
      ctx.loading = false;
      if (ctx === active) {
        mount();
        clearTimeout(ctx.timer);
        if (manual) ctx.tries = 0;
        const delay = [10000, 20000, 30000, 40000, 50000][ctx.tries++];
        if (delay && (!ctx.status || ctx.syncing)) ctx.timer = setTimeout(() => load(ctx), delay);
      }
    }
  }
  function route() {
    const loc = address();
    if (loc?.route === active?.route) return;
    if (active) {
      active.controller.abort();
      clearTimeout(active.timer);
      active.bar.remove();
      document.querySelector(".vq-drawer")?.close();
      clearBadges();
      active = null;
    }
    if (!loc) return;
    const bar = el("section", null, "vq vq-bar");
    bar.setAttribute("aria-label", "对话质量评分");
    active = { ...loc, bar, tries: 0, controller: new AbortController() };
    load(active);
  }
  let frame = 0;
  function sync() {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      route();
      mount();
    });
  }
  new MutationObserver(sync).observe(document.body, {
    subtree: true,
    childList: true,
    attributes: true,
    attributeFilter: ["title", "data-session-trace-id"],
  });
  window.addEventListener("popstate", sync);
  window.addEventListener("pageshow", sync);
  sync();
})();
