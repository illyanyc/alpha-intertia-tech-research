// Shared shell for every dashboard page: theme, the left sidebar, and hash-routed sections.
// Served at /ui/shell.js and loaded in <head>. Builds DOM with createElement only (no HTML strings).
// The sidebar's topic switch filters epochs, rooms, the graph and the Library by research topic (corpus).
// The theme choice lives in this tab's session storage, like the sign-in token.
"use strict";
(() => {
  const THEME_KEY = "research-theme";
  const SVG = "http://www.w3.org/2000/svg";
  const root = document.documentElement;

  function applyTheme(choice) {
    if (choice === "light" || choice === "dark") root.setAttribute("data-theme", choice);
    else root.removeAttribute("data-theme");
  }
  const storedTheme = () => sessionStorage.getItem(THEME_KEY) || "auto";
  applyTheme(storedTheme());

  // Research topic filter (a corpus id, "" = all topics). It lives in the URL (?topic=) and in local storage, so
  // it survives navigation, new tabs and reloads; the URL wins. Only this non-secret preference is kept in local
  // storage; the sign-in token stays in session storage. Pages read Shell.topic() and re-query on Shell.onTopic.
  const TOPIC_KEY = "research-topic";
  const prefs = window.localStorage;
  const urlTopic = () => new URLSearchParams(location.search).get("topic");
  const storedTopic = () => (urlTopic() ?? prefs.getItem(TOPIC_KEY)) || "";
  const topicListeners = [];
  let topicList = [];
  function syncTopicUrl(corpus) {
    const url = new URL(location.href);
    if (corpus) url.searchParams.set("topic", corpus); else url.searchParams.delete("topic");
    if (url.href !== location.href) history.replaceState(history.state, "", url.href);
    for (const a of document.querySelectorAll("a.nav-item")) a.href = topicHref(a.dataset.target, corpus);
  }
  function topicHref(target, corpus) {
    const [path, section] = target.split("#");
    return `${path}${corpus ? "?topic=" + encodeURIComponent(corpus) : ""}#${section}`;
  }
  if (urlTopic() !== null) prefs.setItem(TOPIC_KEY, urlTopic());

  const ICONS = {
    overview: [["rect", { x: 3, y: 3, width: 7, height: 9, rx: 1.5 }], ["rect", { x: 14, y: 3, width: 7, height: 5, rx: 1.5 }],
               ["rect", { x: 14, y: 12, width: 7, height: 9, rx: 1.5 }], ["rect", { x: 3, y: 16, width: 7, height: 5, rx: 1.5 }]],
    epochs: [["path", { d: "M12 3v3M12 18v3M4.6 6.6l2.1 2.1M17.3 15.3l2.1 2.1M3 12h3M18 12h3M4.6 17.4l2.1-2.1M17.3 8.7l2.1-2.1" }],
             ["circle", { cx: 12, cy: 12, r: 3 }]],
    lab: [["path", { d: "M9 3h6M10 3v6.5L4.8 18.2A2 2 0 0 0 6.5 21h11a2 2 0 0 0 1.7-2.8L14 9.5V3" }], ["path", { d: "M7.5 15h9" }]],
    conversations: [["path", { d: "M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z" }]],
    library: [["path", { d: "M4 19.5A2.5 2.5 0 0 1 6.5 17H20V3H6.5A2.5 2.5 0 0 0 4 5.5v14z" }], ["path", { d: "M4 19.5A2.5 2.5 0 0 0 6.5 22H20v-5" }]],
    search: [["circle", { cx: 11, cy: 11, r: 7 }], ["path", { d: "M20 20l-3.5-3.5" }]],
    discovery: [["circle", { cx: 12, cy: 12, r: 9 }], ["path", { d: "M15.5 8.5l-2 5-5 2 2-5z" }]],
    wanted: [["path", { d: "M19 21l-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z" }]],
    ingest: [["path", { d: "M12 3v12M7 10l5 5 5-5" }], ["path", { d: "M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" }]],
    graph: [["circle", { cx: 6, cy: 6, r: 2.5 }], ["circle", { cx: 18, cy: 7, r: 2.5 }], ["circle", { cx: 12, cy: 18, r: 2.5 }],
            ["path", { d: "M8.3 7.1l7.4.0M7.3 8.2l3.6 7.6M16.9 9.2l-3.7 6.6" }]],
    citations: [["path", { d: "M7 7h4v4c0 3-1.5 5-4 6M14 7h4v4c0 3-1.5 5-4 6" }]],
    execution: [["rect", { x: 3, y: 4, width: 18, height: 6, rx: 1.5 }], ["rect", { x: 3, y: 14, width: 18, height: 6, rx: 1.5 }],
                ["path", { d: "M7 7h.01M7 17h.01" }]],
    autonomy: [["path", { d: "M12 3l8 3v6c0 4.5-3.4 8.3-8 9-4.6-.7-8-4.5-8-9V6z" }], ["path", { d: "M9 12l2 2 4-4" }]],
    spend: [["rect", { x: 3, y: 6, width: 18, height: 13, rx: 2 }], ["path", { d: "M3 10h18M7 15h3" }]],
    settings: [["circle", { cx: 12, cy: 12, r: 3 }],
               ["path", { d: "M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z" }]],
    theme: [["circle", { cx: 12, cy: 12, r: 8 }], ["path", { d: "M12 4a8 8 0 0 0 0 16z", fill: "currentColor" }]],
  };

  // [key, label, path, section]. A key appears once; the section is the hash on that page.
  const NAV = [
    [null, [["overview", "Overview", "/", "overview"]]],
    ["Research", [["epochs", "Epochs", "/", "epochs"], ["lab", "Lab", "/", "lab"],
                  ["conversations", "Conversations", "/chat", "conversations"]]],
    ["Knowledge", [["library", "Library", "/library", "documents"], ["search", "Search", "/", "search"],
                   ["discovery", "Discovery", "/", "discovery"], ["wanted", "Wanted", "/library", "wanted"],
                   ["ingest", "Ingest jobs", "/library", "ingest"], ["graph", "Graph", "/graph", "graph"],
                   ["citations", "Citations", "/", "citations"]]],
    ["Operations", [["execution", "Execution and workers", "/", "execution"], ["autonomy", "Autonomy", "/", "autonomy"],
                    ["spend", "Spend and caps", "/", "spend"]]],
    [null, [["settings", "Settings", "/", "settings"]]],
  ];

  function el(tag, attrs, ...kids) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") node.className = v;
      else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? "" : String(v));
    }
    for (const c of kids.flat()) if (c !== null && c !== undefined && c !== false) node.append(c instanceof Node ? c : String(c));
    return node;
  }
  function icon(name) {
    const svg = document.createElementNS(SVG, "svg");
    svg.setAttribute("viewBox", "0 0 24 24"); svg.setAttribute("aria-hidden", "true");
    for (const [tag, attrs] of ICONS[name] || []) {
      const part = document.createElementNS(SVG, tag);
      for (const [k, v] of Object.entries(attrs)) part.setAttribute(k, String(v));
      svg.append(part);
    }
    return svg;
  }

  const badges = {}, items = {};
  const sections = () => Array.from(document.querySelectorAll("[data-section]"));

  // "#epochs" or "#epoch=<id>" -> the section to show; falls back to the page's first section.
  function sectionFromHash() {
    const key = location.hash.replace(/^#/, "").split("=")[0];
    const all = sections();
    if (!all.length) return null;
    const hit = all.find((s) => s.dataset.section === key)
      || all.find((s) => (s.dataset.alias || "").split(" ").includes(key));
    return (hit || all[0]).dataset.section;
  }

  let current = null;
  const listeners = [];
  function show(name) {
    const all = sections();
    if (!all.some((s) => s.dataset.section === name)) return;
    for (const s of all) s.classList.toggle("shown", s.dataset.section === name);
    const changed = current !== name;
    current = name;
    for (const a of Object.values(items)) {
      const [path, section] = a.dataset.target.split("#");
      const active = path === location.pathname && section === name;
      a.classList.toggle("active", active);
      if (active) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    }
    if (changed) { window.scrollTo(0, 0); for (const fn of listeners) fn(name); }
  }
  function route() { const name = sectionFromHash(); if (name) show(name); }

  function themeLabel(choice) { return { auto: "Theme: auto", light: "Theme: light", dark: "Theme: dark" }[choice]; }
  function setTheme(choice) {
    sessionStorage.setItem(THEME_KEY, choice);
    applyTheme(choice);
    const btn = document.getElementById("theme-toggle");
    if (btn) btn.title = themeLabel(choice);
    for (const fn of themeListeners) fn(choice);
  }
  const themeListeners = [];

  function topicSelect() {
    const sel = el("select", { id: "topic-switch", "aria-label": "Research topic", title: "Filter by research topic",
                               onchange: (ev) => setTopic(ev.target.value) },
      el("option", { value: "" }, "All topics"),
      topicList.map((t) => el("option", { value: t.corpus }, t.label + (t.primary ? " (primary)" : ""))));
    sel.value = topicList.some((t) => t.corpus === storedTopic()) ? storedTopic() : "";
    return el("div", { class: "topic-switch" }, el("label", { for: "topic-switch", class: "nav-label" }, "Topic"), sel);
  }
  function setTopic(corpus) {
    prefs.setItem(TOPIC_KEY, corpus || "");
    syncTopicUrl(corpus || "");
    const sel = document.getElementById("topic-switch");
    if (sel && sel.value !== (corpus || "")) sel.value = corpus || "";
    for (const fn of topicListeners) fn(corpus || "");
  }
  // The topics come from /status (one per corpus with an epoch config); call after sign-in.
  async function loadTopics() {
    const token = sessionStorage.getItem("research-token");
    if (!token) return topicList;
    try {
      const res = await fetch("/status", { headers: { Authorization: "Bearer " + token } });
      if (res.ok) topicList = (await res.json()).topics || [];
    } catch (e) { return topicList; }
    const old = document.querySelector(".topic-switch");
    if (old) old.replaceWith(topicSelect());
    return topicList;
  }

  function render() {
    const host = document.getElementById("sidebar");
    if (!host) return;
    const groups = NAV.map(([label, entries]) => el("div", { class: "nav-group" },
      label ? el("div", { class: "nav-label" }, label) : null,
      entries.map(([key, text, path, section]) => {
        const badge = el("span", { class: "nav-badge hidden" });
        const a = el("a", { class: "nav-item", href: topicHref(`${path}#${section}`, storedTopic()), "data-target": `${path}#${section}`,
                            "data-key": key }, icon(key), el("span", { class: "nav-text" }, text), badge);
        items[key] = a; badges[key] = badge;
        return a;
      })));
    const order = ["auto", "light", "dark"];
    host.replaceChildren(
      el("div", { class: "brand" }, el("div", { class: "brand-mark", "aria-hidden": "true" }, "α"),
        el("div", {}, el("div", { class: "brand-name" }, "Alpha Inertia"), el("div", { class: "brand-sub" }, "Research lab"))),
      topicSelect(),
      el("nav", { "aria-label": "Sections" }, groups),
      el("div", { class: "sidebar-foot" },
        el("button", { class: "chip audit-badge", id: "audit-badge", type: "button", title: "Audit log: not checked yet",
          onclick: () => loadAudit(true) }, "Audit …"),
        el("button", { class: "ghost small", id: "theme-toggle", type: "button", title: themeLabel(storedTheme()),
          onclick: () => setTheme(order[(order.indexOf(storedTheme()) + 1) % order.length]) }, icon("theme"), " Theme")));
    for (const [key, v] of Object.entries(pendingBadges)) badge(key, ...v);
    syncTopicUrl(storedTopic());
    route();
    loadAudit(false);
  }

  // Audit-log badge: the writer recomputes the hash chain (click for a fresh check) and reports Slack mirror lag.
  function auditView(s) {
    if (!s.configured) return ["Audit off", "", "The audit writer is not configured (AUDIT_SOCKET unset)"];
    if (!s.reachable) return ["Audit offline", "bad", `Audit writer unreachable (${s.error}); ${s.pending} records pending`];
    const r = s.report, m = s.mirror || {};
    const lines = [r.ok ? "Hash chain verified" : `Hash chain FAILED: ${r.problems.length} problems`,
      `${r.events} events, head #${r.head_seq}, checked ${r.checked_at.slice(0, 19).replace("T", " ")} UTC`,
      `Signed checkpoints: ${r.checkpoints} (last #${r.last_checkpoint_seq}, ${r.unsigned_tail} events after it)`,
      `Rewrite attempts recorded: ${r.conflicts}`,
      m.configured === false ? "Slack mirror: no token yet" : `Slack mirror: ${m.lag ?? "?"} behind` + (m.last_error ? ` (${m.last_error})` : "")];
    for (const p of r.problems.slice(0, 5)) lines.push(`${p.kind}${p.seq != null ? " at #" + p.seq : ""}: ${p.detail}`);
    const tone = !r.ok ? "bad" : (r.conflicts || (m.lag || 0) > 50 || m.last_error ? "warn" : "ok");
    return [r.ok ? `Audit ✓ ${r.head_seq}` : "Audit ✗", tone, lines.join("\n")];
  }
  async function loadAudit(fresh) {
    const b = document.getElementById("audit-badge"), token = sessionStorage.getItem("research-token");
    if (!b || !token) return;
    try {
      const res = await fetch("/chat/audit" + (fresh ? "?fresh=true" : ""), { headers: { Authorization: "Bearer " + token } });
      if (!res.ok) return;
      const [text, tone, title] = auditView(await res.json());
      b.textContent = text; b.title = title; b.className = "chip audit-badge" + (tone ? " " + tone : "");
    } catch (e) { b.textContent = "Audit ?"; }
  }
  setInterval(() => loadAudit(false), 60000);

  const pendingBadges = {};
  function badge(key, text, tone) {
    const b = badges[key];
    if (!b) { pendingBadges[key] = [text, tone]; return; }
    const on = text !== null && text !== undefined && text !== "" && text !== 0;
    b.className = "nav-badge" + (tone ? " " + tone : "") + (on ? "" : " hidden");
    b.textContent = on ? String(text) : "";
  }

  window.addEventListener("hashchange", route);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", render);
  else render();

  window.Shell = {
    show, route, badge, setTheme, theme: storedTheme,
    current: () => current,
    onShow: (fn) => listeners.push(fn),
    onTheme: (fn) => themeListeners.push(fn),
    topic: () => (topicList.length && !topicList.some((t) => t.corpus === storedTopic()) ? "" : storedTopic()),
    topics: () => topicList.slice(),
    setTopic, loadTopics,
    onTopic: (fn) => topicListeners.push(fn),
    go: (name) => { if (location.hash === "#" + name) route(); else location.hash = name; },
  };
})();
