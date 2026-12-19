// Haico's page. Talks to Rust by console.log lines with a prefix (see shell.rs), and is
// driven back through haico.recv(event).
"use strict";

const IPC = "\u0001haico:";
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

function send(cmd, args = {}) {
  console.log(IPC + JSON.stringify(Object.assign({ cmd }, args)));
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "html") node.innerHTML = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.appendChild(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

// Servo 0.8 paints no caret in an empty field while its native placeholder is shown, so fields get
// no placeholder attribute and their hint is drawn by this wrapper (.hinted in app.css).
function hinted(field, hint) {
  const wrap = el("div", { class: field.tagName === "TEXTAREA" ? "hinted multi" : "hinted", "data-hint": hint }, field);
  syncHint(field);
  return wrap;
}

// Typing is tracked by a document-wide listener; a value set from code needs this call.
function syncHint(field) {
  const wrap = field.parentNode;
  if (wrap && wrap.classList.contains("hinted")) wrap.classList.toggle("filled", field.value !== "");
}

const S = {
  config: null,
  chats: [],
  chat: null,            // the open chat, as the controller sent it; null for a new one
  opts: { server: "", model: "", expert: "", effort: null, tools: [] },
  models: {},            // server name -> { list, error, loading }
  attachments: [],       // { id, name, url }
  filter: "",
  openReasoning: new Set(), // "chatId:index" the user opened by hand; all start collapsed
};

// ---------------------------------------------------------------------------------------
// Events from Rust

window.haico = {
  recv(event) {
    const handler = handlers[event.ev];
    if (handler) handler(event);
    else console.warn("unknown event " + event.ev);
  },
};

const handlers = {
  init(e) {
    S.config = e.config;
    S.chats = e.chats;
    const last = e.config.last || {};
    S.opts = { server: last.server || "", model: last.model || "", expert: last.expert || "", effort: last.effort || null, tools: [...(last.tools || [])] };
    fixOpts();
    renderChatList();
    newChat();
    ensureModels(S.opts.server);
  },
  config(e) {
    S.config = e.config;
    fixOpts();
    S.models = {};
    ensureModels(S.opts.server);
    renderOptions();
  },
  chats(e) {
    S.chats = e.chats;
    renderChatList();
    if (S.chat) {
      const meta = S.chats.find((c) => c.id === S.chat.id);
      if (meta) { S.chat.title = meta.title; $("#chat-title").textContent = meta.title; }
    }
  },
  chat(e) {
    const firstOpen = !S.chat || S.chat.id !== e.chat.id;
    S.chat = e.chat;
    S.opts = { server: e.chat.server, model: e.chat.model, expert: e.chat.expert, effort: e.chat.effort || null, tools: [...(e.chat.tools || [])] };
    fixOpts();
    ensureModels(S.opts.server);
    if (firstOpen) S.pin = null;
    renderChat();
    renderChatList();
    if (e.turn) pinLastQuestion();
    else if (firstOpen) { layoutPin(); scrollToBottom(); }
    else layoutPin();
  },
  msg(e) {
    if (!S.chat || S.chat.id !== e.chat_id) return;
    const stick = !S.pin && nearBottom();
    S.chat.messages[e.index] = e.msg;
    S.chat.context_tokens = e.context_tokens;
    const node = $(`.msg[data-index="${e.index}"]`);
    const fresh = renderMessage(e.msg, e.index);
    if (node) node.replaceWith(fresh); else $("#transcript").appendChild(fresh);
    refreshLastActions();
    renderContext();
    layoutPin();
    if (stick) scrollToBottom();
  },
  busy(e) {
    if (S.chat && S.chat.id === e.chat_id) {
      S.chat.busy = e.busy;
      renderSendButton();
      refreshLastActions();
    }
  },
  models(e) {
    S.models[e.server] = { list: e.models, error: e.error, loading: false };
    if (e.server === S.opts.server) renderOptions();
    if (popoverRefresh) popoverRefresh();
  },
  attachment(e) {
    S.attachments.push({ id: e.id, name: e.name, url: e.url });
    renderAttachments();
    renderSendButton();
  },
  toast(e) { toast(e.text); },
};

// ---------------------------------------------------------------------------------------
// Options: server, model, expert, thinking

function fixOpts() {
  const c = S.config;
  if (!c) return;
  if (!c.servers.some((s) => s.name === S.opts.server)) S.opts.server = c.servers[0] ? c.servers[0].name : "";
  if (!c.experts.some((x) => x.name === S.opts.expert)) S.opts.expert = c.experts[0] ? c.experts[0].name : "";
  renderOptions();
}

function ensureModels(server) {
  if (!server || S.models[server]) return;
  S.models[server] = { list: [], error: null, loading: true };
  send("list_models", { server });
}

function currentModelInfo() {
  const entry = S.models[S.opts.server];
  return entry && entry.list.find((m) => m.id === S.opts.model);
}

function renderOptions() {
  $("#server-label").textContent = S.opts.server || "No server";
  $("#expert-label").textContent = S.opts.expert || "No expert";
  const info = currentModelInfo();
  $("#model-label").textContent = info ? info.name : (S.opts.model || "Server default");
  const bits = [];
  if (info) {
    if (info.params) bits.push(info.params);
    if (info.quant) bits.push(info.quant);
    if (info.context_length) bits.push(formatTokens(info.context_length) + " context");
    if (info.vision) bits.push("vision");
  }
  $("#model-info").textContent = bits.join(" · ");
  const web = $("#web-btn");
  const on = WEB_TOOLS.filter((t) => S.opts.tools.includes(t.name));
  web.classList.toggle("on", on.length > 0);
  web.title = on.length ? "Web tools: " + on.map((t) => t.label).join(", ") : "Web tools off";
  // Only LM Studio says which models reason; other servers' models get the switch either way.
  const server = S.config && S.config.servers.find((s) => s.name === S.opts.server);
  const silent = server && server.kind === "lmstudio" && info && !(info.reasoning && info.reasoning.length);
  const effort = $("#effort-btn");
  effort.classList.toggle("hidden", !!silent);
  effort.classList.toggle("on", !!S.opts.effort && S.opts.effort !== "none");
  const level = EFFORTS.find((e) => e.value === S.opts.effort);
  $("#effort-label").textContent = level ? level.label : "Effort";
  renderContext();
}

const EFFORTS = [
  { value: "none", label: "None", sub: "No thinking" },
  { value: "low", label: "Low" },
  { value: "medium", label: "Medium" },
  { value: "high", label: "High" },
  { value: "xhigh", label: "Extra high" },
];

function renderContext() {
  const info = currentModelInfo();
  const used = S.chat && S.chat.context_tokens;
  const box = $("#ctx");
  if (!info || !info.context_length || !used) { box.classList.add("hidden"); return; }
  const pct = Math.min(100, Math.round((used / info.context_length) * 100));
  box.classList.remove("hidden");
  box.classList.toggle("warn", pct >= 70 && pct < 90);
  box.classList.toggle("full", pct >= 90);
  $("#ctx-fill").style.width = Math.max(pct, 2) + "%";
  $("#ctx-label").textContent = `${pct}% · ${formatTokens(used)} / ${formatTokens(info.context_length)}`;
}

function formatTokens(n) {
  if (n >= 1000000) return (n / 1000000).toFixed(n % 1000000 ? 1 : 0) + "M";
  if (n >= 1000) return Math.round(n / 1000) + "K";
  return String(n);
}

// ---------------------------------------------------------------------------------------
// Sidebar

function renderChatList() {
  const list = $("#chat-list");
  list.textContent = "";
  const q = S.filter.trim().toLowerCase();
  const chats = S.chats.filter((c) => !q || c.title.toLowerCase().includes(q));
  if (!chats.length) {
    list.appendChild(el("div", { class: "list-empty", text: q ? "No chats match." : "No chats yet." }));
    return;
  }
  let group = null;
  for (const chat of chats) {
    const label = dayGroup(chat.updated);
    if (label !== group) {
      group = label;
      list.appendChild(el("div", { class: "group-label", text: label }));
    }
    const item = el("div", {
      class: "chat-item" + (S.chat && S.chat.id === chat.id ? " active" : ""),
      title: chat.title,
      onclick: () => openChat(chat.id),
    },
      el("span", { class: "title", text: chat.title }),
      chat.busy ? el("span", { class: "busy-dot" }) : null,
      el("button", {
        class: "more i-dots-horizontal", title: "More",
        onclick: (ev) => { ev.stopPropagation(); chatMenu(ev.currentTarget, chat.id, item); },
      }),
    );
    list.appendChild(item);
  }
}

function dayGroup(ms) {
  const day = 86400000;
  const today = new Date(); today.setHours(0, 0, 0, 0);
  const t = today.getTime();
  if (ms >= t) return "Today";
  if (ms >= t - day) return "Yesterday";
  if (ms >= t - 7 * day) return "Previous 7 days";
  if (ms >= t - 30 * day) return "Previous 30 days";
  return "Older";
}

function chatMenu(anchor, id, item) {
  const chat = S.chats.find((c) => c.id === id);
  if (!chat) return;
  if (item) item.classList.add("menu-open");
  showMenu(anchor, [
    { icon: "pencil-outline", label: "Rename", onclick: () => renameChat(chat) },
    { icon: "export-variant", label: "Export as Markdown", onclick: () => send("export_chat", { id }) },
    { sep: true },
    { icon: "trash-can-outline", label: "Delete", danger: true, onclick: () => deleteChat(chat) },
  ], { onclose: () => item && item.classList.remove("menu-open") });
}

function renameChat(chat) {
  const input = el("input", { class: "input", value: chat.title, spellcheck: "false" });
  modal("Rename chat", el("div", { class: "field" }, input), [
    { label: "Cancel" },
    { label: "Rename", primary: true, onclick: () => send("rename_chat", { id: chat.id, title: input.value }) },
  ], input);
}

function deleteChat(chat) {
  modal("Delete chat?", el("p", { text: `“${chat.title}” will be deleted for good.` }), [
    { label: "Cancel" },
    {
      label: "Delete", danger: true,
      onclick: () => {
        send("delete_chat", { id: chat.id });
        if (S.chat && S.chat.id === chat.id) newChat();
      },
    },
  ]);
}

function openChat(id) {
  if (S.chat && S.chat.id === id) return;
  send("open_chat", { id });
}

function newChat() {
  S.chat = null;
  const last = (S.config && S.config.last) || {};
  S.opts = { server: last.server || S.opts.server, model: last.model || S.opts.model, expert: last.expert || S.opts.expert, effort: last.effort || null, tools: S.opts.tools };
  fixOpts();
  ensureModels(S.opts.server);
  renderChat();
  renderChatList();
  $("#input").focus();
}

// ---------------------------------------------------------------------------------------
// Transcript

function renderChat() {
  const t = $("#transcript");
  t.textContent = "";
  const chat = S.chat;
  $("#empty").classList.toggle("hidden", !!(chat && chat.messages.length));
  $("#chat-title").textContent = chat ? chat.title : "New chat";
  $("#chat-menu-btn").classList.toggle("hidden", !chat);
  $("#input").parentNode.setAttribute("data-hint", chat ? "Continue this conversation…" : "Ask anything…");
  if (chat) chat.messages.forEach((m, i) => t.appendChild(renderMessage(m, i)));
  refreshLastActions();
  renderSendButton();
  renderOptions();
}

function renderMessage(m, index) {
  return m.role === "user" ? renderUser(m, index) : renderAssistant(m, index);
}

function renderUser(m, index) {
  const node = el("div", { class: "msg user", "data-index": index });
  if (m.images && m.images.length) {
    node.appendChild(el("div", { class: "imgs" }, m.images.map((src) => el("img", { src }))));
  }
  if (m.text.trim()) node.appendChild(el("div", { class: "bubble", html: m.html }));
  node.appendChild(el("div", { class: "actions" },
    el("button", { class: "i-content-copy", title: "Copy", onclick: () => copy(m.text) }),
    el("button", { class: "i-pencil-outline edit-btn hidden", title: "Edit", onclick: () => editUser(node, m) }),
    el("button", { class: "i-refresh regen-btn hidden", title: "Get a reply", onclick: regenerate }),
    deleteButton(index),
  ));
  return node;
}

// Formulas arrive as <span class="math"> holding TeX (see markdown.rs). A streaming reply is
// re-rendered on every token, so typeset ones are kept; the cache starts over when full.
const MATH_CACHE_LIMIT = 1000;
const mathCache = new Map();

// KaTeX draws radicals and stretchy accents as inline <svg>, which Servo does not paint, but
// it does paint SVG images. The images are drawn in the light theme's text color and
// inverted for the dark one (app.css), since an image cannot see the page's colors.
function svgToImg(html) {
  if (!html.includes("<svg")) return html;
  return html.replace(/<svg([^>]*)>([\s\S]*?)<\/svg>/g, (_, attrs, body) => {
    const attr = (name) => (attrs.match(new RegExp(`\\b${name}="([^"]*)"`)) || [])[1];
    const svg = `<svg xmlns="http://www.w3.org/2000/svg"${attrs} fill="#1c1e1d">${body}</svg>`;
    // The wide pieces are cropped by their box; the side they keep is the one they hang from.
    const aspect = attr("preserveAspectRatio") || "";
    const anchor = aspect.includes("xMax") ? "right:0" : aspect.includes("xMid") ? "left:50%;transform:translateX(-50%)" : "left:0";
    const style = [attr("width") && `width:${attr("width")}`, attr("height") && `height:${attr("height")}`, anchor, attr("style")]
      .filter(Boolean).join(";");
    return `<img class="katex-svg" alt="" style="${style}" src="data:image/svg+xml,${encodeURIComponent(svg)}">`;
  });
}

function md(cls, html) {
  const node = el("div", { class: cls, html });
  if (typeof katex === "undefined") return node;
  for (const span of node.querySelectorAll(".math")) {
    const tex = span.textContent;
    const display = span.classList.contains("display");
    const key = (display ? "D" : "I") + tex;
    let out = mathCache.get(key);
    if (out === undefined) {
      try {
        out = svgToImg(katex.renderToString(tex, { displayMode: display, throwOnError: false, output: "html" }));
      } catch (e) {
        out = null;
      }
      if (mathCache.size >= MATH_CACHE_LIMIT) mathCache.clear();
      mathCache.set(key, out);
    }
    // Unparsable TeX stays as the source text.
    if (out !== null) span.innerHTML = out;
  }
  return node;
}

function renderAssistant(m, index) {
  const node = el("div", { class: "msg assistant", "data-index": index });
  const key = (S.chat ? S.chat.id : "") + ":" + index;
  if (m.reasoning_html) {
    const live = m.thinking;
    const open = S.openReasoning.has(key);
    const secs = m.stats && m.stats.thinking_ms ? Math.max(1, Math.round(m.stats.thinking_ms / 1000)) : null;
    const label = live ? "Thinking…" : secs ? `Thought for ${secs}s` : "Thoughts";
    const box = el("div", { class: "reasoning" + (open ? " open" : "") + (live ? " live" : "") },
      el("button", {
        class: "reasoning-head",
        onclick: () => {
          const nowOpen = !box.classList.contains("open");
          box.classList.toggle("open", nowOpen);
          caret.className = "caret " + (nowOpen ? "i-chevron-down" : "i-chevron-right");
          if (nowOpen) S.openReasoning.add(key); else S.openReasoning.delete(key);
        },
      }, el("span", { class: "i-lightbulb-outline" }), el("span", { text: label })),
      md("reasoning-body md", m.reasoning_html),
    );
    const caret = el("span", { class: "caret " + (open ? "i-chevron-down" : "i-chevron-right") });
    box.firstChild.appendChild(caret);
    node.appendChild(box);
  }
  if (m.text.trim()) node.appendChild(md("content md", m.html));
  else if (m.streaming && !m.thinking) node.appendChild(el("div", { class: "typing" }, el("span"), el("span"), el("span")));
  if (m.error) {
    node.appendChild(el("div", { class: "msg-error" }, el("span", { class: "i-alert-circle-outline" }), el("span", { text: m.error })));
  }
  const calls = m.tools || [];
  if (calls.length) {
    node.appendChild(renderTools(calls, key, m));
    node.classList.add("step");
  }
  if (m.stopped) node.appendChild(el("div", { class: "stopped-note", text: "Stopped." }));
  // A message that called tools is a step of the reply; the actions go under its end.
  if (!m.streaming && (!calls.length || m.stopped || m.error)) {
    node.appendChild(el("div", { class: "actions" },
      el("button", { class: "i-content-copy", title: "Copy", onclick: () => copy(m.text) }),
      el("button", { class: "i-refresh regen-btn hidden", title: "Regenerate", onclick: regenerate }),
      deleteButton(index),
      el("span", { class: "stats", text: statsText(m.stats) }),
    ));
  }
  return node;
}

const TOOL_LOOK = {
  web_search: { icon: "magnify", doing: "Searching", done: "Searched" },
  web_get: { icon: "file-document-outline", doing: "Reading", done: "Read" },
  web_fetch: { icon: "text-box-search-outline", doing: "Extracting from", done: "Extracted from" },
};

// The tools the web menu switches, in the order Rust offers them (tools::ALL).
const WEB_TOOLS = [
  { name: "web_search", label: "Search", sub: "Find pages by keywords" },
  { name: "web_get", label: "Read page", sub: "Get a page's whole text" },
  { name: "web_fetch", label: "Extract from page", sub: "The model pulls out just what it asked for" },
];

function renderTools(calls, key, m) {
  const busy = !!(S.chat && S.chat.busy);
  const list = el("div", { class: "tools" });
  calls.forEach((t, i) => {
    const look = TOOL_LOOK[t.name] || { icon: "web", doing: t.name, done: t.name };
    const toolKey = key + ":tool" + i;
    const hasResult = t.result !== null && t.result !== undefined;
    const pending = !hasResult && busy && !m.stopped;
    const verb = pending ? look.doing : hasResult ? (t.error ? look.done + " (failed)" : look.done) : look.done + " (not run)";
    const card = el("div", { class: "tool" + (pending ? " pending" : "") + (t.error ? " failed" : "") + (S.openReasoning.has(toolKey) ? " open" : "") });
    const caret = hasResult ? el("span", { class: "caret " + (card.classList.contains("open") ? "i-chevron-down" : "i-chevron-right") }) : null;
    card.append(...[
      el("button", {
        class: "tool-head", title: t.label,
        onclick: () => {
          if (!hasResult) return;
          const open = !card.classList.contains("open");
          card.classList.toggle("open", open);
          caret.className = "caret " + (open ? "i-chevron-down" : "i-chevron-right");
          if (open) S.openReasoning.add(toolKey); else S.openReasoning.delete(toolKey);
        },
      }, el("span", { class: "i-" + look.icon }), el("span", { class: "tool-verb", text: verb }), el("span", { class: "tool-label", text: t.label }), caret),
      hasResult ? el("div", { class: "tool-body", text: t.result }) : null,
    ].filter(Boolean));
    list.appendChild(card);
  });
  return list;
}

function statsText(s) {
  if (!s) return "";
  const parts = [];
  if (s.model) parts.push(s.model);
  if (s.completion_tokens) parts.push(`${s.completion_tokens} tokens`);
  if (s.tokens_per_sec) parts.push(`${s.tokens_per_sec.toFixed(1)} tok/s`);
  if (s.ttft_ms) parts.push(`${(s.ttft_ms / 1000).toFixed(2)}s to first token`);
  if (s.duration_ms) parts.push(`${durationText(s.duration_ms)} total`);
  return parts.join(" · ");
}

// 8400 → "8.4s", 95000 → "1m 35s".
function durationText(ms) {
  if (ms < 60000) return `${(ms / 1000).toFixed(1)}s`;
  const secs = Math.round(ms / 1000);
  return `${Math.floor(secs / 60)}m ${String(secs % 60).padStart(2, "0")}s`;
}

// Edit and regenerate act on the last exchange only, and not while it is being written.
function refreshLastActions() {
  const busy = !!(S.chat && S.chat.busy);
  const msgs = $$("#transcript .msg");
  $$(".edit-btn, .regen-btn").forEach((b) => b.classList.add("hidden"));
  $$(".del-btn").forEach((b) => b.classList.toggle("hidden", busy));
  if (busy) return;
  const lastUser = msgs.filter((n) => n.classList.contains("user")).pop();
  const lastAssistant = msgs.filter((n) => n.classList.contains("assistant")).pop();
  if (lastUser) $(".edit-btn", lastUser).classList.remove("hidden");
  // Regenerate on the last message: the reply, or a question left unanswered by a delete.
  const last = msgs[msgs.length - 1];
  if (last && (last === lastAssistant || last === lastUser)) {
    const b = $(".regen-btn", last);
    if (b) b.classList.remove("hidden");
  }
}

function editUser(node, m) {
  const area = el("textarea", { spellcheck: "false" });
  area.value = m.text;
  const box = el("div", { class: "edit-box" }, area,
    el("div", { class: "row" },
      el("button", { class: "btn small", text: "Cancel", onclick: () => renderChat() }),
      el("button", {
        class: "btn small primary", text: "Send",
        onclick: () => send("edit_last", { chat_id: S.chat.id, text: area.value, options: S.opts }),
      }),
    ));
  node.replaceWith(box);
  area.focus();
  area.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); send("edit_last", { chat_id: S.chat.id, text: area.value, options: S.opts }); }
    if (ev.key === "Escape") renderChat();
  });
}

// Deletes one message; for a reply that used tools, all of its steps. Not while replying.
function deleteButton(index) {
  return el("button", {
    class: "i-trash-can-outline del-btn", title: "Delete message",
    onclick: () => {
      if (!S.chat || S.chat.busy) return;
      S.pin = null; // the indices below this one shift
      send("delete_message", { chat_id: S.chat.id, index });
    },
  });
}

function regenerate() {
  if (S.chat) send("regenerate", { chat_id: S.chat.id, options: S.opts });
}

function copy(text) {
  send("copy", { text });
  toast("Copied");
}

function nearBottom() {
  const s = $("#scroller");
  return s.scrollHeight - s.scrollTop - s.clientHeight < 120;
}

function scrollToBottom() {
  const s = $("#scroller");
  s.scrollTop = s.scrollHeight;
}

// ---------------------------------------------------------------------------------------
// Scrollbars
//
// Servo draws none (servo#41341), so every scrollable area gets a thin thumb that only shows
// where the area is and how much there is; it takes no clicks. It is shown whenever the
// content overflows. The thumbs sit in the area's parent, laid over the area from outside:
// inside it, Servo counts an absolute box plus the area's padding as scrollable overflow,
// so the thumbs would make the area scroll further than its content.

const SCROLL_AREAS = "#scroller, #chat-list, .code pre, .tool-body, #popover, .modal-body, .list-col, .form-col, textarea.input";
const THUMB_MIN = 24;   // shortest thumb, px
const THUMB_INSET = 3;  // gap between the thumb and the area's edges, px
const THUMB_SIZE = 5;   // thumb thickness, px; keep in step with .sb in app.css

function updateScrollbar(area) {
  let bars = area._sb;
  if (!bars) {
    bars = area._sb = { y: el("div", { class: "sb sb-y" }), x: el("div", { class: "sb sb-x" }) };
    area.addEventListener("scroll", () => updateScrollbar(area));
  }
  const host = area.parentElement;
  if (!host) return;
  if (getComputedStyle(host).position === "static") host.style.position = "relative";
  // The area's padding box, in the host's coordinates.
  const a = area.getBoundingClientRect();
  const h = host.getBoundingClientRect();
  const left = a.left - h.left - host.clientLeft + area.clientLeft;
  const top = a.top - h.top - host.clientTop + area.clientTop;
  for (const axis of ["y", "x"]) {
    const bar = bars[axis];
    if (bar.parentNode !== host) host.appendChild(bar);
    const v = axis === "y";
    const total = v ? area.scrollHeight : area.scrollWidth;
    const view = v ? area.clientHeight : area.clientWidth;
    const scrolled = v ? area.scrollTop : area.scrollLeft;
    if (total - view < 1) { bar.style.display = "none"; continue; }
    const track = view - 2 * THUMB_INSET;
    const length = Math.max(THUMB_MIN, (track * view) / total);
    const along = (v ? top : left) + THUMB_INSET + ((track - length) * scrolled) / (total - view);
    // Along the far edge, across the other axis.
    const across = v ? left + area.clientWidth - THUMB_SIZE - 2 : top + area.clientHeight - THUMB_SIZE - 2;
    const s = bar.style;
    s.display = "block";
    if (v) { s.top = along + "px"; s.height = length + "px"; s.left = across + "px"; }
    else { s.left = along + "px"; s.width = length + "px"; s.top = across + "px"; }
  }
}

let scrollbarsQueued = false;
function updateScrollbars() {
  if (scrollbarsQueued) return;
  scrollbarsQueued = true;
  requestAnimationFrame(() => {
    scrollbarsQueued = false;
    $$(SCROLL_AREAS).forEach(updateScrollbar);
  });
}

function watchScrollbars() {
  // Content changes, opened and closed sections, new areas: all recheck. Only class and
  // `open` attributes are watched, so the thumbs' own style changes do not loop back here.
  new MutationObserver(updateScrollbars).observe(document.body, {
    childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ["class", "open"],
  });
  window.addEventListener("resize", updateScrollbars);
  document.addEventListener("input", updateScrollbars, true); // typing grows a textarea's content
  document.addEventListener("load", updateScrollbars, true); // images changing heights
  updateScrollbars();
}

// After a send the new question moves to the top of the view and the answer grows below it,
// rather than the view chasing the bottom. While the exchange is shorter than the view, a
// spacer under the transcript leaves room for that.
const PIN_GAP = 16;

function pinLastQuestion() {
  const users = $$("#transcript .msg.user");
  const last = users[users.length - 1];
  S.pin = last ? { chatId: S.chat.id, index: last.dataset.index } : null;
  layoutPin();
  if (!last) return scrollToBottom();
  const s = $("#scroller");
  s.scrollTop += last.getBoundingClientRect().top - s.getBoundingClientRect().top - PIN_GAP;
}

function layoutPin() {
  const t = $("#transcript");
  const node = S.pin && S.chat && S.pin.chatId === S.chat.id && $(`.msg[data-index="${S.pin.index}"]`);
  if (!node) { t.style.paddingBottom = ""; return; }
  const msgs = $$("#transcript .msg");
  const below = msgs[msgs.length - 1].getBoundingClientRect().bottom - node.getBoundingClientRect().top;
  const room = $("#scroller").clientHeight - below - PIN_GAP;
  t.style.paddingBottom = Math.max(24, room) + "px";
}

// ---------------------------------------------------------------------------------------
// Composer

function renderSendButton() {
  const b = $("#send");
  const busy = !!(S.chat && S.chat.busy);
  const empty = !$("#input").value.trim() && !S.attachments.length;
  b.className = "send " + (busy ? "stop i-stop" : "i-arrow-up" + (empty ? " disabled" : ""));
  b.title = busy ? "Stop" : "Send (Enter)";
}

function renderAttachments() {
  const box = $("#attachments");
  box.textContent = "";
  for (const a of S.attachments) {
    box.appendChild(el("div", { class: "thumb", title: a.name },
      el("img", { src: a.url }),
      el("button", {
        class: "i-close", title: "Remove",
        onclick: () => {
          S.attachments = S.attachments.filter((x) => x.id !== a.id);
          send("remove_attachment", { id: a.id });
          renderAttachments();
          renderSendButton();
        },
      })));
  }
}

function submit() {
  if (S.chat && S.chat.busy) { send("stop", { chat_id: S.chat.id }); return; }
  const input = $("#input");
  const text = input.value;
  if (!text.trim() && !S.attachments.length) return;
  send("send", {
    chat_id: S.chat ? S.chat.id : null,
    text,
    attachments: S.attachments.map((a) => a.id),
    options: S.opts,
  });
  S.config.last = { server: S.opts.server, model: S.opts.model, expert: S.opts.expert, effort: S.opts.effort, tools: [...S.opts.tools] };
  input.value = "";
  syncHint(input);
  S.attachments = [];
  renderAttachments();
  autosize();
  renderSendButton();
}

function autosize() {
  fitHeight($("#input"), 240);
}

const PROMPT_MAX_HEIGHT = 300; // tallest the expert's system prompt box grows, px (~12 lines)

// Grows a textarea with its text up to `max` px, borders included; past that it scrolls.
function fitHeight(n, max) {
  n.style.height = "auto";
  n.style.height = Math.min(n.scrollHeight + n.offsetHeight - n.clientHeight, max) + "px";
}

// ---------------------------------------------------------------------------------------
// Menus

let popoverClose = null;
let popoverRefresh = null;

function hidePopover() {
  const p = $("#popover");
  if (p.classList.contains("hidden")) return;
  p.classList.add("hidden");
  p.textContent = "";
  popoverRefresh = null;
  const close = popoverClose;
  popoverClose = null;
  if (close) close();
}

// items: { label, sub, icon, checked, danger, badge, onclick } | { sep } | { header } | { note, error }
// An item with `toggle` (true/false) shows a switch, and clicking it keeps the menu open.
function showMenu(anchor, items, opts = {}) {
  hidePopover();
  const p = $("#popover");
  const build = () => {
    p.textContent = "";
    const list = typeof items === "function" ? items() : items;
    if (opts.search) p.appendChild(opts.search);
    for (const it of list) {
      if (it.sep) { p.appendChild(el("div", { class: "menu-sep" })); continue; }
      if (it.header) { p.appendChild(el("div", { class: "menu-label", text: it.header })); continue; }
      if (it.note) { p.appendChild(el("div", { class: "menu-note" + (it.error ? " error" : ""), text: it.note })); continue; }
      const toggle = it.toggle !== undefined;
      p.appendChild(el("button", {
        class: "menu-item" + (it.danger ? " danger" : ""),
        onclick: (ev) => {
          ev.stopPropagation();
          if (toggle) { if (it.onclick) it.onclick(); build(); return; }
          hidePopover();
          if (it.onclick) it.onclick();
        },
      },
        it.icon ? el("span", { class: "mi-icon i-" + it.icon }) : null,
        el("span", { class: "mi-text" }, it.label, ...(it.badges || []).map((b) => el("span", { class: "badge" + (b.grey ? " grey" : ""), text: b.text })),
          it.sub ? el("span", { class: "mi-sub", text: it.sub }) : null),
        toggle ? el("span", { class: "switch" + (it.toggle ? " on" : "") }) : null,
        opts.checks && !toggle ? el("span", { class: "mi-check" + (it.checked ? " i-check" : "") }) : null,
      ));
    }
  };
  build();
  popoverRefresh = () => build();
  popoverClose = opts.onclose || null;
  p.classList.remove("hidden");
  const r = anchor.getBoundingClientRect();
  const w = p.offsetWidth, h = p.offsetHeight;
  let left = opts.alignRight ? r.right - w : r.left;
  left = Math.max(8, Math.min(left, window.innerWidth - w - 8));
  let top = r.bottom + 6;
  if (top + h > window.innerHeight - 8) top = Math.max(8, r.top - h - 6);
  p.style.left = left + "px";
  p.style.top = top + "px";
  if (opts.search) $("input", opts.search).focus();
}

function modelMenu(anchor) {
  const server = S.opts.server;
  ensureModels(server);
  let query = "";
  const search = el("div", { class: "menu-search" }, hinted(el("input", {
    spellcheck: "false",
    oninput: (ev) => { query = ev.target.value.toLowerCase(); popoverRefresh(); },
  }), "Search models"));
  const pick = (id) => { S.opts.model = id; renderOptions(); };
  const items = () => {
    const entry = S.models[server] || { list: [], loading: true };
    const out = [];
    if (!query) {
      out.push({ label: "Server default", sub: "Whatever the server has loaded", icon: "creation-outline", checked: !S.opts.model, onclick: () => pick("") });
      out.push({ sep: true });
    }
    if (entry.loading) out.push({ note: "Loading models…" });
    if (entry.error) out.push({ note: entry.error, error: true });
    const shown = entry.list.filter((m) => !query || m.name.toLowerCase().includes(query) || m.id.toLowerCase().includes(query));
    for (const m of shown) {
      const sub = [m.params, m.quant, m.context_length ? formatTokens(m.context_length) + " ctx" : null].filter(Boolean).join(" · ");
      const badges = [];
      if (m.loaded) badges.push({ text: "loaded" });
      if (m.vision) badges.push({ text: "vision", grey: true });
      out.push({ label: m.name, sub: sub || (m.name !== m.id ? m.id : ""), badges, checked: m.id === S.opts.model, onclick: () => pick(m.id) });
    }
    if (!entry.loading && !entry.error && !shown.length) out.push({ note: "No models." });
    if (!query) {
      out.push({ sep: true });
      out.push({ label: "Refresh list", icon: "refresh", onclick: () => { delete S.models[server]; ensureModels(server); } });
    }
    return out;
  };
  showMenu(anchor, items, { checks: true, alignRight: true, search: (S.models[server] && S.models[server].list.length > 8) ? search : null });
}

function expertMenu(anchor) {
  showMenu(anchor, [
    { header: "Expert" },
    ...S.config.experts.map((x) => ({
      label: x.name, sub: x.system_prompt ? x.system_prompt.slice(0, 60) + (x.system_prompt.length > 60 ? "…" : "") : "No system prompt",
      checked: x.name === S.opts.expert, onclick: () => { S.opts.expert = x.name; renderOptions(); },
    })),
    { sep: true },
    { label: "Edit experts…", icon: "pencil-outline", onclick: () => openSettings("experts") },
  ], { checks: true });
}

function serverMenu(anchor) {
  showMenu(anchor, [
    { header: "Server" },
    ...S.config.servers.map((s) => ({
      label: s.name, sub: s.url, checked: s.name === S.opts.server,
      onclick: () => { S.opts.server = s.name; S.opts.model = ""; ensureModels(s.name); renderOptions(); },
    })),
    { sep: true },
    { label: "Edit servers…", icon: "pencil-outline", onclick: () => openSettings("servers") },
  ], { checks: true });
}

function effortMenu(anchor) {
  const set = (v) => { S.opts.effort = v; renderOptions(); };
  showMenu(anchor, [
    { header: "Reasoning effort" },
    { label: "Model default", sub: "Nothing is sent", checked: !S.opts.effort, onclick: () => set(null) },
    { sep: true },
    ...EFFORTS.map((e) => ({ label: e.label, sub: e.sub, checked: S.opts.effort === e.value, onclick: () => set(e.value) })),
  ], { checks: true, alignRight: true });
}

function toolsMenu(anchor) {
  const flip = (name) => {
    const on = S.opts.tools.includes(name);
    S.opts.tools = on ? S.opts.tools.filter((t) => t !== name) : [...S.opts.tools, name];
    renderOptions();
  };
  showMenu(anchor, () => [
    { header: "Web tools" },
    ...WEB_TOOLS.map((t) => ({
      label: t.label, sub: t.sub, icon: TOOL_LOOK[t.name].icon, toggle: S.opts.tools.includes(t.name), onclick: () => flip(t.name),
    })),
    { sep: true },
    { label: "Search settings…", icon: "cog-outline", onclick: () => openSettings("web") },
  ]);
}

function themeMenu(anchor) {
  const set = (theme) => { S.config.theme = theme; send("set_theme", { theme }); };
  showMenu(anchor, [
    { header: "Theme" },
    { label: "System", checked: S.config.theme === "system", onclick: () => set("system") },
    { label: "Light", checked: S.config.theme === "light", onclick: () => set("light") },
    { label: "Dark", checked: S.config.theme === "dark", onclick: () => set("dark") },
  ], { checks: true });
}

// ---------------------------------------------------------------------------------------
// Modals

let modalClose = null;

function modal(title, body, buttons, focus, wide) {
  const root = $("#modal-root");
  root.textContent = "";
  const close = () => { root.classList.add("hidden"); root.textContent = ""; modalClose = null; };
  const box = el("div", { class: "modal" + (wide ? " wide" : ""), onclick: (ev) => ev.stopPropagation() },
    el("div", { class: "modal-head" }, el("h2", { text: title }), el("button", { class: "icon-btn i-close", onclick: close })),
    el("div", { class: "modal-body" }, body),
    buttons ? el("div", { class: "modal-foot" }, buttons.map((b) => el("button", {
      class: "btn" + (b.primary ? " primary" : "") + (b.danger ? " danger" : ""),
      text: b.label,
      onclick: () => { if (b.onclick && b.onclick() === false) return; close(); },
    }))) : null,
  );
  root.appendChild(box);
  root.classList.remove("hidden");
  root.onclick = close;
  modalClose = close;
  const primary = buttons && buttons.find((b) => b.primary || b.danger);
  if (focus) {
    focus.focus();
    focus.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && primary && focus.tagName === "INPUT") { ev.preventDefault(); if (!primary.onclick || primary.onclick() !== false) close(); }
    });
  }
  return { box, close };
}

function openSettings(tab = "servers") {
  // Edited on a copy; nothing reaches the controller until Save.
  const draft = JSON.parse(JSON.stringify(S.config));
  let current = tab;
  let selServer = Math.max(0, draft.servers.findIndex((s) => s.name === S.opts.server));
  let selExpert = Math.max(0, draft.experts.findIndex((x) => x.name === S.opts.expert));
  const pane = el("div", { class: "settings-pane" });
  const tabs = el("div", { class: "settings-tabs" });
  const wrap = el("div", { class: "settings" }, tabs, pane);

  const field = (label, input, hint) => el("label", { class: "field" }, el("span", { text: label }), input, hint ? el("small", { text: hint }) : null);
  const text = (value, oninput, attrs = {}) => {
    const { placeholder, ...rest } = attrs;
    const i = el("input", Object.assign({ class: "input", spellcheck: "false" }, rest));
    i.value = value == null ? "" : String(value);
    i.addEventListener("input", () => oninput(i.value));
    return placeholder ? hinted(i, placeholder) : i;
  };
  const num = (v, set, float) => text(v, (s) => {
    const t = s.trim();
    const n = float ? parseFloat(t) : parseInt(t, 10);
    set(t === "" || isNaN(n) ? null : n);
  }, { placeholder: "Server default" });
  const seg = (options, value, set) => {
    const box = el("div", { class: "seg" });
    for (const [v, label] of options) {
      box.appendChild(el("button", { class: v === value ? "on" : "", text: label, onclick: () => { set(v); render(); } }));
    }
    return box;
  };

  const renderTabs = () => {
    tabs.textContent = "";
    for (const [id, label, icon] of [["servers", "Servers", "server-outline"], ["experts", "Experts", "account-cog-outline"], ["web", "Web", "web"], ["general", "General", "cog-outline"]]) {
      tabs.appendChild(el("button", { class: "nav-item" + (current === id ? " active" : ""), onclick: () => { current = id; render(); } },
        el("span", { class: "i-" + icon }), el("span", { class: "label", text: label })));
    }
  };

  const listCol = (items, sel, onSelect, onAdd, addLabel) => {
    const col = el("div", { class: "list-col" });
    items.forEach((it, i) => col.appendChild(el("button", { class: "nav-item" + (i === sel ? " active" : ""), onclick: () => onSelect(i) },
      el("span", { class: "label", text: it.name || "(unnamed)" }))));
    col.appendChild(el("button", { class: "nav-item add-btn", onclick: onAdd }, el("span", { class: "i-plus" }), el("span", { class: "label", text: addLabel })));
    return col;
  };

  const renderServers = () => {
    pane.appendChild(listCol(draft.servers, selServer, (i) => { selServer = i; render(); }, () => {
      draft.servers.push({ name: "New server", url: "http://localhost:1234", token: "", kind: "openai" });
      selServer = draft.servers.length - 1;
      render();
    }, "Add server"));
    const s = draft.servers[selServer];
    const form = el("div", { class: "form-col" });
    if (!s) { form.appendChild(el("p", { class: "menu-note", text: "No servers. Add one to start chatting." })); pane.appendChild(form); return; }
    const result = el("span", { class: "test-result" });
    form.append(
      field("Name", text(s.name, (v) => { s.name = v; }, { onchange: () => render() })),
      field("Type", seg([["lmstudio", "LM Studio"], ["openai", "OpenAI-compatible"]], s.kind, (v) => { s.kind = v; }),
        s.kind === "lmstudio" ? "Uses LM Studio's own API for model details: loaded state, vision, reasoning, context size." : "Works with llama.cpp, Ollama, vLLM, OpenRouter, OpenAI and others."),
      field("Base URL", text(s.url, (v) => { s.url = v; }, { placeholder: "http://localhost:1234" }), "Without /v1; it is added for you."),
      field("API token", text(s.token, (v) => { s.token = v; }, { type: "password", placeholder: "None" })),
      el("div", { class: "field-row" },
        el("div", {},
          el("button", { class: "btn small", text: "Test connection", onclick: () => testServer(s, result) }), result),
        el("span", { class: "spacer" }),
        el("button", {
          class: "btn small", text: "Remove server",
          onclick: () => { draft.servers.splice(selServer, 1); selServer = Math.max(0, selServer - 1); render(); },
        })),
    );
    pane.appendChild(form);
  };

  const renderExperts = () => {
    pane.appendChild(listCol(draft.experts, selExpert, (i) => { selExpert = i; render(); }, () => {
      draft.experts.push({ name: "New expert", system_prompt: "" });
      selExpert = draft.experts.length - 1;
      render();
    }, "Add expert"));
    const x = draft.experts[selExpert];
    const form = el("div", { class: "form-col" });
    if (!x) { pane.appendChild(form); return; }
    const prompt = el("textarea", { class: "input", spellcheck: "false" });
    prompt.value = x.system_prompt || "";
    // A fixed-height box showed only the first lines of a long prompt, and with no scrollbars
    // in Servo nothing hinted at the rest; it grows instead and scrolls with a thumb past that.
    const fitPrompt = () => fitHeight(prompt, PROMPT_MAX_HEIGHT);
    prompt.addEventListener("input", () => { x.system_prompt = prompt.value; fitPrompt(); });
    form.append(
      field("Name", text(x.name, (v) => { x.name = v; }, { onchange: () => render() })),
      field("System prompt", hinted(prompt, "You are a helpful assistant.")),
      el("div", { class: "field-row" },
        field("Temperature", num(x.temperature, (v) => { x.temperature = v; }, true)),
        field("Top P", num(x.top_p, (v) => { x.top_p = v; }, true)),
        field("Max tokens", num(x.max_tokens, (v) => { x.max_tokens = v; }, false))),
      el("small", { class: "menu-note", text: "Empty fields leave the setting to the server, so its own per-model settings apply." }),
      el("div", { class: "field-row" }, el("span", { class: "spacer" }),
        draft.experts.length > 1 ? el("button", {
          class: "btn small", text: "Remove expert",
          onclick: () => { draft.experts.splice(selExpert, 1); selExpert = Math.max(0, selExpert - 1); render(); },
        }) : null),
    );
    pane.appendChild(form);
    fitPrompt();
  };

  const renderWeb = () => {
    const form = el("div", { class: "form-col" });
    const s = draft.search;
    form.appendChild(field("Search engine",
      seg([["duckduckgo", "DuckDuckGo"], ["searxng", "SearxNG"], ["tinyfish", "Tinyfish"]], s.engine, (v) => { s.engine = v; })));
    if (s.engine === "searxng") {
      form.appendChild(field("SearxNG URL", text(s.searxng_url, (v) => { s.searxng_url = v; }, { placeholder: "https://searx.example.org" })));
    } else if (s.engine === "tinyfish") {
      form.appendChild(field("Tinyfish API key", text(s.tinyfish_key, (v) => { s.tinyfish_key = v; }, { type: "password" })));
    } else {
      form.appendChild(el("small", { class: "menu-note", text: "No key needed, but DuckDuckGo sometimes answers automated searches with a CAPTCHA." }));
    }
    pane.appendChild(form);
  };

  const renderGeneral = () => {
    const form = el("div", { class: "form-col" });
    form.append(
      field("Theme", seg([["system", "System"], ["light", "Light"], ["dark", "Dark"]], draft.theme, (v) => { draft.theme = v; })),
      field("Largest image to attach (MB)", num(draft.max_image_mb, (v) => { draft.max_image_mb = v || 20; }, false)),
      el("small", { class: "menu-note", text: `Haico ${S.version || ""} · chats and settings live in %APPDATA%\\haico_agent` }),
    );
    pane.appendChild(form);
  };

  const render = () => {
    renderTabs();
    pane.textContent = "";
    if (current === "servers") renderServers();
    else if (current === "experts") renderExperts();
    else if (current === "web") renderWeb();
    else renderGeneral();
  };
  render();

  modal("Settings", wrap, [
    { label: "Cancel" },
    {
      label: "Save", primary: true,
      onclick: () => {
        const names = (list) => list.map((x) => x.name.trim());
        const dup = (list) => names(list).some((n, i, all) => !n || all.indexOf(n) !== i);
        if (dup(draft.servers) || dup(draft.experts)) { toast("Names must be filled in and unique"); return false; }
        draft.servers.forEach((s) => { s.name = s.name.trim(); s.url = s.url.trim(); });
        draft.experts.forEach((x) => { x.name = x.name.trim(); });
        send("save_settings", { config: draft });
      },
    },
  ], null, true);
  $(".modal.wide .modal-body").style.padding = "0";
  $(".modal.wide .modal-body").style.display = "flex";
}

// The draft is tested as it stands, before it is saved.
let pendingTest = null;
function testServer(server, out) {
  out.className = "test-result";
  out.textContent = "Testing…";
  pendingTest = out;
  send("probe_server", { server });
}
handlers.probe = (e) => {
  if (!pendingTest) return;
  pendingTest.className = "test-result " + (e.error ? "error" : "ok");
  pendingTest.textContent = e.error ? e.error : `Connected · ${e.count} model${e.count === 1 ? "" : "s"}`;
  pendingTest = null;
};

// ---------------------------------------------------------------------------------------
// Toasts

function toast(text) {
  const node = el("div", { class: "toast", text });
  $("#toasts").appendChild(node);
  setTimeout(() => node.remove(), text.length > 60 ? 6000 : 2200);
}

// ---------------------------------------------------------------------------------------
// Undo / redo

// Servo keeps no edit history for text fields (Ctrl+Z did nothing), so the page records one:
// the state before each edit, with a run of typing or deleting merged into one step.
const UNDO_LIMIT = 100;   // steps kept per field
const UNDO_MERGE_MS = 1000; // a pause this long ends a typing run
const TEXT_TYPES = new Set(["text", "search", "url", "email", "tel", "password", "number"]);
const undoHistories = new WeakMap();
let undoRestoring = false;

function isTextField(n) {
  return !!n && (n.tagName === "TEXTAREA" || (n.tagName === "INPUT" && TEXT_TYPES.has(n.type)));
}

function fieldSnap(n) {
  return { value: n.value, start: n.selectionStart, end: n.selectionEnd };
}

function fieldHistory(n) {
  let h = undoHistories.get(n);
  // A value that differs from the last one seen was set by the app (e.g. the composer cleared
  // after sending); undoing across it would resurrect unrelated text, so start afresh like browsers.
  if (!h || h.cur.value !== n.value) {
    h = { undo: [], redo: [], cur: fieldSnap(n), kind: "", at: 0, caret: -1, pasting: false };
    undoHistories.set(n, h);
  }
  return h;
}

function undoStep(n, h, redo) {
  const from = redo ? h.redo : h.undo;
  const to = redo ? h.undo : h.redo;
  const snap = from.pop();
  if (!snap) return;
  to.push(fieldSnap(n));
  h.cur = snap;
  h.kind = "";
  n.value = snap.value;
  n.setSelectionRange(snap.start, snap.end);
  // Let the field's own listeners (autosize, chat filter, settings) see the change.
  undoRestoring = true;
  try { n.dispatchEvent(new Event("input", { bubbles: true })); } finally { undoRestoring = false; }
}

function watchUndo() {
  document.addEventListener("keydown", (ev) => {
    const n = ev.target;
    if (!isTextField(n)) return;
    const h = fieldHistory(n);
    // The selection right before this key's edit is where undo should put the caret back.
    h.cur.start = n.selectionStart;
    h.cur.end = n.selectionEnd;
    if (!ev.ctrlKey || ev.altKey || ev.metaKey) return;
    const k = ev.key.toLowerCase();
    if (k === "z" || k === "y") {
      ev.preventDefault();
      undoStep(n, h, k === "y" || ev.shiftKey);
    } else if (k === "v" || k === "x") {
      h.pasting = true;
    }
  }, true);
  document.addEventListener("input", (ev) => {
    const n = ev.target;
    if (undoRestoring || !isTextField(n)) return;
    const h = undoHistories.get(n);
    if (!h) { fieldHistory(n); return; } // edited without a keydown first: no earlier state known
    const kind = h.pasting ? "paste" : n.value.length > h.cur.value.length ? "insert" : "delete";
    const now = Date.now();
    const continues = kind !== "paste" && kind === h.kind && now - h.at < UNDO_MERGE_MS
      && h.cur.start === h.cur.end && h.cur.start === h.caret;
    if (!continues) {
      h.undo.push(h.cur);
      if (h.undo.length > UNDO_LIMIT) h.undo.shift();
    }
    h.redo = [];
    h.cur = fieldSnap(n);
    h.caret = n.selectionEnd;
    h.kind = kind;
    h.at = now;
    h.pasting = false;
  }, true);
}

// ---------------------------------------------------------------------------------------
// Wiring

function wire() {
  document.addEventListener("input", (ev) => syncHint(ev.target), true);
  const input = $("#input");
  input.addEventListener("input", () => { autosize(); renderSendButton(); });
  input.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) { ev.preventDefault(); submit(); }
  });
  input.addEventListener("focus", () => $("#composer").classList.add("focus"));
  input.addEventListener("blur", () => $("#composer").classList.remove("focus"));
  // Stop acts on mousedown: while a reply streams the page re-renders constantly, and Servo
  // can lose the click between the button's mousedown and mouseup.
  $("#send").addEventListener("mousedown", (ev) => {
    if (S.chat && S.chat.busy) { ev.preventDefault(); send("stop", { chat_id: S.chat.id }); }
  });
  $("#send").addEventListener("click", () => { if (!(S.chat && S.chat.busy)) submit(); });
  $("#attach").addEventListener("click", () => send("pick_images"));
  $("#new-chat").addEventListener("click", newChat);
  $("#search").addEventListener("input", (ev) => { S.filter = ev.target.value; renderChatList(); });
  $("#open-settings").addEventListener("click", () => openSettings());
  $("#theme-btn").addEventListener("click", (ev) => { ev.stopPropagation(); themeMenu(ev.currentTarget); });
  $("#model-btn").addEventListener("click", (ev) => { ev.stopPropagation(); modelMenu(ev.currentTarget); });
  $("#expert-btn").addEventListener("click", (ev) => { ev.stopPropagation(); expertMenu(ev.currentTarget); });
  $("#server-btn").addEventListener("click", (ev) => { ev.stopPropagation(); serverMenu(ev.currentTarget); });
  $("#web-btn").addEventListener("click", (ev) => { ev.stopPropagation(); toolsMenu(ev.currentTarget); });
  $("#effort-btn").addEventListener("click", (ev) => { ev.stopPropagation(); effortMenu(ev.currentTarget); });
  $("#chat-menu-btn").addEventListener("click", (ev) => { ev.stopPropagation(); if (S.chat) chatMenu(ev.currentTarget, S.chat.id); });
  $("#collapse").addEventListener("click", () => setSidebar(false));
  $("#expand").addEventListener("click", () => setSidebar(true));
  $("#popover").addEventListener("click", (ev) => ev.stopPropagation());

  document.addEventListener("click", (ev) => {
    hidePopover();
    const copyBtn = ev.target.closest && ev.target.closest(".code-copy");
    if (copyBtn) {
      const code = copyBtn.closest(".code");
      if (code) copy($("pre", code).textContent);
    }
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      if (!$("#popover").classList.contains("hidden")) hidePopover();
      else if (modalClose) modalClose();
      else if (S.chat && S.chat.busy) send("stop", { chat_id: S.chat.id });
    } else if (ev.ctrlKey && (ev.key === "n" || ev.key === "N")) {
      ev.preventDefault();
      newChat();
    } else if (ev.ctrlKey && ev.key === ",") {
      ev.preventDefault();
      openSettings();
    }
  });
  $("#scroller").addEventListener("scroll", hidePopover);
  window.addEventListener("resize", layoutPin);
  watchScrollbars();
  watchUndo();
}

function setSidebar(open) {
  $("#sidebar").classList.toggle("hidden", !open);
  $("#expand").classList.toggle("hidden", open);
  $("#main").style.marginLeft = open ? "0" : "8px";
}

wire();
send("ready");
