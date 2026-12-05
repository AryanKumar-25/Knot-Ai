/* Knot chat UI for Project Nexus. Plain JS, no build step. */
(function () {
  "use strict";

  const els = {
    body: document.body,
    chatList: document.getElementById("chat-list"),
    newChat: document.getElementById("new-chat"),
    modelName: document.getElementById("model-name"),
    messages: document.getElementById("messages"),
    scroller: document.getElementById("scroller"),
    composer: document.getElementById("composer"),
    input: document.getElementById("input"),
    send: document.getElementById("send"),
    hint: document.querySelector(".composer-hint"),
    menu: document.getElementById("menu-button"),
    backdrop: document.getElementById("backdrop"),
    topTitle: document.getElementById("topbar-title"),
    openMemory: document.getElementById("open-memory"),
    memoryState: document.getElementById("memory-state"),
    privateToggle: document.getElementById("private-toggle"),
  };
  const DEFAULT_HINT = "Enter to send, Shift+Enter for a new line";
  const PRIVATE_HINT = "Private chat: Nexus does not read or save memory or history here";
  const REFRESHABLE = { duckduckgo_search: "query", news_headlines: "topic" };

  const state = {
    chatId: null,          // chat shown in the main area
    chats: [],
    streams: new Map(),    // chatId -> AbortController for a running request
    pendingApproval: false,
    private: false,        // private flag of the chat shown (or of the next new chat)
    view: "chat",          // "chat" or "memory"
  };

  // ---------------- Markdown (sanitized) ----------------
  function escapeHtml(text) {
    return String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }
  // Raw HTML written by the model is shown as text, never rendered.
  marked.use({ gfm: true, breaks: false, renderer: { html(token) { return escapeHtml(token.text || token.raw || ""); } } });
  DOMPurify.addHook("afterSanitizeAttributes", (node) => {
    if (node.tagName === "A") {
      node.setAttribute("target", "_blank");
      node.setAttribute("rel", "noopener");
    }
  });
  const PURIFY = {
    FORBID_TAGS: ["img", "style", "form", "input", "button", "iframe", "svg", "math", "video", "audio", "source", "picture"],
    FORBID_ATTR: ["style"],
  };
  if (window.hljs) hljs.configure({ ignoreUnescapedHTML: true });

  function renderMarkdown(target, text) {
    target.innerHTML = DOMPurify.sanitize(marked.parse(text || ""), PURIFY);
    target.querySelectorAll("pre > code").forEach(enhanceCode);
  }

  function enhanceCode(code) {
    const pre = code.parentElement;
    const lang = (code.className.match(/language-([\w+-]+)/) || [])[1] || "";
    if (window.hljs) {
      if (lang && hljs.getLanguage(lang)) {
        code.innerHTML = hljs.highlight(code.textContent, { language: lang }).value;
      } else {
        code.innerHTML = hljs.highlightAuto(code.textContent).value;
      }
    }
    const wrap = document.createElement("div");
    wrap.className = "code-block";
    const head = document.createElement("div");
    head.className = "code-head";
    const name = document.createElement("span");
    name.textContent = lang || "code";
    const copy = document.createElement("button");
    copy.type = "button";
    copy.className = "copy-button";
    copy.textContent = "Copy";
    copy.addEventListener("click", () => copyText(code.textContent, copy));
    head.append(name, copy);
    pre.replaceWith(wrap);
    wrap.append(head, pre);
  }

  async function copyText(text, button) {
    try {
      await navigator.clipboard.writeText(text);
    } catch (_) {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    button.textContent = "Copied";
    setTimeout(() => { button.textContent = "Copy"; }, 1500);
  }

  // ---------------- Small DOM helpers ----------------
  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function nearBottom() {
    const s = els.scroller;
    return s.scrollHeight - s.scrollTop - s.clientHeight < 120;
  }
  function scrollToBottom(force) {
    if (force || nearBottom()) els.scroller.scrollTop = els.scroller.scrollHeight;
  }

  function ageText(epochSeconds) {
    const secs = Math.max(0, Date.now() / 1000 - epochSeconds);
    if (secs < 60) return "under 1 min ago";
    if (secs < 3600) return Math.floor(secs / 60) + " min ago";
    if (secs < 86400) return Math.floor(secs / 3600) + " h ago";
    return Math.floor(secs / 86400) + " d ago";
  }

  // ---------------- Assistant turn view ----------------
  const TOOL_STATES = { done: "Done", declined: "Declined", error: "Error", not_run: "Not run", awaiting: "Waiting for approval" };

  class AssistantTurn {
    constructor(container) {
      this.root = el("div", "turn assistant-msg");
      container.appendChild(this.root);
      this.segment = null;   // active text segment {node, text}
      this.tools = new Map();
      this.renderQueued = false;
      this.cursor = el("span", "cursor");
      this.streaming = false;
    }
    appendText(text) {
      const stick = nearBottom();
      if (!this.segment) {
        const node = el("div", "md");
        this.root.appendChild(node);
        this.segment = { node, text: "" };
      }
      this.segment.text += text;
      if (!this.renderQueued) {
        this.renderQueued = true;
        requestAnimationFrame(() => {
          this.renderQueued = false;
          if (this.segment) this.renderSegment();
          if (stick) scrollToBottom(true);
        });
      }
    }
    renderSegment() {
      renderMarkdown(this.segment.node, this.segment.text);
      if (this.streaming) this.placeCursor();
    }
    placeCursor() {
      let target = this.segment ? this.segment.node : this.root;
      const descend = ["P", "UL", "OL", "LI", "H1", "H2", "H3", "H4", "H5", "H6", "BLOCKQUOTE"];
      while (target.lastElementChild && descend.includes(target.lastElementChild.tagName)) target = target.lastElementChild;
      target.appendChild(this.cursor);
    }
    setStreaming(on) {
      this.streaming = on;
      if (on) this.placeCursor(); else this.cursor.remove();
    }
    closeText() {
      if (this.segment) this.renderSegment();
      this.segment = null;
      this.cursor.remove();
    }
    addText(text) { // finished text (history)
      const node = el("div", "md");
      this.root.appendChild(node);
      renderMarkdown(node, text);
    }
    addTool(part) {
      this.closeText();
      const box = el("div", "callout tool");
      const head = el("button", "tool-head");
      head.type = "button";
      head.setAttribute("aria-expanded", "false");
      const label = el("span", "label", "Tool");
      const spinner = el("span", "spinner");
      const text = el("span", "tool-text");
      const status = el("span", "tool-state");
      const chevron = el("span", "chevron", "+");
      head.append(label, spinner, text, status, chevron);
      const body = el("div", "tool-body");
      body.append(el("span", "label", "Input"), el("pre", "tool-input", formatInput(part.input)));
      const resultLabel = el("span", "label", "Result");
      const result = el("pre", "tool-output");
      body.append(resultLabel, result);
      head.addEventListener("click", () => {
        const open = box.classList.toggle("open");
        head.setAttribute("aria-expanded", String(open));
        chevron.textContent = open ? "-" : "+";
      });
      const headRow = el("div", "tool-head-row");
      const refresh = el("button", "refresh-button", "Refresh");
      refresh.type = "button";
      refresh.title = "Run this again with live data (skips the cache)";
      headRow.append(head, refresh);
      box.append(headRow, body);
      this.root.appendChild(box);
      const view = { box, spinner, text, status, result, resultLabel, refresh, label: part.label || part.name,
                     name: part.name, input: part.input, cache: part.cache || null };
      refresh.addEventListener("click", () => refreshTool(view));
      this.tools.set(part.id, view);
      this.setToolStatus(part.id, part.status || "running", part.output, part.cache);
      scrollToBottom();
      return view;
    }
    setToolStatus(id, status, output, cache) {
      const v = this.tools.get(id);
      if (!v) return;
      if (cache !== undefined) v.cache = cache || null;
      const running = status === "running";
      const cached = status === "done" && v.cache && v.cache.hit;
      v.spinner.style.display = running ? "" : "none";
      v.text.textContent = running ? v.label + "..." : v.label;
      v.status.textContent = cached ? "cached, " + ageText(v.cache.fetched_at) : (TOOL_STATES[status] || "");
      v.status.className = "tool-state " + status + (cached ? " cached" : "");
      v.box.dataset.status = status;
      v.box.classList.toggle("cached", Boolean(cached));
      v.refresh.style.display = cached && REFRESHABLE[v.name] ? "" : "none";
      const hasOutput = output !== undefined && output !== null;
      if (hasOutput) v.result.textContent = output;
      v.result.style.display = hasOutput ? "" : "none";
      v.resultLabel.style.display = hasOutput ? "" : "none";
    }
    addNotice(text) {
      this.closeText();
      const box = el("div", "callout notice");
      box.append(el("span", "label", "Notice"), document.createTextNode(text));
      this.root.appendChild(box);
      scrollToBottom();
    }
    addError(message) {
      this.closeText();
      this.root.appendChild(el("div", "error-line", "Error: " + message));
      scrollToBottom();
    }
    addStopped() {
      this.closeText();
      this.root.appendChild(el("div", "stopped-line", "Stopped."));
    }
    addApproval(ev, chatId) {
      this.closeText();
      const v = this.tools.get(ev.tool_call_id);
      if (v) this.setToolStatus(ev.tool_call_id, "awaiting");
      const card = el("div", "callout approval");
      card.append(el("span", "label", "Approval needed"));
      card.append(el("div", "tool-name", ev.tool));
      card.append(el("div", "task", ev.task));
      const actions = el("div", "approval-actions");
      const approve = el("button", "btn", "Approve");
      const cancel = el("button", "btn secondary", "Cancel");
      approve.type = cancel.type = "button";
      actions.append(approve, cancel);
      card.appendChild(actions);
      this.root.appendChild(card);
      setPendingApproval(true);
      const decide = (approved) => {
        approve.disabled = cancel.disabled = true;
        actions.replaceWith(el("div", "approval-result", approved ? "Approved." : "Cancelled. Nexus was told: User declined."));
        if (v) this.setToolStatus(ev.tool_call_id, approved ? "running" : "declined");
        setPendingApproval(false);
        runStream(chatId, "/api/chats/" + chatId + "/resume", { approved }, this);
      };
      approve.addEventListener("click", () => decide(true));
      cancel.addEventListener("click", () => decide(false));
      scrollToBottom(true);
    }
  }

  function formatInput(input) {
    if (input === undefined || input === null) return "";
    if (typeof input === "string") return input;
    const keys = Object.keys(input);
    if (keys.length === 1 && typeof input[keys[0]] === "string") return input[keys[0]];
    return JSON.stringify(input, null, 2);
  }

  // ---------------- Rendering a whole chat ----------------
  function showEmptyState() {
    els.messages.replaceChildren();
    const empty = el("div", "empty-state");
    empty.append(el("h1", null, "What can Nexus do for you?"), el("p", null, "Ask a question, search the web, check a package, or run code."));
    els.messages.appendChild(empty);
  }

  function addUserTurn(text) {
    els.messages.querySelector(".empty-state")?.remove();
    const turn = el("div", "turn");
    turn.appendChild(el("div", "user-msg", text));
    els.messages.appendChild(turn);
  }

  function renderChat(chat) {
    els.messages.replaceChildren();
    setPendingApproval(false);
    if (!chat.turns.length) { showEmptyState(); return; }
    for (const turn of chat.turns) {
      if (turn.role === "user") { addUserTurn(turn.text); continue; }
      const view = new AssistantTurn(els.messages);
      for (const part of turn.parts) {
        if (part.type === "text") view.addText(part.text);
        else if (part.type === "tool") view.addTool(part);
        else if (part.type === "notice") view.addNotice(part.text);
        else if (part.type === "approval") view.addApproval(part, chat.id);
      }
    }
    scrollToBottom(true);
  }

  // ---------------- API ----------------
  async function api(path, options) {
    const resp = await fetch(path, options);
    if (!resp.ok) throw new Error(await errorText(resp));
    return resp.json();
  }
  async function errorText(resp) {
    try {
      const data = await resp.json();
      if (typeof data.detail === "string") return data.detail;
      return JSON.stringify(data.detail || data);
    } catch (_) {
      return resp.status + " " + resp.statusText;
    }
  }

  async function loadConfig() {
    try {
      const cfg = await api("/api/config");
      els.modelName.textContent = cfg.model;
      els.memoryState.textContent = cfg.memory_enabled ? "on" : "off";
    } catch (_) {
      els.modelName.textContent = "unknown";
    }
  }

  async function loadChats() {
    try { state.chats = await api("/api/chats"); } catch (_) { state.chats = []; }
    renderChatList();
  }

  function renderChatList() {
    els.chatList.replaceChildren();
    if (!state.chats.length) {
      els.chatList.appendChild(el("li", "chat-empty", "No chats yet"));
    }
    for (const chat of state.chats) {
      const li = el("li", "chat-item" + (chat.id === state.chatId ? " active" : ""));
      li.dataset.id = chat.id;
      const open = el("button", "chat-open", chat.title);
      open.type = "button";
      open.title = chat.title;
      open.addEventListener("click", () => { closeSidebar(); location.hash = "#/c/" + chat.id; });
      const del = el("button", "chat-delete", "Delete");
      del.type = "button";
      del.setAttribute("aria-label", "Delete chat: " + chat.title);
      del.addEventListener("click", () => deleteChat(chat));
      li.append(open);
      if (chat.private) li.append(el("span", "chat-tag", "private"));
      li.append(del);
      els.chatList.appendChild(li);
    }
    const current = state.chats.find((c) => c.id === state.chatId);
    els.topTitle.textContent = current ? current.title : "Knot";
  }

  async function deleteChat(chat) {
    if (!confirm('Delete "' + chat.title + '"? This cannot be undone.')) return;
    state.streams.get(chat.id)?.abort();
    try {
      await api("/api/chats/" + chat.id, { method: "DELETE" });
    } catch (e) {
      alert("Could not delete the chat: " + e.message);
      return;
    }
    if (chat.id === state.chatId) newChat();
    await loadChats();
  }

  function newChat() {
    leaveMemoryView();
    state.chatId = null;
    setPrivate(false);
    history.replaceState(null, "", location.pathname);
    showEmptyState();
    setPendingApproval(false);
    updateComposer();
    renderChatList();
    els.input.focus();
  }

  async function openChat(id) {
    leaveMemoryView();
    state.chatId = id;
    renderChatList();
    updateComposer();
    try {
      const chat = await api("/api/chats/" + id);
      if (state.chatId !== id) return;
      setPrivate(chat.private);
      renderChat(chat);
    } catch (e) {
      if (state.chatId !== id) return;
      newChat();
    }
    updateComposer();
  }

  function routeFromHash() {
    if (location.hash === "#/memory") { openMemory(); return; }
    const m = location.hash.match(/^#\/c\/([0-9a-f]+)$/);
    if (m) openChat(m[1]); else newChat();
  }

  // ---------------- Private chat ----------------
  function setPrivate(on) {
    state.private = Boolean(on);
    els.privateToggle.checked = state.private;
    updateComposer();
  }

  els.privateToggle.addEventListener("change", async () => {
    const want = els.privateToggle.checked;
    if (!state.chatId) { setPrivate(want); return; }  // applied when the chat is created
    try {
      await api("/api/chats/" + state.chatId, {
        method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ private: want }),
      });
      setPrivate(want);
      loadChats();
    } catch (e) {
      setPrivate(!want);
      alert("Could not change the private setting: " + e.message);
    }
  });

  // ---------------- Cached tool rows ----------------
  function refreshTool(view) {
    const arg = REFRESHABLE[view.name];
    if (!arg || isGenerating() || state.pendingApproval || !state.chatId) return;
    const value = view.input && typeof view.input === "object" ? (view.input[arg] || "") : "";
    sendMessage("Refresh with live data: " + view.name + ' "' + value + '"');
  }

  // ---------------- Memory view ----------------
  function leaveMemoryView() {
    if (state.view !== "memory") return;
    state.view = "chat";
    els.body.classList.remove("memory-view");
    els.openMemory.classList.remove("active");
  }

  async function openMemory() {
    state.view = "memory";
    state.chatId = null;
    els.body.classList.add("memory-view");
    els.openMemory.classList.add("active");
    els.topTitle.textContent = "Memory";
    renderChatList();
    els.topTitle.textContent = "Memory";
    let data;
    try {
      data = await api("/api/memory");
    } catch (e) {
      els.messages.replaceChildren(el("div", "error-line", "Error: " + e.message));
      return;
    }
    if (state.view !== "memory") return;
    renderMemory(data);
  }

  function renderMemory(data) {
    const page = el("div", "memory-page");
    page.append(el("h1", null, "Memory"));
    page.append(el("p", "memory-intro", "Notes you told Nexus, kept on this computer only. They are added to the prompt " +
      "as data for each new message. Private chats never read or save memory."));

    // On / off
    const sw = el("div", "callout memory-switch");
    sw.append(el("span", "label", "Memory"));
    const swText = el("div", "memory-switch-text", data.enabled
      ? "On. Nexus can read and save notes and search your past chats."
      : "Off. Nexus does not read or save notes or search past chats.");
    const swButton = el("button", "btn secondary", data.enabled ? "Turn off" : "Turn on");
    swButton.type = "button";
    swButton.id = "memory-toggle";
    swButton.addEventListener("click", async () => {
      await api("/api/memory/settings", { method: "PUT", headers: { "Content-Type": "application/json" },
                                          body: JSON.stringify({ enabled: !data.enabled }) });
      loadConfig();
      openMemory();
    });
    sw.append(swText, swButton);
    page.append(sw);

    // Notes
    const head = el("div", "memory-section-head");
    head.append(el("h2", null, "Notes (" + data.notes.length + ")"));
    const actions = el("div", "memory-actions");
    const exportLink = el("a", "btn secondary", "Export JSON");
    exportLink.href = "/api/memory/export";
    exportLink.setAttribute("download", "nexus-notes.json");
    const clearAll = el("button", "btn secondary", "Clear all");
    clearAll.type = "button";
    clearAll.disabled = !data.notes.length;
    clearAll.addEventListener("click", async () => {
      if (!confirm("Delete all " + data.notes.length + " notes? This cannot be undone.")) return;
      await api("/api/memory/notes", { method: "DELETE" });
      openMemory();
    });
    actions.append(exportLink, clearAll);
    head.append(actions);
    page.append(head);

    if (!data.notes.length) {
      page.append(el("p", "memory-empty", 'No notes yet. In a chat, say "remember ..." to add one.'));
    }
    for (const note of data.notes) {
      const card = el("div", "callout note-card");
      card.dataset.id = note.id;
      card.append(el("span", "label", note.kind));
      card.append(el("div", "note-text", note.text));
      const meta = el("div", "note-meta");
      meta.append(el("span", null, "Saved " + new Date(note.created_at * 1000).toLocaleString()));
      const del = el("button", "link-button", "Delete");
      del.type = "button";
      del.setAttribute("aria-label", "Delete note: " + note.text);
      del.addEventListener("click", async () => {
        await api("/api/memory/notes/" + note.id, { method: "DELETE" });
        openMemory();
      });
      meta.append(del);
      card.append(meta);
      page.append(card);
    }

    // Cache stats
    const c = data.stats.cache;
    page.append(el("h2", null, "Tool cache"));
    const stats = el("div", "callout cache-stats");
    stats.append(el("span", "label", "Cache"));
    const grid = el("dl", "stat-grid");
    const items = [
      ["Entries", c.entries], ["Hits", c.hits], ["Misses", c.misses],
      ["Hit rate", (c.hit_rate * 100).toFixed(1) + "%"], ["Size", formatBytes(c.bytes)],
      ["Characters saved", c.chars_saved.toLocaleString()],
    ];
    for (const [k, v] of items) {
      const cell = el("div", "stat");
      cell.append(el("dt", null, k), el("dd", null, String(v)));
      grid.append(cell);
    }
    stats.append(grid);
    stats.append(el("div", "memory-intro", "Search results are reused for 6 hours, news for 15 minutes and PyPI for " +
      "1 hour. Errors and empty results are never cached."));
    const clearCache = el("button", "btn secondary", "Clear cache");
    clearCache.type = "button";
    clearCache.addEventListener("click", async () => { await api("/api/memory/cache", { method: "DELETE" }); openMemory(); });
    stats.append(clearCache);
    page.append(stats);

    els.messages.replaceChildren(page);
    els.scroller.scrollTop = 0;
  }

  function formatBytes(n) {
    if (n < 1024) return n + " B";
    if (n < 1024 * 1024) return (n / 1024).toFixed(1) + " KB";
    return (n / 1024 / 1024).toFixed(1) + " MB";
  }

  // ---------------- Streaming ----------------
  async function runStream(chatId, url, payload, turn) {
    const controller = new AbortController();
    state.streams.set(chatId, controller);
    updateComposer();
    turn.setStreaming(true);
    let status = null;
    try {
      const resp = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
      if (!resp.ok) {
        turn.addError(await errorText(resp));
        return;
      }
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let cut;
        while ((cut = buffer.indexOf("\n\n")) >= 0) {
          const block = buffer.slice(0, cut);
          buffer = buffer.slice(cut + 2);
          for (const line of block.split("\n")) {
            if (!line.startsWith("data: ")) continue;
            const ev = JSON.parse(line.slice(6));
            if (ev.type === "done") status = ev.status;
            handleEvent(ev, turn, chatId);
          }
        }
      }
    } catch (e) {
      if (e.name === "AbortError") status = "stopped";
      else turn.addError(e.message || String(e));
    } finally {
      if (state.streams.get(chatId) === controller) state.streams.delete(chatId);
      turn.setStreaming(false);
      turn.closeText();
      if (status === "stopped") turn.addStopped();
      updateComposer();
      loadChats();
    }
  }

  function handleEvent(ev, turn, chatId) {
    switch (ev.type) {
      case "token": turn.appendText(ev.text); break;
      case "tool_start": turn.addTool({ ...ev, status: "running" }); break;
      case "tool_end": turn.setToolStatus(ev.id, ev.status, ev.output, ev.cache); break;
      case "notice": turn.addNotice(ev.text); break;
      case "approval": turn.addApproval(ev, chatId); break;
      case "error": turn.addError(ev.message); break;
      default: break;
    }
  }

  async function sendMessage(text) {
    let chatId = state.chatId;
    if (!chatId) {
      try {
        const chat = await api("/api/chats", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ private: state.private }),
        });
        chatId = chat.id;
      } catch (e) {
        addUserTurn(text);
        new AssistantTurn(els.messages).addError("Could not create the chat: " + e.message);
        return;
      }
      state.chatId = chatId;
      history.replaceState(null, "", "#/c/" + chatId);
    }
    addUserTurn(text);
    const turn = new AssistantTurn(els.messages);
    scrollToBottom(true);
    loadChats();
    await runStream(chatId, "/api/chats/" + chatId + "/messages", { text }, turn);
  }

  // ---------------- Composer ----------------
  function isGenerating() { return state.chatId !== null && state.streams.has(state.chatId); }

  function setPendingApproval(on) {
    state.pendingApproval = on;
    updateComposer();
  }

  function updateComposer() {
    const generating = isGenerating();
    els.send.textContent = generating ? "Stop" : "Send";
    els.send.classList.toggle("secondary", generating);
    els.send.disabled = !generating && state.pendingApproval;
    els.hint.textContent = state.pendingApproval && !generating
      ? "Approve or cancel the action above before sending a new message"
      : (state.private ? PRIVATE_HINT : DEFAULT_HINT);
    els.composer.classList.toggle("is-private", state.private);
  }

  function autoGrow() {
    els.input.style.height = "auto";
    els.input.style.height = Math.min(els.input.scrollHeight, 220) + "px";
  }

  function stopGenerating() {
    const chatId = state.chatId;
    const controller = state.streams.get(chatId);
    if (!controller) return;
    fetch("/api/chats/" + chatId + "/stop", { method: "POST" }).catch(() => {});
    controller.abort();
  }

  els.composer.addEventListener("submit", (e) => {
    e.preventDefault();
    if (isGenerating()) { stopGenerating(); return; }
    if (state.pendingApproval) return;
    const text = els.input.value.trim();
    if (!text) return;
    els.input.value = "";
    autoGrow();
    sendMessage(text);
  });
  els.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (!isGenerating()) els.composer.requestSubmit();
    }
  });
  els.input.addEventListener("input", autoGrow);

  // ---------------- Sidebar ----------------
  function closeSidebar() { els.body.classList.remove("sidebar-open"); }
  els.menu.addEventListener("click", () => els.body.classList.toggle("sidebar-open"));
  els.backdrop.addEventListener("click", closeSidebar);
  els.newChat.addEventListener("click", () => { closeSidebar(); newChat(); });
  els.openMemory.addEventListener("click", () => { closeSidebar(); location.hash = "#/memory"; });
  window.addEventListener("hashchange", routeFromHash);

  // ---------------- Start ----------------
  loadConfig();
  loadChats().then(routeFromHash);
  autoGrow();
})();
