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
  };
  const DEFAULT_HINT = "Enter to send, Shift+Enter for a new line";

  const state = {
    chatId: null,          // chat shown in the main area
    chats: [],
    streams: new Map(),    // chatId -> AbortController for a running request
    pendingApproval: false,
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
      box.append(head, body);
      this.root.appendChild(box);
      const view = { box, spinner, text, status, result, resultLabel, label: part.label || part.name };
      this.tools.set(part.id, view);
      this.setToolStatus(part.id, part.status || "running", part.output);
      scrollToBottom();
      return view;
    }
    setToolStatus(id, status, output) {
      const v = this.tools.get(id);
      if (!v) return;
      const running = status === "running";
      v.spinner.style.display = running ? "" : "none";
      v.text.textContent = running ? v.label + "..." : v.label;
      v.status.textContent = TOOL_STATES[status] || "";
      v.status.className = "tool-state " + status;
      v.box.dataset.status = status;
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
      li.append(open, del);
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
    state.chatId = null;
    history.replaceState(null, "", location.pathname);
    showEmptyState();
    setPendingApproval(false);
    updateComposer();
    renderChatList();
    els.input.focus();
  }

  async function openChat(id) {
    state.chatId = id;
    renderChatList();
    updateComposer();
    try {
      const chat = await api("/api/chats/" + id);
      if (state.chatId !== id) return;
      renderChat(chat);
    } catch (e) {
      if (state.chatId !== id) return;
      newChat();
    }
    updateComposer();
  }

  function routeFromHash() {
    const m = location.hash.match(/^#\/c\/([0-9a-f]+)$/);
    if (m) openChat(m[1]); else newChat();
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
      case "tool_end": turn.setToolStatus(ev.id, ev.status, ev.output); break;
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
        const chat = await api("/api/chats", { method: "POST" });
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
      : DEFAULT_HINT;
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
  window.addEventListener("hashchange", routeFromHash);

  // ---------------- Start ----------------
  loadConfig();
  loadChats().then(routeFromHash);
  autoGrow();
})();
