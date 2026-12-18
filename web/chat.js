/* Cascade chat — same-origin /ui-api, SSE streaming, no client-side key. */
(() => {
  "use strict";

  const $ = (s, r = document) => r.querySelector(s);
  const els = {
    messages: $("#messages"),
    empty: $("#empty"),
    input: $("#input"),
    form: $("#composer"),
    send: $("#sendBtn"),
    stop: $("#stopBtn"),
    stats: $("#stats"),
    max: $("#maxTokens"),
    maxOut: $("#maxOut"),
    temp: $("#temperature"),
    tempOut: $("#tempOut"),
    clear: $("#clearBtn"),
    conn: $(".conn"),
    connText: $("#connText"),
  };

  const ENDPOINT = "/ui-api/v1/chat/completions";
  const MODELS = "/ui-api/v1/models";
  const chatText = window.CascadeChatText;
  if (!chatText) throw new Error("chat-text.js 未加载，无法安全处理对话内容");
  const state = {
    messages: [],
    controller: null,
    busy: false,
    lastStats: "",
    session: 0,
  };

  /* ---------------- side drawer: 3s idle auto-collapse ---------------- */
  const sideToggle = $("#sideToggle");
  let sideOpen = false;
  let sideTimer = 0;
  function setSide(open) {
    sideOpen = open;
    document.body.classList.toggle("side-open", open);
    sideToggle.setAttribute("aria-expanded", String(open));
    sideToggle.textContent = open ? "收起" : "参数";
    clearTimeout(sideTimer);
    if (open) sideTimer = setTimeout(() => setSide(false), 3000);
  }
  const pokeSide = () => {
    if (!sideOpen) return;
    clearTimeout(sideTimer);
    sideTimer = setTimeout(() => setSide(false), 3000);
  };
  ["mousemove", "mousedown", "keydown", "wheel", "touchstart", "scroll"].forEach((ev) =>
    window.addEventListener(ev, pokeSide, { passive: true })
  );
  sideToggle.addEventListener("click", () => setSide(!sideOpen));
  setSide(true);

  /* ---------------- settings ---------------- */
  const saved = (() => {
    try {
      const v = JSON.parse(localStorage.getItem("cascade-chat") || "{}");
      return v && typeof v === "object" ? v : {};
    } catch {
      return {};
    }
  })();
  const restoreNumber = (el, raw) => {
    const n = Number(raw);
    if (!Number.isFinite(n)) return;
    const min = Number(el.min);
    const max = Number(el.max);
    const clamped = Math.min(
      Number.isFinite(max) ? max : n,
      Math.max(Number.isFinite(min) ? min : n, n)
    );
    el.value = String(clamped);
  };
  restoreNumber(els.max, saved.max);
  restoreNumber(els.temp, saved.temp);
  const syncSettings = () => {
    els.maxOut.textContent = els.max.value;
    els.tempOut.textContent = Number(els.temp.value).toFixed(1);
    try {
      localStorage.setItem(
        "cascade-chat",
        JSON.stringify({ max: els.max.value, temp: els.temp.value })
      );
    } catch {
      // 隐私模式或企业策略可能禁用存储；设置仍在当前页面生效。
    }
  };
  els.max.addEventListener("input", syncSettings);
  els.temp.addEventListener("input", syncSettings);
  syncSettings();

  /* ---------------- health ---------------- */
  fetch(MODELS, { headers: { Accept: "application/json" } })
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
    .then(() => {
      els.conn.classList.add("online");
      els.connText.textContent = "已连接";
    })
    .catch(() => {
      els.conn.classList.add("offline");
      els.connText.textContent = "连接失败";
    });

  /* ---------------- markdown-lite ---------------- */
  const escapeHtml = (s) =>
    s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");

  function renderMarkdown(text) {
    const lines = String(text).split("\n");
    let out = "";
    let prose = [];
    let code = null;
    let fence = null;
    let lang = "";

    const flushProse = () => {
      if (!prose.length) return;
      const html = escapeHtml(prose.join("\n"))
        .replace(/`([^`\n]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
      out += html
        .split(/\n{2,}/)
        .map((p) => (p.trim() ? `<p>${p.replace(/\n/g, "<br>")}</p>` : ""))
        .join("");
      prose = [];
    };

    for (const line of lines) {
      const m = /^( {0,3})(`{3,}|~{3,})(.*)$/.exec(line);
      // 与 chat-text.js 一致：反引号围栏 info string 不能含反引号。
      const fenceOk = m && !(m[2][0] === "`" && m[3].includes("`"));
      if (code === null) {
        if (fenceOk) {
          flushProse();
          code = [];
          fence = { char: m[2][0], len: m[2].length };
          lang = (m[3] || "").trim();
        } else {
          prose.push(line);
        }
      } else if (
        m &&
        m[2][0] === fence.char &&
        m[2].length >= fence.len &&
        m[3].trim() === ""
      ) {
        out += `<pre data-lang="${escapeHtml(lang)}"><code>${escapeHtml(code.join("\n"))}</code></pre>`;
        code = null;
        fence = null;
        lang = "";
      } else {
        code.push(line);
      }
    }
    if (code !== null) {
      out += `<pre data-lang="${escapeHtml(lang)}"><code>${escapeHtml(code.join("\n"))}</code></pre>`;
    }
    flushProse();
    return out || "";
  }

  /* ---------------- rendering ---------------- */
  function addMessage(role, content, pending = false) {
    const wrap = document.createElement("div");
    wrap.className = `msg ${role}${pending ? " pending" : ""}`;
    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = role === "user" ? "ME" : "AI";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    const label = document.createElement("div");
    label.className = "role";
    label.textContent = role === "user" ? "你" : "Cascade";
    const body = document.createElement("div");
    body.className = "content";
    if (role === "user") {
      body.textContent = content;
    } else {
      body.innerHTML = renderMarkdown(content);
    }
    bubble.append(label, body);
    wrap.append(avatar, bubble);
    els.messages.appendChild(wrap);
    if (els.empty) els.empty.style.display = "none";
    return { wrap, body };
  }

  function nearBottom() {
    const el = els.messages;
    return el.scrollHeight - el.scrollTop - el.clientHeight < 120;
  }
  function scrollToBottom(force = false) {
    if (force || nearBottom()) {
      els.messages.scrollTop = els.messages.scrollHeight;
    }
  }

  /* ---------------- UI state ---------------- */
  function setBusy(v) {
    state.busy = v;
    els.send.disabled = v;
    els.stop.hidden = !v;
    els.input.disabled = v;
    if (!v) els.input.focus();
  }

  function clearChat() {
    // Invalidate the old request before aborting; its catch/finally may run
    // after a new send has already installed a different controller.
    const controller = state.controller;
    const oldRid = state.lastRequestId;
    state.session += 1;
    state.controller = null;
    if (controller) controller.abort();
    // 显式取消远端请求：旧请求的 catch 因 active() 为 false 直接 return，
    // 不会执行 cancelRemote，必须在这里补一次。
    cancelRemoteById(oldRid);
    state.lastRequestId = "";
    state.messages = [];
    els.messages.querySelectorAll(".msg").forEach((n) => n.remove());
    if (els.empty) els.empty.style.display = "";
    els.stats.textContent = "";
    state.lastStats = "";
    els.input.value = "";
    els.input.style.height = "auto";
    setBusy(false);
  }

  // clearChat 里也能触发：不依赖 active()，直接用 state 里存的 rid。
  function cancelRemoteById(rid) {
    if (!rid) return;
    fetch(`/ui-api/v1/requests/${encodeURIComponent(rid)}/abort`, {
      method: "POST",
      keepalive: true,
    }).catch(() => {});
  }

  function isCurrentRequest(session, controller) {
    return state.session === session && state.controller === controller;
  }

  /* ---------------- streaming send ---------------- */
  async function send(text) {
    text = text.trim();
    if (!text || state.busy) return;
    // 只有明确要求“对话模板/对话格式/transcript 模板”时才豁免；
    // 普通解释 role 的请求仍然做角色泄漏清理。
    const allowRoleText =
      /(对话模板|对话格式|聊天模板|dialogue template|transcript template)/i.test(text) ||
      /(生成|写|给出|generate|write).{0,32}(user|assistant).{0,32}(示例|模板|example|template)/i.test(text);

    // A new turn invalidates any previous async task even if its abort is
    // delivered late (clear -> immediate resend is the common race).
    state.session += 1;
    const session = state.session;
    const controller = new AbortController();
    const active = () => isCurrentRequest(session, controller);

    state.messages.push({ role: "user", content: text });
    addMessage("user", text);
    els.input.value = "";
    els.input.style.height = "auto";
    scrollToBottom(true);

    const assistant = addMessage("assistant", "", true);
    let content = "";
    let chunks = 0;
    let ttft = 0;
    const t0 = performance.now();
    state.controller = controller;
    setBusy(true);
    els.stats.textContent = "思考中…";

    // 定义在 try 之外：catch/finally 也要能调用；const 是块级作用域，
    // 放在 try 内会导致停止/异常路径 ReferenceError。
    // 客户端预生成 rid：即使响应头还没到，clearChat/stop 也能取消远端。
    const clientRid =
      typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? `web-${crypto.randomUUID()}`
        : `web-${Date.now().toString(36)}${Math.random().toString(36).slice(2)}`;
    state.lastRequestId = clientRid;
    let requestId = clientRid;
    const cancelRemote = () => {
      // abort 只断开本地 SSE；必须显式通知服务端释放调度槽，否则幽灵
      // 请求会继续生成到 max_tokens。失败仅记录，不影响本地收尾。
      if (!requestId) return;
      fetch(`/ui-api/v1/requests/${encodeURIComponent(requestId)}/abort`, {
        method: "POST",
        keepalive: true,
      }).catch(() => {});
    };

    const finalizeContent = (text) => {
      if (allowRoleText) return text;
      // 分片扫描可能错过跨 delta 拼出的角色行，收尾必须再扫一次全文。
      const finalLeak = chatText.cutRoleLeak(text);
      return finalLeak.stopped ? finalLeak.text : text;
    };

    // 注意：send 开始时 state.lastRequestId 可能还是上一次的 rid，
    // 不能在这里取消；真正的取消在 clearChat 里做。

    try {
      const resp = await fetch(ENDPOINT, {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify({
          model: "cascade",
          request_id: clientRid,
          messages: [
            {
              role: "system",
              content:
                "你是 Cascade 助手。请用中文直接回答用户的问题；不要续写对话、不要模拟用户，也不要输出 User: / Assistant: 这类角色标记。",
            },
            ...state.messages,
          ],
          max_tokens: Number(els.max.value),
          temperature: Number(els.temp.value),
          stop: [],  // 角色标记由 fence-aware 客户端清理；服务端 stop 会误伤代码块
          stream: true,
        }),
        signal: controller.signal,
      });

      const headerRid = resp.headers.get("x-request-id");
      if (!resp.ok) {
        // 服务端可能已注册请求；即使 HTTP 错误也要显式取消，避免后台继续生成。
        cancelRemoteById(headerRid || clientRid);
        const detail = await resp.text().catch(() => "");
        throw new Error(`HTTP ${resp.status}${detail ? ` · ${detail.slice(0, 180)}` : ""}`);
      }
      if (!active()) {
        cancelRemoteById(headerRid || clientRid);
        return;
      }
      if (!resp.body) {
        cancelRemoteById(headerRid || clientRid);
        throw new Error("当前浏览器不支持流式响应");
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let pendingCR = "";
      let done = false;
      let sawDone = false;
      let stoppedByLeak = false;
      let finishReason = "";

      let lastPaint = 0;
      const paint = () => {
        assistant.body.innerHTML = renderMarkdown(
          allowRoleText ? content : chatText.trimPartialRoleTail(content)
        );
        scrollToBottom();
        lastPaint = performance.now();
      };

      const handleEvent = (event) => {
        const dataLines = [];
        for (const line of event.split("\n")) {
          if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
        }
        const payload = dataLines.join("\n").trim();
        if (!payload) return;
        if (payload === "[DONE]") { sawDone = true; done = true; return; }
        let chunk;
        try {
          chunk = JSON.parse(payload);
        } catch {
          // 心跳/注释类 data 忽略；看起来是 JSON 却解析失败则中止，
          // 不能静默丢弃 delta 后仍把截断回答当完整内容。
          if (/^[\[{]/.test(payload)) throw new Error("invalid SSE data");
          return;
        }
        if (chunk.error) {
          const err = new Error(chunk.error.message || "engine error");
          err.engineError = true;
          throw err;
        }
        const choice = chunk.choices?.[0];
        if (choice?.finish_reason) finishReason = choice.finish_reason;
        const delta = choice?.delta?.content || "";
        if (!delta) return;
          if (!ttft) ttft = performance.now() - t0;
          content += delta;
          chunks += 1;
          // 基座模型可能续写角色标记；只检查代码围栏外的完整行首标记。
          // 只在新行/角色词/周期性检查时扫描全文，配合 paint 节流，
          // 避免每个 token 都做 O(n) 扫描 + 全量 Markdown 重渲染。
          const scanNeeded =
            chunks === 1 ||
            chunks % 8 === 0 ||
            /[\r\n]/.test(delta) ||
            /(user|assistant|用户|助手|系统)/i.test(delta);
          const leak = allowRoleText
              ? { text: content, stopped: false }
              : scanNeeded
                ? chatText.cutRoleLeak(content)
                : { text: content, stopped: false };
          if (leak.stopped) {
            content = leak.text;
            paint();
            cancelRemote();
            stoppedByLeak = true;
            controller.abort();
            done = true;
            return;
          }
          if (chunks === 1 || performance.now() - lastPaint >= 50) paint();
          const elapsed = (performance.now() - t0) / 1000;
          state.lastStats =
            `TTFT ${Math.round(ttft)}ms · ${chunks} chunks · ${elapsed.toFixed(1)}s`;
        els.stats.textContent = state.lastStats;
      };

      while (!done) {
        const { value, done: eof } = await reader.read();
        if (!active()) return;
        if (eof) break;
        buffer += pendingCR + decoder.decode(value, { stream: true });
        pendingCR = "";
        // 末尾孤立的 \r 先扣留，等下一 chunk 的 \n 组成 CRLF；其余
        // CRLF/CR/LF 全部归一化为 LF，兼容 SSE 的混合换行边界。
        if (buffer.endsWith("\r")) {
          pendingCR = "\r";
          buffer = buffer.slice(0, -1);
        }
        buffer = buffer.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
        let idx;
        while ((idx = buffer.indexOf("\n\n")) >= 0) {
          const event = buffer.slice(0, idx).trim();
          buffer = buffer.slice(idx + 2);
          handleEvent(event);
          if (done) break;
        }
      }

      // 刷新 TextDecoder 内部的不完整 UTF-8 序列；最后一段即使没有
      // \n\n 也要尝试处理，避免末尾字符/事件静默丢失。
      buffer += pendingCR + decoder.decode();
      buffer = buffer.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
      if (!done && buffer.trim()) handleEvent(buffer.trim());

      if (!sawDone && !stoppedByLeak) {
        // 代理/网络在 SSE 中途干净断开（无 [DONE]）：不能把截断内容当完整回答。
        throw new Error("stream ended before [DONE]");
      }
      if (!active()) return;
      content = finalizeContent(
        chatText.cutTrailingPartialRole(content, finishReason === "length").trimEnd()
      );
      assistant.wrap.classList.remove("pending");
      assistant.body.innerHTML = renderMarkdown(content);
      if (!content.trim()) {
        assistant.body.innerHTML = '<div class="error-box">模型没有返回内容，请重试。</div>';
      } else {
        state.messages.push({ role: "assistant", content });
      }
    } catch (err) {
      if (!active()) return;
      assistant.wrap.classList.remove("pending");
      if (err.name === "AbortError") {
        content = finalizeContent(
          chatText.cutTrailingPartialRole(content, true).trimEnd()
        );
        if (content) {
          assistant.body.innerHTML = renderMarkdown(content);
          state.messages.push({ role: "assistant", content });
        } else {
          assistant.body.innerHTML = '<div class="error-box">已停止生成。</div>';
        }
      } else {
        if (content.trim()) {
          content = finalizeContent(content).trimEnd();
          // 已生成正文后断流/出错：保留可复制的部分，并明确区分引擎错误。
          const reason = err.engineError ? "引擎错误" : "请求中断";
          assistant.body.innerHTML =
            renderMarkdown(content) +
            `<div class="error-box">${reason}：${escapeHtml(
              String(err.message || err)
            )}（回答可能不完整）</div>`;
          // 非用户主动 stop 的半截回答不进入历史，避免污染下一轮。
        } else {
          assistant.body.innerHTML = `<div class="error-box">请求失败：${escapeHtml(
            String(err.message || err)
          )}</div>`;
        }
      }
      // 本地 abort（停止按钮/角色泄漏/页面清理）后补一次显式取消；流正常
      // 结束（[DONE]）时 requestId 已失效，服务端返回 aborted=false，无副作用。
      cancelRemote();
      // clearChat 递增 session 后 active() 为 false，catch 直接 return，
      // 但 cancelRemote 已在上面执行，不依赖 active()。
    } finally {
      if (active()) {
        state.controller = null;
        setBusy(false);
        scrollToBottom();
      }
    }
  }

  /* ---------------- events ---------------- */
  els.form.addEventListener("submit", (e) => {
    e.preventDefault();
    send(els.input.value);
  });

  els.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send(els.input.value);
    }
  });

  els.input.addEventListener("input", () => {
    els.input.style.height = "auto";
    els.input.style.height = `${Math.min(180, els.input.scrollHeight)}px`;
  });

  els.stop.addEventListener("click", () => {
    if (state.controller) state.controller.abort();
  });

  els.clear.addEventListener("click", clearChat);

  document.querySelectorAll(".suggest, .empty-chips button").forEach((btn) => {
    btn.addEventListener("click", () => {
      els.input.value = btn.textContent.trim();
      send(els.input.value);
    });
  });

  els.input.focus();
})();
