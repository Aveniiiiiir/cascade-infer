/* Chat transcript sanitisation helpers.
 *
 * Independent of chat.js and free of DOM/network dependencies: Node's built-in
 * test runner can exercise them on Windows. chat.js loads this classic script
 * before itself.
 *
 * Role markers are interpreted only in unfenced text. A complete marker on a
 * new line stops the transcript; a partial marker at the end of an unfinished
 * line is held back until more deltas arrive (or removed at end-of-stream).
 */

(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  } else {
    root.CascadeChatText = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  // Longest first: the partial-prefix logic relies on the complete set.
  const ROLE_NAMES = Object.freeze([
    "Assistant", "User", "助手", "用户", "系统",
  ]);
  // Markdown 标题/列表/引用不是角色标记：`## User: permissions` 是正文。
  // 真实泄漏通常从行首直接开始，不能带 Markdown 前缀。
  const MD_PREFIX = "(?![#>*+-]|\\d+[.)]\\s)";
  const ROLE_LINE = new RegExp(
    "(?:^|\\n)[\\t ]*" + MD_PREFIX + "(?:" + ROLE_NAMES.join("|") + ")[\\t ]*[:：]", "i"
  );
  const ROLE_REPEAT = new RegExp(
    "(?:^|\\n)[\\t ]*" + MD_PREFIX + "(?:" + ROLE_NAMES.join("|") + ")" +
      "(?:[\\t ]*(?:" + ROLE_NAMES.join("|") + "))+(?![A-Za-z])", "i"
  );
  // System 单独处理：只有在同一段后面还出现 User/Assistant 等角色行时，
  // 才把 "System:" 当伪造续写；单独的 "System: requirements" 是正文。
  const SYSTEM_LINE = /(?:^|\n)[\t ]*System[\t ]*[:：]/i;
  // 行内续写只认句末标点后的角色：`More details. User: ...`；
  // `Use User: to identify` 这种解释性文字不截断。
  const ROLE_INLINE = new RegExp(
    "(?:^|[.!?。！？])[\\t ]*(?:" + ROLE_NAMES.join("|") + ")[\\t ]*[:：]", "i"
  );
  // 列表形式的模拟对话（至少两条角色项）才判泄漏；单条列表项可能是正文。
  const ROLE_LIST = new RegExp(
    "(?:^|\\n)[\\t ]*[-*+]\\s+(?:" + ROLE_NAMES.join("|") + ")[\\t ]*[:：]", "gi"
  );
  // 行内 `User:` 可能是正常说明文字（如 "Use User: to identify..."），
  // 无法可靠区分为伪造续写；只处理行首/重复角色标记，避免误删正文。

  /**
   * Split text into unfenced segments using Markdown line-fence semantics.
   * Supports backtick and tilde fences of length >= 3; a closing fence must
   * use the same character and be at least as long as the opener. Returns
   * `open: true` when the text currently ends inside a fence.
   */
  function scanFences(text) {
    const value = String(text);
    const segments = [];
    let open = null;
    let segStart = 0;
    let offset = 0;
    const lines = value.split("\n");
    for (const line of lines) {
      const lineStart = offset;
      const lineEnd = offset + line.length;
      const fence = /^( {0,3})(`{3,}|~{3,})(.*)$/.exec(line);
      // Markdown 规定反引号围栏的 info string 不能含反引号；否则是普通文本。
      const fenceOk = fence && !(fence[2][0] === "`" && fence[3].includes("`"));
      if (!open) {
        // 末尾还没有换行的 ``` 可能只是流式片段，尚不能确定是围栏；
        // 等换行到达后再进入代码状态，避免把 \nUser: 当代码保护掉。
        if (fenceOk && lineEnd < value.length) {
          if (lineStart > segStart) {
            segments.push({ text: value.slice(segStart, lineStart), offset: segStart });
          }
          open = { char: fence[2][0], len: fence[2].length };
          segStart = lineEnd + 1;
        }
      } else if (
        fence &&
        fence[2][0] === open.char &&
        fence[2].length >= open.len &&
        fence[3].trim() === ""
      ) {
        open = null;
        segStart = lineEnd + 1;
      }
      offset = lineEnd + 1;
    }
    if (open) return { segments, open: true };
    if (segStart <= value.length) {
      segments.push({ text: value.slice(segStart), offset: segStart });
    }
    return { segments, open: false };
  }

  /** Mask inline code spans and indented code lines, preserving offsets. */
  function maskCode(text) {
    const masked = String(text).split("\n").map((line) => {
      let out = "";
      let i = 0;
      while (i < line.length) {
        if (line[i] !== "`") {
          out += line[i++];
          continue;
        }
        let n = 0;
        while (line[i + n] === "`") n++;
        let close = -1;
        for (let j = i + n; j < line.length; j++) {
          if (line[j] !== "`") continue;
          let m = 0;
          while (line[j + m] === "`") m++;
          if (m === n) { close = j; break; }
          j += m - 1;
        }
        if (close < 0) {
          out += line.slice(i);
          break;
        }
        const end = close + n;
        out += " ".repeat(end - i);
        i = end;
      }
      return out;
    }).join("\n");
    return masked.replace(/(^|\n)(?: {4}|\t)[^\n]*/g, (m) => m.replace(/[^\n]/g, " "));
  }

  /** Return text up to the first role marker outside a fenced code block. */
  function cutRoleLeak(text) {
    const raw = String(text);
    // 只替换等长的 \r → \n 用于匹配/扫描，切片仍回到原文，避免改变正文。
    const value = raw.replace(/\r/g, "\n");
    for (const segment of scanFences(value).segments) {
      const masked = maskCode(segment.text);
      const line = ROLE_LINE.exec(masked);
      const repeat = ROLE_REPEAT.exec(masked);
      const inline = ROLE_INLINE.exec(masked);
      const system = SYSTEM_LINE.exec(masked);
      const laterRole = [line, repeat, inline].filter(
        (m) => m && (!system || m.index > system.index)
      );
      const listMatches = [...masked.matchAll(ROLE_LIST)];
      const matches = [line, repeat, inline].filter(Boolean);
      if (listMatches.length >= 2) matches.push(listMatches[0]);
      // System 只有在后面紧跟另一个角色标记时才纳入（伪造多轮）。
      if (system && laterRole.length) matches.push(system);
      if (!matches.length) continue;
      const match = matches.reduce((a, b) => (a.index <= b.index ? a : b));
      let end = segment.offset + match.index;
      // 行内匹配可能以句末标点开头：保留该标点，只截掉角色部分。
      if ("。！？.!?".includes(masked[match.index])) end += 1;
      return {
        text: raw.slice(0, end).trimEnd(),
        stopped: true,
      };
    }
    return { text: raw, stopped: false };
  }

  /**
   * Last unfenced segment, or null when the text currently ends inside a
   * fenced code block. Markers inside code must never be treated as roles.
   */
  function lastUnfencedSegment(text) {
    const raw = String(text);
    // 等长替换 lone \r 供扫描；返回原文切片，偏移不变。
    const value = raw.replace(/\r/g, "\n");
    const scan = scanFences(value);
    if (scan.open) return null;
    const tail = scan.segments[scan.segments.length - 1];
    if (!tail) return { text: "", offset: raw.length };
    return { text: raw.slice(tail.offset), offset: tail.offset };
  }

  /**
   * End-of-stream cleanup is intentionally a no-op: a trailing "Assist"/
   * "Assis" may be a legitimate word cut by max_tokens, and deleting it
   * destroys valid output. Streaming already holds back possible markers;
   * if the stream ends before a colon arrives, show the original text.
   */
  function cutTrailingPartialRole(text, _preservePartial = false) {
    return String(text);
  }

  /** Streaming display is not held back for partial role prefixes: doing so
   * hides legitimate words like "Assis"/"Syste" until the stream ends. */
  function trimPartialRoleTail(text) {
    return String(text);
  }

  return Object.freeze({ cutRoleLeak, cutTrailingPartialRole, trimPartialRoleTail });
});
