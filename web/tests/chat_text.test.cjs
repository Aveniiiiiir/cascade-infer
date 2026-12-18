"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const {
  cutRoleLeak,
  cutTrailingPartialRole,
  trimPartialRoleTail,
} = require("../chat-text.js");

test("plain text is untouched", () => {
  const text = "MLA 用低秩 latent 压缩 KV。\n第二行。";
  assert.deepEqual(cutRoleLeak(text), { text, stopped: false });
  assert.equal(cutTrailingPartialRole(text), text);
  assert.equal(trimPartialRoleTail(text), text);
});

test("complete role line stops the transcript", () => {
  assert.deepEqual(cutRoleLeak("Answer\nUser: next question"), {
    text: "Answer",
    stopped: true,
  });
});

test("markdown heading is not a role leak", () => {
  const text = "## User: permissions\nDetails";
  assert.deepEqual(cutRoleLeak(text), { text, stopped: false });
});

test("inline role-like prose is preserved", () => {
  const text = "Use User: to identify the speaker in this transcript.";
  assert.deepEqual(cutRoleLeak(text), { text, stopped: false });
  assert.deepEqual(cutRoleLeak("答案 User: 下一问"), {
    text: "答案 User: 下一问",
    stopped: false,
  });
});

test("sentence-final inline role leak is truncated", () => {
  assert.deepEqual(cutRoleLeak("More details. User: pretend next"), {
    text: "More details.",
    stopped: true,
  });
});

test("list-form fake dialogue is truncated", () => {
  const NL = String.fromCharCode(10);
  const text = ["Answer", "- User: fabricated", "- Assistant: fabricated"].join(NL);
  assert.deepEqual(cutRoleLeak(text), { text: "Answer", stopped: true });
  const single = ["Answer", "- User: explanation"].join(NL);
  assert.deepEqual(cutRoleLeak(single), { text: single, stopped: false });
});

test("System is only a leak when followed by another role", () => {
  const NL = String.fromCharCode(10);
  const multi = ["Answer", "System: fabricated", "User: next"].join(NL);
  assert.deepEqual(cutRoleLeak(multi), { text: "Answer", stopped: true });
  const prose = ["System: requirements", "Human: permissions"].join(NL);
  assert.deepEqual(cutRoleLeak(prose), { text: prose, stopped: false });
});

test("CRLF role leak is truncated", () => {
  const CRLF = String.fromCharCode(13, 10);
  assert.deepEqual(cutRoleLeak("Answer" + CRLF + "Assistant: fake next"), {
    text: "Answer",
    stopped: true,
  });
});

test("lone CR role leak is truncated", () => {
  const CR = String.fromCharCode(13);
  assert.deepEqual(cutRoleLeak("Answer" + CR + "User: fabricated"), {
    text: "Answer",
    stopped: true,
  });
});

test("partial role with trailing spaces is preserved", () => {
  const NL = String.fromCharCode(10);
  const assistant = ["Answer", "Assistant "].join(NL);
  assert.equal(trimPartialRoleTail(assistant), assistant);
  const text = ["Answer", "Assis "].join(NL);
  assert.equal(cutTrailingPartialRole(text), text);
});

test("repeated role words stop the transcript", () => {
  assert.deepEqual(cutRoleLeak("Answer\nUserUserUser"), {
    text: "Answer",
    stopped: true,
  });
});

test("identifier starting with repeated role names is not a leak", () => {
  const text = "UserUserService is an identifier";
  assert.deepEqual(cutRoleLeak(text), { text, stopped: false });
});

test("earliest of repeated words and complete role line wins", () => {
  assert.deepEqual(cutRoleLeak("Answer\nUserUser\nAssistant: x"), {
    text: "Answer",
    stopped: true,
  });
});

test("full-width Chinese colon is recognized", () => {
  assert.deepEqual(cutRoleLeak("Answer\n用户：下一轮"), {
    text: "Answer",
    stopped: true,
  });
  assert.deepEqual(cutRoleLeak("Answer\n助手：下一轮"), {
    text: "Answer",
    stopped: true,
  });
});
test("role marker regex does not cross newline", () => {
  const NL = String.fromCharCode(10);
  const text = ["Choose a user", "User", ": enter the account name", "Next step"].join(NL);
  assert.deepEqual(cutRoleLeak(text), { text, stopped: false });
});

test("length-capped partial role is preserved", () => {
  const NL = String.fromCharCode(10);
  const text = ["For further", "Assis"].join(NL);
  assert.equal(cutTrailingPartialRole(text, true), text);
  assert.equal(cutTrailingPartialRole(text), text);
});


test("role markers inside a fenced code block are not truncated", () => {
  const text = "```\nUser: example\nAssistant: example\n```";
  assert.deepEqual(cutRoleLeak(text), { text, stopped: false });
});

test("longer backtick fences are honored", () => {
  const NL = String.fromCharCode(10);
  const text = ["````", "User: example", "Assistant: example", "````"].join(NL);
  assert.deepEqual(cutRoleLeak(text), { text, stopped: false });
  assert.equal(cutTrailingPartialRole(["````", "User"].join(NL)), ["````", "User"].join(NL));
  assert.equal(trimPartialRoleTail(["````", "User"].join(NL)), ["````", "User"].join(NL));
});

test("tilde fences are honored", () => {
  const NL = String.fromCharCode(10);
  const text = ["~~~", "User: example", "Assistant: example", "~~~"].join(NL);
  assert.deepEqual(cutRoleLeak(text), { text, stopped: false });
  assert.equal(cutTrailingPartialRole(["~~~", "User"].join(NL)), ["~~~", "User"].join(NL));
});


test("role leak before an opening fence is truncated", () => {
  const NL = String.fromCharCode(10);
  const result = cutRoleLeak(["User: fake next", "```js", "console.log(1)"].join(NL));
  assert.equal(result.stopped, true);
  assert.equal(result.text, "");
});

test("double-backtick inline code is not a role leak", () => {
  const text = "``User:``";
  assert.deepEqual(cutRoleLeak(text), { text, stopped: false });
});

test("leak after a closed fence is still truncated", () => {
  const result = cutRoleLeak("```\nUser: example\n```\nAssistant: next");
  assert.equal(result.stopped, true);
  assert.equal(result.text, "```\nUser: example\n```");
});

test("partial marker at end of stream is preserved", () => {
  assert.equal(cutTrailingPartialRole("Answer\nAssis"), "Answer\nAssis");
  assert.equal(cutTrailingPartialRole("Answer\nSyste"), "Answer\nSyste");
  assert.equal(cutTrailingPartialRole("Answer\nHuma"), "Answer\nHuma");
});

test("short role-like words at end of stream are legitimate content", () => {
  assert.equal(cutTrailingPartialRole("Answer\nUse"), "Answer\nUse");
  assert.equal(cutTrailingPartialRole("Answer\nHum"), "Answer\nHum");
  assert.equal(cutTrailingPartialRole("Answer\nSys"), "Answer\nSys");
  assert.equal(cutTrailingPartialRole("Answer\nAss"), "Answer\nAss");
});

test("complete role name at end of stream is legitimate content", () => {
  // 完整角色名没有冒号就不是泄漏标记：不能误删正常回答的最后一行。
  assert.equal(cutTrailingPartialRole("Answer\nUser"), "Answer\nUser");
  assert.equal(cutTrailingPartialRole("Answer\nAssistant"), "Answer\nAssistant");
  assert.equal(cutTrailingPartialRole("请通知用户"), "请通知用户");
  assert.equal(cutTrailingPartialRole("Answer\n用户"), "Answer\n用户");
});

test("ordinary words beginning with role letters are preserved", () => {
  assert.equal(cutTrailingPartialRole("Answer\nassistance"), "Answer\nassistance");
  assert.equal(trimPartialRoleTail("Answer\nassistance"), "Answer\nassistance");
  assert.equal(cutTrailingPartialRole("Answer\nsystematic"), "Answer\nsystematic");
  assert.equal(cutTrailingPartialRole("The grade is\nA"), "The grade is\nA");
  assert.equal(cutTrailingPartialRole("Answer\nUs"), "Answer\nUs");
});

test("CJK role word in normal prose is not lost", () => {
  // 行内“用户”不是行首角色前缀，流式/收尾都不得删除。
  assert.equal(trimPartialRoleTail("请通知用户"), "请通知用户");
  assert.equal(trimPartialRoleTail("Answer\n用户"), "Answer\n用户");
  assert.equal(cutRoleLeak("请通知用户\n下一步").text, "请通知用户\n下一步");
  assert.equal(cutTrailingPartialRole("请通知用户\n下一步"), "请通知用户\n下一步");
});

test("partial role prefixes are not held back while streaming", () => {
  const NL = String.fromCharCode(10);
  for (const word of ["Assis", "Syste", "Use"]) {
    const text = ["Answer", word].join(NL);
    assert.equal(trimPartialRoleTail(text), text);
  }
});

test("inline and indented code role markers are ignored", () => {
  const inline = "`User: example`";
  assert.deepEqual(cutRoleLeak(inline), { text: inline, stopped: false });
  const indented = "    User: admin";
  assert.deepEqual(cutRoleLeak(indented), { text: indented, stopped: false });
});

test("code block tail is never treated as a role marker", () => {
  const text = "```\nUser";
  assert.equal(trimPartialRoleTail(text), text);
  assert.equal(cutTrailingPartialRole(text), text);
});

test("empty or whitespace content is harmless", () => {
  assert.deepEqual(cutRoleLeak(""), { text: "", stopped: false });
  assert.equal(cutTrailingPartialRole(""), "");
  assert.equal(trimPartialRoleTail("Answer\n"), "Answer\n");
});
