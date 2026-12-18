# Cascade 每日高倍率审计（只审不改）

工作目录：`C:\Users\yuhuang.liu\projects\cascade-infer`

## 目标

在冻结的工作区上做一次**窄范围、只读**的高倍率 delta 审计，输出可复核的报告。不要修改任何源码、测试或部署文件。

## 步骤

1. 记录快照：
   - `git rev-parse HEAD`
   - `git diff HEAD | git patch-id --stable`
   - 报告里必须包含这两个值。

2. 先跑机械门槛（任一失败只报告，不启动高倍率）：
   - `python -m pytest tests/cpu -q -rN`
   - `node --test web/tests/chat_text.test.cjs`
   - `node --check web/chat.js`
   - `python -m ruff check` 本次改动涉及的 Python 文件
   - `bash -n deploy/run_server.sh scripts/serve.sh`
   - `git diff --check`

3. 门槛通过后，用 Skill 工具调用 `code-review`，参数：
   `high --max-findings 10`

   模型由启动脚本固定为 `kimi-k3.1-pro`（高倍率）；`high` 只是审查力度，
   不要把它误写成“高倍率模型”。若额度耗尽，按第 4 条停止。

   只审这三块，不要扩大到整个仓库：
   - 部署入口：`deploy/run_server.sh`、`deploy/supervisord.conf`、`deploy/supervisor/cascade-infer.conf`、`deploy/systemd/cascade-infer.service`、`.gitattributes`
   - FP8/模型加载：`cascade/model_executor/model_loader.py`、`tests/model/test_fp8_loader.py`、`tests/model/test_loader_streaming.py`
   - 聊天 session 竞态：`web/chat.js`、`web/chat-text.js`、`web/chat.css`、`web/tests/chat_text.test.cjs`

4. 额度保护：
   - 任何步骤返回 `400002` / “高倍率模型额度已用完”，立即停止。
   - 明确写“本轮未完成、非 PASS”。
   - **不要重试，不要改用普通/低倍率模型，不要修改代码。**

5. 输出格式（Markdown）：
   - 快照：HEAD + patch-id
   - 结论：`PASS` 或 `BLOCK` 或 `未完成（额度）`
   - findings 表格：文件:行、严重度、问题、失败场景
   - 未验证项（尤其 GPU/集群测试）
   - 明确写出：未提交、未推送、未部署

不要自动修复，不要 `git commit`，不要 `git push`，不要部署。
