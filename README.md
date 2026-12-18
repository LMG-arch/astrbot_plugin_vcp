# astrbot_plugin_vcp

面向 **AstrBot v4.x+** 的全功能远程 **VCPToolBox** 接入插件。无需在 AstrBot 所在机器或 Docker 容器中安装任何本地桥接程序，通过 Tailscale 私网或 HTTPS API 即可直连宿主机 VCP 记忆与工具生态。

## 核心特性

1. **纯远程 Tailscale API 接入与 SSRF 防护**
   - 仅允许 `https://`、本机回环（`127.0.0.1` / `localhost` / `::1`）以及 Tailscale CGNAT 私网段（`100.64.0.0/10`），拒绝其他不安全明文 HTTP 端点。
   - 通过 `6007` HumanTool（`ServerFileOperator`）与可选 `8025` Everything HTTP 远程探测并拉取 `VCPToolBox/Agent/*.txt`，自动清洗 VCPChat `<span>`、`<<<[TOOL_REQUEST]>>>` 与记忆占位符，并解析绑定日记本。
2. **私人会话级接管与动态工具隔离**
   - 按 `unified_msg_origin` 绑定 VCP Agent（`/vcp bind <Agent>`）。
   - 未绑定会话零网络开销直接放行，并在 `on_llm_request` 中动态剔除全部 `vcp_*` 工具。
3. **框架级 4 总闸全生态兼容（无需逐个硬编码插件）**
   - **总闸 1 · 双层人设覆盖**：`priority=500000` 抢占覆盖 `req.system_prompt` 原生人设；绑定时同步写入 `context.persona_manager`（`[VCP]<AgentName>`），让后台定时插件直接采用 VCP 人设。
   - **总闸 2 · 前后夹击状态捕获**：`priority=500000` 前门快照 + `priority=-999999` 后门差分，自动提取其他日常/情绪/日程插件注入的增量状态，哈希去重后异步同步至 VCP `OneRing`。
   - **总闸 3 · 主动消息旁路捕获**：非侵入式、只读、异常安全地包装 `context.send_message`，自动捕获早安/日程主动消息并同步至 `OneRing`。
   - **总闸 4 · 工具轨迹回流**：与 AstrBot 平台工具平等共存，自动采集本轮工具调用轨迹并折叠长代码块写入 `OneRing`。
   - **开放协议扩展**：自动探测 `astrbot_plugin_private_companion` 并注册 `companion.external-memory.v1`（`handles_model_memory=True`），同时支持配置通用后台静默文件/JSONL 增量订阅规则。
4. **双轨记忆召回与前缀缓存友好**
   - 并发调用 `AntigravityBridge.recall` + `AntigravityBridge.read`，不可用时自动降级 `POST /v1/memory/search` + `DailyNoteSearcher` BM25。
   - 复用 5 轮 `[路径:]` 滑动窗口折叠去重与 `frontendSource` 自回显过滤；动态记忆块默认通过 `TextPart.mark_as_temp()` 挂载到本轮用户消息末尾，保护 LLM 前缀缓存。

## 快速配置

仓库地址：`https://github.com/LMG-arch/astrbot_plugin_vcp`（可在 AstrBot WebUI「插件市场 → 从仓库地址安装」直接拉取）。

在 AstrBot WebUI 插件配置页填写：

- `vcp_url`：如 `http://100.64.0.10:6005`
- `human_tool_url`：如 `http://100.64.0.10:6007`
- `memory_token` / `human_tool_token`：对应 VCP Bearer Token
- `everything_url`（可选）：如 `http://100.64.0.10:8025`

## 常用指令

| 指令 | 说明 |
| --- | --- |
| `/vcp bind <Agent>` | 绑定当前会话到指定 VCP Agent 并同步原生人格 |
| `/vcp unbind` | 解绑当前会话，恢复原生模式 |
| `/vcp agents` | 列出远程可用 VCP Agent |
| `/vcp status` | 查看绑定状态与各 VCP 通道连通性 |
| `/vcp recall <关键词>` | 手动检索长期记忆与 OneRing 流水 |
| `/vcp save [标题]` | 将当前会话近期历史归档至 DailyNote |
| `/vcp tools [关键词]` | 查询 VCP 宿主机已启用插件目录 |
| `/vcp find <关键词>` | 搜索 VCP 宿主机文件 |
| `/vcp refresh` | 重置熔断器并刷新远程人设缓存 |
| `/vcp sync_history [条数]` | 补同步近期 AstrBot 对话历史至 OneRing |
| `/vcp import <文件路径>` | 将本地文件导入当前 Agent 的 DailyNote |
