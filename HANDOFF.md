# Evidence RAG 开发交接

本文对应开发分支 `feat/graph-dependency-retrieval-20261118` 的代码快照 `6e86fe6`。用 `git status -sb` 和 `git rev-parse --short HEAD` 确认手头代码。[本机运行](README.md#本机运行)给出最小示例。

## 按任务找入口

表中省略了通用源码目录 `evidence_rag/` 和验证目录 `tests/v2/`。带仓库目录的路径从项目根目录开始。

| 任务 | 从哪里看 | 相关验证 |
| --- | --- | --- |
| 通用导入与服务 | `python -m evidence_rag` → `cli.py`、`ingest.py`、`catalog.py`，服务入口 `evidence_rag.api:app` | `test_public_entry.py`、`test_general.py`、`test_index_lifecycle.py` |
| 法律兼容 | `legal_rag/cli.py`、`legal_rag/api.py` 复用通用核心。旧 `main-system/server_text01.py` 转到同一法律应用。来源与时效看 `legal_source.py`、`legal_versions.py`、`temporal.py` | `test_legal_source.py`、`test_version_selection.py`、`test_temporal_retrieval.py` |
| 网页与问答 | `/` 对应 `static/index.html`、`static/workspace.mjs`。只检索走 `/api/v2/explore`，流式问答走 `/api/v2/chat/stream`，服务端看 `api.py`、`exploration.py`、`answer.py` | `test_local_workspace.py`、`test_workspace_ui.py`、`workspace.test.mjs` |
| 图谱依赖 | `graph_index.py` 构图与激活，`graph_retrieval.py` 遍历，`graph_flow.py` 组织证据。见[来源核验与启用步骤](docs/development/graph-dependency-20261118/README.md) | `test_graph_index.py`、`test_graph_walk.py`、`test_graph_api.py` |
| 检索与排序 | `POST /api/v2/retrieve` → `api.py`、`retrieval.py`。版本内 URI 映射看 `catalog.py`，证据预算看 `budget.py` | `test_dense_uri_lookup.py`、`test_rerank_window.py`、`test_conservative_budget.py` |
| 性能与评测 | [评测脚本](benchmarks/public_gate.py) 对照两个 HTTP 服务。判定看 [AGENTS.md](AGENTS.md) 和 [SPEC.md](SPEC.md) | `test_public_gate.py` 验证脚本逻辑。[历史对照](README.md#性能与评测)列出实测范围 |

## 核对实际运行

已部署的进程可能来自其他提交。启动参数和环境变量决定数据库、模型与功能开关。查看已认证的 `GET /api/v2/models`，从 `runtime_identity` 核对向量范围、重排窗口和模型版本。用 `GET /health/ready` 查看活动版本和缺失组件，用实际检索响应确认 `corpus_revision`、证据和降级原因。

## 历史交接

以下材料只记录当时的方案、授权和运行结果。当前任务以用户本次要求为准。

2026-11-10：[用户版](docs/development/handoff-20261110/PLAN-FOR-YOU.md) · [AI执行版](docs/development/handoff-20261110/PLAN-FOR-AI.md) · [历史与实现](docs/development/handoff-20261110/HISTORY-AND-IMPLEMENTATION.md) · [选型与证据](docs/development/handoff-20261110/DECISIONS.md) · [阅读顺序](docs/development/handoff-20261110/READ-FIRST.md)。
