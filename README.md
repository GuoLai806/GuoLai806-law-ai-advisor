# Evidence RAG

按语料版本检索资料，返回可回查的原文、位置和引用编号。默认使用通用文本检索，可单独启用依赖关系检索或使用法律兼容入口。

## 系统架构

```mermaid
flowchart LR
    Q[查询] --> L[BM25 与精确命中]
    Q --> V[OpenViking]
    V -->|URI 与分数| C[同版本原文映射]
    C --> R[RRF 融合]
    L --> R
    R --> P[可选段落重排] --> E[证据与预算]
    E --> A[可选生成与引用检查]
```

SQLite 保存版本和原文，用 FTS5 做 BM25 关键词检索。向量检索示例用 BGE-M3 将问题和资料转成向量，OpenViking 返回最多 40 个地址（URI）及分数，服务在同一 `revision` 内批量映射到原文单元。RRF 按各路排名合并候选，优先保留精确命中，可再用 BGE 或 Qwen 重排器逐段对照问题打分。

普通请求默认最多返回 8 条证据。只检索时可直接查看原文。生成还要满足预算与证据条件，引用编号通过检查也不能证明每句话都有原文支持。

[依赖关系检索](docs/development/graph-dependency-20261118/README.md)沿已核验来源的关系多跳查询。民法典示例用 PaddleOCR 提取条文，法律模式按事件日期和已核验的有效期筛选版本与条文。两者都不改变默认的通用入口。

## 本机运行

在项目根目录用 Python 3.12 新建独立环境。以下命令适用于 macOS 或 Linux。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
python -m evidence_rag --help
```

### 试一次只检索资料

在未加载其他 RAG 配置的终端、已激活的虚拟环境中执行。每次使用新目录和随机令牌，子 shell 退出后原终端配置不变。

```sh
(
  set -e
  mkdir -p work
  demo=$(mktemp -d work/demo.XXXXXXXX)
  printf '%s\n' '{"_id":"repair-1","title":"报修指南","text":"空调故障请拨打分机 8123 报修。"}' > "$demo/docs.jsonl"
  export EVIDENCE_RAG_DB="$demo/demo.sqlite3"
  python -m evidence_rag ingest --db "$EVIDENCE_RAG_DB" --input "$demo/docs.jsonl" --corpus-id demo --revision r1
  python -m evidence_rag activate --db "$EVIDENCE_RAG_DB" --revision r1
  export EVIDENCE_RAG_AUTH="$(python -c 'import json,secrets; print(json.dumps({secrets.token_urlsafe(32): "demo-reader"}))')"
  export EVIDENCE_RAG_LOCAL_DEMO_USER=demo-reader
  python -m uvicorn evidence_rag.api:app --host 127.0.0.1 --port 8000 --no-proxy-headers
)
```

打开 [本机网页](http://127.0.0.1:8000/)，输入「空调报修」，点「只检索资料」。预期能看到《报修指南》和分机 8123。示例没有配置 OpenViking 和重排器，会提示检索降级。也没有 tokenizer 和生成模型，`GET /health/ready` 预期返回 503，可查看 `missing`。按 `Ctrl+C` 停止，样例数据留在 `work/`。

### 使用自己的资料和配置

- **导入与切换**　通用 JSONL 每行包含 `_id`、`title`、`text`，也支持 UTF-8 文本、Markdown 和 PDF。已有活动版本时，用 `activate --db <数据库> --revision <目标版本> --expected <当前版本>` 切换，切回保留的旧版本同理。同步核对向量索引范围和版本。
- **访问**　默认无身份时业务请求返回 401。`EVIDENCE_RAG_AUTH` 是令牌到用户 ID 的 JSON 映射。本机演示仅限回环地址、同源访问和映射中已有的非管理员身份，勿对外代理。管理员 API 导入还需 `EVIDENCE_RAG_ADMINS` 和 `EVIDENCE_RAG_INGEST_DIR`。公共语料对已认证用户共享，私有文件不要入共享索引。生产环境另行配置认证、授权、TLS 和数据保护。
- **模型与预算**　可选安装 `.[dev]` 或 `.[models]`。权重需在仓库外按固定版本下载，见 [BGE 与 OpenViking 示例](examples/README.md)。生成默认需要匹配的 tokenizer、模板和预算配置，通用问题的重排阈值需按语料校准。`conservative_bytes` 仅供服务端显式允许的通用模式试验，无法精确计数或保证未知模板的开销上限。见[预算与生成说明](evidence_rag/README.md)。
- **法律资料**　用 `python -m legal_rag` 或 `uvicorn legal_rag.api:app`。核验正文来源、版本和有效期，仓库 PDF 仍未审核。历史静态网页不适用于当前鉴权和 SSE 协议。
- **部署**　既有实测环境为 Apple Silicon macOS、Python 3.12。受限文件读取和缓存锁依赖 POSIX，Windows 需适配。`constraints-runtime.txt` 和 `constraints-models-tested.txt` 是版本快照，跨平台部署前仍需锁定依赖、校验哈希并在干净环境复验。
- **容器**　以仓库根目录为构建上下文，凭据和权重留在镜像外。配置身份后可运行 `docker compose -f main-system/docker-compose.yml up --build`。Compose 绑定本机端口，使用独立数据卷。Linux 容器仅有配置校验记录，未做端到端验收。容器健康检查只看 `/health/live`，完整就绪看 `/health/ready`，检索质量另测。

## 性能与评测

下表为开发线历史对照。每轮使用 SciFact 全部 5,183 篇文档和 300 道题，新旧两端共 600 次计时 HTTP 检索，每次最多返回 10 条，零失败。耗时不含答案生成。P95 表示约 95% 的检索请求在该时长内完成。nDCG@10 衡量前 10 条结果中相关资料排得多靠前，越高越好。

| 轮次与开发线提交 | 变化 | 检索 P95（ms） | nDCG@10 |
| --- | --- | --- | --- |
| R01 · `9de1a4b` | 通用重排上限 60 → 24 | 1754.10 → 1025.26（−41.55%） | 0.743016 → 0.745547（+0.34%） |
| R03 · `6e86fe6` | 两端均为 24，改为批量映射 OpenViking URI | 1110.26 → 918.20（−17.30%） | 0.745547 → 0.745547 |

R01 的 Recall@10 从 0.860556 降到 0.849556，下降 1.10 个百分点。已合入可选配置 `EVIDENCE_RAG_GENERAL_RERANK_TOP_N=24`，默认仍为 60。R03 的 300 题排序、分数和证据均一致。两轮基线不同，降幅不能相加。长段落候选方案仍在实验分支。答案生成耗时和回答准确率需单独验证。

## 开发交接

按任务查 [源码与验证入口](HANDOFF.md)。性能优化按 [项目规则](AGENTS.md) 和 [正式对照协议](SPEC.md) 判断，速度或排序质量至少一项相对改善严格超过 10%，另一项不能退步。

## 2026 年历史记录

以下记录保留当时的配置、结果和限制。当前运行状态以实际服务为准。

| 日期与主题 | 资料 |
| --- | --- |
| 11-11 民法典时间检索 | [用户版](docs/development/paddleocr-openviking-timely-rag-20261111/PLAN-FOR-YOU.md) · [执行版](docs/development/paddleocr-openviking-timely-rag-20261111/PLAN-FOR-AI.md) · [测试](docs/development/paddleocr-openviking-timely-rag-20261111/TEST-RESULTS.md) |
| 11-10 交接 | [用户版](docs/development/handoff-20261110/PLAN-FOR-YOU.md) · [执行版](docs/development/handoff-20261110/PLAN-FOR-AI.md) |
| 11-09 进度 | [用户版](docs/development/project-progress-20261109/PLAN-FOR-YOU.md) · [执行版](docs/development/project-progress-20261109/PLAN-FOR-AI.md) |
| 11-07 网页展示 | [用户版](docs/development/rag-workspace-clarity-20261107/PLAN-FOR-YOU.md) · [执行版](docs/development/rag-workspace-clarity-20261107/PLAN-FOR-AI.md) · [结果](docs/development/rag-workspace-clarity-20261107/RESULTS.md) · [交付](docs/development/rag-workspace-clarity-20261107/DELIVERY.md) |
| 11-07 连接复用与预览 | [用户版](docs/development/rag-exploration-20261107/PLAN-FOR-YOU.md) · [执行版](docs/development/rag-exploration-20261107/PLAN-FOR-AI.md) · [结果](docs/development/rag-exploration-20261107/RESULTS.md) · [交付](docs/development/rag-exploration-20261107/DELIVERY.md) |
| 11-07 OpenViking 质量小样本 | [用户版](docs/development/openviking-quality-20261107/PLAN-FOR-YOU.md) · [执行版](docs/development/openviking-quality-20261107/PLAN-FOR-AI.md) · [结果](docs/development/openviking-quality-20261107/RESULTS.md) · [选型](docs/development/openviking-quality-20261107/TECHNOLOGY-DECISIONS.md) · [简历建议](docs/development/openviking-quality-20261107/RESUME-REWRITE.md) |
| 11-07 bvio 与 SuperAgent 调研 | [用户版](docs/development/bvio-superagent-research-20261107/PLAN-FOR-YOU.md) · [执行版](docs/development/bvio-superagent-research-20261107/PLAN-FOR-AI.md) · [协议](docs/development/bvio-superagent-research-20261107/BENCHMARK-PROTOCOL.md) |
| 11-06 OpenViking 全流程 | [用户版](docs/development/openviking-user-flow-20261106/PLAN-FOR-YOU.md) · [执行版](docs/development/openviking-user-flow-20261106/PLAN-FOR-AI.md) · [复现](docs/development/openviking-user-flow-20261106/REPRODUCTION.md) · [结果](docs/development/openviking-user-flow-20261106/RESULTS.md) |
| 11-06 通用检索 | [用户版](docs/development/general-evidence-rag-20261106/PLAN-FOR-YOU.md) · [执行版](docs/development/general-evidence-rag-20261106/PLAN-FOR-AI.md) · [开发记录](docs/development/general-evidence-rag-20261106/WORK.md) · [选型](docs/development/general-evidence-rag-20261106/TECHNOLOGY-DECISIONS.md) |
| 11-06 离线排序（未经过真实 OpenViking） | [结果](docs/development/generic-benchmark-20261106/RESULTS.md) |
| 11-05 法律资料 | [开发记录](docs/development/legal-rag-20261105/WORK.md) |
