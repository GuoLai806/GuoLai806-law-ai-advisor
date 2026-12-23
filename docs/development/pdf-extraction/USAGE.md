# PDF 导入与差异核对

普通文档和法律条文共用页级提取。问答时读取已入库的文字，不会每次提问都做 OCR。

## 准备本地 OCR

在仓库根目录激活已装 PaddleOCR 的 Python 3.12 虚拟环境。新环境可执行 `python -m pip install '.[ocr]'`。依赖包和模型权重需分别准备，导入不会联网下载缺失权重。默认检查 `~/.paddlex/official_models`，自定义位置用 `EVIDENCE_RAG_OCR_MODEL_DIR` 指向包含以下子目录的目录。

- `PP-OCRv6_medium_det` 检测文字区域
- `PP-OCRv6_medium_rec` 识别文字
- `PP-LCNet_x1_0_textline_ori` 判断文字方向

## 导入

在激活的环境中把 `manual.pdf` 换成实际文件。示例使用新的本地库，首次激活时无需指定旧版本。

```sh
mkdir -p work
python -m evidence_rag ingest --db work/demo.sqlite3 --input manual.pdf --corpus-id manual --revision r1
python -m evidence_rag activate --db work/demo.sqlite3 --revision r1
```

导入后先看回执，再决定是否激活。切换已有版本需加 `--expected 旧版本号`。以上命令导入本地正文及关键词索引，若还要用向量检索，按[索引示例](../../../examples/README.md)核对同一版本的 OpenViking 资源。

| CLI 参数 | 用途 |
| --- | --- |
| `--pdf-mode auto`（默认） | 有原生文字优先保留。空页、图片混排等疑似缺字页才送 OCR，尝试补标题、正文或页码 |
| `--pdf-mode fallback` | 仅原生文字不可用时补识别，可能漏掉正文旁的图片标题 |
| `--pdf-mode dual` | 每页都做双路比对，可查纯文字页与可见内容的差异。按页依次处理 |
| `--pdf-mode native` | 只提取原生文字 |

管理员接口 `POST /api/v2/ingest-jobs` 在原有请求体顶层增加可选的 `"pdf_mode":"dual"` 等字段。原有鉴权、文件目录和幂等键规则不变。对比不同模式时使用独立幂等键和版本。

法律入口 `python -m legal_rag ingest` 仍需 `--manifest`。给已有官方目录补正文的 `attach-legal-text` 同样接受 `--pdf-mode`。显式传入 `--ocr` 时优先沿用已有的外部 OCR 文件对照流程，不再启动本地 OCR。识别成功不会自动核准法律资料来源。

## 同一位置出现两个版本怎么办

相同位置保留原生文字。比如原生写“费用八百”，OCR 读成“费用八十”，检索仍用“费用八百”，把两份读数和页码留给人查原 PDF。只有图片里新增、未与原生行重叠的文字才补入。纯扫描页使用 OCR 结果，仍可能存在识别错误。

触发 OCR、出现告警或需要复核时，导入回执中的 `pdf_extraction` 分别列出尝试识别页 `ocr_pages`、实际补字页 `supplemented_pages`、冲突页 `review_pages` 和 `warnings`。页码从 1 开始。回执不公开正文。缺少 OCR 依赖或权重时，有原生文字的页仍可检索，缺字页可能不完整。整份无可用文字时导入失败，检查 `ocr_unavailable` 等原因后再处理。

需要复核时，在有权限的本机读取对应版本的明细。下面的输出含文档原文，不要直接上传公共仓库。

```sh
python - work/demo.sqlite3 r1 <<'PY'
import json, sqlite3, sys
from pathlib import Path
db = sqlite3.connect(Path(sys.argv[1]).resolve().as_uri() + "?mode=ro", uri=True)
row = db.execute("SELECT manifest FROM revisions WHERE revision=?", (sys.argv[2],)).fetchone()
if not row:
    raise SystemExit("找不到指定版本")
report = json.loads(row[0]).get("pdf_extraction", {})
for item in report.get("review", []):
    print("第", item["page"], "页", item["reason"])
    print("原生", item["native_text"])
    print("OCR", item["ocr_text"])
print("告警", report.get("warnings", []))
db.close()
PY
```

## 入口验收

[实际回执和首次失败记录](evidence/entry.json)使用合成示例。真实 PaddleOCR 和两种导入入口都补入了图片标题“设备报修指南”和页脚“第十二页”。激活后按标题查询，能查到原生正文中的报修分机。HTTP 使用 FastAPI 进程内客户端，本轮核验本地导入和关键词检索。冲突例使用固定模拟识别结果，核对上面脚本能读回两种文本。

纯扫描模拟条文首次导入返回 422。OCR 把独立条号和正文分成两行。法律导入现在只在 OCR 全页识别时，把独占一行的条号和同页后续正文之间的换行恢复为空格。同份扫描件重试成功，识别到两条，来源仍待核验。“第一条规定……”这类正文引用不拆开。跨页、混合页面或条号直接黏着正文的复杂版式仍需核对。
