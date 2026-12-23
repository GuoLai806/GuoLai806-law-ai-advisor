# 重放 PDF 对照

原机为 Apple M5 Pro / macOS，CPU 单进程串行，OMP_NUM_THREADS=1，Paddle 预测器内部线程沿用库默认设置。Python、PaddlePaddle、PaddleOCR、PyMuPDF、输入与源码版本见 [identity.json](paddle/identity.json)，三个离线模型的 inference 文件指纹见 [weights.json](paddle/weights.json)。模型、公开民法典 PDF 以外的输入和提取原文不需要另行下载，测试页由脚本按字面真值绘制，原生文档仅用仓内 PDF。实测 PyMuPDF 2.1 的 MuPDF 引擎为 1.28.6。

在项目根目录、已安装相同依赖和模型的本机环境中执行。请先将 EVIDENCE_RAG_OCR_MODEL_DIR 设为含三个模型子目录的绝对路径。命令只写入 work 下新建的临时目录和结果子目录，复测时不要覆盖历史结果。

```sh
(
  set -e
  mkdir -p work
  run=$(mktemp -d "$PWD/work/pdf-benchmark.XXXXXXXX")
  mkdir -p "$run/tmp"
  export HOME="$run" TMPDIR="$run/tmp" PYTHONDONTWRITEBYTECODE=1
  export PADDLE_PDX_CACHE_HOME="$run/cache" XDG_CACHE_HOME="$run/cache" MPLCONFIGDIR="$run/mpl"
  export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True OMP_NUM_THREADS=1
  echo "$run"
  python -B -m benchmarks.pdf_extraction --out "$run/results"
)
```

[预登记](PROTOCOL.md) · [输入及计算脚本](../../../../benchmarks/pdf_extraction.py) · [全部逐请求原始记录](paddle/trials.jsonl) · [分组汇总](paddle/summary.json)

复核汇总时，在项目根目录使用同一 Python 环境。下列计算只使用已有结果，无需运行 PaddleOCR。

```sh
python -B - <<'PY'
from benchmarks.pdf_extraction import aggregate
import json
from pathlib import Path
p = Path('docs/development/pdf-extraction/evidence/paddle')
runs = [json.loads(line) for line in (p / 'trials.jsonl').read_text().splitlines()]
assert len(runs) == 237 and runs[0]['repeat'] == 'cold'
assert aggregate(runs[1:]) == json.loads((p / 'summary.json').read_text())
print('Matched summary')
PY
```

- repeat 为 cold 的单次记录只计进程首次识别。repeat 为 1/2 的 232 条单页请求包含每种模式的 29 个输入各两次，重复轮次不算新样本。multi 统计独立的 24 页整文档请求，每种模式只执行一次，不能用来推断稳定尾延迟。
- synthetic_no_conflict 包含空白页，不含冲突和真实资料页。scored_fields 为非空的合成页数，title/body/footer 表示输出含完整字段的页数。正文为连续两行。duplicate 表示指定字段整行出现多次。exact 是规范化后整页一致。reviewed_pages 是产生待复核事项的不同页数之和，同一个请求同页只计一次。
- civil 为四份单页原生 PDF，civil_scan 为第一页重新栅格化后的单页 PDF。为避免二次分发原文，逐页只写规范化文本哈希及错误数，复现时可以从仓内 PDF 还原对照。不能由公开来源的一份 PDF 推断其他语言、拍照、低分辨率文档表现。
