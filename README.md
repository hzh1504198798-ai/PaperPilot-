# PaperPilot · 智能论文阅读助手

[功能](#功能) · [快速开始](#快速开始) · [实测数据](#实测数据) · [已知边界](#已知边界)

> 一个可溯源的 RAG 论文阅读工作台：中文提问英文论文，答案中的每句结论都能定位回 PDF 的页码，并在原文上框选出来。

`Python 3.11` · `Streamlit 1.65` · `LangGraph` · `PyMuPDF` · `Qwen Embedding` · `BM25` · `SQLite`

![问答与引用定位](docs/images/shot-qa.png)

---

## 解决什么问题

读英文论文最常见的三个摩擦点：**找不到出处**（只记得大概在第几页）、**比不出差异**（逐篇总结完拼不出一张对照表）、**写综述时大量时间在搬运信息**。

PaperPilot 的目标不是「又快又像的答案」，而是**可核对的结论**——每一条引用都能回到原文。

## 功能

| 功能 | 说明 |
|---|---|
| PDF 解析与知识库 | PyMuPDF 抽取版面块，保留页码与 bbox；900 字符切块（重叠 1 块、上限 1800、遇 REFERENCES 截断）；表格单独成块 |
| 混合检索 | Dense（Qwen text-embedding-v4，1024 维）+ BM25（jieba + rank_bm25），各召回 30 → RRF(k=60) 融合 → 去重 → Top-8 |
| 单篇问答 + 引用溯源 | 中文提问 → 英文检索式改写 → 检索 → 生成带 SID 的答案 → 引用三态核验 → 点击「定位原文」跳页并高亮 |
| 结构化速读卡 | 固定六字段：研究问题 / 方法 / 数据集 / 指标 / 主要发现 / 局限，每条带支持证据 |
| 多论文方法对比 | 模型提议维度 → **interrupt 人工确认** → `Send` 并行抽取每篇 → 合并成对照表 |
| 文献综述 | 大纲 → 分节并行撰写 → 合并编号 → Markdown / Word 导出；参考文献来自入库元数据 |
| 检索评测 | 15 题 gold 集，对比 Dense / BM25 / RRF 的 Recall@5、MRR@5 与本地排序时延 |
| 运行记录与回放 | SQLite `runs` 表记录每次输入输出，可按原输入重跑 |
| 降级 | 无 Key / 断网时进入「离线证据模式」并在界面显示原因；不把缓存冒充实时结果 |

![速读卡](docs/images/shot-card.png)

---

## 技术架构

```
PDF ──PyMuPDF──▶ 版面块(页码 + bbox) ──切块──▶ chunks.jsonl
                                        │
                          Qwen 嵌入(1024维) / BM25 索引
                                        │
用户提问 ─▶ LangGraph 图（route 四路分流）
        ├─ qa      : rewrite → retrieve → answer → verify ─(失败)─▶ 重答一次
        ├─ card    : 单篇抽取（速读卡）
        ├─ compare : compare_plan → interrupt（人工确认维度）→ Send(extract_paper ×N) → merge_matrix
        └─ survey  : survey_outline → Send(write_section ×N) → merge_survey
                                        │
                          SQLite: runs / cache / checkpoints
                                        │
Streamlit 三栏：左会话 · 中五标签 · 右原文核对（页码 + 高亮）
```

## 几个关键设计

- **坐标不由模型给**：模型只输出 `{SID, 逐字摘录}`，位置由 PyMuPDF `page.search_for()` 在 PDF 里搜出来——模型接触不到坐标，所以位置编不出来。
- **引用三态核验**：精确子串命中为 `exact`；同词数滑窗相似度 ≥ 0.72 为 `fuzzy`；否则 `invalid`。不过就带「只准照抄」重答一次，仍不过标「未核实」。
- **RRF 而非加权求和**：余弦 0–1、BM25 无上界，加权要归一化且随语料漂移；RRF 只看名次 `1/(k+rank)`，`k=60` 是常用经验值。
- **LangGraph 四种控制流**：条件分流、核验失败循环回边、`Send` 并行扇出、`interrupt` 人工确认 + `SqliteSaver` 检查点。`per_paper` / `sections` 用 `operator.add` 累加，`chunks` 用覆盖字段避免追问串篇。
- **不用向量数据库**：269 个块一次矩阵乘不到 1 ms，numpy 足够，少一个 Windows 依赖；接口收在 `HybridIndex.search()`，换后端只改一层。

---

## 快速开始

需要 Python 3.11+（推荐 3.12，项目锁定 `streamlit==1.65.0`）。

**Windows**：双击 `run.bat`（首次自动建 `.venv` 并安装依赖）。

**手动**：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

打开 `http://localhost:8501`。首次启动会解析内置 PDF 并建立本地索引。**没有 API Key 也能启动**：自动进入离线证据模式（BM25 + 原文摘录）。

在线模型：复制 `.env.example` 为 `.env`，填写 `DEEPSEEK_API_KEY` 与 `QWEN_API_KEY`。

```powershell
# 环境/索引/在线连通性自检
.\.venv\Scripts\python.exe -m scripts.smoke_test
.\.venv\Scripts\python.exe -m scripts.smoke_test --online

# 重建索引（可加 --no-tables 或 --provider hash 纯离线）
.\.venv\Scripts\python.exe -m scripts.ingest

# 15 题检索评测
.\.venv\Scripts\python.exe -m scripts.run_eval --k 5

# 单元测试（24 个用例）
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 实测数据

| 项 | 值 |
|---|---|
| 语料 | 4 篇论文 / 269 个文本块 |
| Recall@5 | Dense 0.933 · BM25 0.667 · RRF 0.867 |
| MRR@5 | Dense 0.566 · BM25 0.511 · RRF 0.608 |
| 本地排序时延 | 中位 0.97 ms · P95 1.53 ms（不含查询嵌入与模型调用） |
| 引用核验 | 20 条中 19 条 exact（95%），1 条 invalid 标未核实 |
| 自动化测试 | 24 个 unittest + 1 套 Playwright 浏览器检查 |

> 以上为本地 4 篇论文语料的实测值；仓库按 .gitignore 仅内置 ReAct 示例 PDF，其余论文可在「文献库管理」中自行导入。n=15 只说明「在这套语料上混合检索优于单路」，不能外推；引用 exact 率不等于答案准确率。

## 目录

```
app.py                  Streamlit 工作台（三栏、五标签）
graph.py                LangGraph：QA / card / compare / survey
core/parsing.py         PDF 版面块、章节、chunk、表格
core/index.py           NumPy Dense + BM25 + RRF
core/providers.py       Qwen 嵌入、DeepSeek 对话、降级、重排
core/citations.py       引用三态核验与 PyMuPDF 页内高亮
core/services.py        入库、速读卡、对比、综述
core/storage.py         SQLite 运行记录与响应缓存
core/evaluation.py      Dense / BM25 / RRF 评测
core/exports.py         Markdown → Word（手写 OOXML）
source_splitter.js      自研可拖拽分栏组件（106 行）
scripts/                ingest、评测、烟测、浏览器检查
tests/                  24 个单元/界面测试
docs/                   技术方案、实验报告、答辩问答与截图
```

## 已知边界

- 扫描件没有文字层，不做 OCR；双栏阅读顺序未重排；表格只做线性化。接入 OCR 时把结果连同 bbox 写回即可，下游不用改。
- 引用核验只证明「这句话在原文里」，不证明「它支持这个结论」；语义支持判定（NLI）是下一步。
- 本项目是 **LangGraph 单图多分支工作流**，不是多智能体系统；没有 Tool Use / MCP / Skills。

课程项目 · 智能体应用与开发 · 2026.11
