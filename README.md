# RAG Evaluation Platform

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green.svg)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**RAG 配置评测平台** — 系统化量化对比 Embedding 模型、Chunk 策略、Top-K、Reranker 组合效果，帮你在自己的文档上找到最优 RAG 配置。

---

## 一句话描述

上传你的知识库文档 → 自动生成测试题 → 自动跑遍所有 RAG 配置组合 → 自动评测对比 → 推荐最佳配置。**选定前先量化，别盲目试。**

---

## 核心功能

| 模块 | 说明 |
|------|------|
| **一键优化** | 上传文档 → 自动生成测试集 → 全量模型组合评测 → 输出最优配置 |
| **评测对比** | 手动选择模型 × Chunk × Top-K × Reranker，Grid Search 或 Bayesian 优化 |
| **快速问答** | 即时测试当前 RAG 配置的问答效果 |
| **资源管理** | 文档上传/删除，FAISS 索引构建（Flat/HNSW/IVF），测试集管理，系统监控 |
| **报告导出** | 评测结果导出为 PDF / Word |

## 技术栈

- **后端**: Python 3.11 · FastAPI · uvicorn
- **RAG 层**: LangChain（文本分割）· FAISS（向量库，支持 Flat/HNSW/IVF）· sentence-transformers（本地 Embedding + Reranker）
- **LLM**: DeepSeek API（OpenAI 兼容格式）
- **前端**: 纯 HTML/CSS/JS（零框架）· Chart.js 4.x · OKLCH 设计系统
- **优化**: scikit-optimize（Bayesian GP）
- **导出**: reportlab（PDF）· python-docx（Word）

## 内置模型

| 模型 | 维度 | 大小 | 类型 |
|------|------|------|------|
| BGE-M3 | 1024d | 568M | 多语言，本地 |
| GTE-Qwen2 | 1536d | 1.5B | 中英文，本地 |
| Jina v3 | 1024d | 560M | 多语言，本地 |
| BGE-Reranker v2-m3 | — | 568M | 重排序，本地 |

支持动态注册自定义 HuggingFace 模型。

---

## 快速开始

### 前置条件

- Python 3.11+
- DeepSeek API Key
- 本地 HuggingFace 模型缓存（BGE-M3 / GTE / Jina / BGE-Reranker）

### 1. 初始化环境（仅首次）

```bash
./scripts/setup.sh
```

该命令会创建项目专用的 `.venv`、安装依赖，并在缺失时从 `.env.example` 创建 `.env`。

### 2. 配置 API Key

```bash
# 编辑 .env，填入 DEEPSEEK_API_KEY
```

### 3. 启动

```bash
./start.sh
```

服务就绪后会自动打开 Dashboard。服务器或无桌面环境可在 `.env` 中设置
`OPEN_BROWSER=false`（或启动前传入同名环境变量）关闭自动打开。

开发时启用热重载：

```bash
./start.sh --dev
```

生产环境通过 `.env` 设置 `APP_ENV=production`、受信任的
`CORS_ORIGINS` 和 `FORWARDED_ALLOW_IPS`，再使用同一个入口启动。生产环境通常由
systemd、Supervisor 或容器编排平台负责进程守护，并在前方配置反向代理。
当前模型和活动索引保存在单进程内，因此 `API_WORKERS` 必须保持为 `1`；耗时评测由
持久化后台作业队列串行调度，避免 GPU 显存争用。

### 4. 访问

浏览器打开 **http://localhost:8000/dashboard**

---

## 项目结构

```
.
├── start.sh                      # 唯一服务启动入口
├── scripts/setup.sh              # 首次环境初始化
├── run.py                        # 内部 CLI（serve/ingest/index/ask/evaluate/benchmark）
├── requirements.txt              # Python 依赖
├── config/
│   └── settings.yaml             # 默认配置（LLM/Embedding/Chunk/Retrieval/索引）
├── src/
│   ├── api/main.py               # FastAPI 应用（34 个 REST 端点）
│   ├── config.py                 # 配置加载（pydantic-settings + YAML）
│   ├── ingestion/                # 文档解析（PDF/TXT/MD）+ 文本分割
│   ├── embedding/                # 本地 Embedding 模型管理（工厂+缓存+动态注册）
│   ├── retrieval/                # FAISS 向量索引 + 检索 + Reranker
│   ├── generation/               # DeepSeek API 客户端 + RAG 生成
│   ├── evaluation/               # 评测指标（ExactMatch/F1/Recall/MRR）+ LLM Judge
│   ├── experiment.py             # 共享实验逻辑（Benchmark + Comparison 统一入口）
│   ├── benchmark/                # 系统化 Benchmark（Embedding/Chunk/Reranker）
│   ├── comparison.py             # 用户自定义多策略对比
│   ├── optimizer/                # Bayesian 超参数优化（scikit-optimize）
│   ├── pipeline/                 # 一键优化流水线
│   ├── testgen/                  # LLM 自动生成测试题
│   └── export/                   # PDF/Word 报告导出
├── static/
│   ├── index.html                # SPA 单页应用
│   ├── css/dashboard.css         # OKLCH 设计系统
│   └── js/dashboard.js           # 前端交互逻辑（Vanilla JS）
├── data/
│   ├── testset/questions.json    # 测试问题集
│   ├── vector_store/             # FAISS 索引文件
│   ├── results/                  # 评测结果 JSON
│   └── uploads/                  # Pipeline 上传缓存
├── agent_docs/                   # 知识库文档（AI Agent 框架 PDF）
└── tests/                        # 测试
```

## API 端点

| 方法 | 端点 | 说明 |
|------|------|------|
| GET | `/api/health` | 健康检查 |
| GET | `/api/system/info` | 系统信息（GPU/Python/磁盘） |
| GET | `/api/documents` | 文档列表 |
| POST | `/api/documents/upload` | 上传文档 |
| DELETE | `/api/documents/{filename}` | 删除文档 |
| GET/POST | `/api/index` `/api/index/build` | 索引状态 / 构建 |
| GET/POST/DELETE | `/api/models` | 模型管理 |
| GET/PUT | `/api/config` | RAG 配置 |
| POST | `/api/qa` | 快速问答 |
| POST | `/api/comparison` | 运行对比评测 |
| POST | `/api/benchmark` | 运行 Benchmark |
| POST | `/api/pipeline/upload` | Pipeline 上传 |
| POST | `/api/pipeline/run` | 启动一键优化 |
| GET | `/api/pipeline/status` | 流水线状态 |
| GET | `/api/results` | 结果列表 |
| GET | `/api/results/{filename}/export` | 导出 PDF/Word |
| POST | `/api/testset/generate` | 自动生成测试题 |

完整文档访问 **http://localhost:8000/docs**（Swagger UI）。

耗时评测接口返回 HTTP 202 和 `job_id`。使用 `GET /api/jobs/{job_id}` 查询结果，
或使用 `POST /api/jobs/{job_id}/cancel` 请求取消。任务状态保存在
`data/runtime.sqlite3`，服务意外重启后不会把旧任务误报为仍在运行。

---

## 评测指标

| 指标 | 说明 |
|------|------|
| Recall@5 | Top-5 中相关 chunk 的比例 |
| F1 Score | Token 级 F1 分数 |
| MRR | 第一个相关结果排名的倒数均值 |
| Exact Match | 生成答案与标准答案的完全匹配率 |
| Hit@5 | 是否至少有一个相关 chunk 在 Top-5 中 |

LLM Judge（可选启用）：Faithfulness / Context Precision / Context Recall / Answer Relevancy

检索指标优先使用测试题中标注的 `source_chunk_ids` 和 `evidence_texts`，并按实际
Top-K 输出 Recall/Hit/NDCG@K。系统同时记录 P95 延迟、吞吐量、token、错误率、
估算成本和 95% 置信区间。少于 30 道题时采用全量交叉验证标记与不确定性惩罚，
30～99 道题使用开发/验证划分，100 道题以上才保留独立 holdout。

---

## License

MIT — 见 [LICENSE](LICENSE)
