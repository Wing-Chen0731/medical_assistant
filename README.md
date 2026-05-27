# 医疗问诊智能助手

基于 LangGraph 多Agent协作 + RAG 语义检索的智能医疗问诊系统。

## 目录

- [项目简介](#项目简介)
- [功能特性](#功能特性)
- [系统架构](#系统架构)
- [快速开始](#快速开始)
- [使用指南](#使用指南)
- [项目结构](#项目结构)
- [核心模块](#核心模块)
- [配置说明](#配置说明)
- [API文档](#api文档)
- [测试](#测试)
- [评估体系](#评估体系)
- [部署指南](#部署指南)
- [常见问题](#常见问题)
- [许可证](#许可证)

---

## 项目简介

### 背景

医疗问诊是人们日常生活中的常见需求，但存在以下痛点：
- 普通用户缺乏医学专业知识，难以准确描述症状
- 搜索引擎返回的信息杂乱，缺乏针对性
- 在线问诊需要排队等待，响应时间长
- 用户担心隐私泄露，不愿在线咨询

### 解决方案

本项目构建了一个智能医疗问诊助手，通过以下技术手段解决上述问题：

1. **多Agent协作**：模拟真实问诊流程，分步骤采集信息、分析症状、给出建议
2. **RAG知识增强**：基于医学知识库检索，提供专业、可靠的医疗建议
3. **思维链可视化**：展示推理过程，让用户了解分析逻辑，增强信任感
4. **本地部署**：数据不上传云端，保护用户隐私

### 技术特点

| 特性 | 说明 |
|------|------|
| 多Agent编排 | 基于LangGraph状态机，4个Agent分工协作 |
| RAG语义检索 | 中文向量模型 + FAISS，Top-5命中率83% |
| 思维链可视化 | CoT推理过程独立展示，可折叠显示 |
| 流式响应 | 多阶段加载提示，实时反馈处理进度 |
| 多轮对话 | 支持连续追问，上下文记忆 |
| 完整评估 | 100条测试用例，4项评估指标 |

---

## 功能特性

### 1. 症状问诊

完整的问诊流程，采集用户基本信息（年龄、性别、症状、持续时间、伴随症状），给出专业的疾病可能性分析和健康建议。

**输入**：
- 年龄、性别
- 主要症状描述
- 持续时间
- 伴随症状（可选）

**输出**：
- 思考过程（可折叠）
- 疾病可能性分析
- 健康建议
- 就医建议

### 2. 快速咨询

简化版问诊，适用于简单症状咨询，无需填写详细信息。

### 3. 多轮对话

支持连续追问，系统会记住之前的对话内容，提供连贯的咨询服务。

### 4. 知识库查询

直接检索医学知识库，查看相关疾病信息。

### 5. 问诊记录

保存历史问诊记录，支持导出为Markdown报告。

---

## 系统架构

### 整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                      用户界面层 (Gradio)                      │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐       │
│  │症状问诊  │ │快速咨询  │ │多轮对话  │ │知识库查询│       │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘       │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   Agent编排层 (LangGraph)                    │
│                                                             │
│   ┌──────────────┐                                         │
│   │   START      │                                         │
│   └──────┬───────┘                                         │
│          ▼                                                  │
│   ┌──────────────┐     信息不完整     ┌──────────────┐     │
│   │ UserInfo     │─────────────────▶│ 追问补充     │     │
│   │ Collector    │                   └──────────────┘     │
│   └──────┬───────┘                                         │
│          │ 信息完整                                         │
│          ▼                                                  │
│   ┌──────────────┐                                         │
│   │ Symptom      │                                         │
│   │ Analyzer     │◀──── RAG检索 ◀────┐                    │
│   └──────┬───────┘                    │                    │
│          │                            │                    │
│          ▼                            ▼                    │
│   ┌──────────────┐            ┌──────────────┐            │
│   │ Health       │            │   FAISS      │            │
│   │ Adviser      │            │   向量库     │            │
│   └──────┬───────┘            └──────────────┘            │
│          │                                                  │
│          ▼                                                  │
│   ┌──────────────┐                                         │
│   │ Inquiry      │                                         │
│   │ Summarizer   │                                         │
│   └──────┬───────┘                                         │
│          │                                                  │
│          ▼                                                  │
│   ┌──────────────┐                                         │
│   │    END       │                                         │
│   └──────────────┘                                         │
│                                                             │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                      推理引擎 (LLM)                          │
│                    Qwen3-235B API                            │
└─────────────────────────────────────────────────────────────┘
```

### Agent职责分工

| Agent | 职责 | 输入 | 输出 |
|-------|------|------|------|
| UserInfoCollector | 采集用户信息 | 原始输入 | 结构化用户信息 |
| SymptomAnalyzer | 分析症状，检索知识 | 症状描述 | 可能疾病列表 |
| HealthAdviser | 生成健康建议 | 分析结果 | 建议+注意事项 |
| InquirySummarizer | 总结问诊 | 全部信息 | 结构化报告 |

### 数据流

```
用户输入 → 信息采集 → [信息完整?] 
                         ├─ 否 → 追问用户 → 返回采集
                         └─ 是 → RAG检索 → 症状分析 → 健康建议 → 问诊总结 → 输出
```

---

## 快速开始

### 环境要求

- Python 3.10+
- 8GB+ RAM
- 网络连接（用于调用LLM API）

### 安装步骤

```bash
# 1. 克隆项目
git clone https://github.com/yourname/medical_rag.git
cd medical_rag

# 2. 创建虚拟环境
python -m venv medical_rag_env

# 3. 激活虚拟环境
# Windows:
medical_rag_env\Scripts\activate
# Linux/Mac:
source medical_rag_env/bin/activate

# 4. 安装依赖
pip install -r requirements.txt

# 5. 配置环境变量
cp .env.example .env
# 编辑 .env 文件，填入API配置

# 6. 启动服务
python app.py
```

### 访问界面

启动成功后，打开浏览器访问：**http://localhost:7860**

---

## 使用指南

### 症状问诊模式

1. 点击"症状问诊"标签页
2. 填写基本信息（年龄、性别）
3. 描述主要症状，如"咳嗽、发热3天"
4. 填写持续时间和伴随症状
5. 点击"开始分析"
6. 查看分析结果，可展开查看思考过程

### 快速咨询模式

1. 点击"快速咨询"标签页
2. 直接输入问题，如"最近头痛怎么办"
3. 点击"快速分析"

### 多轮对话模式

1. 点击"多轮对话"标签页
2. 输入第一个问题
3. 系统回复后，可继续追问
4. 点击"清空对话"开始新对话

### 知识库查询

1. 点击"知识库查询"标签页
2. 输入疾病关键词，如"高血压"
3. 查看检索到的相关知识

---

## 项目结构

```
medical_rag/
├── app.py                      # Gradio Web应用入口
├── medical_inquiry_agent.py    # 多Agent核心逻辑
├── medical_inquiry_agent_v2.py # 多轮对话版本（扩展）
├── medical_retrieval_tool.py   # RAG检索工具
│
├── config/                     # 配置模块
│   ├── __init__.py
│   ├── settings.py             # 配置管理（单例模式）
│   ├── logging_config.py       # 日志配置
│   └── exceptions.py           # 自定义异常
│
├── data/                       # 数据目录
│   └── medical_knowledge.txt   # 医学知识库（100+疾病条目）
│
├── local_faiss_medical_db/     # FAISS向量数据库（首次运行自动生成）
│
├── evaluation/                 # 评估模块
│   ├── test_cases.json         # 测试用例（100条）
│   ├── rag_evaluation.py       # RAG评估脚本
│   ├── rag_evaluation_results.json  # 评估结果
│   └── benchmark_report.md     # 评估报告
│
├── tests/                      # 单元测试
│   ├── __init__.py
│   └── test_main.py            # 主测试文件
│
├── docs/                       # 文档目录
│   ├── ARCHITECTURE.md         # 架构文档
│   ├── API.md                  # API文档
│   └── DEPLOYMENT.md           # 部署指南
│
├── showcase/                   # 展示材料
│   ├── index.html              # 项目展示页
│   └── assets/                 # 截图资源
│
├── .github/                    # GitHub配置
│   └── workflows/
│       ├── ci.yml              # CI流程
│       └── security.yml        # 安全扫描
│
├── .env                        # 环境变量（需自行配置）
├── .env.example                # 环境变量示例
├── requirements.txt            # Python依赖
├── Dockerfile                  # Docker配置
├── pytest.ini                  # pytest配置
└── README.md                   # 项目说明
```

---

## 核心模块

### 1. medical_inquiry_agent.py

多Agent协作的核心实现。

**主要组件**：

```python
# 状态定义
class MedicalInquiryState(TypedDict):
    user_info: dict           # 用户信息
    symptom_analysis: List    # 症状分析结果
    health_suggestion: dict   # 健康建议
    inquiry_summary: str      # 问诊总结
    need_supplement: bool     # 是否需要补充信息

# Agent函数
def user_info_collector(state: MedicalInquiryState) -> dict
def symptom_analyzer(state: MedicalInquiryState) -> dict
def health_adviser(state: MedicalInquiryState) -> dict
def inquiry_summarizer(state: MedicalInquiryState) -> dict

# 条件路由
def should_supplement_info(state: MedicalInquiryState) -> str

# 构建图
def build_medical_graph() -> CompiledGraph
```

**使用示例**：

```python
from medical_inquiry_agent import build_medical_graph

# 构建图
graph = build_medical_graph()

# 执行问诊
result = graph.invoke({
    "user_info": {
        "age": "30",
        "gender": "男",
        "symptom": "咳嗽3天，伴有发热",
        "duration": "3天"
    }
})
```

### 2. medical_retrieval_tool.py

RAG检索工具实现。

**主要函数**：

```python
def build_medical_db():
    """构建医学知识向量数据库"""
    
def medical_knowledge_retriever(query: str, top_k: int = 5) -> List[str]:
    """
    医学知识检索器
    
    Args:
        query: 查询文本
        top_k: 返回结果数量
    
    Returns:
        相关文档列表
    """
```

**使用示例**：

```python
from medical_retrieval_tool import medical_knowledge_retriever

# 检索相关知识
results = medical_knowledge_retriever("头痛", top_k=5)
for doc in results:
    print(doc)
```

### 3. app.py

Gradio Web应用。

**主要函数**：

```python
def analyze_symptom(symptom, age, gender, duration, accompany, history):
    """症状分析主函数"""
    
def quick_consult(message, history):
    """快速咨询"""
    
def chat_with_history(message, history):
    """多轮对话"""
    
def get_knowledge_detail(keyword):
    """知识库查询"""
    
def export_report(history):
    """导出报告"""
    
def create_ui():
    """创建Gradio界面"""
```

### 4. config/settings.py

配置管理模块。

```python
# 配置类
class ModelConfig:     # 模型配置
class RAGConfig:       # RAG配置
class LoggingConfig:   # 日志配置
class AppConfig:       # 应用总配置

# 获取配置
def get_config() -> AppConfig:
    """获取配置实例（单例模式）"""
```

---

## 配置说明

### 环境变量

在 `.env` 文件中配置：

```bash
# API配置（必填）
QWEN_API_KEY=your_api_key_here
QWEN_API_URL=https://api.example.com/v1/chat/completions
QWEN_MODEL_NAME=qwen2.5-72b-instruct

# 应用配置（可选）
DEBUG=false
LOG_LEVEL=INFO
```

### RAG配置

在 `config/settings.py` 中修改：

```python
class RAGConfig:
    knowledge_base_path: str = "data/medical_knowledge.txt"  # 知识库路径
    vector_db_path: str = "local_faiss_medical_db"          # 向量库路径
    embedding_model: str = "shibing624/text2vec-base-chinese"
    top_k: int = 5                                           # 检索数量
    chunk_size: int = 150                                    # 分块大小
```

---

## API文档

### REST API

应用启动后，可通过REST API调用：

```bash
# 健康检查
GET /health

# 症状分析
POST /api/analyze
Content-Type: application/json
{
    "symptom": "咳嗽、发热",
    "age": "30",
    "gender": "男",
    "duration": "3天"
}
```

### Python API

```python
# 直接调用Agent
from medical_inquiry_agent import build_medical_graph

graph = build_medical_graph()
result = graph.invoke({"user_info": {...}})

# 直接调用RAG检索
from medical_retrieval_tool import medical_knowledge_retriever

results = medical_knowledge_retriever("头痛", top_k=5)
```

---

## 测试

### 运行测试

```bash
# 运行所有测试
pytest tests/ -v

# 运行特定测试类
pytest tests/test_main.py::TestRetrieval -v

# 运行并生成覆盖率报告
pytest tests/ -v --cov=. --cov-report=html
```

### 测试覆盖

| 模块 | 测试数量 | 说明 |
|------|----------|------|
| TestRetrieval | 3 | RAG检索测试 |
| TestAgent | 3 | Agent功能测试 |
| TestUtils | 1 | 工具函数测试 |
| TestConfig | 2 | 配置测试 |
| TestEvaluation | 2 | 评估模块测试 |
| TestKnowledgeBase | 2 | 知识库测试 |
| TestSafety | 3 | 安全性测试 |
| TestChatHistory | 2 | 多轮对话测试 |

---

## 评估体系

### 评估指标

| 指标 | 说明 | 计算方式 |
|------|------|----------|
| Hit Rate@K | 前K个结果是否包含正确答案 | 命中数/总查询数 |
| MRR@K | 第一个正确答案的排名倒数 | 排名倒数的平均值 |
| NDCG@K | 考虑排序位置的综合质量 | DCG/IDCG |
| Recall@K | 找回的相关内容比例 | 检出相关数/总相关数 |

### 评估结果

| 指标 | Top-1 | Top-3 | Top-5 | Top-10 |
|------|-------|-------|-------|--------|
| Hit Rate | 53% | 77% | **83%** | 85% |
| MRR | 0.53 | 0.64 | 0.65 | 0.66 |
| NDCG | 0.53 | 0.67 | 0.69 | 0.68 |
| Recall | 21% | 36% | 41% | 47% |

### 运行评估

```bash
cd evaluation
python rag_evaluation.py
```

详见：[benchmark_report.md](evaluation/benchmark_report.md)

---

## 部署指南

### Docker部署

```bash
# 构建镜像
docker build -t medical-rag:latest .

# 运行容器
docker run -d \
  --name medical-rag \
  -p 7860:7860 \
  -e QWEN_API_KEY=your_api_key \
  medical-rag:latest
```

### Docker Compose

```bash
docker-compose up -d
```

### 云服务器部署

详见：[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)

---

## 常见问题

### Q: 启动报错 "Module not found"

确保已激活虚拟环境并安装依赖：
```bash
source medical_rag_env/bin/activate
pip install -r requirements.txt
```

### Q: API调用失败

检查 `.env` 文件中的API配置是否正确：
- QWEN_API_KEY 是否有效
- QWEN_API_URL 是否正确
- 网络是否可达

### Q: 知识库检索返回空结果

首次运行需要构建向量库：
```bash
python -c "from medical_retrieval_tool import build_medical_db; build_medical_db()"
```

### Q: 响应速度慢

可能原因：
- 首次运行需要加载模型（约10-30秒）
- API调用网络延迟
- 建议使用本地LLM或优化网络

---

## 免责声明

**本系统所有建议仅供参考，不构成医疗诊断。**

- 不替代执业医师诊断
- 不推荐具体药物
- 如有健康问题，请咨询专业医生
- 紧急情况请立即拨打120

---

## 许可证

MIT License

---

## 致谢

本项目基于以下开源技术构建：

- [LangChain](https://github.com/langchain-ai/langchain) - LLM应用框架
- [LangGraph](https://github.com/langchain-ai/langgraph) - 多Agent编排框架
- [FAISS](https://github.com/facebookresearch/faiss) - 向量检索库
- [text2vec-base-chinese](https://huggingface.co/shibing624/text2vec-base-chinese) - 中文语义向量模型
- [Gradio](https://github.com/gradio-app/gradio) - Web界面框架
