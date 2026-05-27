# API文档

## 一、核心模块API

### 1. RAG检索模块

#### `medical_knowledge_retriever`

检索与症状相关的医学知识。

**签名**：
```python
def medical_knowledge_retriever(symptom: str, top_k: int = 5) -> list[str]
```

**参数**：

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| symptom | str | 是 | - | 症状描述文本 |
| top_k | int | 否 | 5 | 返回的相关知识数量 |

**返回值**：
```python
List[str]  # 相关医学知识文本列表
```

**示例**：
```python
from medical_retrieval_tool import medical_knowledge_retriever

results = medical_knowledge_retriever("头痛、发热、咳嗽", top_k=3)
for i, r in enumerate(results, 1):
    print(f"{i}. {r}")
```

**输出**：
```
1. 普通感冒：常见症状为鼻塞、流涕、咽痛、轻微咳嗽...
2. 流行性感冒：症状包括高热（38.5℃以上）、肌肉酸痛...
3. 急性咽炎：主要表现为咽痛、咽部干燥...
```

---

#### `build_medical_db`

构建医学知识向量库。

**签名**：
```python
def build_medical_db() -> FAISS
```

**返回值**：
```python
FAISS  # 构建完成的向量库对象
```

**示例**：
```python
from medical_retrieval_tool import build_medical_db

db = build_medical_db()
# 向量库将保存到 local_faiss_medical_db 目录
```

---

### 2. Agent模块

#### `build_medical_graph`

构建问诊流程图。

**签名**：
```python
def build_medical_graph() -> CompiledGraph
```

**返回值**：
```python
CompiledGraph  # 编译后的LangGraph图
```

**示例**：
```python
from medical_inquiry_agent import build_medical_graph

graph = build_medical_graph()
result = graph.invoke(initial_state)
```

---

#### `call_qwen_api`

调用大模型API。

**签名**：
```python
def call_qwen_api(prompt: str, system_prompt: str = None) -> str
```

**参数**：

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| prompt | str | 是 | - | 用户提示词 |
| system_prompt | str | 否 | 默认医疗提示 | 系统提示词 |

**返回值**：
```python
str  # 模型生成的回复
```

**异常**：
- `Exception`: API调用失败时抛出

**示例**：
```python
from medical_inquiry_agent import call_qwen_api

response = call_qwen_api(
    prompt="分析头痛的可能原因",
    system_prompt="你是专业的医疗健康助手..."
)
print(response)
```

---

### 3. 状态定义

#### `MedicalInquiryState`

问诊流程共享状态。

```python
class MedicalInquiryState(TypedDict):
    user_info: dict              # 用户信息
    symptom_analysis: List[dict] # 症状分析结果
    health_suggestion: dict      # 健康建议
    inquiry_summary: str         # 问诊总结
    need_supplement: bool        # 是否需要补充信息
```

**user_info 结构**：
```python
{
    "age": str,           # 年龄
    "gender": str,        # 性别
    "symptom": str,       # 主要症状
    "duration": str,      # 持续时间
    "accompany_symptom": str  # 伴随症状
}
```

---

## 二、配置模块API

### `get_config`

获取应用配置实例。

**签名**：
```python
def get_config() -> AppConfig
```

**示例**：
```python
from config import get_config

config = get_config()
print(config.model.model_name)
print(config.rag.top_k)
```

---

### `setup_logging`

配置日志系统。

**签名**：
```python
def setup_logging(
    log_level: str = "INFO",
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    log_file: Optional[str] = None,
    log_to_console: bool = True,
    log_to_file: bool = True
) -> logging.Logger
```

**示例**：
```python
from config import setup_logging

logger = setup_logging(
    log_level="DEBUG",
    log_file="logs/app.log"
)
logger.info("应用启动")
```

---

## 三、异常类

### 异常层次结构

```
MedicalRAGError (基类)
├── ConfigurationError    # 配置错误
├── APIError              # API调用错误
├── KnowledgeBaseError    # 知识库错误
├── RetrievalError        # 检索错误
├── GenerationError       # 生成错误
├── ValidationError       # 验证错误
├── RateLimitError        # 速率限制
└── TimeoutError          # 超时错误
```

### 异常处理

```python
from config import APIError, handle_errors

@handle_errors(default_response="服务暂时不可用")
def my_function():
    # 业务逻辑
    pass
```

---

## 四、Web API

### 症状分析接口

**端点**：通过Gradio界面访问

**输入**：
| 字段 | 类型 | 说明 |
|------|------|------|
| symptom | str | 主要症状 |
| age | str | 年龄 |
| gender | str | 性别 |
| duration | str | 持续时间 |
| accompany_symptom | str | 伴随症状 |

**输出**：
```markdown
## 症状分析报告

**患者信息：** 30岁，男
**主要症状：** 头痛、发热

### 分析结果
[模型生成的分析内容]

### 检索参考
[知识库检索结果]

⚠️ **免责声明：** 本分析仅供参考...
```

---

## 五、使用示例

### 完整问诊流程

```python
from medical_inquiry_agent import build_medical_graph

# 1. 构建问诊图
graph = build_medical_graph()

# 2. 初始化状态
initial_state = {
    "user_info": {
        "age": "30",
        "gender": "男",
        "symptom": "头痛、发热3天",
        "duration": "3天",
        "accompany_symptom": "恶心"
    },
    "symptom_analysis": [],
    "health_suggestion": {},
    "inquiry_summary": "",
    "need_supplement": False
}

# 3. 执行问诊
result = graph.invoke(initial_state)

# 4. 获取结果
print("症状分析:", result["symptom_analysis"])
print("健康建议:", result["health_suggestion"])
print("问诊总结:", result["inquiry_summary"])
```

### 仅使用RAG检索

```python
from medical_retrieval_tool import medical_knowledge_retriever

# 检索相关知识
knowledge = medical_knowledge_retriever("咳嗽、发热", top_k=5)

# 处理结果
for i, k in enumerate(knowledge, 1):
    print(f"相关度第{i}: {k[:100]}...")
```

---

*API文档版本: 1.0.0*
