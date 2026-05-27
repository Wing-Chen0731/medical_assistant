# 医疗问诊智能助手 - 优化版核心模块
# 支持多轮对话、模型切换、可扩展架构

import os
import sys
import requests
import json
from typing import TypedDict, List, Dict, Optional, Any, Union
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langgraph import StateGraph, END
from dotenv import load_dotenv

# 导入配置和异常
from config import get_config, logger, APIError, GenerationError
from medical_retrieval_tool import medical_knowledge_retriever

# 加载环境变量
load_dotenv()

# ====================== 1. 状态定义 ======================

class ConversationRole(Enum):
    """对话角色"""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


@dataclass
class Message:
    """对话消息"""
    role: ConversationRole
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict:
        return {
            "role": self.role.value,
            "content": self.content,
            "timestamp": self.timestamp
        }


class MedicalInquiryState(TypedDict):
    """问诊全流程共享状态"""
    # 用户信息
    user_info: Dict[str, Any]
    
    # 对话历史
    conversation_history: List[Dict]
    
    # 症状分析结果
    symptom_analysis: List[Dict]
    
    # 健康建议
    health_suggestion: Dict
    
    # 问诊总结
    inquiry_summary: str
    
    # 是否需要补充用户信息
    need_supplement: bool
    
    # 当前对话轮数
    turn_count: int
    
    # 会话ID
    session_id: str
    
    # 错误信息
    error: Optional[str]


# ====================== 2. LLM后端抽象层 ======================

class LLMBackend(ABC):
    """LLM后端抽象基类"""
    
    @abstractmethod
    def generate(self, prompt: str, system_prompt: str = None, **kwargs) -> str:
        """生成回复"""
        pass
    
    @abstractmethod
    def generate_with_history(
        self, 
        messages: List[Dict], 
        system_prompt: str = None,
        **kwargs
    ) -> str:
        """带历史记录的生成"""
        pass


class QwenBackend(LLMBackend):
    """通义千问后端"""
    
    def __init__(self):
        self.config = get_config()
        self.api_key = self.config.model.api_key
        self.api_url = self.config.model.api_url
        self.model_name = self.config.model.model_name
        self.default_system = self._get_default_system_prompt()
    
    def _get_default_system_prompt(self) -> str:
        """获取默认系统提示"""
        return """你是专业的医疗健康助手，仅提供初步健康建议，不替代执业医师诊断。

核心原则：
1. 所有回复需基于权威医学科普
2. 不确诊、不推荐具体药物
3. 症状严重时强调就医紧迫性
4. 明确说明"不替代医生诊断"
5. 如遇急症，建议立即拨打120或就医

回答格式：
- 先列举可能原因（按概率排序）
- 给出护理建议
- 添加免责声明"""
    
    def generate(self, prompt: str, system_prompt: str = None, **kwargs) -> str:
        """生成回复"""
        system_content = system_prompt or self.default_system
        temperature = kwargs.get("temperature", self.config.model.temperature)
        max_tokens = kwargs.get("max_tokens", self.config.model.max_tokens)
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        body = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_content},
                {"role": "user", "content": prompt}
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False
        }
        
        try:
            logger.info(f"调用API: {self.api_url}")
            resp = requests.post(
                self.api_url, 
                headers=headers, 
                json=body, 
                timeout=self.config.model.timeout
            )
            
            if resp.status_code == 200:
                result = resp.json()
                content = result["choices"][0]["message"]["content"].strip()
                logger.info("API调用成功")
                return content
            else:
                error_msg = f"API调用失败：状态码{resp.status_code}，内容{resp.text[:200]}"
                logger.error(error_msg)
                raise APIError(error_msg, status_code=resp.status_code)
                
        except requests.Timeout:
            logger.error("API调用超时")
            raise APIError("API调用超时", status_code=None)
        except requests.RequestException as e:
            logger.error(f"网络请求异常: {str(e)}")
            raise APIError(f"网络请求异常: {str(e)}")
    
    def generate_with_history(
        self, 
        messages: List[Dict], 
        system_prompt: str = None,
        **kwargs
    ) -> str:
        """带历史记录的生成"""
        system_content = system_prompt or self.default_system
        temperature = kwargs.get("temperature", self.config.model.temperature)
        max_tokens = kwargs.get("max_tokens", self.config.model.max_tokens)
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        full_messages = [{"role": "system", "content": system_content}]
        full_messages.extend(messages)
        
        body = {
            "model": self.model_name,
            "messages": full_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False
        }
        
        try:
            resp = requests.post(
                self.api_url, 
                headers=headers, 
                json=body, 
                timeout=self.config.model.timeout
            )
            
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"].strip()
            else:
                raise APIError(f"API调用失败：{resp.status_code}", status_code=resp.status_code)
                
        except requests.RequestException as e:
            raise APIError(f"网络请求异常: {str(e)}")


class MockBackend(LLMBackend):
    """模拟后端（用于测试）"""
    
    def generate(self, prompt: str, system_prompt: str = None, **kwargs) -> str:
        return f"[模拟回复] 针对您的问题：{prompt[:50]}...，这是一个模拟的回答。"
    
    def generate_with_history(
        self, 
        messages: List[Dict], 
        system_prompt: str = None,
        **kwargs
    ) -> str:
        return f"[模拟回复] 基于历史对话的模拟回答。"


# LLM后端工厂
class LLMBackendFactory:
    """LLM后端工厂"""
    
    _backends: Dict[str, LLMBackend] = {}
    
    @classmethod
    def get_backend(cls, backend_type: str = "qwen") -> LLMBackend:
        """获取LLM后端"""
        if backend_type not in cls._backends:
            if backend_type == "qwen":
                cls._backends[backend_type] = QwenBackend()
            elif backend_type == "mock":
                cls._backends[backend_type] = MockBackend()
            else:
                raise ValueError(f"未知的后端类型: {backend_type}")
        return cls._backends[backend_type]
    
    @classmethod
    def register_backend(cls, name: str, backend: LLMBackend):
        """注册自定义后端"""
        cls._backends[name] = backend


# ====================== 3. Agent节点定义 ======================

class AgentNode(ABC):
    """Agent节点抽象基类"""
    
    def __init__(self, llm_backend: LLMBackend = None):
        self.llm = llm_backend or LLMBackendFactory.get_backend("qwen")
    
    @abstractmethod
    def __call__(self, state: MedicalInquiryState) -> MedicalInquiryState:
        """执行节点逻辑"""
        pass
    
    def add_message(self, state: MedicalInquiryState, role: ConversationRole, content: str):
        """添加消息到历史"""
        message = Message(role=role, content=content)
        state["conversation_history"].append(message.to_dict())


class UserInfoCollectorAgent(AgentNode):
    """用户信息采集Agent"""
    
    def __call__(self, state: MedicalInquiryState) -> MedicalInquiryState:
        logger.info("执行用户信息采集...")
        
        user_info = state["user_info"]
        
        # 检查必填信息
        required_fields = ["symptom"]
        missing_fields = [f for f in required_fields if not user_info.get(f)]
        
        if missing_fields:
            state["need_supplement"] = True
            state["error"] = f"缺少必要信息：{', '.join(missing_fields)}"
        else:
            state["need_supplement"] = False
            state["error"] = None
            
            # 记录用户输入
            user_msg = self._format_user_message(user_info)
            self.add_message(state, ConversationRole.USER, user_msg)
        
        return state
    
    def _format_user_message(self, user_info: Dict) -> str:
        """格式化用户消息"""
        parts = []
        if user_info.get("age"):
            parts.append(f"年龄：{user_info['age']}")
        if user_info.get("gender"):
            parts.append(f"性别：{user_info['gender']}")
        parts.append(f"主要症状：{user_info.get('symptom', '未提供')}")
        if user_info.get("duration"):
            parts.append(f"持续时间：{user_info['duration']}")
        if user_info.get("accompany_symptom"):
            parts.append(f"伴随症状：{user_info['accompany_symptom']}")
        return "；".join(parts)


class SymptomAnalyzerAgent(AgentNode):
    """症状分析Agent"""
    
    def __call__(self, state: MedicalInquiryState) -> MedicalInquiryState:
        logger.info("执行症状分析...")
        
        user_info = state["user_info"]
        symptom = user_info.get("symptom", "")
        
        try:
            # 1. 检索相关知识
            logger.info(f"检索症状相关知识: {symptom[:50]}...")
            retrieved_knowledge = medical_knowledge_retriever(symptom, top_k=5)
            knowledge_str = "\n".join([f"{i+1}. {k}" for i, k in enumerate(retrieved_knowledge)])
            
            # 2. 构建分析Prompt
            prompt = self._build_analysis_prompt(user_info, knowledge_str)
            
            # 3. 调用LLM分析
            logger.info("调用LLM进行症状分析...")
            analysis_result = self.llm.generate(prompt)
            
            # 4. 记录结果
            state["symptom_analysis"].append({
                "disease_analysis": analysis_result,
                "retrieved_knowledge": retrieved_knowledge,
                "timestamp": datetime.now().isoformat()
            })
            
            # 5. 添加到对话历史
            self.add_message(state, ConversationRole.ASSISTANT, analysis_result[:500])
            
            state["need_supplement"] = False
            state["error"] = None
            
            logger.info("症状分析完成")
            
        except Exception as e:
            logger.exception(f"症状分析失败: {str(e)}")
            state["symptom_analysis"].append({
                "disease_analysis": "分析失败，请稍后重试",
                "error": str(e)
            })
            state["error"] = str(e)
        
        return state
    
    def _build_analysis_prompt(self, user_info: Dict, knowledge_str: str) -> str:
        """构建分析提示词"""
        return f"""
用户基本信息：
- 年龄：{user_info.get('age', '未提供')}
- 性别：{user_info.get('gender', '未提供')}
- 主要症状：{user_info.get('symptom', '未提供')}
- 持续时间：{user_info.get('duration', '未提供')}
- 伴随症状：{user_info.get('accompany_symptom', '无')}

相关医学知识参考：
{knowledge_str}

请分析该症状对应的常见疾病可能性：
1. 按概率从高到低排序，列举3种可能疾病
2. 每种疾病说明概率和判断依据
3. 注意：不确诊、不推荐具体药物
4. 如症状严重，强调就医紧迫性
"""


class HealthAdviserAgent(AgentNode):
    """健康建议Agent"""
    
    def __call__(self, state: MedicalInquiryState) -> MedicalInquiryState:
        logger.info("生成健康建议...")
        
        try:
            # 获取症状分析结果
            analysis = state["symptom_analysis"][-1] if state["symptom_analysis"] else {}
            analysis_content = analysis.get("disease_analysis", "")
            user_info = state["user_info"]
            
            # 构建建议Prompt
            prompt = f"""
基于以下症状分析结果：
{analysis_content}

用户情况：
- 年龄：{user_info.get('age', '未提供')}
- 症状：{user_info.get('symptom', '未提供')}

请生成针对性的健康建议：
1. 日常护理建议
2. 饮食注意事项
3. 休息与活动建议
4. 何时需要就医

注意：必须包含"不替代医生诊断，症状加重请及时就医"的提示。
"""
            
            suggestion = self.llm.generate(prompt)
            
            state["health_suggestion"] = {
                "content": suggestion,
                "timestamp": datetime.now().isoformat()
            }
            
            self.add_message(state, ConversationRole.ASSISTANT, suggestion[:300])
            
            logger.info("健康建议生成完成")
            
        except Exception as e:
            logger.exception(f"建议生成失败: {str(e)}")
            state["health_suggestion"] = {
                "content": "建议生成失败，请稍后重试",
                "error": str(e)
            }
        
        return state


class InquirySummarizerAgent(AgentNode):
    """问诊总结Agent"""
    
    def __call__(self, state: MedicalInquiryState) -> MedicalInquiryState:
        logger.info("生成问诊总结...")
        
        try:
            user_info = state["user_info"]
            analysis = state["symptom_analysis"][-1] if state["symptom_analysis"] else {}
            suggestion = state["health_suggestion"]
            
            prompt = f"""
请生成结构化的问诊总结报告：

用户信息：
- 年龄：{user_info.get('age', '未提供')}岁
- 性别：{user_info.get('gender', '未提供')}
- 主诉：{user_info.get('symptom', '未提供')}
- 病程：{user_info.get('duration', '未提供')}

症状分析：
{analysis.get('disease_analysis', '未进行分析')}

健康建议：
{suggestion.get('content', '未生成建议')}

请按以下格式生成报告：
## 问诊总结
### 基本信息
[用户基本信息摘要]

### 症状分析
[可能的疾病分析]

### 健康建议
[护理、饮食、休息建议]

### 就医建议
[何时就医、是否紧急]

### 免责声明
[医疗免责声明]
"""
            
            summary = self.llm.generate(prompt)
            state["inquiry_summary"] = summary
            
            logger.info("问诊总结生成完成")
            
        except Exception as e:
            logger.exception(f"总结生成失败: {str(e)}")
            state["inquiry_summary"] = f"总结生成失败：{str(e)}"
        
        return state


class FollowUpAgent(AgentNode):
    """追问Agent（多轮对话支持）"""
    
    def __call__(self, state: MedicalInquiryState) -> MedicalInquiryState:
        logger.info("处理追问...")
        
        user_info = state["user_info"]
        history = state["conversation_history"]
        
        # 构建带历史的Prompt
        prompt = f"""
用户追问，请基于之前的对话历史进行回答：

用户原始症状：{user_info.get('symptom', '')}
当前追问：{user_info.get('follow_up_question', '')}

请提供针对性的回答，保持专业性和医疗合规性。
"""
        
        try:
            # 使用带历史的生成
            messages = [
                {"role": msg["role"], "content": msg["content"]}
                for msg in history[-10:]  # 只保留最近10轮
            ]
            
            response = self.llm.generate_with_history(messages)
            
            self.add_message(state, ConversationRole.ASSISTANT, response)
            state["turn_count"] += 1
            
        except Exception as e:
            logger.exception(f"追问处理失败: {str(e)}")
            state["error"] = str(e)
        
        return state


# ====================== 4. 图构建 ======================

def build_medical_graph(llm_backend: LLMBackend = None) -> StateGraph:
    """
    构建问诊流程图
    
    Args:
        llm_backend: LLM后端实例，默认使用Qwen
    
    Returns:
        编译后的状态图
    """
    # 初始化Agent节点
    user_collector = UserInfoCollectorAgent(llm_backend)
    symptom_analyzer = SymptomAnalyzerAgent(llm_backend)
    health_adviser = HealthAdviserAgent(llm_backend)
    summarizer = InquirySummarizerAgent(llm_backend)
    follow_up = FollowUpAgent(llm_backend)
    
    # 定义条件判断函数
    def should_supplement(state: MedicalInquiryState) -> str:
        if state.get("need_supplement", False):
            return "need_info"
        return "analyze"
    
    def should_follow_up(state: MedicalInquiryState) -> str:
        if state.get("follow_up_question"):
            return "follow_up"
        return "end"
    
    # 构建图
    graph_builder = StateGraph(MedicalInquiryState)
    
    # 添加节点
    graph_builder.add_node("user_info_collector", user_collector)
    graph_builder.add_node("symptom_analyzer", symptom_analyzer)
    graph_builder.add_node("health_adviser", health_adviser)
    graph_builder.add_node("inquiry_summarizer", summarizer)
    graph_builder.add_node("follow_up_handler", follow_up)
    
    # 设置入口
    graph_builder.set_start_node("user_info_collector")
    
    # 添加条件边
    graph_builder.add_conditional_edges(
        "user_info_collector",
        should_supplement,
        {
            "need_info": "user_info_collector",
            "analyze": "symptom_analyzer"
        }
    )
    
    # 添加顺序边
    graph_builder.add_edge("symptom_analyzer", "health_adviser")
    graph_builder.add_edge("health_adviser", "inquiry_summarizer")
    
    # 添加追问边
    graph_builder.add_conditional_edges(
        "inquiry_summarizer",
        should_follow_up,
        {
            "follow_up": "follow_up_handler",
            "end": END
        }
    )
    
    graph_builder.add_edge("follow_up_handler", END)
    
    return graph_builder.compile()


# ====================== 5. 便捷函数 ======================

def create_initial_state(
    symptom: str,
    age: str = "",
    gender: str = "",
    duration: str = "",
    accompany_symptom: str = "",
    session_id: str = None
) -> MedicalInquiryState:
    """
    创建初始状态
    
    Args:
        symptom: 主要症状
        age: 年龄
        gender: 性别
        duration: 持续时间
        accompany_symptom: 伴随症状
        session_id: 会话ID
    
    Returns:
        初始状态字典
    """
    import uuid
    
    return MedicalInquiryState(
        user_info={
            "age": age,
            "gender": gender,
            "symptom": symptom,
            "duration": duration,
            "accompany_symptom": accompany_symptom
        },
        conversation_history=[],
        symptom_analysis=[],
        health_suggestion={},
        inquiry_summary="",
        need_supplement=False,
        turn_count=0,
        session_id=session_id or str(uuid.uuid4()),
        error=None
    )


def run_inquiry(
    symptom: str,
    age: str = "",
    gender: str = "",
    duration: str = "",
    accompany_symptom: str = "",
    backend_type: str = "qwen"
) -> Dict:
    """
    运行问诊流程（便捷函数）
    
    Args:
        symptom: 主要症状
        age: 年龄
        gender: 性别
        duration: 持续时间
        accompany_symptom: 伴随症状
        backend_type: LLM后端类型
    
    Returns:
        问诊结果字典
    """
    # 获取后端
    llm_backend = LLMBackendFactory.get_backend(backend_type)
    
    # 构建图
    graph = build_medical_graph(llm_backend)
    
    # 创建初始状态
    initial_state = create_initial_state(
        symptom=symptom,
        age=age,
        gender=gender,
        duration=duration,
        accompany_symptom=accompany_symptom
    )
    
    # 执行
    result = graph.invoke(initial_state)
    
    return {
        "summary": result["inquiry_summary"],
        "analysis": result["symptom_analysis"],
        "suggestion": result["health_suggestion"],
        "session_id": result["session_id"]
    }


# ====================== 6. 主程序入口 ======================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("医疗问诊智能助手 v1.0.0")
    print("=" * 60)
    
    # 采集用户输入
    age = input("\n请输入您的年龄：").strip()
    gender = input("请输入您的性别（男/女/其他）：").strip()
    symptom = input("请描述您的主要症状：").strip()
    duration = input("请说明症状持续时间：").strip()
    accompany_symptom = input("是否有伴随症状？如有请描述：").strip()
    
    # 运行问诊
    print("\n正在分析，请稍候...")
    print("-" * 60)
    
    result = run_inquiry(
        symptom=symptom,
        age=age,
        gender=gender,
        duration=duration,
        accompany_symptom=accompany_symptom
    )
    
    # 输出结果
    print(result["summary"])
    print("\n" + "=" * 60)
    print("问诊结束")
