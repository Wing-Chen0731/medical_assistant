# 导入依赖
import os
import requests
import json
from typing import TypedDict, List
from langgraph.graph import StateGraph, END, START
from dotenv import load_dotenv
# 导入知识库检索工具（可选）
from medical_retrieval_tool import medical_knowledge_retriever

# 加载.env文件中的API配置
load_dotenv()
API_KEY = os.getenv("QWEN_API_KEY")
API_URL = os.getenv("QWEN_API_URL")
MODEL_NAME = os.getenv("QWEN_MODEL_NAME")

# ====================== 1. 定义全局共享状态 ======================
class MedicalInquiryState(TypedDict):
    """问诊全流程共享状态：所有Agent可读写"""
    user_info: dict  # 年龄/性别/症状/时长/伴随症状
    symptom_analysis: List[dict]  # 症状分析结果
    health_suggestion: dict  # 健康建议
    inquiry_summary: str  # 问诊总结
    need_supplement: bool  # 是否需要补充用户信息

# ====================== 2. 封装API调用函数 ======================
def call_qwen_api(prompt: str, system_prompt: str = None, return_reasoning: bool = False) -> str:
    """调用Qwen API（支持流式响应）
    
    Args:
        prompt: 用户提示
        system_prompt: 系统提示
        return_reasoning: 是否返回包含推理过程的字典
        
    Returns:
        如果return_reasoning=False: 返回完整文本（推理+内容）
        如果return_reasoning=True: 返回 {"reasoning": 推理过程, "content": 实际内容}
    """
    # 1. 构造Header
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    # 2. 构造System Prompt（医疗合规）
    default_system = "你是专业的医疗健康助手，仅提供初步健康建议，不替代执业医师诊断。所有回复需基于权威医学科普，不确诊、不推荐具体药物。"
    system_content = system_prompt if system_prompt else default_system
    # 3. 构造请求体
    body = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_content},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7,
        "max_tokens": 4096,  # 增加token上限，确保完整输出
        "stream": True  # 使用流式模式
    }
    # 4. 发送请求并处理流式响应
    try:
        resp = requests.post(API_URL, headers=headers, json=body, timeout=120, stream=True)
        if resp.status_code == 200:
            # 解析流式响应，分别收集reasoning和content
            reasoning_parts = []
            content_parts = []
            
            for line in resp.iter_lines():
                if line:
                    line_str = line.decode('utf-8')
                    if line_str.startswith('data: '):
                        data_json = line_str[6:]
                        if data_json.strip() == '[DONE]':
                            break
                        try:
                            data = json.loads(data_json)
                            delta = data.get('choices', [{}])[0].get('delta', {})
                            # 分别获取reasoning_content和content
                            reasoning = delta.get('reasoning_content')
                            content = delta.get('content')
                            if reasoning:
                                reasoning_parts.append(reasoning)
                            if content:
                                content_parts.append(content)
                        except:
                            pass
            
            reasoning_text = ''.join(reasoning_parts).strip()
            content_text = ''.join(content_parts).strip()
            
            if return_reasoning:
                return {
                    "reasoning": reasoning_text,
                    "content": content_text,
                    "full": reasoning_text + content_text
                }
            else:
                return reasoning_text + content_text
        else:
            raise Exception(f"API调用失败：状态码{resp.status_code}，内容{resp.text[:200]}")
    except Exception as e:
        raise Exception(f"API异常：{str(e)}")

# 简化调用函数（适配Agent节点）
def qwen_generate(prompt: str) -> str:
    return call_qwen_api(prompt)

# ====================== 3. 定义4个核心Agent节点 ======================
def user_info_collector(state: MedicalInquiryState) -> MedicalInquiryState:
    """Agent1：采集用户基础信息"""
    print("\n=== 医疗问诊助手 ===")
    user_info = state["user_info"]
    # 补充缺失的信息（仅在交互模式下）
    try:
        if not user_info["age"]:
            user_info["age"] = input("请输入你的年龄：")
        if not user_info["gender"]:
            user_info["gender"] = input("请输入你的性别（男/女/其他）：")
        if not user_info["symptom"]:
            user_info["symptom"] = input("请描述你的主要症状：")
        if not user_info["duration"]:
            user_info["duration"] = input("请说明症状持续时间（如3天/1周）：")
        if not user_info.get("accompany_symptom"):
            user_info["accompany_symptom"] = input("是否有伴随症状？如有请描述：")
    except (EOFError, OSError):
        # 非交互模式，跳过input
        if not user_info.get("accompany_symptom"):
            user_info["accompany_symptom"] = ""
    
    # 判断是否需要补充（简单规则：核心信息不全则补充）
    state["need_supplement"] = not (user_info["age"] and user_info["symptom"] and user_info["duration"])
    state["user_info"] = user_info
    return state

def symptom_analyzer(state: MedicalInquiryState) -> MedicalInquiryState:
    """Agent2：症状分析（结合知识库+API）"""
    user_info = state["user_info"]
    # 1. 检索相关医学知识
    retrieved_knowledge = medical_knowledge_retriever(user_info["symptom"])
    knowledge_str = "\n".join([f"{i+1}. {k}" for i, k in enumerate(retrieved_knowledge)])
    # 2. 构造分析Prompt
    prompt = f"""
用户基本信息：年龄{user_info['age']}，性别{user_info['gender']}
主要症状：{user_info['symptom']}，持续时间：{user_info['duration']}
伴随症状：{user_info['accompany_symptom']}
相关医学知识：
{knowledge_str}
请分析该症状对应的常见疾病可能性（按概率从高到低排序），仅列举3种，每一种说明概率和原因，不确诊、不推荐药物。
"""
    # 3. 调用API分析
    print("\n=== 症状分析中，请稍候 ===")
    try:
        analysis_result = qwen_generate(prompt)
        print(f"症状分析结果：\n{analysis_result}")
        state["symptom_analysis"] = [{"disease_analysis": analysis_result}]
    except Exception as e:
        print(f"分析失败：{str(e)}")
        state["symptom_analysis"] = [{"disease_analysis": "暂无法完成分析，请稍后重试"}]
    state["need_supplement"] = False
    return state

def health_adviser(state: MedicalInquiryState) -> MedicalInquiryState:
    """Agent3：生成健康建议"""
    analysis = state["symptom_analysis"][0]["disease_analysis"]
    prompt = f"""
基于以下症状分析结果：
{analysis}
生成对应的健康建议（包括护理、饮食、休息等），明确说明“不替代医生诊断，症状加重请及时就医”。
"""
    print("\n=== 生成健康建议中 ===")
    try:
        suggestion = qwen_generate(prompt)
        print(f"健康建议：\n{suggestion}")
        state["health_suggestion"] = {"content": suggestion}
    except Exception as e:
        state["health_suggestion"] = {"content": f"建议生成失败：{str(e)}"}
    return state

def inquiry_summarizer(state: MedicalInquiryState) -> MedicalInquiryState:
    """Agent4：生成问诊总结"""
    user_info = state["user_info"]
    analysis = state["symptom_analysis"][0]["disease_analysis"]
    suggestion = state["health_suggestion"]["content"]
    prompt = f"""
用户信息：{user_info['age']}岁，{user_info['gender']}，症状{user_info['symptom']}（持续{user_info['duration']}）
症状分析：{analysis}
健康建议：{suggestion}
请生成结构化的问诊总结，语言简洁，包含用户信息、核心分析、关键建议，最后附加免责声明。
"""
    print("\n=== 生成问诊总结 ===")
    try:
        summary = qwen_generate(prompt)
        print(f"问诊总结：\n{summary}")
        state["inquiry_summary"] = summary
    except Exception as e:
        state["inquiry_summary"] = f"总结生成失败：{str(e)}"
    return state

# ====================== 4. 定义流转逻辑 ======================
def should_supplement_info(state: MedicalInquiryState) -> str:
    """条件判断：是否需要补充用户信息"""
    if state["need_supplement"]:
        return "user_info_collector"  # 回到信息采集节点
    else:
        return "symptom_analyzer"     # 进入症状分析节点

# ====================== 5. 构建并编译LangGraph图 ======================
def build_medical_graph():
    """构建问诊流程图"""
    # 初始化图
    graph_builder = StateGraph(MedicalInquiryState)
    # 添加节点
    graph_builder.add_node("user_info_collector", user_info_collector)
    graph_builder.add_node("symptom_analyzer", symptom_analyzer)
    graph_builder.add_node("health_adviser", health_adviser)
    graph_builder.add_node("inquiry_summarizer", inquiry_summarizer)
    # 定义流转规则
    graph_builder.add_edge(START, "user_info_collector")  # 起始节点
    graph_builder.add_conditional_edges(
        "user_info_collector",
        should_supplement_info,
        {
            "user_info_collector": "user_info_collector",
            "symptom_analyzer": "symptom_analyzer"
        }
    )
    # 线性流转：分析→建议→总结→结束
    graph_builder.add_edge("symptom_analyzer", "health_adviser")
    graph_builder.add_edge("health_adviser", "inquiry_summarizer")
    graph_builder.add_edge("inquiry_summarizer", END)
    # 编译图
    return graph_builder.compile()

# ====================== 6. 运行智能体 ======================
if __name__ == "__main__":
    # 初始化初始状态
    initial_state = {
        "user_info": {"age": "", "gender": "", "symptom": "", "duration": "", "accompany_symptom": ""},
        "symptom_analysis": [],
        "health_suggestion": {},
        "inquiry_summary": "",
        "need_supplement": False
    }
    # 构建并运行图
    medical_graph = build_medical_graph()
    final_state = medical_graph.invoke(initial_state)
    print("\n=== 问诊结束 ===")