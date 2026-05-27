# 医疗问诊智能助手 - Web界面
# 基于Gradio构建

import os
import sys
import gradio as gr
import requests
from datetime import datetime
from typing import List, Tuple, Optional
import json

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medical_inquiry_agent import (
    build_medical_graph,
    MedicalInquiryState,
    call_qwen_api
)
from medical_retrieval_tool import medical_knowledge_retriever
from config import get_config, setup_logging, logger

# 初始化配置和日志
config = get_config()
setup_logging(
    log_level=config.logging.log_level,
    log_file=config.logging.log_file,
    log_to_console=True,
    log_to_file=True
)


# ==================== 核心功能函数 ====================

def analyze_symptom(
    symptom: str,
    age: str,
    gender: str,
    duration: str,
    accompany_symptom: str,
    history: List
):
    """
    分析症状并生成建议（支持流式输出加载状态）
    
    Args:
        symptom: 主要症状
        age: 年龄
        gender: 性别
        duration: 持续时间
        accompany_symptom: 伴随症状
        history: 对话历史
    
    Yields:
        (回复内容, 更新后的历史)
    """
    if not symptom.strip():
        yield "请输入您的症状描述", history
        return
    
    try:
        logger.info(f"用户咨询: {symptom[:50]}...")
        
        # 显示加载状态
        yield "⏳ 正在检索医学知识库...", history
        
        # 构建用户信息
        user_info = f"""
年龄：{age if age else '未提供'}
性别：{gender if gender else '未提供'}
主要症状：{symptom}
持续时间：{duration if duration else '未提供'}
伴随症状：{accompany_symptom if accompany_symptom else '无'}
"""
        
        # 1. 检索相关知识
        retrieved_knowledge = medical_knowledge_retriever(symptom, top_k=5)
        knowledge_str = "\n".join([f"{i+1}. {k}" for i, k in enumerate(retrieved_knowledge)])
        
        yield "⏳ 正在分析症状...", history
        
        # 2. 构建分析Prompt
        prompt = f"""
用户基本信息：
{user_info}

相关医学知识参考：
{knowledge_str}

请根据以上信息分析该症状对应的常见疾病可能性（按概率从高到低排序，列举3种），并给出健康建议。
要求：
1. 每种疾病说明概率和原因
2. 不确诊、不推荐具体药物
3. 给出护理、饮食、休息等建议
4. 明确说明"不替代医生诊断，症状加重请及时就医"
5. 如果症状严重或有危险信号，强调就医紧迫性
"""
        
        # 3. 调用模型生成回答（返回分离的推理和内容）
        yield "⏳ 正在生成分析报告...", history
        result = call_qwen_api(prompt, return_reasoning=True)
        reasoning = result.get("reasoning", "")
        content = result.get("content", "")
        
        # 4. 格式化输出
        formatted_response = f"""
## 症状分析报告

**患者信息：** {age}岁，{gender}
**主要症状：** {symptom}
**持续时间：** {duration if duration else '未提供'}

---

<details>
<summary>🧠 思考过程（点击展开）</summary>

<div style="color: #888; font-size: 0.9em; padding: 10px; background: #f8f9fa; border-radius: 5px; margin-top: 10px;">

{reasoning if reasoning else "（无推理过程）"}

</div>
</details>

---

### 📋 分析结果

{content if content else result.get("full", "分析结果生成中...")}

---

### 📚 检索参考（知识库片段）

{knowledge_str[:500]}...

---

⚠️ **免责声明：** 本分析仅供参考，不替代执业医师诊断。如症状持续或加重，请及时就医。
"""
        
        # 更新对话历史 (Gradio 6.x 格式)
        user_msg = f"[{age}岁/{gender}] {symptom}（{duration}）"
        history.append({"role": "user", "content": user_msg})
        history.append({"role": "assistant", "content": (content if content else result.get("full", ""))[:500] + "..."})
        
        logger.info("症状分析完成")
        yield formatted_response, history
        
    except Exception as e:
        logger.exception(f"分析失败: {str(e)}")
        error_msg = f"抱歉，分析过程中出现错误：{str(e)}\n请稍后重试或联系管理员。"
        yield error_msg, history


def quick_consult(symptom: str, history: List):
    """快速咨询模式（简化输入）"""
    yield from analyze_symptom(symptom, "成人", "未指定", "未提供", "", history)


def get_knowledge_detail(keyword: str) -> str:
    """查询知识库详情"""
    if not keyword.strip():
        return "请输入要查询的关键词"
    
    try:
        results = medical_knowledge_retriever(keyword, top_k=10)
        formatted = f"## 知识库检索结果：'{keyword}'\n\n"
        for i, r in enumerate(results, 1):
            formatted += f"### {i}. 相关知识\n{r}\n\n---\n\n"
        return formatted
    except Exception as e:
        return f"查询失败：{str(e)}"


def export_report(history: List) -> str:
    """导出问诊记录"""
    if not history:
        return "暂无问诊记录"
    
    def extract_text(content):
        """提取文本内容（处理多种格式）"""
        if isinstance(content, str):
            return content
        elif isinstance(content, dict):
            return content.get("text", str(content))
        elif isinstance(content, list):
            texts = []
            for item in content:
                if isinstance(item, dict):
                    texts.append(item.get("text", ""))
                else:
                    texts.append(str(item))
            return " ".join(texts)
        else:
            return str(content)
    
    report = f"""# 问诊记录导出

导出时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
记录条数：{len(history)}

---

"""
    # 处理历史记录
    i = 1
    user_msg = ""
    for msg in history:
        role = msg.get("role", "")
        content = msg.get("content", "")
        
        # 提取纯文本
        text = extract_text(content)
        
        if role == "user":
            user_msg = text
        elif role == "assistant":
            report += f"""## 第{i}次咨询

**用户：** {user_msg}

**助手：**

{text}

---

"""
            i += 1
    
    # 保存到文件
    filename = f"问诊记录_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(report)
    
    return f"""✅ 报告已导出：`{filename}`

---

{report}"""


def chat_with_history(message: str, history: List) -> tuple:
    """多轮对话处理函数"""
    if not message.strip():
        return history, ""
    
    user_message = message  # 保存用户消息
    
    # 构建对话上下文
    messages = []
    
    # 添加历史对话
    if history:
        for msg in history:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            
            # 处理内容格式
            if isinstance(content, list):
                text = " ".join([item.get("text", "") if isinstance(item, dict) else str(item) for item in content])
            else:
                text = str(content)
            
            messages.append({"role": role, "content": text})
    
    # 添加当前用户消息
    messages.append({"role": "user", "content": user_message})
    
    # RAG检索
    try:
        retrieval_results = medical_knowledge_retriever(user_message, top_k=3)
        retrieval_text = "\n\n".join(retrieval_results) if retrieval_results else "未找到相关知识"
    except Exception as e:
        retrieval_text = "知识库检索暂时不可用"
    
    # 构建提示
    system_prompt = f"""你是一位专业的医疗问诊助手。请根据用户的问题和检索到的医学知识，提供专业、准确的建议。

【检索到的相关知识】
{retrieval_text}

【回答要求】
1. 基于检索到的知识回答问题
2. 如果有历史对话，要结合之前的上下文
3. 给出专业但易懂的建议
4. 必要时提醒就医
5. 不要推荐具体药物"""

    # 构建完整的消息列表
    full_messages = [{"role": "system", "content": system_prompt}] + messages
    
    # 调用LLM
    try:
        # 从环境变量获取API配置
        api_key = os.getenv("QWEN_API_KEY")
        api_url = os.getenv("QWEN_API_URL")
        model_name = os.getenv("QWEN_MODEL_NAME", "qwen2.5-72b-instruct")
        
        if not api_key or not api_url:
            assistant_reply = "抱歉，API配置缺失，请检查环境变量"
        else:
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            }
            
            response = requests.post(
                api_url,
                headers=headers,
                json={
                    "model": model_name,
                    "messages": full_messages,
                    "max_tokens": 2000,
                    "temperature": 0.7,
                    "stream": False
                },
                timeout=60
            )
            response.raise_for_status()
            result = response.json()
            
            # 处理特殊的响应格式
            resp_message = result["choices"][0]["message"]
            assistant_reply = resp_message.get("content")
            
            # 如果content为空，使用reasoning_content
            if not assistant_reply:
                assistant_reply = resp_message.get("reasoning_content", "抱歉，未能生成回复")
            
    except Exception as e:
        assistant_reply = f"抱歉，处理请求时出错：{str(e)}"
    
    # 更新历史 - 使用正确的变量名
    new_history = history.copy() if history else []
    new_history.append({"role": "user", "content": user_message})
    new_history.append({"role": "assistant", "content": assistant_reply})
    
    return new_history, ""


# ==================== Gradio界面 ====================

def create_ui():
    """创建Gradio界面"""
    
    # 自定义CSS
    custom_css = """
    .container {max-width: 1200px; margin: auto;}
    .header {text-align: center; margin-bottom: 20px;}
    .warning-box {background-color: #fff3cd; border: 1px solid #ffc107; padding: 10px; border-radius: 5px;}
    .disclaimer {color: #6c757d; font-size: 0.9em; text-align: center; margin-top: 20px;}
    """
    
    with gr.Blocks(css=custom_css, title="医疗问诊智能助手", theme=gr.themes.Soft()) as demo:
        
        # 标题
        gr.HTML("""
        <div class="header">
            <h1>🏥 医疗问诊智能助手</h1>
            <p>基于RAG增强的医疗问诊系统，提供症状分析和健康建议</p>
        </div>
        """)
        
        # 免责声明
        gr.HTML("""
        <div class="warning-box">
            <strong>⚠️ 重要提示：</strong>本系统仅供参考，不替代执业医师诊断。如有紧急情况，请立即拨打120或前往医院就诊。
        </div>
        """)
        
        with gr.Tabs():
            # Tab 1: 完整问诊
            with gr.TabItem("📝 完整问诊"):
                with gr.Row():
                    with gr.Column(scale=2):
                        gr.Markdown("### 患者信息")
                        with gr.Row():
                            age_input = gr.Textbox(label="年龄", placeholder="如：30岁", value="")
                            gender_input = gr.Radio(["男", "女", "其他"], label="性别", value=None)
                        
                        gr.Markdown("### 症状描述")
                        symptom_input = gr.Textbox(
                            label="主要症状",
                            placeholder="请详细描述您的症状，如：头痛、发热、咳嗽等",
                            lines=3
                        )
                        
                        with gr.Row():
                            duration_input = gr.Textbox(label="持续时间", placeholder="如：3天、1周", value="")
                            accompany_input = gr.Textbox(label="伴随症状", placeholder="如：恶心、呕吐", value="")
                        
                        analyze_btn = gr.Button("🔍 开始分析", variant="primary", size="lg")
                        clear_btn = gr.Button("🗑️ 清空重填", variant="secondary")
                    
                    with gr.Column(scale=3):
                        gr.Markdown("### 分析结果")
                        output_text = gr.Markdown(label="分析报告")
            
            # Tab 2: 快速咨询
            with gr.TabItem("💬 快速咨询"):
                gr.Markdown("### 快速咨询模式")
                gr.Markdown("适用于简单的症状咨询，无需填写详细信息")
                
                quick_input = gr.Textbox(
                    label="请描述您的症状",
                    placeholder="如：最近总是头痛怎么办？",
                    lines=2
                )
                quick_btn = gr.Button("🔍 快速分析", variant="primary")
                quick_output = gr.Markdown(label="分析结果")
            
            # Tab 3: 多轮对话
            with gr.TabItem("🗣️ 多轮对话"):
                gr.Markdown("### 多轮对话模式")
                gr.Markdown("支持连续追问，系统会记住之前的对话内容")
                
                chatbot = gr.Chatbot(label="对话", height=400)
                
                with gr.Row():
                    chat_input = gr.Textbox(
                        label="输入您的问题",
                        placeholder="可以追问、补充症状描述或提出新问题...",
                        lines=2,
                        scale=4
                    )
                    chat_submit = gr.Button("发送", variant="primary", scale=1)
                
                clear_chat_btn = gr.Button("🗑️ 清空对话", variant="secondary")
            
            # Tab 4: 知识库查询
            with gr.TabItem("📚 知识库查询"):
                gr.Markdown("### 医学知识库检索")
                gr.Markdown("查询医学知识库中的相关信息")
                
                kb_input = gr.Textbox(
                    label="输入关键词",
                    placeholder="如：高血压、糖尿病、感冒等"
                )
                kb_btn = gr.Button("🔍 查询知识库", variant="primary")
                kb_output = gr.Markdown(label="查询结果")
            
            # Tab 4: 问诊记录
            with gr.TabItem("📋 问诊记录"):
                gr.Markdown("### 历史问诊记录")
                
                history_box = gr.Chatbot(label="问诊历史", height=400)
                export_btn = gr.Button("📄 导出报告", variant="primary")
                export_output = gr.Markdown(label="导出结果")
        
        # 底部免责声明
        gr.HTML("""
        <div class="disclaimer">
            <p>© 2026 医疗问诊智能助手 | 基于LangGraph + RAG技术构建</p>
            <p>本系统所有建议仅供参考，不构成医疗诊断。如有健康问题，请咨询专业医生。</p>
        </div>
        """)
        
        # 事件绑定
        analyze_btn.click(
            fn=analyze_symptom,
            inputs=[symptom_input, age_input, gender_input, duration_input, accompany_input, history_box],
            outputs=[output_text, history_box]
        )
        
        clear_btn.click(
            fn=lambda: ["", "", None, "", "", "", []],
            outputs=[symptom_input, age_input, gender_input, duration_input, accompany_input, output_text, history_box]
        )
        
        quick_btn.click(
            fn=quick_consult,
            inputs=[quick_input, history_box],
            outputs=[quick_output, history_box]
        )
        
        # 多轮对话事件绑定
        chat_submit.click(
            fn=chat_with_history,
            inputs=[chat_input, chatbot],
            outputs=[chatbot, chat_input]
        )
        
        chat_input.submit(
            fn=chat_with_history,
            inputs=[chat_input, chatbot],
            outputs=[chatbot, chat_input]
        )
        
        clear_chat_btn.click(
            fn=lambda: ([], ""),
            outputs=[chatbot, chat_input]
        )
        
        kb_btn.click(
            fn=get_knowledge_detail,
            inputs=[kb_input],
            outputs=[kb_output]
        )
        
        export_btn.click(
            fn=export_report,
            inputs=[history_box],
            outputs=[export_output]
        )
    
    return demo


# ==================== 启动应用 ====================

def main():
    """启动Web应用"""
    logger.info("正在启动医疗问诊智能助手...")
    
    # 创建并启动界面
    demo = create_ui()
    
    # 启动服务
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        quiet=False
    )


if __name__ == "__main__":
    main()
