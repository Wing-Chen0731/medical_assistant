# 医学知识库检索工具：输入症状→返回Top5相关知识
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# 初始化Embedding模型（中文模型，支持中文语义检索）
embedding_model = HuggingFaceEmbeddings(
    model_name="shibing624/text2vec-base-chinese",  # 中文语义向量模型
    model_kwargs={"device": "cpu"}
)

def build_medical_db():
    """构建并加载本地FAISS医学知识库"""
    # 读取文本
    with open("data/medical_knowledge.txt", "r", encoding="utf-8") as f:
        text = f.read()
    print(f"知识库加载完成，共{len(text)}字符")
    
    # 按疾病条目分块（每个[疾病名]作为一个块）
    chunks = []
    current_chunk = []
    
    for line in text.split('\n'):
        # 跳过注释和分隔线
        if line.startswith('#') or line.startswith('==='):
            continue
        # 遇到新的疾病条目，保存当前块并开始新块
        if line.startswith('[') and line.endswith(']'):
            if current_chunk:
                chunk_text = '\n'.join(current_chunk).strip()
                if len(chunk_text) > 50:  # 过滤太短的块
                    chunks.append(chunk_text)
            current_chunk = [line]
        elif line.strip():  # 非空行
            current_chunk.append(line)
    
    # 保存最后一个块
    if current_chunk:
        chunk_text = '\n'.join(current_chunk).strip()
        if len(chunk_text) > 50:
            chunks.append(chunk_text)
    
    print(f"共分割为{len(chunks)}个知识块")
    
    # 构建向量库并保存
    db = FAISS.from_texts(chunks, embedding_model)
    db.save_local("local_faiss_medical_db")
    print("向量库保存成功")
    return db

def medical_knowledge_retriever(symptom: str, top_k: int = 5) -> list:
    """检索症状相关的医学知识"""
    try:
        # 加载本地向量库
        db = FAISS.load_local(
            "local_faiss_medical_db",
            embedding_model,
            allow_dangerous_deserialization=True
        )
        # 检索Top5
        docs = db.similarity_search(symptom, k=top_k)
        return [doc.page_content for doc in docs]
    except:
        # 首次运行先构建库
        build_medical_db()
        return medical_knowledge_retriever(symptom, top_k)

# 测试检索功能（可选）
if __name__ == "__main__":
    print(medical_knowledge_retriever("咳嗽流涕"))