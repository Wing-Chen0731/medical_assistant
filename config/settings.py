# 配置管理模块
# 统一管理项目配置，支持环境变量覆盖

import os
from typing import Optional
from dataclasses import dataclass, field
from dotenv import load_dotenv

# 加载.env文件
load_dotenv()


@dataclass
class ModelConfig:
    """模型配置"""
    api_key: str = field(default_factory=lambda: os.getenv("QWEN_API_KEY", ""))
    api_url: str = field(default_factory=lambda: os.getenv("QWEN_API_URL", "https://api.example.com/v1/chat/completions"))
    model_name: str = field(default_factory=lambda: os.getenv("QWEN_MODEL_NAME", "qwen2.5-72b-instruct"))
    temperature: float = 0.7
    max_tokens: int = 1024
    timeout: int = 30
    
    def validate(self) -> bool:
        """验证配置是否有效"""
        if not self.api_key:
            raise ValueError("API_KEY 未配置，请检查环境变量或.env文件")
        return True


@dataclass
class RAGConfig:
    """RAG配置"""
    knowledge_base_path: str = "data/medical_knowledge.txt"
    vector_db_path: str = "local_faiss_medical_db"
    embedding_model: str = "all-MiniLM-L6-v2"
    device: str = "cpu"
    chunk_size: int = 150
    chunk_overlap: int = 20
    top_k: int = 5


@dataclass
class LoggingConfig:
    """日志配置"""
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_file: str = "logs/medical_rag.log"
    log_to_console: bool = True
    log_to_file: bool = True


@dataclass
class AppConfig:
    """应用总配置"""
    app_name: str = "医疗问诊智能助手"
    version: str = "1.0.0"
    debug: bool = False
    
    model: ModelConfig = field(default_factory=ModelConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    
    def validate(self) -> bool:
        """验证配置"""
        self.model.validate()
        return True


# 全局配置实例
_config: Optional[AppConfig] = None


def get_config() -> AppConfig:
    """获取配置实例（单例模式）"""
    global _config
    if _config is None:
        _config = AppConfig()
    return _config


def reload_config() -> AppConfig:
    """重新加载配置"""
    global _config
    _config = AppConfig()
    return _config


# 便捷访问
config = get_config()


if __name__ == "__main__":
    # 测试配置
    cfg = get_config()
    print(f"应用名称: {cfg.app_name}")
    print(f"版本: {cfg.version}")
    print(f"模型: {cfg.model.model_name}")
    print(f"知识库路径: {cfg.rag.knowledge_base_path}")
    print(f"日志级别: {cfg.logging.log_level}")
