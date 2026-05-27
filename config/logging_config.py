# 日志配置模块
# 提供统一的日志管理

import os
import logging
import sys
from datetime import datetime
from typing import Optional


def setup_logging(
    log_level: str = "INFO",
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    log_file: Optional[str] = None,
    log_to_console: bool = True,
    log_to_file: bool = True
) -> logging.Logger:
    """
    配置日志系统
    
    Args:
        log_level: 日志级别 (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_format: 日志格式
        log_file: 日志文件路径
        log_to_console: 是否输出到控制台
        log_to_file: 是否输出到文件
    
    Returns:
        配置好的Logger实例
    """
    # 创建日志目录
    if log_to_file and log_file:
        log_dir = os.path.dirname(log_file)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)
    
    # 获取根日志器
    logger = logging.getLogger("medical_rag")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    
    # 清除已有的处理器
    logger.handlers.clear()
    
    # 创建格式器
    formatter = logging.Formatter(log_format, datefmt="%Y-%m-%d %H:%M:%S")
    
    # 控制台处理器
    if log_to_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, log_level.upper(), logging.INFO))
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # 文件处理器
    if log_to_file and log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(getattr(logging, log_level.upper(), logging.INFO))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_logger(name: str = "medical_rag") -> logging.Logger:
    """
    获取日志器
    
    Args:
        name: 日志器名称
    
    Returns:
        Logger实例
    """
    return logging.getLogger(name)


class LoggerAdapter:
    """日志适配器，提供更便捷的日志记录方法"""
    
    def __init__(self, name: str = "medical_rag"):
        self.logger = get_logger(name)
    
    def debug(self, msg: str, *args, **kwargs):
        self.logger.debug(msg, *args, **kwargs)
    
    def info(self, msg: str, *args, **kwargs):
        self.logger.info(msg, *args, **kwargs)
    
    def warning(self, msg: str, *args, **kwargs):
        self.logger.warning(msg, *args, **kwargs)
    
    def error(self, msg: str, *args, **kwargs):
        self.logger.error(msg, *args, **kwargs)
    
    def critical(self, msg: str, *args, **kwargs):
        self.logger.critical(msg, *args, **kwargs)
    
    def exception(self, msg: str, *args, **kwargs):
        self.logger.exception(msg, *args, **kwargs)
    
    def log_request(self, user_input: str, response: str = None):
        """记录用户请求"""
        self.info(f"用户输入: {user_input[:100]}...")
        if response:
            self.info(f"系统响应: {response[:100]}...")
    
    def log_error(self, error_type: str, error_msg: str, details: dict = None):
        """记录错误"""
        self.error(f"[{error_type}] {error_msg}")
        if details:
            self.error(f"详细信息: {details}")


# 初始化默认日志配置
def init_default_logging():
    """初始化默认日志配置"""
    return setup_logging(
        log_level="INFO",
        log_file="logs/medical_rag.log",
        log_to_console=True,
        log_to_file=True
    )


# 创建默认日志器
logger = LoggerAdapter()


if __name__ == "__main__":
    # 测试日志
    init_default_logging()
    logger.info("日志系统初始化完成")
    logger.warning("这是一条警告日志")
    logger.error("这是一条错误日志")
    logger.log_request("我最近头痛", "可能是紧张性头痛...")
