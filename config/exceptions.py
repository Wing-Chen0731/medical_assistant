# 异常处理模块
# 定义统一的异常类型和处理机制

from typing import Optional, Dict, Any


class MedicalRAGError(Exception):
    """医疗RAG系统基础异常"""
    
    def __init__(self, message: str, code: Optional[str] = None, details: Optional[Dict[str, Any]] = None):
        self.message = message
        self.code = code or "UNKNOWN_ERROR"
        self.details = details or {}
        super().__init__(self.message)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "error": True,
            "code": self.code,
            "message": self.message,
            "details": self.details
        }


class ConfigurationError(MedicalRAGError):
    """配置错误"""
    
    def __init__(self, message: str, config_key: Optional[str] = None):
        details = {"config_key": config_key} if config_key else {}
        super().__init__(message, code="CONFIG_ERROR", details=details)


class APIError(MedicalRAGError):
    """API调用错误"""
    
    def __init__(self, message: str, status_code: Optional[int] = None, api_response: Optional[str] = None):
        details = {
            "status_code": status_code,
            "api_response": api_response
        }
        super().__init__(message, code="API_ERROR", details=details)


class KnowledgeBaseError(MedicalRAGError):
    """知识库错误"""
    
    def __init__(self, message: str, kb_path: Optional[str] = None):
        details = {"kb_path": kb_path} if kb_path else {}
        super().__init__(message, code="KB_ERROR", details=details)


class RetrievalError(MedicalRAGError):
    """检索错误"""
    
    def __init__(self, message: str, query: Optional[str] = None):
        details = {"query": query} if query else {}
        super().__init__(message, code="RETRIEVAL_ERROR", details=details)


class GenerationError(MedicalRAGError):
    """生成错误"""
    
    def __init__(self, message: str, prompt: Optional[str] = None):
        details = {"prompt": prompt[:200] if prompt else None}
        super().__init__(message, code="GENERATION_ERROR", details=details)


class ValidationError(MedicalRAGError):
    """输入验证错误"""
    
    def __init__(self, message: str, field: Optional[str] = None, value: Optional[Any] = None):
        details = {
            "field": field,
            "value": str(value)[:100] if value else None
        }
        super().__init__(message, code="VALIDATION_ERROR", details=details)


class RateLimitError(MedicalRAGError):
    """速率限制错误"""
    
    def __init__(self, message: str = "请求过于频繁，请稍后再试", retry_after: Optional[int] = None):
        details = {"retry_after": retry_after}
        super().__init__(message, code="RATE_LIMIT_ERROR", details=details)


class TimeoutError(MedicalRAGError):
    """超时错误"""
    
    def __init__(self, message: str = "请求超时", timeout: Optional[int] = None):
        details = {"timeout": timeout}
        super().__init__(message, code="TIMEOUT_ERROR", details=details)


# 异常处理装饰器
def handle_errors(default_response: str = "抱歉，系统遇到问题，请稍后再试"):
    """
    异常处理装饰器
    
    Args:
        default_response: 发生异常时的默认响应
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except MedicalRAGError as e:
                from config.logging_config import logger
                logger.error(f"业务异常: {e.code} - {e.message}", details=e.details)
                return {"error": True, "message": e.message, "code": e.code}
            except Exception as e:
                from config.logging_config import logger
                logger.exception(f"系统异常: {str(e)}")
                return {"error": True, "message": default_response, "code": "SYSTEM_ERROR"}
        return wrapper
    return decorator


# 重试装饰器
def retry(max_retries: int = 3, delay: float = 1.0, exceptions: tuple = (Exception,)):
    """
    重试装饰器
    
    Args:
        max_retries: 最大重试次数
        delay: 重试间隔（秒）
        exceptions: 需要重试的异常类型
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            import time
            last_exception = None
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < max_retries:
                        from config.logging_config import logger
                        logger.warning(f"第{attempt + 1}次尝试失败，{delay}秒后重试: {str(e)}")
                        time.sleep(delay)
                    else:
                        raise last_exception
            
            raise last_exception
        return wrapper
    return decorator


if __name__ == "__main__":
    # 测试异常
    try:
        raise APIError("API调用失败", status_code=500, api_response="Internal Server Error")
    except MedicalRAGError as e:
        print(f"错误代码: {e.code}")
        print(f"错误消息: {e.message}")
        print(f"错误详情: {e.details}")
        print(f"字典格式: {e.to_dict()}")
