# 测试API调用 - 流式解析
import os
import requests
import json
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv('QWEN_API_KEY')
api_url = os.getenv('QWEN_API_URL')
model_name = os.getenv('QWEN_MODEL_NAME')

print('='*60)
print('API测试 - 流式模式')
print('='*60)
print()

headers = {
    'Authorization': f'Bearer {api_key}',
    'Content-Type': 'application/json'
}

body = {
    'model': model_name,
    'messages': [
        {'role': 'user', 'content': '你好，请简短回复'}
    ],
    'max_tokens': 100
}

print('发送请求...')
resp = requests.post(api_url, headers=headers, json=body, timeout=60, stream=True)
print('状态码:', resp.status_code)
print()

full_content = ''
print('API回复: ', end='', flush=True)

for line in resp.iter_lines():
    if line:
        line_str = line.decode('utf-8')
        if line_str.startswith('data: '):
            data_json = line_str[6:]  # 去掉 "data: " 前缀
            if data_json.strip() == '[DONE]':
                break
            try:
                data = json.loads(data_json)
                choices = data.get('choices', [])
                if choices:
                    delta = choices[0].get('delta', {})
                    content = delta.get('content', '')
                    if content:
                        print(content, end='', flush=True)
                        full_content += content
            except json.JSONDecodeError:
                pass

print()
print()
print('='*60)
print('完整回复长度:', len(full_content))
print('='*60)
