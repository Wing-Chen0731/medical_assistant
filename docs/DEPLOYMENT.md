# 部署文档

## 一、环境要求

### 1.1 硬件要求

| 配置项 | 最低要求 | 推荐配置 |
|--------|----------|----------|
| CPU | 2核 | 4核+ |
| 内存 | 4GB | 8GB+ |
| 存储 | 2GB | 5GB+ |
| GPU | 无需 | 可选（加速向量检索） |

### 1.2 软件要求

| 软件 | 版本要求 |
|------|----------|
| Python | 3.10+ |
| pip | 21.0+ |
| Git | 2.0+ |
| Docker | 20.0+（可选） |

### 1.3 网络要求

- 需要访问通义千问API（或其他LLM API）
- 首次运行需下载嵌入模型（约100MB）

---

## 二、本地部署

### 2.1 方式一：直接运行

**Step 1: 克隆项目**
```bash
git clone https://github.com/your-repo/medical_rag.git
cd medical_rag
```

**Step 2: 创建虚拟环境**
```bash
# Linux/Mac
python -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

**Step 3: 安装依赖**
```bash
pip install -r requirements.txt
```

**Step 4: 配置环境变量**
```bash
# 复制示例配置
cp .env.example .env

# 编辑配置文件
nano .env  # 或使用其他编辑器
```

必填配置项：
```bash
QWEN_API_KEY=your_api_key_here
QWEN_API_URL=https://api.example.com/v1/chat/completions
QWEN_MODEL_NAME=qwen2.5-72b-instruct
```

**Step 5: 初始化知识库**
```bash
# 首次运行会自动构建向量库
python -c "from medical_retrieval_tool import build_medical_db; build_medical_db()"
```

**Step 6: 启动服务**
```bash
# 启动Web界面
python app.py

# 或启动命令行版本
python medical_inquiry_agent.py
```

**Step 7: 访问服务**

打开浏览器访问：http://localhost:7860

---

### 2.2 方式二：Docker部署

**Step 1: 构建镜像**
```bash
docker build -t medical-rag:latest .
```

**Step 2: 运行容器**
```bash
docker run -d \
  --name medical-rag \
  -p 7860:7860 \
  -e QWEN_API_KEY=your_api_key_here \
  -e QWEN_API_URL=https://api.example.com/v1/chat/completions \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/logs:/app/logs \
  medical-rag:latest
```

**Step 3: 查看日志**
```bash
docker logs -f medical-rag
```

**Step 4: 停止服务**
```bash
docker stop medical-rag
docker rm medical-rag
```

---

### 2.3 方式三：Docker Compose

创建 `docker-compose.yml`：
```yaml
version: '3.8'

services:
  medical-rag:
    build: .
    container_name: medical-rag
    ports:
      - "7860:7860"
    environment:
      - QWEN_API_KEY=${QWEN_API_KEY}
      - QWEN_API_URL=${QWEN_API_URL}
      - QWEN_MODEL_NAME=${QWEN_MODEL_NAME:-qwen2.5-72b-instruct}
      - LOG_LEVEL=${LOG_LEVEL:-INFO}
    volumes:
      - ./data:/app/data
      - ./logs:/app/logs
      - ./local_faiss_medical_db:/app/local_faiss_medical_db
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:7860"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 10s
```

运行：
```bash
docker-compose up -d
```

---

## 三、生产环境部署

### 3.1 使用Nginx反向代理

**Nginx配置示例**：
```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://127.0.0.1:7860;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        
        # WebSocket支持
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
    }
}
```

### 3.2 使用Systemd管理服务

创建服务文件 `/etc/systemd/system/medical-rag.service`：
```ini
[Unit]
Description=Medical RAG Service
After=network.target

[Service]
Type=simple
User=www-data
WorkingDirectory=/opt/medical_rag
Environment="PATH=/opt/medical_rag/venv/bin"
ExecStart=/opt/medical_rag/venv/bin/python app.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

管理命令：
```bash
# 启动服务
sudo systemctl start medical-rag

# 开机自启
sudo systemctl enable medical-rag

# 查看状态
sudo systemctl status medical-rag

# 查看日志
sudo journalctl -u medical-rag -f
```

### 3.3 使用Supervisor管理进程

配置文件 `/etc/supervisor/conf.d/medical-rag.conf`：
```ini
[program:medical-rag]
directory=/opt/medical_rag
command=/opt/medical_rag/venv/bin/python app.py
user=www-data
autostart=true
autorestart=true
redirect_stderr=true
stdout_logfile=/var/log/medical-rag/app.log
```

---

## 四、配置说明

### 4.1 环境变量

| 变量名 | 必填 | 默认值 | 说明 |
|--------|------|--------|------|
| QWEN_API_KEY | 是 | - | 通义千问API密钥 |
| QWEN_API_URL | 是 | - | API地址 |
| QWEN_MODEL_NAME | 否 | qwen2.5-72b-instruct | 模型名称 |
| DEBUG | 否 | false | 调试模式 |
| LOG_LEVEL | 否 | INFO | 日志级别 |
| USE_GPU | 否 | false | 是否使用GPU |

### 4.2 应用配置

编辑 `config/settings.py` 可修改：
- 模型参数（temperature、max_tokens）
- RAG参数（chunk_size、top_k）
- 日志配置

---

## 五、常见问题

### Q1: 嵌入模型下载失败

**问题**：首次运行时下载嵌入模型失败

**解决**：
```bash
# 手动下载模型
pip install huggingface-hub
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# 或设置镜像
export HF_ENDPOINT=https://hf-mirror.com
```

### Q2: FAISS向量库加载失败

**问题**：向量库文件损坏或不存在

**解决**：
```bash
# 删除旧向量库
rm -rf local_faiss_medical_db

# 重新构建
python -c "from medical_retrieval_tool import build_medical_db; build_medical_db()"
```

### Q3: API调用超时

**问题**：大模型API调用超时

**解决**：
```bash
# 增加超时时间
# 在 config/settings.py 中修改
ModelConfig.timeout = 60
```

### Q4: 内存不足

**问题**：运行时内存不足

**解决**：
```bash
# 减小分块大小
# 在 config/settings.py 中修改
RAGConfig.chunk_size = 100
RAGConfig.chunk_overlap = 10
```

### Q5: 端口被占用

**问题**：7860端口被占用

**解决**：
```bash
# 修改端口
# 在 app.py 中修改
demo.launch(server_port=8080)
```

---

## 六、监控与日志

### 6.1 日志位置

- 应用日志：`logs/medical_rag.log`
- Docker日志：`docker logs medical-rag`

### 6.2 健康检查

```bash
# 检查服务是否运行
curl http://localhost:7860

# 检查Docker容器健康状态
docker inspect --format='{{.State.Health.Status}}' medical-rag
```

---

## 七、升级与备份

### 7.1 备份

```bash
# 备份知识库和数据
tar -czf backup_$(date +%Y%m%d).tar.gz data/ local_faiss_medical_db/
```

### 7.2 升级

```bash
# 拉取最新代码
git pull origin main

# 更新依赖
pip install -r requirements.txt --upgrade

# 重启服务
sudo systemctl restart medical-rag
# 或
docker-compose restart
```

---

*部署文档版本: 1.0.0*
