#!/bin/bash

echo "🚀 启动监控视频变动检测工具..."
echo "=================================="

# 检查Python是否安装
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 未安装，请先安装Python3"
    exit 1
fi

# 检查依赖是否安装
echo "📦 检查依赖包..."
python3 -c "import flask, cv2, numpy" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "📥 安装依赖包..."
    pip3 install -r requirements.txt
fi

# 启动应用
echo "🌐 启动Web服务器..."
echo "📱 访问地址: http://localhost:8080"
echo "🛑 按 Ctrl+C 停止服务器"
echo "=================================="

python3 app.py

