#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import subprocess
import importlib.util

def check_dependencies():
    """检查必要的依赖是否已安装"""
    required_packages = [
        'flask',
        'opencv-python',
        'numpy',
        'Pillow',
        'werkzeug'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        if package == 'opencv-python':
            spec = importlib.util.find_spec('cv2')
        else:
            spec = importlib.util.find_spec(package)
        
        if spec is None:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ 缺少以下依赖包:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\n请运行以下命令安装依赖:")
        print("pip install -r requirements.txt")
        return False
    
    print("✅ 所有依赖包已安装")
    return True

def main():
    print("🚀 启动监控视频变动检测工具...")
    print("=" * 50)
    
    # 检查依赖
    if not check_dependencies():
        sys.exit(1)
    
    try:
        # 导入并运行Flask应用
        from app import app
        print("✅ 应用启动成功!")
        print("🌐 请在浏览器中访问: http://localhost:8080")
        print("📱 支持移动设备访问: http://[您的IP地址]:8080")
        print("\n按 Ctrl+C 停止服务器")
        print("=" * 50)
        
        app.run(debug=True, host='0.0.0.0', port=8080)
        
    except ImportError as e:
        print(f"❌ 导入错误: {e}")
        print("请确保所有依赖包已正确安装")
        sys.exit(1)
    except Exception as e:
        print(f"❌ 启动失败: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()
