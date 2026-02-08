# Roboflow Sports Demo 🏆⚽

一个酷炫的计算机视觉体育分析 Demo，支持足球比赛视频中的球员追踪、足球检测和轨迹可视化。

## ✨ 功能特性

- 🎯 **球员检测** - 实时检测画面中的所有球员
- ⚽ **足球检测** - 精准识别足球位置
- 📊 **智能追踪** - ByteTRACK 多目标追踪，保持 ID 一致性
- 🎨 **轨迹可视化** - 绘制球员和足球的运动轨迹
- 🌐 **Web 界面** - 现代化 Gradio UI，支持视频上传

## 🚀 快速开始

### 1. 安装依赖

```bash
cd roboflow-demo
pip install -r requirements.txt
```

### 2. 配置 API Key

在 `.env` 文件中设置你的 Roboflow API Key：

```bash
ROBOFLOW_API_KEY=your_api_key_here
```

或通过环境变量：

```bash
export ROBOFLOW_API_KEY=your_api_key_here
```

### 3. 启动应用

```bash
python app.py
```

打开浏览器访问 `http://127.0.0.1:7860`

## 📁 项目结构

```
roboflow-demo/
├── app.py                 # Gradio Web 应用入口
├── requirements.txt       # Python 依赖
├── .env.example          # 环境变量模板
├── src/
│   ├── __init__.py
│   ├── detector.py       # 检测器封装
│   ├── tracker.py        # 追踪器封装
│   └── visualizer.py     # 可视化工具
└── outputs/              # 处理结果输出
```

## 🔑 获取 API Key

1. 访问 [roboflow.com](https://roboflow.com) 注册免费账号
2. 进入 Settings → API Keys
3. 复制你的 API Key

## 📝 License

MIT License
