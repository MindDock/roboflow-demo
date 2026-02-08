"""
Roboflow Sports Demo 🏆⚽
一个酷炫的计算机视觉体育分析 Web 应用
"""
import os
import cv2
import numpy as np
import gradio as gr
from pathlib import Path
from typing import Optional, Tuple
import tempfile
import time

from dotenv import load_dotenv
load_dotenv()

from src.detector import SportsDetector
from src.tracker import SportsTracker, BallTracker
from src.visualizer import SportsVisualizer

# 全局变量
detector: Optional[SportsDetector] = None
player_tracker: Optional[SportsTracker] = None
ball_tracker: Optional[BallTracker] = None
visualizer: Optional[SportsVisualizer] = None

# 输出目录
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def initialize_components(api_key: str) -> str:
    """初始化所有组件"""
    global detector, player_tracker, ball_tracker, visualizer
    
    try:
        detector = SportsDetector(api_key=api_key)
        player_tracker = SportsTracker()
        ball_tracker = BallTracker()
        visualizer = SportsVisualizer()
        return "✅ 初始化成功！系统已就绪。"
    except Exception as e:
        return f"❌ 初始化失败: {str(e)}"


def process_image(image: np.ndarray, show_trajectory: bool = True) -> Tuple[np.ndarray, str]:
    """处理单张图片"""
    global detector, visualizer
    
    if detector is None:
        return image, "❌ 请先在设置中输入 API Key 并初始化系统"
    
    try:
        import supervision as sv
        
        # 检测球员和足球
        player_result, ball_result = detector.detect_all(image)
        
        # 解析检测结果
        players = detector.parse_detections(player_result)
        balls = detector.parse_detections(ball_result)
        
        # 转换为 supervision Detections 格式
        all_detections = players + balls
        
        if all_detections:
            xyxy = np.array([[d["x1"], d["y1"], d["x2"], d["y2"]] for d in all_detections])
            confidence = np.array([d["confidence"] for d in all_detections])
            class_id = np.array([0] * len(players) + [1] * len(balls))
            
            sv_detections = sv.Detections(
                xyxy=xyxy,
                confidence=confidence,
                class_id=class_id
            )
            
            # 生成标签
            labels = []
            for i, d in enumerate(all_detections):
                if i < len(players):
                    labels.append(f"Player {d['confidence']:.2f}")
                else:
                    labels.append(f"Ball {d['confidence']:.2f}")
            
            # 绘制检测结果
            annotated = visualizer.draw_detections(image, sv_detections, labels)
        else:
            annotated = image.copy()
        
        # 绘制统计信息
        stats = {
            "Players": len(players),
            "Ball": "Detected" if balls else "Not Found",
            "Confidence": f"{np.mean([d['confidence'] for d in all_detections]):.2f}" if all_detections else "N/A"
        }
        annotated = visualizer.draw_stats_panel(annotated, stats)
        
        status = f"✅ 检测完成 | 球员: {len(players)} | 足球: {'是' if balls else '否'}"
        return annotated, status
        
    except Exception as e:
        return image, f"❌ 处理失败: {str(e)}"


def process_video(
    video_path: str,
    show_trajectory: bool = True,
    skip_frames: int = 2,
    progress=gr.Progress()
) -> Tuple[str, str]:
    """处理视频文件"""
    global detector, player_tracker, ball_tracker, visualizer
    
    if detector is None:
        return None, "❌ 请先在设置中输入 API Key 并初始化系统"
    
    try:
        import supervision as sv
        
        # 重置追踪器
        player_tracker.reset()
        ball_tracker.reset()
        
        # 打开视频
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None, "❌ 无法打开视频文件"
        
        # 获取视频信息
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # 创建输出视频
        output_path = OUTPUT_DIR / f"output_{int(time.time())}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        frame_count = 0
        processed_count = 0
        total_players = 0
        ball_detected_frames = 0
        
        progress(0, desc="正在处理视频...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # 跳帧处理（节省 API 调用）
            if frame_count % (skip_frames + 1) != 0:
                out.write(frame)
                continue
            
            processed_count += 1
            
            # 检测
            player_result, ball_result = detector.detect_all(frame)
            players = detector.parse_detections(player_result)
            balls = detector.parse_detections(ball_result)
            
            total_players = max(total_players, len(players))
            if balls:
                ball_detected_frames += 1
            
            # 追踪球员
            if players:
                tracked_players = player_tracker.update(players, (height, width))
                
                # 生成标签
                labels = []
                if tracked_players.tracker_id is not None:
                    for i, track_id in enumerate(tracked_players.tracker_id):
                        conf = tracked_players.confidence[i] if tracked_players.confidence is not None else 0
                        labels.append(f"#{track_id} {conf:.2f}")
                
                # 绘制检测框
                frame = visualizer.draw_detections(frame, tracked_players, labels)
                
                # 绘制轨迹
                if show_trajectory:
                    frame = visualizer.draw_trajectories(
                        frame, 
                        player_tracker.track_history,
                        color=(255, 100, 100)
                    )
            
            # 追踪足球
            ball_pos = ball_tracker.update(balls)
            if show_trajectory and ball_tracker.trajectory:
                frame = visualizer.draw_ball_trajectory(frame, ball_tracker.trajectory)
            
            # 绘制统计信息
            stats = {
                "Frame": f"{frame_count}/{total_frames}",
                "Players": len(players),
                "Ball": "✓" if balls else "✗",
                "Tracked": len(player_tracker.track_history)
            }
            frame = visualizer.draw_stats_panel(frame, stats)
            
            out.write(frame)
            
            # 更新进度
            progress(frame_count / total_frames, desc=f"处理中... {frame_count}/{total_frames}")
        
        cap.release()
        out.release()
        
        # 转换为兼容格式
        final_output = OUTPUT_DIR / f"final_{int(time.time())}.mp4"
        os.system(f'ffmpeg -i "{output_path}" -c:v libx264 -preset fast -crf 22 "{final_output}" -y -loglevel quiet')
        
        if final_output.exists():
            output_path.unlink(missing_ok=True)
            output_path = final_output
        
        status = f"""✅ 处理完成！
📊 统计信息:
- 总帧数: {total_frames}
- 处理帧数: {processed_count}
- 最大球员数: {total_players}
- 足球检测帧: {ball_detected_frames}
- 追踪 ID 数: {len(player_tracker.track_history)}
"""
        return str(output_path), status
        
    except Exception as e:
        return None, f"❌ 处理失败: {str(e)}"


# =================== Gradio UI ===================

# 自定义 CSS
custom_css = """
/* 主题色彩 */
:root {
    --primary: #6366f1;
    --primary-hover: #4f46e5;
    --accent: #22d3ee;
    --bg-dark: #0f172a;
    --bg-card: #1e293b;
    --text-primary: #f8fafc;
    --text-secondary: #94a3b8;
}

/* 整体背景 */
.gradio-container {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%) !important;
    min-height: 100vh;
}

/* 标题样式 */
.title-text {
    background: linear-gradient(90deg, #6366f1, #22d3ee, #a855f7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 2.5rem !important;
    font-weight: 800 !important;
    text-align: center;
    margin-bottom: 0.5rem !important;
}

.subtitle-text {
    color: #94a3b8 !important;
    text-align: center;
    font-size: 1.1rem !important;
    margin-bottom: 2rem !important;
}

/* 卡片样式 */
.panel-box {
    background: rgba(30, 41, 59, 0.8) !important;
    border: 1px solid rgba(99, 102, 241, 0.3) !important;
    border-radius: 16px !important;
    backdrop-filter: blur(10px);
    padding: 1.5rem !important;
}

/* 按钮样式 */
.primary-btn {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 12px 24px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4) !important;
}

.primary-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(99, 102, 241, 0.6) !important;
}

/* 输入框样式 */
.input-box input, .input-box textarea {
    background: rgba(15, 23, 42, 0.8) !important;
    border: 1px solid rgba(99, 102, 241, 0.3) !important;
    border-radius: 10px !important;
    color: #f8fafc !important;
}

.input-box input:focus, .input-box textarea:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.2) !important;
}

/* Tab 样式 */
.tabs {
    background: transparent !important;
}

.tab-nav {
    background: rgba(30, 41, 59, 0.6) !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 4px !important;
}

.tab-nav button {
    background: transparent !important;
    border: none !important;
    border-radius: 8px !important;
    color: #94a3b8 !important;
    padding: 10px 20px !important;
    transition: all 0.2s ease !important;
}

.tab-nav button.selected {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
    color: white !important;
}

/* 状态文本 */
.status-text {
    background: rgba(15, 23, 42, 0.8) !important;
    border: 1px solid rgba(34, 211, 238, 0.3) !important;
    border-radius: 10px !important;
    padding: 1rem !important;
    color: #22d3ee !important;
    font-family: 'Fira Code', monospace !important;
}

/* 图片/视频容器 */
.media-container {
    border-radius: 16px !important;
    overflow: hidden !important;
    border: 2px solid rgba(99, 102, 241, 0.3) !important;
}

/* 发光效果 */
.glow-effect {
    box-shadow: 0 0 30px rgba(99, 102, 241, 0.3) !important;
}

/* 滑块样式 */
input[type="range"] {
    accent-color: #6366f1 !important;
}

/* 复选框样式 */
input[type="checkbox"] {
    accent-color: #6366f1 !important;
}
"""

# 构建界面
with gr.Blocks(
    css=custom_css,
    title="Roboflow Sports Demo",
    theme=gr.themes.Base(
        primary_hue="indigo",
        secondary_hue="cyan",
        neutral_hue="slate"
    ).set(
        body_background_fill="*neutral_950",
        block_background_fill="*neutral_900",
        block_border_width="0px",
        button_primary_background_fill="*primary_600",
        button_primary_background_fill_hover="*primary_500",
    )
) as demo:
    
    # 标题
    gr.HTML("""
        <div style="text-align: center; padding: 2rem 0;">
            <h1 class="title-text">🏆 ROBOFLOW SPORTS DEMO ⚽</h1>
            <p class="subtitle-text">AI-Powered Sports Video Analytics | 智能体育视频分析</p>
            <div style="display: flex; justify-content: center; gap: 1rem; margin-top: 1rem;">
                <span style="background: rgba(99, 102, 241, 0.2); color: #a5b4fc; padding: 4px 12px; border-radius: 20px; font-size: 0.85rem;">
                    🎯 Player Detection
                </span>
                <span style="background: rgba(34, 211, 238, 0.2); color: #67e8f9; padding: 4px 12px; border-radius: 20px; font-size: 0.85rem;">
                    ⚽ Ball Tracking
                </span>
                <span style="background: rgba(168, 85, 247, 0.2); color: #c4b5fd; padding: 4px 12px; border-radius: 20px; font-size: 0.85rem;">
                    📊 Analytics
                </span>
            </div>
        </div>
    """)
    
    with gr.Tabs() as tabs:
        
        # =================== 设置标签页 ===================
        with gr.Tab("⚙️ 设置", id="settings"):
            with gr.Row():
                with gr.Column(scale=2):
                    gr.Markdown("### 🔑 API 配置")
                    api_key_input = gr.Textbox(
                        label="Roboflow API Key",
                        placeholder="输入你的 API Key...",
                        type="password",
                        elem_classes=["input-box"]
                    )
                    init_btn = gr.Button(
                        "🚀 初始化系统", 
                        variant="primary",
                        elem_classes=["primary-btn"]
                    )
                    init_status = gr.Textbox(
                        label="状态",
                        interactive=False,
                        elem_classes=["status-text"]
                    )
                    
                with gr.Column(scale=1):
                    gr.Markdown("### 📖 使用说明")
                    gr.Markdown("""
                    1. 从 [roboflow.com](https://roboflow.com) 获取免费 API Key
                    2. 在左侧输入 API Key
                    3. 点击 **初始化系统**
                    4. 切换到 **图片分析** 或 **视频分析** 标签页
                    
                    > 💡 免费额度：每月 1000 次推理
                    """)
            
            init_btn.click(
                fn=initialize_components,
                inputs=[api_key_input],
                outputs=[init_status]
            )
        
        # =================== 图片分析标签页 ===================
        with gr.Tab("🖼️ 图片分析", id="image"):
            with gr.Row():
                with gr.Column(scale=1):
                    image_input = gr.Image(
                        label="上传图片",
                        type="numpy",
                        elem_classes=["media-container"]
                    )
                    with gr.Row():
                        img_trajectory = gr.Checkbox(
                            label="显示轨迹",
                            value=True
                        )
                        analyze_img_btn = gr.Button(
                            "🔍 分析图片",
                            variant="primary",
                            elem_classes=["primary-btn"]
                        )
                        
                with gr.Column(scale=1):
                    image_output = gr.Image(
                        label="分析结果",
                        elem_classes=["media-container", "glow-effect"]
                    )
                    img_status = gr.Textbox(
                        label="分析状态",
                        interactive=False,
                        elem_classes=["status-text"]
                    )
            
            analyze_img_btn.click(
                fn=process_image,
                inputs=[image_input, img_trajectory],
                outputs=[image_output, img_status]
            )
        
        # =================== 视频分析标签页 ===================
        with gr.Tab("🎬 视频分析", id="video"):
            with gr.Row():
                with gr.Column(scale=1):
                    video_input = gr.Video(
                        label="上传视频",
                        elem_classes=["media-container"]
                    )
                    
                    gr.Markdown("### ⚙️ 处理参数")
                    with gr.Row():
                        vid_trajectory = gr.Checkbox(
                            label="显示轨迹",
                            value=True
                        )
                        skip_frames = gr.Slider(
                            label="跳帧数",
                            minimum=0,
                            maximum=10,
                            value=2,
                            step=1,
                            info="增加跳帧可节省 API 调用"
                        )
                    
                    analyze_vid_btn = gr.Button(
                        "🎬 开始分析",
                        variant="primary",
                        elem_classes=["primary-btn"]
                    )
                    
                with gr.Column(scale=1):
                    video_output = gr.Video(
                        label="分析结果",
                        elem_classes=["media-container", "glow-effect"]
                    )
                    vid_status = gr.Textbox(
                        label="处理状态",
                        interactive=False,
                        lines=8,
                        elem_classes=["status-text"]
                    )
            
            analyze_vid_btn.click(
                fn=process_video,
                inputs=[video_input, vid_trajectory, skip_frames],
                outputs=[video_output, vid_status]
            )
        
        # =================== 关于标签页 ===================
        with gr.Tab("ℹ️ 关于", id="about"):
            gr.Markdown("""
            ## 🏆 Roboflow Sports Demo
            
            这是一个基于 [Roboflow](https://roboflow.com) 计算机视觉平台的体育分析演示应用。
            
            ### ✨ 功能特性
            
            | 功能 | 描述 |
            |------|------|
            | 🎯 球员检测 | 实时检测画面中的所有球员 |
            | ⚽ 足球检测 | 精准识别足球位置 |
            | 📊 智能追踪 | ByteTRACK 多目标追踪算法 |
            | 🎨 轨迹可视化 | 绘制运动轨迹和热力图 |
            
            ### 🛠️ 技术栈
            
            - **检测模型**: Roboflow 预训练模型
            - **追踪算法**: ByteTRACK
            - **可视化**: Supervision + OpenCV
            - **Web 框架**: Gradio
            
            ### 📚 参考资源
            
            - [Roboflow Sports GitHub](https://github.com/roboflow/sports)
            - [Supervision 文档](https://supervision.roboflow.com)
            - [Roboflow Universe 数据集](https://universe.roboflow.com)
            
            ---
            
            Made with ❤️ using Roboflow
            """)
    
    # 页脚
    gr.HTML("""
        <div style="text-align: center; padding: 2rem 0; color: #64748b; font-size: 0.9rem;">
            <p>Powered by Roboflow | Supervision | Gradio</p>
            <p>© 2024 Sports Analytics Demo</p>
        </div>
    """)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )
