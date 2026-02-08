"""
Roboflow Sports Demo - 可视化模块
绘制检测框、追踪轨迹和统计信息
"""
from typing import List, Dict, Tuple, Optional
import numpy as np
import cv2

try:
    import supervision as sv
except ImportError:
    sv = None


# 颜色配置 (BGR 格式)
COLORS = {
    "player_team1": (255, 107, 107),   # 红色系
    "player_team2": (107, 203, 255),   # 蓝色系
    "referee": (255, 255, 107),        # 黄色系
    "goalkeeper": (107, 255, 203),     # 绿色系
    "ball": (0, 255, 255),             # 亮黄色
    "default": (180, 180, 180),        # 灰色
}

# 渐变轨迹颜色
TRAJECTORY_COLORS = {
    "player": [(255, 100, 100), (255, 200, 200)],  # 从深到浅
    "ball": [(0, 200, 255), (100, 255, 255)],
}


class SportsVisualizer:
    """体育场景可视化器"""
    
    def __init__(self):
        """初始化可视化器"""
        # 边界框标注器
        if sv is not None:
            self.box_annotator = sv.BoxAnnotator(
                thickness=2,
                color=sv.Color.from_hex("#FF6B6B")
            )
            self.label_annotator = sv.LabelAnnotator(
                text_scale=0.5,
                text_thickness=1,
                text_position=sv.Position.TOP_LEFT
            )
            self.trace_annotator = sv.TraceAnnotator(
                thickness=2,
                trace_length=50,
                position=sv.Position.BOTTOM_CENTER
            )
        
    def draw_detections(
        self,
        frame: np.ndarray,
        detections: sv.Detections,
        labels: Optional[List[str]] = None,
        show_labels: bool = True
    ) -> np.ndarray:
        """
        绘制检测框和标签
        
        Args:
            frame: 输入帧
            detections: 检测结果
            labels: 标签列表
            show_labels: 是否显示标签
            
        Returns:
            标注后的帧
        """
        if sv is None or len(detections) == 0:
            return frame
            
        annotated = frame.copy()
        
        # 绘制边界框
        annotated = self.box_annotator.annotate(
            scene=annotated,
            detections=detections
        )
        
        # 绘制标签
        if show_labels and labels:
            annotated = self.label_annotator.annotate(
                scene=annotated,
                detections=detections,
                labels=labels
            )
            
        return annotated
    
    def draw_trajectories(
        self,
        frame: np.ndarray,
        track_history: Dict[int, List[Tuple[float, float]]],
        color: Tuple[int, int, int] = (255, 100, 100),
        thickness: int = 2,
        fade: bool = True
    ) -> np.ndarray:
        """
        绘制追踪轨迹
        
        Args:
            frame: 输入帧
            track_history: 追踪历史 {track_id: [(x, y), ...]}
            color: 轨迹颜色
            thickness: 线条粗细
            fade: 是否使用渐变效果
            
        Returns:
            绘制轨迹后的帧
        """
        annotated = frame.copy()
        
        for track_id, points in track_history.items():
            if len(points) < 2:
                continue
                
            # 绘制轨迹线
            for i in range(1, len(points)):
                if fade:
                    # 渐变效果 - 越旧越淡
                    alpha = i / len(points)
                    current_color = tuple(int(c * alpha) for c in color)
                    current_thickness = max(1, int(thickness * alpha))
                else:
                    current_color = color
                    current_thickness = thickness
                
                pt1 = (int(points[i-1][0]), int(points[i-1][1]))
                pt2 = (int(points[i][0]), int(points[i][1]))
                
                cv2.line(annotated, pt1, pt2, current_color, current_thickness)
                
        return annotated
    
    def draw_ball_trajectory(
        self,
        frame: np.ndarray,
        trajectory: List[Tuple[float, float]],
        color: Tuple[int, int, int] = (0, 255, 255),
        thickness: int = 3
    ) -> np.ndarray:
        """
        绘制足球轨迹（带发光效果）
        
        Args:
            frame: 输入帧
            trajectory: 轨迹点列表
            color: 轨迹颜色
            thickness: 线条粗细
            
        Returns:
            绘制轨迹后的帧
        """
        if len(trajectory) < 2:
            return frame
            
        annotated = frame.copy()
        
        # 绘制发光效果（多层叠加）
        for glow_size in [thickness + 4, thickness + 2, thickness]:
            glow_alpha = 0.3 if glow_size > thickness else 1.0
            glow_color = tuple(int(c * glow_alpha) for c in color)
            
            for i in range(1, len(trajectory)):
                alpha = i / len(trajectory)
                pt1 = (int(trajectory[i-1][0]), int(trajectory[i-1][1]))
                pt2 = (int(trajectory[i][0]), int(trajectory[i][1]))
                
                current_thickness = max(1, int(glow_size * alpha))
                cv2.line(annotated, pt1, pt2, glow_color, current_thickness)
        
        # 在最后位置绘制足球标记
        if trajectory:
            last_pos = trajectory[-1]
            cv2.circle(
                annotated,
                (int(last_pos[0]), int(last_pos[1])),
                8,
                color,
                -1
            )
            cv2.circle(
                annotated,
                (int(last_pos[0]), int(last_pos[1])),
                10,
                (255, 255, 255),
                2
            )
            
        return annotated
    
    def draw_stats_panel(
        self,
        frame: np.ndarray,
        stats: Dict[str, any],
        position: str = "top-left"
    ) -> np.ndarray:
        """
        绘制统计信息面板
        
        Args:
            frame: 输入帧
            stats: 统计信息字典
            position: 面板位置
            
        Returns:
            带统计面板的帧
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]
        
        # 面板尺寸
        panel_width = 280
        panel_height = len(stats) * 35 + 50
        margin = 15
        
        # 计算位置
        if position == "top-left":
            x, y = margin, margin
        elif position == "top-right":
            x, y = w - panel_width - margin, margin
        elif position == "bottom-left":
            x, y = margin, h - panel_height - margin
        else:
            x, y = w - panel_width - margin, h - panel_height - margin
            
        # 绘制半透明背景
        overlay = annotated.copy()
        cv2.rectangle(
            overlay,
            (x, y),
            (x + panel_width, y + panel_height),
            (30, 30, 30),
            -1
        )
        cv2.addWeighted(overlay, 0.85, annotated, 0.15, 0, annotated)
        
        # 绘制边框
        cv2.rectangle(
            annotated,
            (x, y),
            (x + panel_width, y + panel_height),
            (100, 100, 100),
            1
        )
        
        # 标题
        cv2.putText(
            annotated,
            "⚽ SPORTS ANALYTICS",
            (x + 15, y + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )
        
        # 绘制统计信息
        line_y = y + 60
        for key, value in stats.items():
            # 键
            cv2.putText(
                annotated,
                f"{key}:",
                (x + 15, line_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (180, 180, 180),
                1
            )
            # 值
            cv2.putText(
                annotated,
                str(value),
                (x + 150, line_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )
            line_y += 35
            
        return annotated
    
    def create_heatmap(
        self,
        frame_shape: Tuple[int, int],
        positions: List[Tuple[float, float]],
        radius: int = 30
    ) -> np.ndarray:
        """
        创建位置热力图
        
        Args:
            frame_shape: 帧尺寸 (height, width)
            positions: 位置点列表
            radius: 热力图半径
            
        Returns:
            热力图图像
        """
        h, w = frame_shape[:2]
        heatmap = np.zeros((h, w), dtype=np.float32)
        
        for pos in positions:
            x, y = int(pos[0]), int(pos[1])
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(heatmap, (x, y), radius, 1.0, -1)
        
        # 应用高斯模糊
        heatmap = cv2.GaussianBlur(heatmap, (0, 0), radius / 2)
        
        # 归一化
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()
        
        # 转换为彩色热力图
        heatmap_colored = cv2.applyColorMap(
            (heatmap * 255).astype(np.uint8),
            cv2.COLORMAP_JET
        )
        
        return heatmap_colored
