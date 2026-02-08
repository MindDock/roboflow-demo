"""
Roboflow Sports Demo - 追踪器模块
使用 ByteTRACK 进行多目标追踪
"""
from typing import List, Dict, Optional, Tuple
import numpy as np

try:
    import supervision as sv
except ImportError:
    sv = None


class SportsTracker:
    """体育场景多目标追踪器"""
    
    def __init__(
        self,
        track_thresh: float = 0.25,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        frame_rate: int = 30
    ):
        """
        初始化追踪器
        
        Args:
            track_thresh: 追踪置信度阈值
            track_buffer: 追踪缓冲帧数
            match_thresh: 匹配阈值
            frame_rate: 视频帧率
        """
        if sv is None:
            raise ImportError("请安装 supervision 库: pip install supervision")
            
        self.tracker = sv.ByteTrack(
            track_activation_threshold=track_thresh,
            lost_track_buffer=track_buffer,
            minimum_matching_threshold=match_thresh,
            frame_rate=frame_rate
        )
        
        # 存储追踪历史用于绘制轨迹
        self.track_history: Dict[int, List[Tuple[float, float]]] = {}
        self.max_history_length = 50
        
    def update(
        self, 
        detections: List[dict],
        image_shape: Tuple[int, int]
    ) -> sv.Detections:
        """
        更新追踪状态
        
        Args:
            detections: 检测结果列表
            image_shape: 图像尺寸 (height, width)
            
        Returns:
            带有追踪 ID 的检测结果
        """
        if not detections:
            return sv.Detections.empty()
        
        # 转换为 supervision Detections 格式
        xyxy = np.array([
            [d["x1"], d["y1"], d["x2"], d["y2"]] 
            for d in detections
        ])
        confidence = np.array([d["confidence"] for d in detections])
        class_id = np.array([d.get("class_id", 0) for d in detections])
        
        sv_detections = sv.Detections(
            xyxy=xyxy,
            confidence=confidence,
            class_id=class_id
        )
        
        # 应用追踪
        tracked = self.tracker.update_with_detections(sv_detections)
        
        # 更新历史轨迹
        if tracked.tracker_id is not None:
            for i, track_id in enumerate(tracked.tracker_id):
                if track_id is not None:
                    # 计算中心点
                    x1, y1, x2, y2 = tracked.xyxy[i]
                    center = ((x1 + x2) / 2, (y1 + y2) / 2)
                    
                    if track_id not in self.track_history:
                        self.track_history[track_id] = []
                    
                    self.track_history[track_id].append(center)
                    
                    # 限制历史长度
                    if len(self.track_history[track_id]) > self.max_history_length:
                        self.track_history[track_id].pop(0)
        
        return tracked
    
    def get_trajectory(self, track_id: int) -> List[Tuple[float, float]]:
        """
        获取指定追踪 ID 的轨迹
        
        Args:
            track_id: 追踪 ID
            
        Returns:
            轨迹点列表
        """
        return self.track_history.get(track_id, [])
    
    def reset(self):
        """重置追踪器状态"""
        self.tracker.reset()
        self.track_history.clear()


class BallTracker:
    """足球专用追踪器 - 使用简化的追踪逻辑"""
    
    def __init__(self, max_distance: float = 100):
        """
        初始化足球追踪器
        
        Args:
            max_distance: 最大关联距离（像素）
        """
        self.last_position: Optional[Tuple[float, float]] = None
        self.trajectory: List[Tuple[float, float]] = []
        self.max_history = 100
        self.max_distance = max_distance
        self.lost_frames = 0
        self.max_lost_frames = 10
        
    def update(self, detections: List[dict]) -> Optional[Tuple[float, float]]:
        """
        更新足球位置
        
        Args:
            detections: 足球检测结果列表
            
        Returns:
            当前足球位置或 None
        """
        if not detections:
            self.lost_frames += 1
            if self.lost_frames > self.max_lost_frames:
                self.last_position = None
            return self.last_position
        
        # 如果有多个检测，选择置信度最高的
        best = max(detections, key=lambda d: d["confidence"])
        
        center = (
            (best["x1"] + best["x2"]) / 2,
            (best["y1"] + best["y2"]) / 2
        )
        
        # 验证是否与上一帧位置合理
        if self.last_position is not None:
            dist = np.sqrt(
                (center[0] - self.last_position[0]) ** 2 +
                (center[1] - self.last_position[1]) ** 2
            )
            if dist > self.max_distance * 3:  # 允许快速移动但限制异常跳变
                # 可能是误检测，使用预测位置
                if self.lost_frames < self.max_lost_frames:
                    return self.last_position
        
        self.last_position = center
        self.trajectory.append(center)
        self.lost_frames = 0
        
        # 限制轨迹长度
        if len(self.trajectory) > self.max_history:
            self.trajectory.pop(0)
            
        return center
    
    def get_trajectory(self) -> List[Tuple[float, float]]:
        """获取足球轨迹"""
        return self.trajectory.copy()
    
    def reset(self):
        """重置追踪器"""
        self.last_position = None
        self.trajectory.clear()
        self.lost_frames = 0
