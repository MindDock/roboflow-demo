"""
Roboflow Sports Demo - 检测器模块
使用 Roboflow REST API 进行球员和足球检测（兼容 Python 3.14）
"""
import os
import base64
import requests
from typing import Optional, Tuple, List
import numpy as np
import cv2
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()


class SportsDetector:
    """体育场景目标检测器 - 使用 REST API"""
    
    # Roboflow API 配置
    API_URL = "https://detect.roboflow.com"
    
    # 预训练模型配置
    PLAYER_MODEL = "football-players-detection-3zvbc"
    PLAYER_VERSION = 2
    BALL_MODEL = "football-ball-detection-rejhg"
    BALL_VERSION = 2
    
    def __init__(self, api_key: Optional[str] = None):
        """
        初始化检测器
        
        Args:
            api_key: Roboflow API Key，如果不提供则从环境变量读取
        """
        self.api_key = api_key or os.getenv("ROBOFLOW_API_KEY")
        if not self.api_key:
            raise ValueError(
                "请设置 ROBOFLOW_API_KEY 环境变量或在初始化时提供 api_key 参数"
            )
    
    def _encode_image(self, image: np.ndarray) -> str:
        """将 numpy 图像编码为 base64 字符串"""
        # 转换为 JPEG 格式
        success, buffer = cv2.imencode('.jpg', image)
        if not success:
            raise ValueError("图像编码失败")
        
        # 转换为 base64
        image_base64 = base64.b64encode(buffer).decode('utf-8')
        return image_base64
    
    def _call_api(
        self,
        image: np.ndarray,
        model_id: str,
        version: int,
        confidence: float = 0.3
    ) -> dict:
        """调用 Roboflow API"""
        
        # 编码图像
        image_base64 = self._encode_image(image)
        
        # 构建 URL
        url = f"{self.API_URL}/{model_id}/{version}"
        
        # 请求参数
        params = {
            "api_key": self.api_key,
            "confidence": confidence * 100  # API 使用百分比
        }
        
        # 发送请求
        response = requests.post(
            url,
            params=params,
            data=image_base64,
            headers={"Content-Type": "application/x-www-form-urlencoded"}
        )
        
        if response.status_code != 200:
            raise Exception(f"API 调用失败: {response.status_code} - {response.text}")
        
        return response.json()
    
    def detect_players(
        self, 
        image: np.ndarray,
        confidence: float = 0.3
    ) -> dict:
        """
        检测图像中的球员
        
        Args:
            image: BGR 格式的图像数组
            confidence: 置信度阈值
            
        Returns:
            检测结果字典
        """
        return self._call_api(
            image,
            self.PLAYER_MODEL,
            self.PLAYER_VERSION,
            confidence
        )
    
    def detect_ball(
        self, 
        image: np.ndarray,
        confidence: float = 0.3
    ) -> dict:
        """
        检测图像中的足球
        
        Args:
            image: BGR 格式的图像数组
            confidence: 置信度阈值
            
        Returns:
            检测结果字典
        """
        return self._call_api(
            image,
            self.BALL_MODEL,
            self.BALL_VERSION,
            confidence
        )
    
    def detect_all(
        self, 
        image: np.ndarray,
        confidence: float = 0.3
    ) -> Tuple[dict, dict]:
        """
        同时检测球员和足球
        
        Args:
            image: BGR 格式的图像数组
            confidence: 置信度阈值
            
        Returns:
            (球员检测结果, 足球检测结果)
        """
        players = self.detect_players(image, confidence)
        ball = self.detect_ball(image, confidence)
        
        return players, ball
    
    @staticmethod
    def parse_detections(result: dict) -> List[dict]:
        """
        解析 Roboflow API 返回的检测结果
        
        Args:
            result: API 返回的原始结果
            
        Returns:
            标准化的检测列表
        """
        detections = []
        
        if "predictions" in result:
            for pred in result["predictions"]:
                detection = {
                    "x": pred.get("x", 0),
                    "y": pred.get("y", 0),
                    "width": pred.get("width", 0),
                    "height": pred.get("height", 0),
                    "confidence": pred.get("confidence", 0),
                    "class": pred.get("class", "unknown"),
                    "class_id": pred.get("class_id", -1)
                }
                # 计算边界框坐标
                detection["x1"] = int(detection["x"] - detection["width"] / 2)
                detection["y1"] = int(detection["y"] - detection["height"] / 2)
                detection["x2"] = int(detection["x"] + detection["width"] / 2)
                detection["y2"] = int(detection["y"] + detection["height"] / 2)
                
                detections.append(detection)
                
        return detections
