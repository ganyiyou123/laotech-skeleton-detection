import os
import warnings
import logging
import uuid
import socket

# 在导入ultralytics之前禁用所有警告（必须在最前面）
os.environ['PYTHONWARNINGS'] = 'ignore'
os.environ['PYTORCH_WARN_LEVEL'] = 'ERROR'
warnings.filterwarnings('ignore')
warnings.filterwarnings('ignore', message='.*NNPACK.*')
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=RuntimeWarning)

from ultralytics import YOLO
import numpy as np
from typing import List, Dict, Any, Optional
import time

# YOLO Pose关键点名称（17个关键点）
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]

class Detector:
    # 模型类型映射
    MODEL_TYPES = {
        'n': 'yolov8n-pose.pt',  # Nano - 最快，精度最低
        's': 'yolov8s-pose.pt',  # Small - 平衡选择
        'm': 'yolov8m-pose.pt',  # Medium - 较高精度
        'l': 'yolov8l-pose.pt',  # Large - 高精度
        'x': 'yolov8x-pose.pt',  # XLarge - 最高精度
    }

    def __init__(self, model_path: Optional[str] = None, device_mode: str = "cpu", model_type: str = "n"):
        # 根据 model_type 确定模型路径
        if model_path is None or model_path == "":
            model_path = self.MODEL_TYPES.get(model_type, "yolov8n-pose.pt")

        self.model_type = model_type
        self.device_mode = device_mode.lower()

        # 根据设备模式设置环境
        if self.device_mode == "cpu":
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
            self.device = 'cpu'
        else:
            self.device = 'cuda' if self.device_mode == "gpu" else 'cpu'

        try:
            self.model = YOLO(model_path)
            # 将模型移到指定设备
            if hasattr(self.model.model, 'to'):
                self.model.model.to(self.device)
            print(f"加载模型: {model_path} (设备: {self.device})")
        except Exception as e:
            print(f"加载模型失败: {e}")
            raise

    def set_device(self, device_mode: str):
        """更改设备模式"""
        self.device_mode = device_mode.lower()
        if self.device_mode == "cpu":
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
            self.device = 'cpu'
        else:
            self.device = 'cuda' if self.device_mode == "gpu" else 'cpu'

        if hasattr(self.model.model, 'to'):
            self.model.model.to(self.device)
        print(f"设备模式已切换为: {self.device}")

    def detect(self, frame, conf_threshold=0.5, keypoint_conf_threshold=0.3, min_keypoints=5) -> List[Dict[str, Any]]:
        """检测人体骨架

        Args:
            frame: 输入图像
            conf_threshold: 边界框置信度阈值，默认0.5
            keypoint_conf_threshold: 关键点置信度阈值，默认0.3
            min_keypoints: 最小关键点数量，默认5
        """
        if frame is None:
            return []

        try:
            # 使用置信度阈值过滤检测结果
            results = self.model(frame, device=self.device, verbose=False, conf=conf_threshold)
            detections = []

            if results[0].keypoints is None:
                return []

            boxes = results[0].boxes
            keypoints = results[0].keypoints

            for person_id in range(len(boxes)):
                box = boxes[person_id]
                if box.cls == 0:  # 只处理人体类别
                    # 检查边界框置信度
                    box_conf = float(box.conf[0].cpu().numpy())
                    if box_conf < conf_threshold:
                        continue

                    # 获取边界框
                    bbox = box.xyxy[0].cpu().numpy()

                    # 获取关键点
                    if person_id < len(keypoints.data):
                        keypoints_data = keypoints.data[person_id].cpu().numpy()

                        keypoint_list = []
                        valid_keypoints = 0
                        for i, kpt in enumerate(keypoints_data):
                            if i < len(KEYPOINT_NAMES):
                                kpt_conf = float(kpt[2])
                                # 只保留置信度足够高的关键点
                                if kpt_conf >= keypoint_conf_threshold:
                                    keypoint_list.append({
                                        "x": float(kpt[0]),
                                        "y": float(kpt[1]),
                                        "confidence": kpt_conf,
                                        "name": KEYPOINT_NAMES[i]
                                    })
                                    valid_keypoints += 1

                        # 至少需要min_keypoints个有效关键点才认为是有效的人体检测
                        if valid_keypoints >= min_keypoints:
                            detections.append({
                                "person_id": person_id,
                                "keypoints": keypoint_list,
                                "bbox": {
                                    "x1": float(bbox[0]),
                                    "y1": float(bbox[1]),
                                    "x2": float(bbox[2]),
                                    "y2": float(bbox[3])
                                },
                                "confidence": box_conf
                            })

            return detections
        except Exception as e:
            print(f"检测失败: {e}")
            return []

    def _get_device_info(self) -> Dict[str, str]:
        """获取设备信息"""
        # 获取MAC地址（跨平台方法）
        mac_addr = "00:00:00:00:00:00"
        try:
            import platform
            if platform.system() == "Windows":
                # Windows系统
                import subprocess
                result = subprocess.run(['getmac', '/FO', 'CSV', '/NH'],
                                        capture_output=True, text=True, timeout=2)
                if result.returncode == 0:
                    lines = result.stdout.strip().split('\n')
                    for line in lines:
                        if line and ',' in line:
                            mac = line.split(',')[0].strip().replace('-', ':')
                            if mac and mac != "00:00:00:00:00:00":
                                mac_addr = mac
                                break
            else:
                # Linux/Unix系统
                import subprocess
                try:
                    # 尝试从/sys/class/net获取
                    result = subprocess.run(['ip', 'link', 'show'],
                                            capture_output=True, text=True, timeout=2)
                    if result.returncode == 0:
                        for line in result.stdout.split('\n'):
                            if 'link/ether' in line:
                                parts = line.split()
                                for i, part in enumerate(parts):
                                    if part == 'link/ether' and i + 1 < len(parts):
                                        mac_addr = parts[i + 1]
                                        break
                                if mac_addr != "00:00:00:00:00:00":
                                    break
                except:
                    # 如果ip命令失败，使用uuid.getnode()
                    mac = ':'.join(['{:02x}'.format((uuid.getnode() >> ele) & 0xff)
                                    for ele in range(0,8*6,8)][::-1])
                    if mac and mac != "00:00:00:00:00:00":
                        mac_addr = mac
        except Exception as e:
            # 如果所有方法都失败，使用uuid.getnode()作为后备
            try:
                mac = ':'.join(['{:02x}'.format((uuid.getnode() >> ele) & 0xff)
                                for ele in range(0,8*6,8)][::-1])
                if mac and mac != "00:00:00:00:00:00":
                    mac_addr = mac
            except:
                pass

        # 获取设备ID（基于MAC地址生成，16位十六进制）
        device_id = mac_addr.replace(':', '').replace('-', '')[:16]
        if len(device_id) < 16:
            # 如果MAC地址不足16位，用0填充或生成固定ID
            device_id = (device_id + "0000000000000000")[:16]

        return {
            "device_name": "skeleton-detection-system",
            "device_id": device_id,
            "mac_addr": mac_addr
        }

    def format_result(self, detections: List[Dict[str, Any]], frame_id: int, frame_shape: tuple = None) -> Dict[str, Any]:
        """格式化检测结果为新的API上传格式

        Args:
            detections: 检测结果列表
            frame_id: 帧ID
            frame_shape: 帧尺寸 (height, width)
        """
        # 获取设备信息
        device_info = self._get_device_info()

        # 获取时间戳（毫秒级）
        timestamp = int(time.time() * 1000)

        # 检测时间间隔（毫秒，假设30fps，即约33ms）
        duration = 33

        # 获取图片尺寸
        if frame_shape:
            height, width = frame_shape[:2]
        else:
            width, height = 640, 480  # 默认尺寸

        # 生成唯一的image_id（基于时间戳和frame_id）
        image_id = int(timestamp + frame_id) % 1000000

        # 构建images数组
        person_count = len(detections)
        images = [{
            "id": image_id,
            "width": int(width),
            "height": int(height),
            "person_count": person_count,
            "fall_detection_count": 0,  # 跌倒检测数量，暂时设为0
            "has_fall": False  # 是否跌倒，暂时设为False
        }]

        # 构建annotations数组
        annotations = []
        annotation_id_base = image_id * 1000

        for idx, detection in enumerate(detections):
            annotation_id = annotation_id_base + idx

            # 转换bbox格式：从 {x1, y1, x2, y2} 到 [x, y, width, height]
            bbox_old = detection.get("bbox", {})
            x1 = bbox_old.get("x1", 0)
            y1 = bbox_old.get("y1", 0)
            x2 = bbox_old.get("x2", 0)
            y2 = bbox_old.get("y2", 0)

            bbox_x = int(x1)
            bbox_y = int(y1)
            bbox_width = int(x2 - x1)
            bbox_height = int(y2 - y1)
            bbox = [bbox_x, bbox_y, bbox_width, bbox_height]

            # 转换keypoints格式：从对象数组到扁平化数组
            # 新格式：每个关键点有 x, y, confidence 三个值，按顺序排列
            # 必须包含所有17个关键点，按照KEYPOINT_NAMES的顺序
            keypoints_flat = []
            keypoints_list = detection.get("keypoints", [])

            # 创建一个字典，以关键点名称为键
            kp_dict = {}
            for kp in keypoints_list:
                kp_name = kp.get("name", "")
                if kp_name:
                    kp_dict[kp_name] = kp

            num_keypoints = 0
            # 按照KEYPOINT_NAMES的顺序处理所有17个关键点
            for kp_name in KEYPOINT_NAMES:
                if kp_name in kp_dict:
                    kp = kp_dict[kp_name]
                    x = int(kp.get("x", 0))
                    y = int(kp.get("y", 0))
                    # confidence转换为整数：0=不可见，1=可见但被遮挡，2=可见且未遮挡
                    conf = kp.get("confidence", 0.0)
                    if conf >= 0.5:
                        confidence_int = 2 if conf >= 0.7 else 1
                    else:
                        confidence_int = 0

                    keypoints_flat.extend([x, y, confidence_int])
                    if confidence_int > 0:
                        num_keypoints += 1
                else:
                    # 如果关键点不存在，填充0
                    keypoints_flat.extend([0, 0, 0])

            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": 1,  # 人体类别ID固定为1
                "bbox": bbox,
                "keypoints": keypoints_flat,
                "num_keypoints": num_keypoints
            })

        # 构建最终的上传数据格式
        return {
            "timestamp": timestamp,
            "duration": duration,
            "device_info": device_info,
            "detection_type": "coco_annotation",
            "image_count": 1,
            "annotation_count": len(annotations),
            "coco_data": {
                "images": images,
                "annotations": annotations
            }
        }
