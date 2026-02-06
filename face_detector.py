"""
Mood-Fit AI - 얼굴 감지 모듈
MediaPipe Face Mesh를 사용한 478개 랜드마크 추출
"""

import numpy as np
from typing import Optional, Tuple, Dict, List
from dataclasses import dataclass

try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False
    print("MediaPipe not installed. Using fallback mode.")

import cv2


@dataclass
class FaceDetectionResult:
    """얼굴 감지 결과"""
    detected: bool
    landmarks: Optional[np.ndarray]  # (478, 3) or (468, 3)
    landmarks_2d: Optional[np.ndarray]  # (478, 2) 정규화된 좌표
    face_bbox: Optional[Tuple[int, int, int, int]]  # x, y, w, h
    confidence: float
    image_with_mesh: Optional[np.ndarray]


class FaceDetector:
    """MediaPipe 기반 얼굴 감지기"""
    
    # 주요 랜드마크 인덱스 (MediaPipe Face Mesh)
    LANDMARKS = {
        # 얼굴 윤곽
        'face_oval': [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                      397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                      172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109],
        # 왼쪽 눈
        'left_eye': [33, 160, 158, 133, 153, 144],
        # 오른쪽 눈
        'right_eye': [362, 385, 387, 263, 373, 380],
        # 왼쪽 눈썹
        'left_eyebrow': [70, 63, 105, 66, 107],
        # 오른쪽 눈썹
        'right_eyebrow': [336, 296, 334, 293, 300],
        # 코
        'nose': [1, 2, 98, 327],
        # 입
        'lips_outer': [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291],
        'lips_inner': [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308],
        # 턱
        'jaw': [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323],
        # 주요 포인트
        'chin': 152,
        'forehead': 10,
        'left_cheek': 234,
        'right_cheek': 454,
        'nose_tip': 1,
    }
    
    def __init__(self, static_image_mode: bool = True, 
                 max_num_faces: int = 1,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5):
        
        self.static_image_mode = static_image_mode
        self.max_num_faces = max_num_faces
        self.min_detection_confidence = min_detection_confidence
        
        if HAS_MEDIAPIPE:
            self.mp_face_mesh = mp.solutions.face_mesh
            self.mp_drawing = mp.solutions.drawing_utils
            self.mp_drawing_styles = mp.solutions.drawing_styles
            
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=static_image_mode,
                max_num_faces=max_num_faces,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
                refine_landmarks=True,  # 눈, 입 주변 정밀 랜드마크
            )
        else:
            self.face_mesh = None
    
    def detect(self, image: np.ndarray, 
               draw_mesh: bool = False) -> FaceDetectionResult:
        """
        얼굴 감지 및 랜드마크 추출
        
        Args:
            image: RGB 이미지 (H, W, 3)
            draw_mesh: 메쉬를 이미지에 그릴지 여부
        
        Returns:
            FaceDetectionResult: 감지 결과
        """
        if not HAS_MEDIAPIPE or self.face_mesh is None:
            return self._fallback_detection(image)
        
        h, w = image.shape[:2]
        
        # MediaPipe 처리
        results = self.face_mesh.process(image)
        
        if not results.multi_face_landmarks:
            return FaceDetectionResult(
                detected=False,
                landmarks=None,
                landmarks_2d=None,
                face_bbox=None,
                confidence=0.0,
                image_with_mesh=None,
            )
        
        # 첫 번째 얼굴 사용
        face_landmarks = results.multi_face_landmarks[0]
        
        # 랜드마크를 numpy 배열로 변환
        landmarks_3d = np.array([
            [lm.x * w, lm.y * h, lm.z * w]
            for lm in face_landmarks.landmark
        ])
        
        landmarks_2d = landmarks_3d[:, :2]
        
        # 바운딩 박스 계산
        x_min, y_min = landmarks_2d.min(axis=0).astype(int)
        x_max, y_max = landmarks_2d.max(axis=0).astype(int)
        bbox = (x_min, y_min, x_max - x_min, y_max - y_min)
        
        # 신뢰도 계산 (랜드마크 분포 기반)
        confidence = self._calculate_confidence(landmarks_2d, w, h)
        
        # 메쉬 그리기 (선택)
        image_with_mesh = None
        if draw_mesh:
            image_with_mesh = self._draw_mesh(image.copy(), face_landmarks)
        
        return FaceDetectionResult(
            detected=True,
            landmarks=landmarks_3d,
            landmarks_2d=landmarks_2d,
            face_bbox=bbox,
            confidence=confidence,
            image_with_mesh=image_with_mesh,
        )
    
    def _calculate_confidence(self, landmarks: np.ndarray, 
                             img_w: int, img_h: int) -> float:
        """랜드마크 품질 기반 신뢰도 계산"""
        # 랜드마크가 이미지 범위 내에 있는지
        in_bounds = (
            (landmarks[:, 0] >= 0) & (landmarks[:, 0] <= img_w) &
            (landmarks[:, 1] >= 0) & (landmarks[:, 1] <= img_h)
        )
        bounds_score = in_bounds.mean()
        
        # 얼굴 크기 비율
        face_width = landmarks[:, 0].max() - landmarks[:, 0].min()
        face_height = landmarks[:, 1].max() - landmarks[:, 1].min()
        size_ratio = (face_width * face_height) / (img_w * img_h)
        size_score = min(1.0, size_ratio / 0.3) if size_ratio > 0.05 else 0.5
        
        # 좌우 대칭성
        center_x = landmarks[:, 0].mean()
        left_mask = landmarks[:, 0] < center_x
        right_mask = ~left_mask
        
        if left_mask.sum() > 0 and right_mask.sum() > 0:
            symmetry = min(left_mask.sum(), right_mask.sum()) / max(left_mask.sum(), right_mask.sum())
        else:
            symmetry = 0.5
        
        # 종합 신뢰도
        confidence = 0.4 * bounds_score + 0.3 * size_score + 0.3 * symmetry
        
        return confidence
    
    def _draw_mesh(self, image: np.ndarray, face_landmarks) -> np.ndarray:
        """얼굴에 메쉬 그리기"""
        if not HAS_MEDIAPIPE:
            return image
        
        self.mp_drawing.draw_landmarks(
            image=image,
            landmark_list=face_landmarks,
            connections=self.mp_face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_tesselation_style(),
        )
        
        return image
    
    def _fallback_detection(self, image: np.ndarray) -> FaceDetectionResult:
        """MediaPipe 없을 때 OpenCV Haar Cascade 사용"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Haar Cascade 로드
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) == 0:
            return FaceDetectionResult(
                detected=False,
                landmarks=None,
                landmarks_2d=None,
                face_bbox=None,
                confidence=0.0,
                image_with_mesh=None,
            )
        
        # 가장 큰 얼굴 선택
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        
        # 간단한 랜드마크 추정 (5개 주요 포인트)
        landmarks_2d = self._estimate_landmarks_from_bbox(x, y, w, h)
        
        return FaceDetectionResult(
            detected=True,
            landmarks=None,
            landmarks_2d=landmarks_2d,
            face_bbox=(x, y, w, h),
            confidence=0.6,  # fallback이므로 낮은 신뢰도
            image_with_mesh=None,
        )
    
    def _estimate_landmarks_from_bbox(self, x: int, y: int, 
                                      w: int, h: int) -> np.ndarray:
        """바운딩 박스에서 주요 랜드마크 추정"""
        # 대략적인 위치 추정 (68-point 스타일)
        landmarks = []
        
        # 턱 라인 (17개 포인트)
        for i in range(17):
            px = x + w * i / 16
            py = y + h * (0.6 + 0.4 * abs(i - 8) / 8)
            landmarks.append([px, py])
        
        # 눈썹 (10개)
        for i in range(5):
            landmarks.append([x + w * (0.2 + 0.15 * i), y + h * 0.3])
        for i in range(5):
            landmarks.append([x + w * (0.55 + 0.15 * i), y + h * 0.3])
        
        # 코 (9개)
        for i in range(4):
            landmarks.append([x + w * 0.5, y + h * (0.35 + 0.1 * i)])
        for i in range(5):
            landmarks.append([x + w * (0.35 + 0.075 * i), y + h * 0.65])
        
        # 눈 (12개)
        for i in range(6):
            landmarks.append([x + w * (0.25 + 0.05 * i), y + h * 0.4])
        for i in range(6):
            landmarks.append([x + w * (0.55 + 0.05 * i), y + h * 0.4])
        
        # 입 (20개)
        for i in range(12):
            angle = np.pi * i / 11
            landmarks.append([
                x + w * (0.5 + 0.12 * np.cos(angle)),
                y + h * (0.78 + 0.05 * np.sin(angle))
            ])
        for i in range(8):
            angle = np.pi * i / 7
            landmarks.append([
                x + w * (0.5 + 0.08 * np.cos(angle)),
                y + h * (0.78 + 0.03 * np.sin(angle))
            ])
        
        return np.array(landmarks)
    
    def get_landmark_indices(self, region: str) -> List[int]:
        """특정 영역의 랜드마크 인덱스 반환"""
        return self.LANDMARKS.get(region, [])
    
    def extract_region_landmarks(self, landmarks: np.ndarray, 
                                 region: str) -> np.ndarray:
        """특정 영역의 랜드마크 추출"""
        indices = self.get_landmark_indices(region)
        if isinstance(indices, int):
            indices = [indices]
        return landmarks[indices]


def detect_face(image: np.ndarray) -> Tuple[bool, Optional[np.ndarray], float]:
    """
    간단한 얼굴 감지 함수 (Streamlit용)
    
    Returns:
        detected: 얼굴 감지 여부
        landmarks: 2D 랜드마크 배열
        confidence: 신뢰도
    """
    detector = FaceDetector()
    result = detector.detect(image)
    
    return result.detected, result.landmarks_2d, result.confidence
