"""
Mood-Fit AI - 이미지 품질 검증 모듈
분석 전 이미지 품질을 검증하여 신뢰도 향상
"""

import numpy as np
from PIL import Image
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
import cv2


@dataclass
class ImageQualityResult:
    """이미지 품질 검증 결과"""
    is_valid: bool
    quality_score: float  # 0-1
    resolution_ok: bool
    brightness_ok: bool
    face_detected: bool
    is_frontal: bool
    frontal_score: float  # 0-1
    issues: list
    recommendations: list


class ImageValidator:
    """이미지 품질 검증기"""
    
    # 품질 기준
    MIN_RESOLUTION = 200  # 최소 가로/세로 픽셀
    MAX_RESOLUTION = 4000  # 최대 가로/세로 픽셀
    MIN_BRIGHTNESS = 40   # 최소 밝기 (0-255)
    MAX_BRIGHTNESS = 220  # 최대 밝기 (0-255)
    MIN_FACE_RATIO = 0.1  # 이미지 대비 얼굴 최소 비율
    MAX_FACE_RATIO = 0.9  # 이미지 대비 얼굴 최대 비율
    
    def __init__(self):
        self.quality_weights = {
            'resolution': 0.2,
            'brightness': 0.2,
            'face_size': 0.2,
            'frontal': 0.3,
            'sharpness': 0.1,
        }
    
    def validate(self, image: np.ndarray, 
                 face_landmarks: Optional[np.ndarray] = None) -> ImageQualityResult:
        """
        이미지 품질 종합 검증
        
        Args:
            image: RGB 이미지 배열
            face_landmarks: 얼굴 랜드마크 (있으면 정면도 계산)
        
        Returns:
            ImageQualityResult: 검증 결과
        """
        issues = []
        recommendations = []
        scores = {}
        
        # 1. 해상도 검증
        resolution_ok, res_score, res_issue = self._check_resolution(image)
        scores['resolution'] = res_score
        if not resolution_ok:
            issues.append(res_issue)
            recommendations.append("더 높은 해상도의 사진을 사용해주세요.")
        
        # 2. 밝기 검증
        brightness_ok, bright_score, bright_issue = self._check_brightness(image)
        scores['brightness'] = bright_score
        if not brightness_ok:
            issues.append(bright_issue)
            recommendations.append("밝은 조명에서 촬영한 사진을 사용해주세요.")
        
        # 3. 얼굴 감지 여부 (외부에서 전달)
        face_detected = face_landmarks is not None
        if not face_detected:
            issues.append("얼굴을 감지하지 못했습니다.")
            recommendations.append("정면을 바라보는 사진을 사용해주세요.")
            scores['face_size'] = 0
            scores['frontal'] = 0
        else:
            # 4. 얼굴 크기 검증
            face_size_ok, size_score, size_issue = self._check_face_size(
                image, face_landmarks
            )
            scores['face_size'] = size_score
            if not face_size_ok:
                issues.append(size_issue)
                recommendations.append("얼굴이 더 잘 보이는 사진을 사용해주세요.")
            
            # 5. 정면도 검증
            is_frontal, frontal_score = self._check_frontal(face_landmarks)
            scores['frontal'] = frontal_score
            if not is_frontal:
                issues.append("얼굴이 정면이 아닙니다.")
                recommendations.append("정면을 바라보는 사진이 더 정확해요.")
        
        # 6. 선명도 검증
        sharp_score = self._check_sharpness(image)
        scores['sharpness'] = sharp_score
        if sharp_score < 0.5:
            issues.append("이미지가 흐릿합니다.")
            recommendations.append("선명한 사진을 사용해주세요.")
        
        # 종합 점수 계산
        quality_score = sum(
            scores.get(k, 0) * w 
            for k, w in self.quality_weights.items()
        )
        
        # 유효성 판단
        is_valid = (
            resolution_ok and 
            brightness_ok and 
            face_detected and 
            quality_score >= 0.4
        )
        
        return ImageQualityResult(
            is_valid=is_valid,
            quality_score=quality_score,
            resolution_ok=resolution_ok,
            brightness_ok=brightness_ok,
            face_detected=face_detected,
            is_frontal=scores.get('frontal', 0) > 0.7,
            frontal_score=scores.get('frontal', 0),
            issues=issues,
            recommendations=recommendations[:3],  # 최대 3개 추천
        )
    
    def _check_resolution(self, image: np.ndarray) -> Tuple[bool, float, str]:
        """해상도 검증"""
        h, w = image.shape[:2]
        min_dim = min(h, w)
        max_dim = max(h, w)
        
        if min_dim < self.MIN_RESOLUTION:
            return False, 0.3, f"이미지 해상도가 너무 낮습니다 ({w}x{h})"
        
        if max_dim > self.MAX_RESOLUTION:
            # 너무 크면 점수는 주되 경고
            score = 0.8
        else:
            # 이상적인 해상도 범위
            score = min(1.0, min_dim / 500)
        
        return True, score, ""
    
    def _check_brightness(self, image: np.ndarray) -> Tuple[bool, float, str]:
        """밝기 검증"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        mean_brightness = gray.mean()
        
        if mean_brightness < self.MIN_BRIGHTNESS:
            return False, 0.3, "이미지가 너무 어둡습니다"
        
        if mean_brightness > self.MAX_BRIGHTNESS:
            return False, 0.4, "이미지가 너무 밝습니다 (과다 노출)"
        
        # 이상적인 밝기 범위 (80-180)
        if 80 <= mean_brightness <= 180:
            score = 1.0
        else:
            score = 0.7
        
        return True, score, ""
    
    def _check_face_size(self, image: np.ndarray, 
                         landmarks: np.ndarray) -> Tuple[bool, float, str]:
        """얼굴 크기 검증"""
        h, w = image.shape[:2]
        image_area = h * w
        
        # 랜드마크로 얼굴 영역 추정
        x_coords = landmarks[:, 0]
        y_coords = landmarks[:, 1]
        face_width = x_coords.max() - x_coords.min()
        face_height = y_coords.max() - y_coords.min()
        face_area = face_width * face_height
        
        face_ratio = face_area / image_area
        
        if face_ratio < self.MIN_FACE_RATIO:
            return False, 0.4, "얼굴이 너무 작게 나왔습니다"
        
        if face_ratio > self.MAX_FACE_RATIO:
            return False, 0.5, "얼굴이 너무 크게 잘렸습니다"
        
        # 이상적인 비율 (0.15 - 0.5)
        if 0.15 <= face_ratio <= 0.5:
            score = 1.0
        else:
            score = 0.7
        
        return True, score, ""
    
    def _check_frontal(self, landmarks: np.ndarray) -> Tuple[bool, float]:
        """정면도 검증 (랜드마크 대칭성 기반)"""
        # 코 중심 기준 좌우 대칭성 계산
        # MediaPipe 랜드마크 기준: 코 끝 = 1
        
        if len(landmarks) < 100:
            return False, 0.5
        
        # 얼굴 중심 계산
        center_x = landmarks[:, 0].mean()
        
        # 좌우 랜드마크 대칭성
        left_points = landmarks[landmarks[:, 0] < center_x]
        right_points = landmarks[landmarks[:, 0] >= center_x]
        
        if len(left_points) == 0 or len(right_points) == 0:
            return False, 0.3
        
        # 좌우 포인트 수 비율
        ratio = min(len(left_points), len(right_points)) / max(len(left_points), len(right_points))
        
        # 정면 점수
        frontal_score = ratio
        is_frontal = frontal_score > 0.7
        
        return is_frontal, frontal_score
    
    def _check_sharpness(self, image: np.ndarray) -> float:
        """선명도 검증 (라플라시안 분산)"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # 정규화 (경험적 값)
        sharpness_score = min(1.0, laplacian_var / 500)
        
        return sharpness_score
    
    def get_quality_feedback(self, result: ImageQualityResult) -> str:
        """사용자 친화적 피드백 생성"""
        if result.quality_score >= 0.8:
            return "✅ 좋은 품질의 사진이에요! 정확한 분석이 가능해요."
        elif result.quality_score >= 0.6:
            return "🟡 분석 가능하지만, 더 좋은 사진으로 정확도를 높일 수 있어요."
        elif result.quality_score >= 0.4:
            return "🟠 분석은 가능하지만 신뢰도가 낮을 수 있어요."
        else:
            return "❌ 사진 품질이 낮아 정확한 분석이 어려워요."


def validate_uploaded_image(image_array: np.ndarray, 
                           face_landmarks: Optional[np.ndarray] = None) -> Dict:
    """업로드된 이미지 검증 (Streamlit용 헬퍼 함수)"""
    validator = ImageValidator()
    result = validator.validate(image_array, face_landmarks)
    
    return {
        'is_valid': result.is_valid,
        'quality_score': result.quality_score,
        'frontal_score': result.frontal_score,
        'issues': result.issues,
        'recommendations': result.recommendations,
        'feedback': validator.get_quality_feedback(result),
    }
