"""
Mood-Fit AI - 랜드마크 분석 모듈
얼굴 랜드마크를 기반으로 얼굴형 분석
"""

import numpy as np
from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass
import pandas as pd


@dataclass
class FaceShapeResult:
    """얼굴형 분석 결과"""
    face_shape: str
    confidence: float
    all_scores: Dict[str, float]
    measurements: Dict[str, float]
    description: str
    keywords: List[str]


class LandmarkAnalyzer:
    """랜드마크 기반 얼굴 분석기"""
    
    # MediaPipe Face Mesh 주요 인덱스
    # 참고: https://github.com/google/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model_uv_visualization.png
    
    INDICES = {
        # 얼굴 윤곽 (좌→우)
        'face_top': 10,           # 이마 중앙 상단
        'face_bottom': 152,       # 턱 끝
        'face_left': 234,         # 왼쪽 광대
        'face_right': 454,        # 오른쪽 광대
        
        # 턱 라인
        'jaw_left': 172,          # 왼쪽 턱
        'jaw_right': 397,         # 오른쪽 턱
        'jaw_bottom': 152,        # 턱 끝
        
        # 이마
        'forehead_left': 71,
        'forehead_right': 301,
        'forehead_center': 10,
        
        # 광대
        'cheekbone_left': 234,
        'cheekbone_right': 454,
        
        # 눈
        'left_eye_inner': 133,
        'left_eye_outer': 33,
        'right_eye_inner': 362,
        'right_eye_outer': 263,
        
        # 눈썹
        'left_eyebrow_inner': 107,
        'left_eyebrow_outer': 70,
        'left_eyebrow_top': 105,
        'right_eyebrow_inner': 336,
        'right_eyebrow_outer': 300,
        'right_eyebrow_top': 334,
        
        # 코
        'nose_tip': 1,
        'nose_bridge': 6,
        
        # 입
        'lip_top': 13,
        'lip_bottom': 14,
        'lip_left': 61,
        'lip_right': 291,
    }
    
    # 얼굴형 분류 기준
    FACE_SHAPE_CRITERIA = {
        '계란형': {
            'width_ratio': (0.70, 0.78),
            'jaw_angle': (120, 140),
            'forehead_jaw_ratio': (0.95, 1.05),
            'description': '이상적인 비율의 갸름한 얼굴형',
            'keywords': ['균형잡힌', '이상적', '부드러운'],
        },
        '둥근형': {
            'width_ratio': (0.78, 0.92),
            'jaw_angle': (140, 165),
            'forehead_jaw_ratio': (0.88, 1.05),
            'description': '볼이 넓고 턱선이 둥근 얼굴형',
            'keywords': ['귀여운', '동안', '사랑스러운'],
        },
        '각진형': {
            'width_ratio': (0.72, 0.85),
            'jaw_angle': (95, 120),
            'forehead_jaw_ratio': (0.92, 1.12),
            'description': '광대와 턱이 각진 얼굴형',
            'keywords': ['시크한', '도시적', '세련된'],
        },
        '긴형': {
            'width_ratio': (0.58, 0.70),
            'jaw_angle': (115, 138),
            'forehead_jaw_ratio': (0.88, 1.05),
            'description': '세로로 긴 형태의 얼굴형',
            'keywords': ['우아한', '성숙한', '고급스러운'],
        },
        '하트형': {
            'width_ratio': (0.68, 0.80),
            'jaw_angle': (125, 148),
            'forehead_jaw_ratio': (1.05, 1.28),
            'description': '이마가 넓고 턱이 좁은 얼굴형',
            'keywords': ['여성스러운', '섬세한', '로맨틱'],
        },
    }
    
    def __init__(self):
        pass
    
    def analyze_face_shape(self, landmarks: np.ndarray) -> FaceShapeResult:
        """
        얼굴형 분석
        
        Args:
            landmarks: (N, 2) 또는 (N, 3) 랜드마크 배열
        
        Returns:
            FaceShapeResult: 분석 결과
        """
        # 2D 좌표만 사용
        if landmarks.shape[1] == 3:
            landmarks = landmarks[:, :2]
        
        # 측정값 계산
        measurements = self._calculate_measurements(landmarks)
        
        # 각 얼굴형과의 매칭 점수 계산
        scores = {}
        for shape, criteria in self.FACE_SHAPE_CRITERIA.items():
            score = self._calculate_shape_score(measurements, criteria)
            scores[shape] = score
        
        # 가장 높은 점수의 얼굴형 선택
        best_shape = max(scores, key=scores.get)
        confidence = scores[best_shape]
        
        # 정규화된 신뢰도 (최고 점수 기준)
        max_possible = 1.0
        normalized_confidence = min(confidence / max_possible, 0.95)
        
        criteria = self.FACE_SHAPE_CRITERIA[best_shape]
        
        return FaceShapeResult(
            face_shape=best_shape,
            confidence=normalized_confidence,
            all_scores=scores,
            measurements=measurements,
            description=criteria['description'],
            keywords=criteria['keywords'],
        )
    
    def _calculate_measurements(self, landmarks: np.ndarray) -> Dict[str, float]:
        """랜드마크에서 측정값 계산"""
        
        # 안전한 인덱스 접근 함수
        def safe_get(idx):
            if idx < len(landmarks):
                return landmarks[idx]
            return landmarks[0]  # fallback
        
        # 얼굴 너비 (광대 기준)
        left_cheek = safe_get(self.INDICES['cheekbone_left'])
        right_cheek = safe_get(self.INDICES['cheekbone_right'])
        face_width = np.linalg.norm(right_cheek - left_cheek)
        
        # 얼굴 높이 (이마 ~ 턱)
        forehead = safe_get(self.INDICES['forehead_center'])
        chin = safe_get(self.INDICES['face_bottom'])
        face_height = np.linalg.norm(chin - forehead)
        
        # 가로/세로 비율
        width_ratio = face_width / (face_height + 1e-6)
        
        # 이마 너비
        forehead_left = safe_get(self.INDICES['forehead_left'])
        forehead_right = safe_get(self.INDICES['forehead_right'])
        forehead_width = np.linalg.norm(forehead_right - forehead_left)
        
        # 턱 너비
        jaw_left = safe_get(self.INDICES['jaw_left'])
        jaw_right = safe_get(self.INDICES['jaw_right'])
        jaw_width = np.linalg.norm(jaw_right - jaw_left)
        
        # 이마/턱 비율
        forehead_jaw_ratio = forehead_width / (jaw_width + 1e-6)
        
        # 턱 각도 계산
        jaw_bottom = safe_get(self.INDICES['jaw_bottom'])
        vec_left = jaw_left - jaw_bottom
        vec_right = jaw_right - jaw_bottom
        
        cos_angle = np.dot(vec_left, vec_right) / (
            np.linalg.norm(vec_left) * np.linalg.norm(vec_right) + 1e-6
        )
        jaw_angle = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
        
        # 광대 돌출도
        cheekbone_width = face_width
        cheekbone_prominence = cheekbone_width / (face_width + 1e-6)
        
        return {
            'face_width': face_width,
            'face_height': face_height,
            'width_ratio': width_ratio,
            'forehead_width': forehead_width,
            'jaw_width': jaw_width,
            'forehead_jaw_ratio': forehead_jaw_ratio,
            'jaw_angle': jaw_angle,
            'cheekbone_prominence': cheekbone_prominence,
        }
    
    def _calculate_shape_score(self, measurements: Dict[str, float], 
                               criteria: Dict) -> float:
        """얼굴형 매칭 점수 계산"""
        score = 0.0
        weight_sum = 0.0
        
        # 가로/세로 비율 (가중치: 0.4)
        width_ratio = measurements['width_ratio']
        wr_min, wr_max = criteria['width_ratio']
        if wr_min <= width_ratio <= wr_max:
            # 범위 내: 중앙에 가까울수록 높은 점수
            center = (wr_min + wr_max) / 2
            dist = abs(width_ratio - center) / ((wr_max - wr_min) / 2)
            score += 0.4 * (1 - dist * 0.5)
        else:
            # 범위 외: 거리에 따라 감소
            if width_ratio < wr_min:
                dist = (wr_min - width_ratio) / wr_min
            else:
                dist = (width_ratio - wr_max) / wr_max
            score += 0.4 * max(0, 0.5 - dist)
        weight_sum += 0.4
        
        # 턱 각도 (가중치: 0.35)
        jaw_angle = measurements['jaw_angle']
        ja_min, ja_max = criteria['jaw_angle']
        if ja_min <= jaw_angle <= ja_max:
            center = (ja_min + ja_max) / 2
            dist = abs(jaw_angle - center) / ((ja_max - ja_min) / 2)
            score += 0.35 * (1 - dist * 0.5)
        else:
            if jaw_angle < ja_min:
                dist = (ja_min - jaw_angle) / ja_min
            else:
                dist = (jaw_angle - ja_max) / ja_max
            score += 0.35 * max(0, 0.5 - dist)
        weight_sum += 0.35
        
        # 이마/턱 비율 (가중치: 0.25)
        fj_ratio = measurements['forehead_jaw_ratio']
        fj_min, fj_max = criteria['forehead_jaw_ratio']
        if fj_min <= fj_ratio <= fj_max:
            center = (fj_min + fj_max) / 2
            dist = abs(fj_ratio - center) / ((fj_max - fj_min) / 2)
            score += 0.25 * (1 - dist * 0.5)
        else:
            if fj_ratio < fj_min:
                dist = (fj_min - fj_ratio) / fj_min
            else:
                dist = (fj_ratio - fj_max) / fj_max
            score += 0.25 * max(0, 0.5 - dist)
        weight_sum += 0.25
        
        return score / weight_sum if weight_sum > 0 else 0
    
    def get_measurement_explanation(self, measurements: Dict[str, float]) -> Dict[str, str]:
        """측정값 설명 생성"""
        explanations = {}
        
        wr = measurements['width_ratio']
        if wr < 0.70:
            explanations['width_ratio'] = "세로로 긴 편이에요"
        elif wr > 0.80:
            explanations['width_ratio'] = "가로로 넓은 편이에요"
        else:
            explanations['width_ratio'] = "균형 잡힌 비율이에요"
        
        ja = measurements['jaw_angle']
        if ja < 120:
            explanations['jaw_angle'] = "턱이 각진 편이에요"
        elif ja > 145:
            explanations['jaw_angle'] = "턱이 둥근 편이에요"
        else:
            explanations['jaw_angle'] = "턱이 부드러운 곡선이에요"
        
        fj = measurements['forehead_jaw_ratio']
        if fj > 1.10:
            explanations['forehead_jaw_ratio'] = "이마가 턱보다 넓어요"
        elif fj < 0.90:
            explanations['forehead_jaw_ratio'] = "턱이 이마보다 넓어요"
        else:
            explanations['forehead_jaw_ratio'] = "이마와 턱이 균형적이에요"
        
        return explanations


def analyze_face_shape(landmarks: np.ndarray) -> Tuple[str, float, Dict]:
    """
    간단한 얼굴형 분석 함수 (Streamlit용)
    
    Returns:
        face_shape: 얼굴형 이름
        confidence: 신뢰도
        details: 상세 정보
    """
    analyzer = LandmarkAnalyzer()
    result = analyzer.analyze_face_shape(landmarks)
    
    return result.face_shape, result.confidence, {
        'all_scores': result.all_scores,
        'measurements': result.measurements,
        'description': result.description,
        'keywords': result.keywords,
    }
