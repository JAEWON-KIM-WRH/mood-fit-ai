"""
Mood-Fit AI - 피부톤 분석 모듈
Lab 색공간을 활용한 퍼스널컬러 분석
"""

import numpy as np
from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass
import cv2


@dataclass
class PersonalColorResult:
    """퍼스널컬러 분석 결과"""
    personal_color: str
    confidence: float
    all_scores: Dict[str, float]
    skin_tone: Dict[str, float]  # L, a, b 값
    warmth: str  # 'warm' or 'cool'
    brightness: str  # 'bright', 'muted', 'vivid'
    description: str
    best_colors: List[str]
    avoid_colors: List[str]


class ColorAnalyzer:
    """피부톤 분석기"""
    
    # 퍼스널컬러 분류 기준 (Lab 색공간)
    # L: 밝기 (0-100), a: 적록 (-128~127), b: 황청 (-128~127)
    PERSONAL_COLOR_CRITERIA = {
        '봄웜톤': {
            'L': (60, 85),      # 밝은 피부
            'a': (5, 20),       # 약간 붉은 기운
            'b': (10, 30),      # 노란 기운 (웜)
            'warmth': 'warm',
            'brightness': 'bright',
            'description': '밝고 화사한 웜톤',
            'best_colors': ['코랄', '피치', '밝은 오렌지', '아이보리', '살구색', '밝은 갈색'],
            'avoid_colors': ['검정', '회색', '차가운 파랑', '버건디'],
        },
        '여름쿨톤': {
            'L': (58, 82),      # 밝은 피부
            'a': (8, 22),       # 핑크 기운
            'b': (-8, 12),      # 청색 기운 (쿨)
            'warmth': 'cool',
            'brightness': 'bright',
            'description': '부드럽고 우아한 쿨톤',
            'best_colors': ['라벤더', '로즈 핑크', '소프트 블루', '파스텔', '말린 장미', '회색빛 핑크'],
            'avoid_colors': ['오렌지', '머스타드', '골드', '카키'],
        },
        '가을웜톤': {
            'L': (45, 72),      # 중간~어두운 피부
            'a': (8, 25),       # 붉은 기운
            'b': (12, 32),      # 노란 기운 (웜)
            'warmth': 'warm',
            'brightness': 'muted',
            'description': '깊고 따뜻한 웜톤',
            'best_colors': ['버건디', '테라코타', '머스타드', '카키', '브라운', '웜 레드'],
            'avoid_colors': ['파스텔 핑크', '밝은 회색', '선명한 파랑', '형광색'],
        },
        '겨울쿨톤': {
            'L': (40, 78),      # 다양한 밝기
            'a': (0, 18),       # 적거나 중립
            'b': (-15, 8),      # 청색 기운 (쿨)
            'warmth': 'cool',
            'brightness': 'vivid',
            'description': '선명하고 강렬한 쿨톤',
            'best_colors': ['와인', '핫핑크', '블랙', '화이트', '로얄 블루', '레드'],
            'avoid_colors': ['오렌지', '카키', '황토색', '머스타드'],
        },
    }
    
    # 피부 영역 추출을 위한 랜드마크 인덱스
    SKIN_REGIONS = {
        'forehead': [10, 67, 109, 108, 69, 104, 68, 71, 301, 298, 333, 299, 337, 338],
        'left_cheek': [117, 118, 119, 120, 121, 128, 245, 233, 232, 231],
        'right_cheek': [346, 347, 348, 349, 350, 357, 465, 453, 452, 451],
        'nose': [1, 2, 3, 4, 5, 6, 122, 351],
    }
    
    def __init__(self):
        pass
    
    def analyze_personal_color(self, image: np.ndarray, 
                               landmarks: Optional[np.ndarray] = None) -> PersonalColorResult:
        """
        퍼스널컬러 분석
        
        Args:
            image: RGB 이미지
            landmarks: 얼굴 랜드마크 (있으면 정확한 피부 영역 추출)
        
        Returns:
            PersonalColorResult: 분석 결과
        """
        # 피부 영역 추출
        if landmarks is not None and len(landmarks) > 400:
            skin_rgb = self._extract_skin_from_landmarks(image, landmarks)
        else:
            skin_rgb = self._extract_skin_simple(image)
        
        # RGB -> Lab 변환
        skin_lab = self._rgb_to_lab(skin_rgb)
        
        # 각 퍼스널컬러와 매칭 점수 계산
        scores = {}
        for color, criteria in self.PERSONAL_COLOR_CRITERIA.items():
            score = self._calculate_color_score(skin_lab, criteria)
            scores[color] = score
        
        # 가장 높은 점수의 퍼스널컬러 선택
        best_color = max(scores, key=scores.get)
        confidence = scores[best_color]
        
        # 정규화 (0.5 ~ 0.95 범위)
        normalized_confidence = 0.5 + (confidence * 0.45)
        
        criteria = self.PERSONAL_COLOR_CRITERIA[best_color]
        
        return PersonalColorResult(
            personal_color=best_color,
            confidence=normalized_confidence,
            all_scores=scores,
            skin_tone={
                'L': skin_lab[0],
                'a': skin_lab[1],
                'b': skin_lab[2],
                'RGB': skin_rgb.tolist() if isinstance(skin_rgb, np.ndarray) else skin_rgb,
            },
            warmth=criteria['warmth'],
            brightness=criteria['brightness'],
            description=criteria['description'],
            best_colors=criteria['best_colors'],
            avoid_colors=criteria['avoid_colors'],
        )
    
    def _extract_skin_from_landmarks(self, image: np.ndarray, 
                                     landmarks: np.ndarray) -> np.ndarray:
        """랜드마크 기반 피부 영역 추출"""
        h, w = image.shape[:2]
        
        # 2D 좌표만 사용
        if landmarks.shape[1] == 3:
            landmarks = landmarks[:, :2]
        
        skin_pixels = []
        
        # 볼 영역에서 샘플링
        for region in ['left_cheek', 'right_cheek']:
            indices = self.SKIN_REGIONS.get(region, [])
            valid_indices = [i for i in indices if i < len(landmarks)]
            
            if len(valid_indices) < 3:
                continue
            
            points = landmarks[valid_indices].astype(np.int32)
            
            # 볼록 껍질 생성
            hull = cv2.convexHull(points)
            
            # 마스크 생성
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(mask, hull, 255)
            
            # 마스크 영역의 픽셀 추출
            region_pixels = image[mask > 0]
            if len(region_pixels) > 0:
                skin_pixels.append(region_pixels)
        
        if skin_pixels:
            all_pixels = np.vstack(skin_pixels)
            # 중앙값 사용 (이상치 제거)
            return np.median(all_pixels, axis=0)
        else:
            return self._extract_skin_simple(image)
    
    def _extract_skin_simple(self, image: np.ndarray) -> np.ndarray:
        """간단한 피부 영역 추출 (랜드마크 없을 때)"""
        h, w = image.shape[:2]
        
        # 중앙 영역 (얼굴이 있을 가능성 높음)
        center_region = image[h//4:3*h//4, w//4:3*w//4]
        
        # HSV 변환 후 피부색 범위 마스킹
        hsv = cv2.cvtColor(center_region, cv2.COLOR_RGB2HSV)
        
        # 피부색 범위 (HSV)
        lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin = np.array([25, 255, 255], dtype=np.uint8)
        
        mask = cv2.inRange(hsv, lower_skin, upper_skin)
        
        skin_pixels = center_region[mask > 0]
        
        if len(skin_pixels) > 100:
            return np.median(skin_pixels, axis=0)
        else:
            # Fallback: 중앙 영역 평균
            return center_region.mean(axis=(0, 1))
    
    def _rgb_to_lab(self, rgb: np.ndarray) -> Tuple[float, float, float]:
        """RGB를 Lab 색공간으로 변환"""
        # 정규화
        rgb = np.array(rgb).reshape(1, 1, 3).astype(np.uint8)
        
        # BGR로 변환 (OpenCV용)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        
        # Lab으로 변환
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        
        L, a, b = lab[0, 0]
        
        # OpenCV Lab 범위 조정
        # L: 0-255 -> 0-100
        # a, b: 0-255 -> -128-127
        L = L * 100 / 255
        a = a - 128
        b = b - 128
        
        return (L, a, b)
    
    def _calculate_color_score(self, skin_lab: Tuple[float, float, float], 
                               criteria: Dict) -> float:
        """퍼스널컬러 매칭 점수 계산"""
        L, a, b = skin_lab
        score = 0.0
        
        # L (밝기) 매칭 - 가중치 0.3
        L_min, L_max = criteria['L']
        if L_min <= L <= L_max:
            center = (L_min + L_max) / 2
            dist = abs(L - center) / ((L_max - L_min) / 2 + 1e-6)
            score += 0.3 * (1 - dist * 0.3)
        else:
            dist = min(abs(L - L_min), abs(L - L_max)) / 30
            score += 0.3 * max(0, 0.5 - dist)
        
        # a (적록) 매칭 - 가중치 0.35
        a_min, a_max = criteria['a']
        if a_min <= a <= a_max:
            center = (a_min + a_max) / 2
            dist = abs(a - center) / ((a_max - a_min) / 2 + 1e-6)
            score += 0.35 * (1 - dist * 0.3)
        else:
            dist = min(abs(a - a_min), abs(a - a_max)) / 20
            score += 0.35 * max(0, 0.5 - dist)
        
        # b (황청) 매칭 - 가중치 0.35 (웜/쿨 결정에 중요)
        b_min, b_max = criteria['b']
        if b_min <= b <= b_max:
            center = (b_min + b_max) / 2
            dist = abs(b - center) / ((b_max - b_min) / 2 + 1e-6)
            score += 0.35 * (1 - dist * 0.3)
        else:
            dist = min(abs(b - b_min), abs(b - b_max)) / 25
            score += 0.35 * max(0, 0.5 - dist)
        
        return score
    
    def get_tone_explanation(self, skin_lab: Dict[str, float]) -> Dict[str, str]:
        """피부톤 설명 생성"""
        L = skin_lab['L']
        a = skin_lab['a']
        b = skin_lab['b']
        
        explanations = {}
        
        # 밝기
        if L > 70:
            explanations['brightness'] = "밝은 피부톤이에요"
        elif L > 55:
            explanations['brightness'] = "중간 밝기의 피부톤이에요"
        else:
            explanations['brightness'] = "깊이있는 피부톤이에요"
        
        # 웜/쿨
        if b > 10:
            explanations['warmth'] = "노란 기운이 있는 웜톤이에요"
        elif b < -5:
            explanations['warmth'] = "푸른 기운이 있는 쿨톤이에요"
        else:
            explanations['warmth'] = "중성에 가까운 톤이에요"
        
        # 핑크/레드 기운
        if a > 15:
            explanations['redness'] = "핑크빛이 도는 피부에요"
        elif a > 8:
            explanations['redness'] = "약간의 혈색이 있어요"
        else:
            explanations['redness'] = "혈색이 적은 편이에요"
        
        return explanations


def analyze_personal_color(image: np.ndarray, 
                          landmarks: Optional[np.ndarray] = None) -> Tuple[str, float, Dict]:
    """
    간단한 퍼스널컬러 분석 함수 (Streamlit용)
    
    Returns:
        personal_color: 퍼스널컬러 이름
        confidence: 신뢰도
        details: 상세 정보
    """
    analyzer = ColorAnalyzer()
    result = analyzer.analyze_personal_color(image, landmarks)
    
    return result.personal_color, result.confidence, {
        'all_scores': result.all_scores,
        'skin_tone': result.skin_tone,
        'warmth': result.warmth,
        'brightness': result.brightness,
        'description': result.description,
        'best_colors': result.best_colors,
        'avoid_colors': result.avoid_colors,
    }
