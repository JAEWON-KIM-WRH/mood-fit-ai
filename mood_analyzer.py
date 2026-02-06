"""
Mood-Fit AI - 무드 분석 모듈
이목구비 특징을 기반으로 무드/분위기 분석
"""

import numpy as np
from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass


@dataclass
class MoodResult:
    """무드 분석 결과"""
    mood: str
    confidence: float
    secondary_mood: Optional[str]
    all_scores: Dict[str, float]
    features: Dict[str, float]
    description: str
    keywords: List[str]
    celebs: List[str]


class MoodAnalyzer:
    """무드/분위기 분석기"""
    
    # MediaPipe 랜드마크 인덱스
    INDICES = {
        # 눈
        'left_eye_inner': 133,
        'left_eye_outer': 33,
        'left_eye_top': 159,
        'left_eye_bottom': 145,
        'right_eye_inner': 362,
        'right_eye_outer': 263,
        'right_eye_top': 386,
        'right_eye_bottom': 374,
        
        # 눈썹
        'left_eyebrow_inner': 107,
        'left_eyebrow_outer': 70,
        'left_eyebrow_top': 105,
        'right_eyebrow_inner': 336,
        'right_eyebrow_outer': 300,
        'right_eyebrow_top': 334,
        
        # 입
        'lip_top': 13,
        'lip_bottom': 14,
        'lip_left': 61,
        'lip_right': 291,
        'lip_left_corner': 61,
        'lip_right_corner': 291,
    }
    
    # 무드 분류 기준
    MOOD_CRITERIA = {
        '청순': {
            'eye_angle': (-5, 3),
            'lip_angle': (-2, 5),
            'eyebrow_curve': 'curved',
            'face_shape_bonus': ['계란형', '하트형'],
            'description': '맑고 순수한 첫사랑 이미지',
            'keywords': ['순수한', '맑은', '여린', '깨끗한', '청아한'],
            'celebs': ['수지', '아이유', '김태희', '박보영'],
        },
        '시크': {
            'eye_angle': (3, 12),
            'lip_angle': (-3, 3),
            'eyebrow_curve': 'straight',
            'face_shape_bonus': ['각진형', '긴형'],
            'description': '도시적이고 세련된 이미지',
            'keywords': ['도시적', '세련된', '쿨한', '샤프한', '모던'],
            'celebs': ['제니', '한소희', '고준희', '이민정'],
        },
        '러블리': {
            'eye_angle': (-6, 2),
            'lip_angle': (2, 8),
            'eyebrow_curve': 'arched',
            'face_shape_bonus': ['둥근형', '하트형'],
            'description': '사랑스럽고 귀여운 이미지',
            'keywords': ['귀여운', '사랑스러운', '발랄한', '동안', '러블리'],
            'celebs': ['장원영', '안유진', '카리나', '김유정'],
        },
        '내추럴': {
            'eye_angle': (-3, 3),
            'lip_angle': (-2, 4),
            'eyebrow_curve': 'natural',
            'face_shape_bonus': ['계란형', '둥근형'],
            'description': '자연스럽고 편안한 이미지',
            'keywords': ['자연스러운', '편안한', '친근한', '건강한', '내추럴'],
            'celebs': ['손예진', '공효진', '한지민', '문채원'],
        },
        '고급스러움': {
            'eye_angle': (0, 8),
            'lip_angle': (-2, 3),
            'eyebrow_curve': 'defined',
            'face_shape_bonus': ['긴형', '계란형'],
            'description': '우아하고 성숙한 이미지',
            'keywords': ['우아한', '성숙한', '고급스러운', '세련된', '페미닌'],
            'celebs': ['전지현', '김희애', '이영애', '손예진'],
        },
    }
    
    def __init__(self):
        pass
    
    def analyze_mood(self, landmarks: np.ndarray, 
                     face_shape: Optional[str] = None) -> MoodResult:
        """
        무드 분석
        
        Args:
            landmarks: 얼굴 랜드마크
            face_shape: 얼굴형 (보너스 점수용)
        
        Returns:
            MoodResult: 분석 결과
        """
        if landmarks.shape[1] == 3:
            landmarks = landmarks[:, :2]
        
        # 특징 추출
        features = self._extract_features(landmarks)
        
        # 각 무드와 매칭 점수 계산
        scores = {}
        for mood, criteria in self.MOOD_CRITERIA.items():
            score = self._calculate_mood_score(features, criteria, face_shape)
            scores[mood] = score
        
        # 1위, 2위 무드 선택
        sorted_moods = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        best_mood = sorted_moods[0][0]
        secondary_mood = sorted_moods[1][0] if len(sorted_moods) > 1 else None
        
        confidence = sorted_moods[0][1]
        normalized_confidence = 0.5 + (confidence * 0.45)
        
        criteria = self.MOOD_CRITERIA[best_mood]
        
        return MoodResult(
            mood=best_mood,
            confidence=normalized_confidence,
            secondary_mood=secondary_mood,
            all_scores=scores,
            features=features,
            description=criteria['description'],
            keywords=criteria['keywords'],
            celebs=criteria['celebs'],
        )
    
    def _extract_features(self, landmarks: np.ndarray) -> Dict[str, float]:
        """이목구비 특징 추출"""
        
        def safe_get(idx):
            if idx < len(landmarks):
                return landmarks[idx]
            return landmarks[0]
        
        # 눈꼬리 각도 계산 (양쪽 평균)
        # 왼쪽 눈
        left_inner = safe_get(self.INDICES['left_eye_inner'])
        left_outer = safe_get(self.INDICES['left_eye_outer'])
        left_angle = np.degrees(np.arctan2(
            left_outer[1] - left_inner[1],
            left_outer[0] - left_inner[0]
        ))
        
        # 오른쪽 눈
        right_inner = safe_get(self.INDICES['right_eye_inner'])
        right_outer = safe_get(self.INDICES['right_eye_outer'])
        right_angle = np.degrees(np.arctan2(
            right_inner[1] - right_outer[1],
            right_inner[0] - right_outer[0]
        ))
        
        eye_angle = (left_angle + right_angle) / 2
        
        # 입꼬리 각도 계산
        lip_left = safe_get(self.INDICES['lip_left_corner'])
        lip_right = safe_get(self.INDICES['lip_right_corner'])
        lip_center_y = (safe_get(self.INDICES['lip_top'])[1] + 
                        safe_get(self.INDICES['lip_bottom'])[1]) / 2
        
        left_lip_angle = np.degrees(np.arctan2(
            lip_center_y - lip_left[1],
            lip_right[0] - lip_left[0]
        ))
        right_lip_angle = np.degrees(np.arctan2(
            lip_center_y - lip_right[1],
            lip_right[0] - lip_left[0]
        ))
        
        lip_angle = (left_lip_angle + right_lip_angle) / 2
        
        # 눈썹 곡률 추정
        left_brow_inner = safe_get(self.INDICES['left_eyebrow_inner'])
        left_brow_outer = safe_get(self.INDICES['left_eyebrow_outer'])
        left_brow_top = safe_get(self.INDICES['left_eyebrow_top'])
        
        # 눈썹 아치 높이
        brow_line_y = (left_brow_inner[1] + left_brow_outer[1]) / 2
        brow_arch = brow_line_y - left_brow_top[1]
        
        # 눈썹 기울기
        brow_slope = (left_brow_outer[1] - left_brow_inner[1]) / (
            left_brow_outer[0] - left_brow_inner[0] + 1e-6
        )
        
        # 눈 크기 (세로)
        left_eye_height = abs(
            safe_get(self.INDICES['left_eye_top'])[1] - 
            safe_get(self.INDICES['left_eye_bottom'])[1]
        )
        
        # 입 두께
        lip_thickness = abs(
            safe_get(self.INDICES['lip_top'])[1] - 
            safe_get(self.INDICES['lip_bottom'])[1]
        )
        
        return {
            'eye_angle': eye_angle,
            'lip_angle': lip_angle,
            'brow_arch': brow_arch,
            'brow_slope': brow_slope,
            'eye_height': left_eye_height,
            'lip_thickness': lip_thickness,
        }
    
    def _calculate_mood_score(self, features: Dict[str, float], 
                              criteria: Dict,
                              face_shape: Optional[str] = None) -> float:
        """무드 매칭 점수 계산"""
        score = 0.0
        
        # 눈꼬리 각도 매칭 (가중치: 0.35)
        eye_angle = features['eye_angle']
        ea_min, ea_max = criteria['eye_angle']
        if ea_min <= eye_angle <= ea_max:
            center = (ea_min + ea_max) / 2
            dist = abs(eye_angle - center) / ((ea_max - ea_min) / 2 + 1e-6)
            score += 0.35 * (1 - dist * 0.3)
        else:
            dist = min(abs(eye_angle - ea_min), abs(eye_angle - ea_max)) / 10
            score += 0.35 * max(0, 0.4 - dist)
        
        # 입꼬리 각도 매칭 (가중치: 0.25)
        lip_angle = features['lip_angle']
        la_min, la_max = criteria['lip_angle']
        if la_min <= lip_angle <= la_max:
            center = (la_min + la_max) / 2
            dist = abs(lip_angle - center) / ((la_max - la_min) / 2 + 1e-6)
            score += 0.25 * (1 - dist * 0.3)
        else:
            dist = min(abs(lip_angle - la_min), abs(lip_angle - la_max)) / 8
            score += 0.25 * max(0, 0.4 - dist)
        
        # 눈썹 형태 매칭 (가중치: 0.2)
        brow_curve = self._classify_eyebrow(features['brow_arch'], features['brow_slope'])
        if brow_curve == criteria['eyebrow_curve']:
            score += 0.2
        elif self._is_similar_brow(brow_curve, criteria['eyebrow_curve']):
            score += 0.1
        
        # 얼굴형 보너스 (가중치: 0.2)
        if face_shape and face_shape in criteria['face_shape_bonus']:
            score += 0.2
        else:
            score += 0.1  # 기본 점수
        
        return score
    
    def _classify_eyebrow(self, arch: float, slope: float) -> str:
        """눈썹 형태 분류"""
        if arch > 8:
            return 'arched'
        elif abs(slope) < 0.05:
            return 'straight'
        elif slope > 0.1:
            return 'defined'
        else:
            return 'natural'
    
    def _is_similar_brow(self, brow1: str, brow2: str) -> bool:
        """유사한 눈썹 형태인지 확인"""
        similar_groups = [
            {'curved', 'arched', 'natural'},
            {'straight', 'defined'},
        ]
        for group in similar_groups:
            if brow1 in group and brow2 in group:
                return True
        return False
    
    def get_feature_explanation(self, features: Dict[str, float]) -> Dict[str, str]:
        """특징 설명 생성"""
        explanations = {}
        
        eye_angle = features['eye_angle']
        if eye_angle > 5:
            explanations['eye'] = "눈꼬리가 올라가 샤프한 인상이에요"
        elif eye_angle < -3:
            explanations['eye'] = "눈꼬리가 내려가 순한 인상이에요"
        else:
            explanations['eye'] = "눈매가 부드럽고 자연스러워요"
        
        lip_angle = features['lip_angle']
        if lip_angle > 3:
            explanations['lip'] = "입꼬리가 올라가 밝은 인상이에요"
        elif lip_angle < -2:
            explanations['lip'] = "입꼬리가 내려가 차분한 인상이에요"
        else:
            explanations['lip'] = "입매가 자연스럽고 편안해요"
        
        return explanations


def analyze_mood(landmarks: np.ndarray, 
                 face_shape: Optional[str] = None) -> Tuple[str, float, Dict]:
    """
    간단한 무드 분석 함수 (Streamlit용)
    
    Returns:
        mood: 무드 이름
        confidence: 신뢰도
        details: 상세 정보
    """
    analyzer = MoodAnalyzer()
    result = analyzer.analyze_mood(landmarks, face_shape)
    
    return result.mood, result.confidence, {
        'secondary_mood': result.secondary_mood,
        'all_scores': result.all_scores,
        'features': result.features,
        'description': result.description,
        'keywords': result.keywords,
        'celebs': result.celebs,
    }
