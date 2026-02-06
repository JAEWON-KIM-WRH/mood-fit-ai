"""
Mood-Fit AI - 스타일 추천 모듈
분석 결과를 바탕으로 맞춤 스타일 추천
"""

import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class StyleRecommendation:
    """스타일 추천 결과"""
    hair_styles: List[str]
    hair_colors: List[str]
    glasses_frames: List[str]
    glasses_colors: List[str]
    makeup_lip: List[str]
    makeup_eye: List[str]
    accessories: List[str]
    styling_tip: str
    best_colors: List[str]
    avoid_colors: List[str]


class StyleRecommender:
    """스타일 추천 엔진"""
    
    # 얼굴형별 기본 추천
    FACE_SHAPE_STYLES = {
        '계란형': {
            'hair': ['레이어드컷', '내추럴 웨이브', '롱헤어', '단발', '대부분 스타일 OK'],
            'glasses': ['라운드', '오벌', '웰링턴', '보스턴', '대부분 프레임 OK'],
            'tip': '균형잡힌 얼굴형이라 대부분의 스타일이 잘 어울려요! 다양하게 시도해보세요 ✨',
        },
        '둥근형': {
            'hair': ['볼륨 레이어드', '사이드뱅', '긴머리', 'C컬펌', '세로 볼륨'],
            'glasses': ['캣아이', '폭스', '각진 프레임', '상부림', '세로가 긴 프레임'],
            'tip': '세로 라인을 살려주는 스타일로 갸름해 보여요! 옆머리나 긴 머리가 특히 좋아요 💕',
        },
        '각진형': {
            'hair': ['소프트 웨이브', 'S컬 레이어드', '부드러운 펌', '레이어드컷'],
            'glasses': ['라운드', '오벌', '부드러운 곡선 프레임'],
            'tip': '부드러운 웨이브로 각진 느낌을 중화하면 더 부드러워 보여요! 🌊',
        },
        '긴형': {
            'hair': ['턱선 레이어드', '풍성한 웨이브', '옆 볼륨', '앞머리', '레이어드펌'],
            'glasses': ['가로로 긴 프레임', '웰링턴', '빅프레임', '하금테'],
            'tip': '가로 볼륨을 주면 균형잡힌 인상이 돼요! 앞머리도 좋은 선택이에요 👍',
        },
        '하트형': {
            'hair': ['턱선 레이어드', '내추럴 웨이브', '턱선 볼륨', '옆머리'],
            'glasses': ['하금테', '라운드 하단', '오벌'],
            'tip': '하관을 채워주는 스타일이 균형감을 줘요! 턱선 근처에 볼륨을 주세요 💖',
        },
    }
    
    # 퍼스널컬러별 추천
    PERSONAL_COLOR_STYLES = {
        '봄웜톤': {
            'hair_color': ['밝은 갈색', '애쉬 베이지', '허니 브라운', '카라멜', '오렌지 브라운'],
            'glasses_color': ['골드', '베이지', '로즈골드', '라이트 브라운', '코랄'],
            'lip': ['코랄', '피치', '오렌지 핑크', '살몬', '밝은 레드'],
            'eye': ['피치 브라운', '골드', '오렌지 브라운', '웜 브라운'],
            'best_colors': ['코랄', '피치', '밝은 오렌지', '아이보리', '살구색'],
            'avoid_colors': ['검정', '회색', '차가운 파랑', '버건디'],
        },
        '여름쿨톤': {
            'hair_color': ['애쉬 브라운', '라벤더 브라운', '그레이 브라운', '밀크 브라운'],
            'glasses_color': ['실버', '로즈골드', '투명', '그레이', '퍼플'],
            'lip': ['로즈 핑크', 'MLBB', '말린 장미', '핑크 베리', '체리 핑크'],
            'eye': ['핑크 브라운', '라벤더', '쿨 브라운', '그레이 톤'],
            'best_colors': ['라벤더', '로즈 핑크', '소프트 블루', '파스텔', '회색빛 핑크'],
            'avoid_colors': ['오렌지', '머스타드', '골드', '카키'],
        },
        '가을웜톤': {
            'hair_color': ['웜 브라운', '카라멜', '다크 브라운', '초코 브라운', '에스프레소'],
            'glasses_color': ['브라운', '골드', '호피', '카키', '버건디'],
            'lip': ['테라코타', '브릭 레드', '버건디', '누드 베이지', '웜 레드'],
            'eye': ['브론즈', '카키', '테라코타', '골드 브라운'],
            'best_colors': ['버건디', '테라코타', '머스타드', '카키', '브라운'],
            'avoid_colors': ['파스텔 핑크', '밝은 회색', '선명한 파랑', '형광색'],
        },
        '겨울쿨톤': {
            'hair_color': ['블랙', '애쉬 블랙', '다크 애쉬', '블루 블랙'],
            'glasses_color': ['블랙', '실버', '건메탈', '와인', '메탈'],
            'lip': ['레드', '와인', '핫핑크', '딥 플럼', '버건디'],
            'eye': ['그레이', '블랙', '버건디', '네이비'],
            'best_colors': ['와인', '핫핑크', '블랙', '화이트', '로얄 블루', '레드'],
            'avoid_colors': ['오렌지', '카키', '황토색', '머스타드'],
        },
    }
    
    # 무드별 악세서리 및 스타일 키워드
    MOOD_STYLES = {
        '청순': {
            'accessories': ['진주 귀걸이', '얇은 목걸이', '심플 팔찌', '작은 스터드'],
            'style_keywords': ['자연스러운', '내추럴', '깔끔한', '단정한'],
            'makeup_level': 'natural',
        },
        '시크': {
            'accessories': ['실버 귀걸이', '체인 목걸이', '모던 워치', '미니멀 링'],
            'style_keywords': ['모던', '미니멀', '세련된', '도시적'],
            'makeup_level': 'bold',
        },
        '러블리': {
            'accessories': ['리본', '하트 귀걸이', '진주', '핑크 악세'],
            'style_keywords': ['사랑스러운', '귀여운', '로맨틱', '여성스러운'],
            'makeup_level': 'cute',
        },
        '내추럴': {
            'accessories': ['우드 악세서리', '가죽 팔찌', '심플 귀걸이', '천연석'],
            'style_keywords': ['편안한', '자연스러운', '건강한', '캐주얼'],
            'makeup_level': 'minimal',
        },
        '고급스러움': {
            'accessories': ['진주 귀걸이', '골드 악세', '클래식 워치', '우아한 목걸이'],
            'style_keywords': ['우아한', '클래식', '성숙한', '페미닌'],
            'makeup_level': 'elegant',
        },
    }
    
    def __init__(self):
        pass
    
    def recommend(self, face_shape: str, personal_color: str, 
                  mood: str) -> StyleRecommendation:
        """
        종합 스타일 추천
        
        Args:
            face_shape: 얼굴형
            personal_color: 퍼스널컬러
            mood: 무드
        
        Returns:
            StyleRecommendation: 추천 결과
        """
        # 얼굴형 기반 추천
        face_style = self.FACE_SHAPE_STYLES.get(face_shape, self.FACE_SHAPE_STYLES['계란형'])
        
        # 퍼스널컬러 기반 추천
        color_style = self.PERSONAL_COLOR_STYLES.get(personal_color, self.PERSONAL_COLOR_STYLES['봄웜톤'])
        
        # 무드 기반 추천
        mood_style = self.MOOD_STYLES.get(mood, self.MOOD_STYLES['내추럴'])
        
        return StyleRecommendation(
            hair_styles=face_style['hair'],
            hair_colors=color_style['hair_color'],
            glasses_frames=face_style['glasses'],
            glasses_colors=color_style['glasses_color'],
            makeup_lip=color_style['lip'],
            makeup_eye=color_style['eye'],
            accessories=mood_style['accessories'],
            styling_tip=face_style['tip'],
            best_colors=color_style['best_colors'],
            avoid_colors=color_style['avoid_colors'],
        )
    
    def get_celeb_matches(self, face_shape: str, personal_color: str, 
                          mood: str) -> List[str]:
        """닮은 연예인 추천"""
        CELEB_DB = {
            # 계란형
            ('계란형', '봄웜톤', '청순'): ['수지', '김태희', '한가인'],
            ('계란형', '여름쿨톤', '청순'): ['아이유', '김지원', '윤아'],
            ('계란형', '가을웜톤', '내추럴'): ['손예진', '한지민', '공효진'],
            ('계란형', '겨울쿨톤', '시크'): ['전지현', '김희선', '이영애'],
            ('계란형', '봄웜톤', '내추럴'): ['한가인', '수지', '윤아'],
            ('계란형', '겨울쿨톤', '고급스러움'): ['김태희', '전지현', '이영애'],
            # 둥근형
            ('둥근형', '봄웜톤', '러블리'): ['장원영', '안유진', '김유정'],
            ('둥근형', '여름쿨톤', '러블리'): ['카리나', '박보영', '아이유'],
            ('둥근형', '봄웜톤', '내추럴'): ['문채원', '박보영', '아이유'],
            ('둥근형', '여름쿨톤', '청순'): ['아이유', '박보영', '문채원'],
            # 각진형
            ('각진형', '봄웜톤', '시크'): ['고준희', '한예슬', '이보영'],
            ('각진형', '겨울쿨톤', '시크'): ['제니', '한소희', '이민정'],
            ('각진형', '가을웜톤', '고급스러움'): ['전지현', '이보영', '고준희'],
            ('각진형', '겨울쿨톤', '고급스러움'): ['전지현', '고준희', '이보영'],
            # 긴형
            ('긴형', '봄웜톤', '고급스러움'): ['이나영', '한예슬', '수영'],
            ('긴형', '가을웜톤', '고급스러움'): ['김희애', '이보영', '수영'],
            ('긴형', '겨울쿨톤', '고급스러움'): ['전도연', '김서형', '염정아'],
            ('긴형', '겨울쿨톤', '시크'): ['한예슬', '수영', '이나영'],
            # 하트형
            ('하트형', '봄웜톤', '청순'): ['송혜교', '아이린', '한소희'],
            ('하트형', '여름쿨톤', '내추럴'): ['김고은', '한효주', '문채원'],
            ('하트형', '여름쿨톤', '청순'): ['아이린', '송혜교', '한소희'],
            ('하트형', '가을웜톤', '시크'): ['한소희', '아이린', '송혜교'],
        }
        
        key = (face_shape, personal_color, mood)
        if key in CELEB_DB:
            return CELEB_DB[key]
        
        # 부분 매칭
        for (shape, color, m), celebs in CELEB_DB.items():
            if shape == face_shape and m == mood:
                return celebs
            if shape == face_shape and color == personal_color:
                return celebs
        
        # 무드 기반 기본값
        mood_celebs = {
            '청순': ['수지', '아이유', '김태희'],
            '시크': ['제니', '한소희', '전지현'],
            '러블리': ['장원영', '카리나', '김유정'],
            '내추럴': ['손예진', '한지민', '공효진'],
            '고급스러움': ['전지현', '김희애', '이영애'],
        }
        
        return mood_celebs.get(mood, ['분석 중...'])


def get_style_recommendation(face_shape: str, personal_color: str, 
                            mood: str) -> Dict:
    """
    스타일 추천 함수 (Streamlit용)
    
    Returns:
        Dict: 스타일 추천 정보
    """
    recommender = StyleRecommender()
    result = recommender.recommend(face_shape, personal_color, mood)
    celebs = recommender.get_celeb_matches(face_shape, personal_color, mood)
    
    return {
        'hair_styles': result.hair_styles,
        'hair_colors': result.hair_colors,
        'glasses_frames': result.glasses_frames,
        'glasses_colors': result.glasses_colors,
        'makeup_lip': result.makeup_lip,
        'makeup_eye': result.makeup_eye,
        'accessories': result.accessories,
        'styling_tip': result.styling_tip,
        'best_colors': result.best_colors,
        'avoid_colors': result.avoid_colors,
        'celebs': celebs,
    }
