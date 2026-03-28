"""GameAI MCP Server 설정.

GameAI_Analytics 프로젝트의 모델과 데이터 경로를 관리한다.
환경 변수로 경로를 오버라이드할 수 있다.
"""

import os
from pathlib import Path

# GameAI_Analytics 프로젝트 루트
GAMEAI_ROOT = Path(
    os.environ.get("GAMEAI_ROOT", "D:/workspace/GameAI_Analytics")
).resolve()

# 데이터 경로
DATA_DIR = GAMEAI_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
GAMING_BEHAVIOR_CSV = RAW_DIR / "gaming_behavior" / "online_gaming_behavior_dataset.csv"

# 모델 경로
MODEL_DIR = GAMEAI_ROOT / "models"
BEST_MODEL_PATH = MODEL_DIR / "best_model.joblib"
SEGMENTER_PATH = MODEL_DIR / "segmenter.joblib"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"

# 피처 이름 파일
FEATURE_NAMES_PATH = MODEL_DIR / "feature_names.txt"

# 모델 메타데이터
MODEL_META = {
    "type": "XGBClassifier",
    "auc": 0.9409,
    "description": "XGBoost 이탈 예측 모델 (Optuna 튜닝)",
    "target": "is_churned",
    "target_definition": "EngagementLevel == 'Low' -> 1, else -> 0",
    "training_rows": 40034,
}

# 세그먼트 정보
SEGMENT_LABELS = {
    "hardcore": {
        "description": "높은 플레이타임, 높은 레벨, 활발한 구매",
        "strategy": ["VIP 보상 프로그램", "경쟁 콘텐츠 제공", "한정판 아이템 우선 접근"],
    },
    "casual": {
        "description": "낮은 세션, 간헐적 접속",
        "strategy": ["가벼운 일일 미션", "로그인 보상 강화", "짧은 세션 콘텐츠"],
    },
    "at_risk": {
        "description": "활동 감소 추세, 낮은 활동",
        "strategy": ["복귀 보상 지급", "맞춤 알림 발송", "이벤트 쿠폰 제공"],
    },
    "new_user": {
        "description": "낮은 레벨, 짧은 플레이 기간",
        "strategy": ["튜토리얼 보상", "초보자 가이드", "멘토 매칭"],
    },
}

# 피처 스키마 정보
FEATURE_SCHEMA = {
    "Age": {"type": "int", "range": "10-100", "description": "플레이어 나이"},
    "Gender": {"type": "str", "values": ["Male", "Female"], "description": "성별"},
    "Location": {
        "type": "str",
        "values": ["USA", "Europe", "Asia", "Other"],
        "description": "지역",
    },
    "GameGenre": {
        "type": "str",
        "values": ["Action", "RPG", "Strategy", "Sports", "Simulation"],
        "description": "게임 장르",
    },
    "GameDifficulty": {
        "type": "str",
        "values": ["Easy", "Medium", "Hard"],
        "description": "게임 난이도",
    },
    "PlayTimeHours": {"type": "float", "range": "0+", "description": "총 플레이 시간(시간)"},
    "SessionsPerWeek": {"type": "int", "range": "0+", "description": "주간 세션 수"},
    "AvgSessionDurationMinutes": {
        "type": "float",
        "range": "0+",
        "description": "평균 세션 길이(분)",
    },
    "PlayerLevel": {"type": "int", "range": "1+", "description": "플레이어 레벨"},
    "AchievementsUnlocked": {"type": "int", "range": "0+", "description": "달성한 업적 수"},
    "InGamePurchases": {"type": "int", "range": "0+", "description": "인게임 구매 횟수"},
}

# 파생 피처 설명
DERIVED_FEATURES = {
    "playtime_per_session": "세션당 플레이 시간 = PlayTimeHours / SessionsPerWeek",
    "weekly_activity_intensity": "주간 활동 강도 = SessionsPerWeek * AvgSessionDurationMinutes",
    "session_engagement_score": "세션 몰입도 = AvgSessionDurationMinutes / 전체 평균",
    "level_efficiency": "레벨 효율 = PlayerLevel / PlayTimeHours",
    "achievement_rate": "업적 달성률 = AchievementsUnlocked / PlayerLevel",
    "purchase_per_hour": "시간당 구매 = InGamePurchases / PlayTimeHours",
    "age_group": "나이 그룹 (teen/young_adult/adult/middle/senior)",
    "activity_score": "활동 점수 = PlayTimeHours*0.3 + SessionsPerWeek*0.3 + PlayerLevel*0.2 + AchievementsUnlocked*0.2",
}

# 수치형/범주형 피처 목록
NUMERIC_FEATURES = [
    "Age", "PlayTimeHours", "SessionsPerWeek",
    "AvgSessionDurationMinutes", "PlayerLevel", "AchievementsUnlocked",
    "InGamePurchases", "playtime_per_session", "weekly_activity_intensity",
    "session_engagement_score", "level_efficiency", "achievement_rate",
    "purchase_per_hour", "activity_score",
]

CATEGORICAL_FEATURES = ["Gender", "Location", "GameGenre", "GameDifficulty"]

# 세그먼트에 사용되는 피처
SEGMENT_FEATURES = [
    "PlayTimeHours", "SessionsPerWeek", "AvgSessionDurationMinutes",
    "PlayerLevel", "AchievementsUnlocked", "InGamePurchases", "activity_score",
]

# KS-test 드리프트 임계치
DRIFT_THRESHOLD = 0.05

# PSI 임계치
PSI_THRESHOLDS = {
    "no_change": 0.1,
    "slight_change": 0.2,
}

# 서버 설정
SERVER_NAME = "gameai-mcp-server"
SERVER_VERSION = "1.0.0"
