"""predict_churn, batch_predict 도구: 이탈 예측."""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import pandas as pd

from src.models.loader import store
from src.utils.features import engineer_single

logger = logging.getLogger(__name__)

# 위험 등급 기준
RISK_THRESHOLDS = {
    "low": (0.0, 0.3),
    "medium": (0.3, 0.6),
    "high": (0.6, 0.8),
    "critical": (0.8, 1.0),
}

# 위험 등급별 추천 액션
RISK_ACTIONS = {
    "low": [
        "현재 참여도 유지를 위한 보상 프로그램 제안",
        "신규 콘텐츠 알림 발송",
    ],
    "medium": [
        "맞춤 이벤트 참여 유도",
        "게임 내 특별 미션 제공",
        "친구 초대 보너스 활성화",
    ],
    "high": [
        "긴급 복귀 보상 지급",
        "1:1 맞춤 메시지 발송",
        "한정 할인 쿠폰 제공",
        "플레이 패턴 기반 콘텐츠 추천",
    ],
    "critical": [
        "즉시 복귀 인센티브 (프리미엄 아이템 지급)",
        "개인화된 복귀 이벤트 생성",
        "CS팀 직접 연락",
        "무료 프리미엄 기간 제공",
        "이탈 원인 설문 발송",
    ],
}

# 피처별 한국어 설명
FEATURE_DESCRIPTIONS = {
    "Age": "나이",
    "PlayTimeHours": "총 플레이 시간",
    "SessionsPerWeek": "주간 세션 수",
    "AvgSessionDurationMinutes": "평균 세션 길이",
    "PlayerLevel": "플레이어 레벨",
    "AchievementsUnlocked": "달성 업적 수",
    "InGamePurchases": "인게임 구매 횟수",
    "playtime_per_session": "세션당 플레이 시간",
    "weekly_activity_intensity": "주간 활동 강도",
    "session_engagement_score": "세션 몰입도",
    "level_efficiency": "레벨 효율",
    "achievement_rate": "업적 달성률",
    "purchase_per_hour": "시간당 구매 빈도",
    "activity_score": "종합 활동 점수",
    "Gender": "성별",
    "Location": "지역",
    "GameGenre": "게임 장르",
    "GameDifficulty": "게임 난이도",
}


def _get_risk_level(prob: float) -> str:
    """확률을 위험 등급으로 변환."""
    for level, (low, high) in RISK_THRESHOLDS.items():
        if low <= prob < high:
            return level
    return "critical"


def _explain_prediction(
    player_features: pd.DataFrame,
    top_n: int = 5,
) -> list[dict]:
    """SHAP으로 예측을 설명한다.

    Args:
        player_features: 모델 입력 피처 (1행)
        top_n: 상위 위험 요인 수

    Returns:
        [{"feature": str, "impact": float, "description": str}, ...]
    """
    try:
        shap_values = store.get_shap_values(player_features)
        if shap_values.ndim == 1:
            sv = shap_values
        else:
            sv = shap_values[0]

        feature_names = list(player_features.columns)
        # 절대값 기준 상위 N개
        abs_shap = np.abs(sv)
        top_indices = np.argsort(abs_shap)[::-1][:top_n]

        factors = []
        for idx in top_indices:
            feat_name = feature_names[idx] if idx < len(feature_names) else f"feature_{idx}"
            # 원래 피처 이름 매핑
            base_name = feat_name.split("_")[0] if "_" in feat_name else feat_name
            desc = FEATURE_DESCRIPTIONS.get(feat_name, FEATURE_DESCRIPTIONS.get(base_name, feat_name))

            impact_val = float(sv[idx])
            direction = "이탈 위험 증가" if impact_val > 0 else "이탈 위험 감소"

            factors.append({
                "feature": feat_name,
                "impact": round(impact_val, 4),
                "description": f"{desc}: {direction} (SHAP={impact_val:.4f})",
            })

        return factors
    except Exception as e:
        logger.warning("SHAP 설명 실패: %s", e)
        return []


def _predict_single_internal(player_data: dict) -> dict:
    """단일 유저 예측 내부 함수.

    Args:
        player_data: 유저 피처 딕셔너리

    Returns:
        예측 결과 딕셔너리
    """
    # 파생 피처 추가
    enriched = engineer_single(player_data, store.global_avg_session)

    # DataFrame으로 변환
    df = pd.DataFrame([enriched])

    # 모델 입력 피처 준비
    X = store.prepare_features(df)

    # 예측
    model = store.model
    proba = model.predict_proba(X)[:, 1][0]
    prediction = bool(proba >= 0.5)
    risk_level = _get_risk_level(float(proba))

    # SHAP 설명
    risk_factors = _explain_prediction(X, top_n=5)

    # 추천 액션
    actions = RISK_ACTIONS.get(risk_level, [])

    return {
        "churn_probability": round(float(proba), 4),
        "churn_prediction": prediction,
        "risk_level": risk_level,
        "top_risk_factors": risk_factors,
        "recommended_actions": actions,
    }


async def predict_churn(
    Age: int,
    Gender: str,
    Location: str,
    GameGenre: str,
    GameDifficulty: str,
    PlayTimeHours: float,
    SessionsPerWeek: int,
    AvgSessionDurationMinutes: float,
    PlayerLevel: int,
    AchievementsUnlocked: int,
    InGamePurchases: int,
) -> str:
    """단일 유저의 이탈 확률을 예측한다.

    XGBoost 모델로 이탈 확률을 예측하고, SHAP 기반 위험 요인을 분석한다.

    Args:
        Age: 플레이어 나이 (10-100)
        Gender: 성별 (Male/Female)
        Location: 지역 (USA/Europe/Asia/Other)
        GameGenre: 게임 장르 (Action/RPG/Strategy/Sports/Simulation)
        GameDifficulty: 난이도 (Easy/Medium/Hard)
        PlayTimeHours: 총 플레이 시간(시간)
        SessionsPerWeek: 주간 세션 수
        AvgSessionDurationMinutes: 평균 세션 길이(분)
        PlayerLevel: 플레이어 레벨
        AchievementsUnlocked: 달성한 업적 수
        InGamePurchases: 인게임 구매 횟수

    Returns:
        이탈 예측 결과 JSON 문자열
    """
    player_data = {
        "Age": Age,
        "Gender": Gender,
        "Location": Location,
        "GameGenre": GameGenre,
        "GameDifficulty": GameDifficulty,
        "PlayTimeHours": PlayTimeHours,
        "SessionsPerWeek": SessionsPerWeek,
        "AvgSessionDurationMinutes": AvgSessionDurationMinutes,
        "PlayerLevel": PlayerLevel,
        "AchievementsUnlocked": AchievementsUnlocked,
        "InGamePurchases": InGamePurchases,
    }

    if not store.is_model_loaded():
        return json.dumps({
            "error": "모델 파일을 찾을 수 없습니다.",
            "hint": "GameAI_Analytics에서 모델 학습을 먼저 실행하세요: python scripts/train.py",
        }, ensure_ascii=False, indent=2)

    result = _predict_single_internal(player_data)
    result["input"] = player_data

    return json.dumps(result, ensure_ascii=False, indent=2)


async def batch_predict(
    players: list[dict],
) -> str:
    """여러 유저의 이탈 확률을 배치로 예측한다.

    각 유저의 이탈 확률, 위험 등급, SHAP 기반 위험 요인을 분석하고
    전체 통계 요약을 제공한다.

    Args:
        players: 유저 데이터 딕셔너리 리스트. 각 항목은 predict_churn과 동일한
                 필드를 포함해야 한다 (Age, Gender, Location, GameGenre,
                 GameDifficulty, PlayTimeHours, SessionsPerWeek,
                 AvgSessionDurationMinutes, PlayerLevel, AchievementsUnlocked,
                 InGamePurchases).

    Returns:
        배치 예측 결과 및 통계 요약 JSON 문자열
    """
    if not store.is_model_loaded():
        return json.dumps({
            "error": "모델 파일을 찾을 수 없습니다.",
            "hint": "GameAI_Analytics에서 모델 학습을 먼저 실행하세요: python scripts/train.py",
        }, ensure_ascii=False, indent=2)

    predictions = []
    probabilities = []

    for i, player in enumerate(players):
        try:
            pred = _predict_single_internal(player)
            pred["player_index"] = i
            predictions.append(pred)
            probabilities.append(pred["churn_probability"])
        except Exception as e:
            predictions.append({
                "player_index": i,
                "error": str(e),
                "churn_probability": None,
                "risk_level": "unknown",
            })

    valid_probs = [p for p in probabilities if p is not None]

    # 위험 등급 분포
    risk_dist = {"low": 0, "medium": 0, "high": 0, "critical": 0}
    for pred in predictions:
        rl = pred.get("risk_level", "unknown")
        if rl in risk_dist:
            risk_dist[rl] += 1

    summary = {
        "total": len(players),
        "successful_predictions": len(valid_probs),
        "failed_predictions": len(players) - len(valid_probs),
        "high_risk_count": risk_dist["high"] + risk_dist["critical"],
        "risk_distribution": risk_dist,
    }

    if valid_probs:
        summary["statistics"] = {
            "mean_churn_probability": round(float(np.mean(valid_probs)), 4),
            "median_churn_probability": round(float(np.median(valid_probs)), 4),
            "min_churn_probability": round(float(np.min(valid_probs)), 4),
            "max_churn_probability": round(float(np.max(valid_probs)), 4),
            "std_churn_probability": round(float(np.std(valid_probs)), 4),
        }

    result = {
        "summary": summary,
        "predictions": predictions,
    }

    return json.dumps(result, ensure_ascii=False, indent=2)
