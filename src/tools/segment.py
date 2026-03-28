"""classify_segment 도구: 유저 세그먼트 분류."""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from config.settings import SEGMENT_FEATURES, SEGMENT_LABELS
from src.models.loader import store
from src.utils.features import engineer_single

logger = logging.getLogger(__name__)


async def classify_segment(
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
    """유저를 세그먼트로 분류하고 리텐션 전략을 제안한다.

    K-Means 모델로 유저를 4가지 세그먼트(hardcore, casual, at_risk, new_user)
    중 하나로 분류한다. 각 세그먼트에 맞는 설명과 구체적인 리텐션 전략을 함께
    제공한다.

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
        세그먼트 분류 결과 및 리텐션 전략 JSON 문자열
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

    # 파생 피처 추가
    enriched = engineer_single(player_data, store.global_avg_session)

    # 세그먼트 모델 로딩
    if not store.is_segmenter_loaded():
        return json.dumps({
            "error": "세그먼트 모델을 찾을 수 없습니다.",
            "hint": "GameAI_Analytics에서 세그먼트 학습을 먼저 실행하세요: python scripts/segment.py",
        }, ensure_ascii=False, indent=2)

    seg_data = store.segmenter
    kmeans = seg_data["model"]
    scaler = seg_data["scaler"]
    cluster_map = seg_data["cluster_map"]

    # 세그먼트 피처 추출
    seg_values = [enriched.get(f, 0) for f in SEGMENT_FEATURES]
    X = np.array([seg_values])
    X_scaled = scaler.transform(X)

    # 예측
    cluster_id = int(kmeans.predict(X_scaled)[0])
    segment_name = cluster_map.get(cluster_id, "unknown")

    # 세그먼트 정보
    seg_info = SEGMENT_LABELS.get(segment_name, {
        "description": "분류 불가",
        "strategy": [],
    })

    # 클러스터 중심과의 거리 계산 (유사도 지표)
    center = kmeans.cluster_centers_[cluster_id]
    distance = float(np.linalg.norm(X_scaled[0] - center))

    # 각 세그먼트와의 거리 (다음으로 가까운 세그먼트 정보)
    all_distances = {}
    for cid, sname in cluster_map.items():
        c = kmeans.cluster_centers_[cid]
        d = float(np.linalg.norm(X_scaled[0] - c))
        all_distances[sname] = round(d, 4)

    # 주요 피처 값
    feature_summary = {}
    for f in SEGMENT_FEATURES:
        feature_summary[f] = round(enriched.get(f, 0), 4)

    result = {
        "segment": segment_name,
        "description": seg_info["description"],
        "retention_strategies": seg_info["strategy"],
        "confidence": {
            "distance_to_center": round(distance, 4),
            "distances_to_all_segments": all_distances,
        },
        "feature_values": feature_summary,
        "input": player_data,
    }

    return json.dumps(result, ensure_ascii=False, indent=2)
