"""analyze_cohort 도구: 코호트 분석."""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from src.models.loader import store

logger = logging.getLogger(__name__)


def _safe_json(obj):
    """numpy/pandas 타입을 JSON 직렬화 가능하게 변환."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return round(float(obj), 4)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: _safe_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_safe_json(v) for v in obj]
    return obj


def _compute_cohort_stats(df: pd.DataFrame, group_col: str) -> dict:
    """그룹별 통계를 계산한다."""
    if group_col not in df.columns:
        return {"error": f"컬럼 '{group_col}'이 데이터에 없습니다."}

    groups = df.groupby(group_col)

    stats = {}
    for name, group in groups:
        group_stats = {
            "count": int(len(group)),
            "ratio": round(len(group) / len(df), 4),
        }

        # 이탈율
        if "is_churned" in group.columns:
            group_stats["churn_rate"] = round(float(group["is_churned"].mean()), 4)
            group_stats["churned_count"] = int(group["is_churned"].sum())

        # 활동 통계
        numeric_cols = {
            "PlayTimeHours": "avg_playtime_hours",
            "SessionsPerWeek": "avg_sessions_per_week",
            "AvgSessionDurationMinutes": "avg_session_duration_min",
            "PlayerLevel": "avg_player_level",
            "AchievementsUnlocked": "avg_achievements",
            "InGamePurchases": "avg_purchases",
            "activity_score": "avg_activity_score",
        }

        for col, alias in numeric_cols.items():
            if col in group.columns:
                group_stats[alias] = round(float(group[col].mean()), 4)

        stats[str(name)] = group_stats

    return stats


async def analyze_cohort(
    group_by: str = "GameGenre",
    filters: dict | None = None,
    include_summary: bool = True,
) -> str:
    """코호트 분석을 수행한다.

    장르별, 난이도별, 연령대별 등 다양한 기준으로 유저를 그룹화하고,
    각 그룹의 이탈율, 평균 활동 통계를 분석한다.

    Args:
        group_by: 그룹화 기준 컬럼. 사용 가능한 값:
                  - "GameGenre": 게임 장르별
                  - "GameDifficulty": 난이도별
                  - "age_group": 연령대별
                  - "Gender": 성별
                  - "Location": 지역별
                  - "EngagementLevel": 참여도 레벨별
        filters: 선택적 필터 딕셔너리. 예: {"GameGenre": "RPG", "GameDifficulty": "Hard"}
        include_summary: 전체 요약 통계 포함 여부 (기본 True)

    Returns:
        코호트 분석 결과 JSON 문자열
    """
    if not store.is_data_loaded():
        return json.dumps({
            "error": "데이터 파일을 찾을 수 없습니다.",
            "hint": "GameAI_Analytics/data/raw/gaming_behavior/ 디렉토리에 CSV 파일이 필요합니다.",
        }, ensure_ascii=False, indent=2)

    df = store.dataframe.copy()

    # 필터 적용
    applied_filters = {}
    if filters:
        for col, val in filters.items():
            if col in df.columns:
                df = df[df[col].astype(str).str.lower() == str(val).lower()]
                applied_filters[col] = val

    if len(df) == 0:
        return json.dumps({
            "error": "필터 조건에 맞는 데이터가 없습니다.",
            "filters_applied": applied_filters,
        }, ensure_ascii=False, indent=2)

    # 코호트 통계 계산
    cohort_stats = _compute_cohort_stats(df, group_by)

    result = {
        "group_by": group_by,
        "total_players": int(len(df)),
        "filters_applied": applied_filters,
        "cohorts": _safe_json(cohort_stats),
    }

    # 전체 요약
    if include_summary:
        summary = {
            "total_players": int(len(df)),
        }
        if "is_churned" in df.columns:
            summary["overall_churn_rate"] = round(float(df["is_churned"].mean()), 4)
            summary["total_churned"] = int(df["is_churned"].sum())

        numeric_summaries = {}
        for col in ["PlayTimeHours", "SessionsPerWeek", "AvgSessionDurationMinutes",
                     "PlayerLevel", "AchievementsUnlocked", "InGamePurchases", "activity_score"]:
            if col in df.columns:
                numeric_summaries[col] = {
                    "mean": round(float(df[col].mean()), 4),
                    "median": round(float(df[col].median()), 4),
                    "std": round(float(df[col].std()), 4),
                    "min": round(float(df[col].min()), 4),
                    "max": round(float(df[col].max()), 4),
                }

        summary["feature_statistics"] = numeric_summaries

        # 코호트 간 이탈율 비교 (높은 순)
        if "is_churned" in df.columns and isinstance(cohort_stats, dict) and "error" not in cohort_stats:
            churn_ranking = []
            for name, stats in cohort_stats.items():
                if "churn_rate" in stats:
                    churn_ranking.append({
                        "cohort": name,
                        "churn_rate": stats["churn_rate"],
                        "count": stats["count"],
                    })
            churn_ranking.sort(key=lambda x: x["churn_rate"], reverse=True)
            summary["churn_ranking"] = churn_ranking

        result["summary"] = _safe_json(summary)

    return json.dumps(result, ensure_ascii=False, indent=2)
