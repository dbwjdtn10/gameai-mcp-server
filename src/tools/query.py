"""query_players 도구: 조건으로 유저 검색."""

from __future__ import annotations

import json
import logging

import pandas as pd

from src.models.loader import store

logger = logging.getLogger(__name__)


async def query_players(
    genre: str | None = None,
    difficulty: str | None = None,
    min_level: int | None = None,
    max_level: int | None = None,
    min_playtime: float | None = None,
    max_playtime: float | None = None,
    min_age: int | None = None,
    max_age: int | None = None,
    gender: str | None = None,
    location: str | None = None,
    is_churned: bool | None = None,
    min_sessions: int | None = None,
    max_sessions: int | None = None,
    sort_by: str | None = None,
    ascending: bool = True,
    limit: int = 20,
) -> str:
    """조건에 맞는 유저를 검색한다.

    Args:
        genre: 게임 장르 필터 (Action, RPG, Strategy, Sports, Simulation)
        difficulty: 난이도 필터 (Easy, Medium, Hard)
        min_level: 최소 레벨
        max_level: 최대 레벨
        min_playtime: 최소 플레이 시간(시간)
        max_playtime: 최대 플레이 시간(시간)
        min_age: 최소 나이
        max_age: 최대 나이
        gender: 성별 필터 (Male, Female)
        location: 지역 필터
        is_churned: 이탈 여부 필터 (true=이탈 유저만, false=활성 유저만)
        min_sessions: 최소 주간 세션 수
        max_sessions: 최대 주간 세션 수
        sort_by: 정렬 기준 컬럼
        ascending: 오름차순 여부 (기본 True)
        limit: 반환 최대 유저 수 (기본 20, 최대 100)

    Returns:
        검색 결과 JSON 문자열
    """
    if not store.is_data_loaded():
        return json.dumps({
            "error": "데이터 파일을 찾을 수 없습니다.",
            "hint": "GameAI_Analytics/data/raw/gaming_behavior/ 디렉토리에 CSV 파일이 필요합니다.",
        }, ensure_ascii=False, indent=2)

    df = store.dataframe.copy()
    original_count = len(df)

    # 필터 적용
    if genre is not None:
        df = df[df["GameGenre"].str.lower() == genre.lower()]
    if difficulty is not None:
        df = df[df["GameDifficulty"].str.lower() == difficulty.lower()]
    if min_level is not None:
        df = df[df["PlayerLevel"] >= min_level]
    if max_level is not None:
        df = df[df["PlayerLevel"] <= max_level]
    if min_playtime is not None:
        df = df[df["PlayTimeHours"] >= min_playtime]
    if max_playtime is not None:
        df = df[df["PlayTimeHours"] <= max_playtime]
    if min_age is not None:
        df = df[df["Age"] >= min_age]
    if max_age is not None:
        df = df[df["Age"] <= max_age]
    if gender is not None:
        df = df[df["Gender"].str.lower() == gender.lower()]
    if location is not None:
        df = df[df["Location"].str.lower() == location.lower()]
    if is_churned is not None:
        df = df[df["is_churned"] == int(is_churned)]
    if min_sessions is not None:
        df = df[df["SessionsPerWeek"] >= min_sessions]
    if max_sessions is not None:
        df = df[df["SessionsPerWeek"] <= max_sessions]

    filtered_count = len(df)

    # 정렬
    if sort_by and sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=ascending)

    # 결과 제한
    limit = min(limit, 100)
    df = df.head(limit)

    # 표시 컬럼 선택
    display_cols = [
        "Age", "Gender", "Location", "GameGenre", "GameDifficulty",
        "PlayTimeHours", "SessionsPerWeek", "AvgSessionDurationMinutes",
        "PlayerLevel", "AchievementsUnlocked", "InGamePurchases",
        "activity_score",
    ]
    if "is_churned" in df.columns:
        display_cols.append("is_churned")
    if "EngagementLevel" in df.columns:
        display_cols.append("EngagementLevel")

    available_cols = [c for c in display_cols if c in df.columns]
    records = df[available_cols].to_dict(orient="records")

    # 숫자 반올림
    for rec in records:
        for k, v in rec.items():
            if isinstance(v, float):
                rec[k] = round(v, 4)

    result = {
        "total_in_dataset": original_count,
        "matched": filtered_count,
        "returned": len(records),
        "filters_applied": {
            k: v for k, v in {
                "genre": genre, "difficulty": difficulty,
                "min_level": min_level, "max_level": max_level,
                "min_playtime": min_playtime, "max_playtime": max_playtime,
                "min_age": min_age, "max_age": max_age,
                "gender": gender, "location": location,
                "is_churned": is_churned,
                "min_sessions": min_sessions, "max_sessions": max_sessions,
            }.items() if v is not None
        },
        "players": records,
    }

    return json.dumps(result, ensure_ascii=False, indent=2)
