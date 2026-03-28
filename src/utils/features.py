"""피처 엔지니어링 유틸리티.

GameAI_Analytics의 engineer.py 로직을 재사용한다.
"""

import numpy as np
import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Gaming Behavior 데이터셋에서 파생 피처를 생성한다.

    GameAI_Analytics/src/features/engineer.py의
    engineer_gaming_behavior_features()와 동일한 로직.

    Args:
        df: 원본 피처가 포함된 DataFrame

    Returns:
        파생 피처가 추가된 DataFrame
    """
    df = df.copy()

    # 세션당 플레이 시간 (시간)
    df["playtime_per_session"] = np.where(
        df["SessionsPerWeek"] > 0,
        df["PlayTimeHours"] / df["SessionsPerWeek"],
        0,
    )

    # 주간 활동 강도 (세션 수 x 평균 세션 길이)
    df["weekly_activity_intensity"] = (
        df["SessionsPerWeek"] * df["AvgSessionDurationMinutes"]
    )

    # 세션 몰입도 (평균 세션 길이 / 전체 평균)
    global_avg_session = df["AvgSessionDurationMinutes"].mean()
    if global_avg_session > 0:
        df["session_engagement_score"] = (
            df["AvgSessionDurationMinutes"] / global_avg_session
        )
    else:
        df["session_engagement_score"] = 0.0

    # 플레이 시간 대비 레벨 효율
    df["level_efficiency"] = np.where(
        df["PlayTimeHours"] > 0,
        df["PlayerLevel"] / df["PlayTimeHours"],
        0,
    )

    # 레벨 대비 업적 달성률
    df["achievement_rate"] = np.where(
        df["PlayerLevel"] > 0,
        df["AchievementsUnlocked"] / df["PlayerLevel"],
        0,
    )

    # 시간당 구매 빈도
    df["purchase_per_hour"] = np.where(
        df["PlayTimeHours"] > 0,
        df["InGamePurchases"] / df["PlayTimeHours"],
        0,
    )

    # 나이 그룹
    df["age_group"] = pd.cut(
        df["Age"],
        bins=[0, 18, 25, 35, 50, 100],
        labels=["teen", "young_adult", "adult", "middle", "senior"],
    )

    # 활동 점수 (종합)
    df["activity_score"] = (
        df["PlayTimeHours"] * 0.3
        + df["SessionsPerWeek"] * 0.3
        + df["PlayerLevel"] * 0.2
        + df["AchievementsUnlocked"] * 0.2
    )

    return df


def engineer_single(player_dict: dict, global_avg_session: float = 30.0) -> dict:
    """단일 유저 데이터에 파생 피처를 추가한다.

    DataFrame을 생성하지 않고 딕셔너리 레벨에서 계산한다.
    global_avg_session은 전체 데이터가 없을 때 기본값 30분을 사용.

    Args:
        player_dict: 원본 피처 딕셔너리
        global_avg_session: 전체 평균 세션 길이 (분)

    Returns:
        파생 피처가 추가된 딕셔너리
    """
    d = dict(player_dict)

    sessions = d.get("SessionsPerWeek", 0)
    playtime = d.get("PlayTimeHours", 0)
    avg_dur = d.get("AvgSessionDurationMinutes", 0)
    level = d.get("PlayerLevel", 0)
    achievements = d.get("AchievementsUnlocked", 0)
    purchases = d.get("InGamePurchases", 0)

    d["playtime_per_session"] = playtime / sessions if sessions > 0 else 0.0
    d["weekly_activity_intensity"] = sessions * avg_dur
    d["session_engagement_score"] = (
        avg_dur / global_avg_session if global_avg_session > 0 else 0.0
    )
    d["level_efficiency"] = level / playtime if playtime > 0 else 0.0
    d["achievement_rate"] = achievements / level if level > 0 else 0.0
    d["purchase_per_hour"] = purchases / playtime if playtime > 0 else 0.0
    d["activity_score"] = (
        playtime * 0.3 + sessions * 0.3 + level * 0.2 + achievements * 0.2
    )

    return d
