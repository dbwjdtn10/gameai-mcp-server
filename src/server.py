"""GameAI MCP Server 메인.

GameAI_Analytics의 ML 모델과 데이터에 MCP를 통해 접근하는 서버.
Claude Desktop이나 Claude Code에서 자연어로 게임 유저 분석을 수행할 수 있다.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

# 프로젝트 루트를 sys.path에 추가
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mcp.server.fastmcp import FastMCP

from config.settings import SERVER_NAME, SERVER_VERSION
from src.tools.query import query_players
from src.tools.predict import predict_churn, batch_predict
from src.tools.segment import classify_segment
from src.tools.cohort import analyze_cohort
from src.tools.drift import detect_drift
from src.resources.info import get_schema, get_model_info, get_dashboard_summary

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# MCP 서버 생성
mcp = FastMCP(
    SERVER_NAME,
    version=SERVER_VERSION,
    description=(
        "GameAI Analytics MCP Server - "
        "게임 유저 이탈 예측, 세그먼트 분류, 코호트 분석, 드리프트 탐지를 "
        "Claude에서 자연어로 수행할 수 있는 MCP 서버"
    ),
)


# ============================================================
# Tools (6개)
# ============================================================

@mcp.tool()
async def tool_query_players(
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
    """조건으로 게임 유저를 검색합니다.

    다양한 필터 조건을 조합하여 유저를 검색하고, 정렬하여 반환합니다.
    40,034명의 게임 유저 데이터에서 조건에 맞는 유저를 찾습니다.

    Args:
        genre: 게임 장르 (Action, RPG, Strategy, Sports, Simulation)
        difficulty: 난이도 (Easy, Medium, Hard)
        min_level: 최소 레벨
        max_level: 최대 레벨
        min_playtime: 최소 플레이 시간(시간)
        max_playtime: 최대 플레이 시간(시간)
        min_age: 최소 나이
        max_age: 최대 나이
        gender: 성별 (Male, Female)
        location: 지역 (USA, Europe, Asia, Other)
        is_churned: 이탈 여부 (true=이탈, false=활성)
        min_sessions: 최소 주간 세션 수
        max_sessions: 최대 주간 세션 수
        sort_by: 정렬 기준 (예: PlayTimeHours, PlayerLevel, activity_score)
        ascending: 오름차순 여부
        limit: 최대 반환 수 (기본 20, 최대 100)
    """
    return await query_players(
        genre=genre, difficulty=difficulty,
        min_level=min_level, max_level=max_level,
        min_playtime=min_playtime, max_playtime=max_playtime,
        min_age=min_age, max_age=max_age,
        gender=gender, location=location,
        is_churned=is_churned,
        min_sessions=min_sessions, max_sessions=max_sessions,
        sort_by=sort_by, ascending=ascending, limit=limit,
    )


@mcp.tool()
async def tool_predict_churn(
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
    """유저의 이탈 확률을 예측합니다.

    XGBoost 모델(AUC 0.9409)로 이탈 확률을 예측하고,
    SHAP 기반으로 주요 위험 요인 Top 5와 위험 등급(low/medium/high/critical),
    그리고 등급별 추천 리텐션 액션을 제공합니다.

    Args:
        Age: 나이 (10-100)
        Gender: 성별 (Male/Female)
        Location: 지역 (USA/Europe/Asia/Other)
        GameGenre: 장르 (Action/RPG/Strategy/Sports/Simulation)
        GameDifficulty: 난이도 (Easy/Medium/Hard)
        PlayTimeHours: 총 플레이 시간(시간)
        SessionsPerWeek: 주간 세션 수
        AvgSessionDurationMinutes: 평균 세션 길이(분)
        PlayerLevel: 레벨
        AchievementsUnlocked: 달성 업적 수
        InGamePurchases: 인게임 구매 횟수
    """
    return await predict_churn(
        Age=Age, Gender=Gender, Location=Location,
        GameGenre=GameGenre, GameDifficulty=GameDifficulty,
        PlayTimeHours=PlayTimeHours, SessionsPerWeek=SessionsPerWeek,
        AvgSessionDurationMinutes=AvgSessionDurationMinutes,
        PlayerLevel=PlayerLevel, AchievementsUnlocked=AchievementsUnlocked,
        InGamePurchases=InGamePurchases,
    )


@mcp.tool()
async def tool_batch_predict(
    players: list[dict],
) -> str:
    """여러 유저의 이탈 확률을 배치로 예측합니다.

    각 유저의 이탈 확률, 위험 등급, SHAP 기반 위험 요인을 분석하고,
    전체 통계 요약(평균/중앙값/표준편차, 위험 등급 분포)을 제공합니다.

    Args:
        players: 유저 데이터 리스트. 각 항목에 다음 필드 포함:
                 Age(int), Gender(str), Location(str), GameGenre(str),
                 GameDifficulty(str), PlayTimeHours(float),
                 SessionsPerWeek(int), AvgSessionDurationMinutes(float),
                 PlayerLevel(int), AchievementsUnlocked(int),
                 InGamePurchases(int)
    """
    return await batch_predict(players=players)


@mcp.tool()
async def tool_classify_segment(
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
    """유저를 세그먼트로 분류하고 리텐션 전략을 제안합니다.

    K-Means 모델로 4가지 세그먼트 중 하나로 분류합니다:
    - hardcore: 높은 플레이타임, 높은 레벨, 활발한 구매
    - casual: 낮은 세션, 간헐적 접속
    - at_risk: 활동 감소 추세, 낮은 활동
    - new_user: 낮은 레벨, 짧은 플레이 기간

    각 세그먼트에 맞는 구체적인 리텐션 전략과 함께,
    다른 세그먼트와의 거리(유사도)도 함께 제공합니다.

    Args:
        Age: 나이 (10-100)
        Gender: 성별 (Male/Female)
        Location: 지역 (USA/Europe/Asia/Other)
        GameGenre: 장르 (Action/RPG/Strategy/Sports/Simulation)
        GameDifficulty: 난이도 (Easy/Medium/Hard)
        PlayTimeHours: 총 플레이 시간(시간)
        SessionsPerWeek: 주간 세션 수
        AvgSessionDurationMinutes: 평균 세션 길이(분)
        PlayerLevel: 레벨
        AchievementsUnlocked: 달성 업적 수
        InGamePurchases: 인게임 구매 횟수
    """
    return await classify_segment(
        Age=Age, Gender=Gender, Location=Location,
        GameGenre=GameGenre, GameDifficulty=GameDifficulty,
        PlayTimeHours=PlayTimeHours, SessionsPerWeek=SessionsPerWeek,
        AvgSessionDurationMinutes=AvgSessionDurationMinutes,
        PlayerLevel=PlayerLevel, AchievementsUnlocked=AchievementsUnlocked,
        InGamePurchases=InGamePurchases,
    )


@mcp.tool()
async def tool_analyze_cohort(
    group_by: str = "GameGenre",
    filters: dict | None = None,
    include_summary: bool = True,
) -> str:
    """코호트 분석을 수행합니다.

    유저를 다양한 기준으로 그룹화하고 각 그룹의 이탈율, 평균 활동 통계를 분석합니다.

    Args:
        group_by: 그룹화 기준. 사용 가능한 값:
                  "GameGenre" (장르별), "GameDifficulty" (난이도별),
                  "age_group" (연령대별), "Gender" (성별),
                  "Location" (지역별), "EngagementLevel" (참여도별)
        filters: 선택적 필터. 예: {"GameGenre": "RPG", "GameDifficulty": "Hard"}
        include_summary: 전체 요약 통계 포함 여부
    """
    return await analyze_cohort(
        group_by=group_by, filters=filters, include_summary=include_summary,
    )


@mcp.tool()
async def tool_detect_drift(
    reference_ratio: float = 0.5,
    features: list[str] | None = None,
    threshold: float | None = None,
    include_psi: bool = True,
) -> str:
    """데이터 드리프트를 탐지합니다.

    전체 데이터를 기준(전반부)과 최근(후반부)으로 나누어
    KS 검정과 PSI로 피처별 분포 변화를 분석합니다.

    드리프트 비율에 따라 전체 상태를 판정합니다:
    - 0%: 안정
    - <30%: 주의 (일부 피처)
    - <60%: 경고 (다수 피처)
    - >=60%: 위험 (재학습 권장)

    Args:
        reference_ratio: 기준 데이터 비율 (기본 0.5). 0.7이면 앞 70% vs 뒤 30%
        features: 분석할 피처 목록 (기본: 전체 수치형). 예: ["PlayTimeHours", "activity_score"]
        threshold: KS p-value 임계치 (기본 0.05)
        include_psi: PSI 포함 여부 (기본 True)
    """
    return await detect_drift(
        reference_ratio=reference_ratio, features=features,
        threshold=threshold, include_psi=include_psi,
    )


# ============================================================
# Resources (3개)
# ============================================================

@mcp.resource("gameai://schema")
async def resource_schema() -> str:
    """데이터 스키마 및 피처 설명.

    원본 피처 11개, 파생 피처 8개의 타입, 범위, 설명과
    피처 그룹(수치형/범주형/세그먼트) 정보를 제공합니다.
    """
    return await get_schema()


@mcp.resource("gameai://model-info")
async def resource_model_info() -> str:
    """모델 메타정보.

    XGBoost 모델 타입, AUC 성능, 학습 데이터 정보,
    XGBoost 내장 피처 중요도, 세그먼트 모델 정보를 제공합니다.
    """
    return await get_model_info()


@mcp.resource("gameai://dashboard-summary")
async def resource_dashboard_summary() -> str:
    """전체 유저 요약 통계.

    이탈율, 장르/난이도/성별/연령대별 분포 및 이탈율,
    주요 피처 통계, 세그먼트 분포를 제공합니다.
    """
    return await get_dashboard_summary()


# ============================================================
# 서버 실행
# ============================================================

def main():
    """MCP 서버를 실행한다."""
    logger.info("GameAI MCP Server v%s 시작", SERVER_VERSION)
    mcp.run()


if __name__ == "__main__":
    main()
