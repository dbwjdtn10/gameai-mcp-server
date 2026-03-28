"""MCP Tools 테스트."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# 프로젝트 루트를 sys.path에 추가
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# 테스트용 픽스처
# ============================================================

@pytest.fixture
def sample_dataframe():
    """테스트용 샘플 DataFrame."""
    np.random.seed(42)
    n = 100
    df = pd.DataFrame({
        "Age": np.random.randint(15, 60, n),
        "Gender": np.random.choice(["Male", "Female"], n),
        "Location": np.random.choice(["USA", "Europe", "Asia", "Other"], n),
        "GameGenre": np.random.choice(["Action", "RPG", "Strategy", "Sports", "Simulation"], n),
        "GameDifficulty": np.random.choice(["Easy", "Medium", "Hard"], n),
        "PlayTimeHours": np.random.uniform(1, 500, n),
        "SessionsPerWeek": np.random.randint(1, 14, n),
        "AvgSessionDurationMinutes": np.random.uniform(10, 120, n),
        "PlayerLevel": np.random.randint(1, 100, n),
        "AchievementsUnlocked": np.random.randint(0, 50, n),
        "InGamePurchases": np.random.randint(0, 30, n),
        "EngagementLevel": np.random.choice(["Low", "Medium", "High"], n),
    })
    df["is_churned"] = (df["EngagementLevel"] == "Low").astype(int)

    # 파생 피처 추가
    from src.utils.features import engineer_features
    df = engineer_features(df)
    return df


@pytest.fixture
def sample_player_data():
    """테스트용 단일 유저 데이터."""
    return {
        "Age": 25,
        "Gender": "Male",
        "Location": "USA",
        "GameGenre": "RPG",
        "GameDifficulty": "Medium",
        "PlayTimeHours": 120.5,
        "SessionsPerWeek": 5,
        "AvgSessionDurationMinutes": 45.0,
        "PlayerLevel": 32,
        "AchievementsUnlocked": 15,
        "InGamePurchases": 8,
    }


# ============================================================
# query_players 테스트
# ============================================================

class TestQueryPlayers:
    """query_players 도구 테스트."""

    @pytest.mark.asyncio
    async def test_query_no_filters(self, sample_dataframe):
        """필터 없는 쿼리."""
        with patch("src.tools.query.store") as mock_store:
            mock_store.is_data_loaded.return_value = True
            mock_store.dataframe = sample_dataframe
            from src.tools.query import query_players

            result = await query_players()
            data = json.loads(result)

            assert data["total_in_dataset"] == 100
            assert data["matched"] == 100
            assert data["returned"] == 20  # 기본 limit
            assert len(data["players"]) == 20

    @pytest.mark.asyncio
    async def test_query_with_genre_filter(self, sample_dataframe):
        """장르 필터 테스트."""
        with patch("src.tools.query.store") as mock_store:
            mock_store.is_data_loaded.return_value = True
            mock_store.dataframe = sample_dataframe
            from src.tools.query import query_players

            result = await query_players(genre="RPG")
            data = json.loads(result)

            assert data["matched"] <= data["total_in_dataset"]
            assert data["filters_applied"]["genre"] == "RPG"

    @pytest.mark.asyncio
    async def test_query_with_level_range(self, sample_dataframe):
        """레벨 범위 필터 테스트."""
        with patch("src.tools.query.store") as mock_store:
            mock_store.is_data_loaded.return_value = True
            mock_store.dataframe = sample_dataframe
            from src.tools.query import query_players

            result = await query_players(min_level=30, max_level=60)
            data = json.loads(result)

            for player in data["players"]:
                assert 30 <= player["PlayerLevel"] <= 60

    @pytest.mark.asyncio
    async def test_query_with_sorting(self, sample_dataframe):
        """정렬 테스트."""
        with patch("src.tools.query.store") as mock_store:
            mock_store.is_data_loaded.return_value = True
            mock_store.dataframe = sample_dataframe
            from src.tools.query import query_players

            result = await query_players(sort_by="PlayTimeHours", ascending=False, limit=5)
            data = json.loads(result)

            playtimes = [p["PlayTimeHours"] for p in data["players"]]
            assert playtimes == sorted(playtimes, reverse=True)

    @pytest.mark.asyncio
    async def test_query_churned_only(self, sample_dataframe):
        """이탈 유저만 필터."""
        with patch("src.tools.query.store") as mock_store:
            mock_store.is_data_loaded.return_value = True
            mock_store.dataframe = sample_dataframe
            from src.tools.query import query_players

            result = await query_players(is_churned=True)
            data = json.loads(result)

            for player in data["players"]:
                assert player["is_churned"] == 1


# ============================================================
# predict_churn 테스트
# ============================================================

class TestPredictChurn:
    """predict_churn 도구 테스트."""

    @pytest.mark.asyncio
    async def test_predict_churn_model_not_loaded(self, sample_player_data):
        """모델 미로딩 시 에러 메시지 반환 테스트."""
        with patch("src.tools.predict.store") as mock_store:
            mock_store.is_model_loaded.return_value = False
            from src.tools.predict import predict_churn

            result = await predict_churn(**sample_player_data)
            data = json.loads(result)

            assert "error" in data

    @pytest.mark.asyncio
    async def test_predict_churn_returns_valid_response(self, sample_player_data):
        """유효한 예측 응답 테스트."""
        mock_model = MagicMock()
        mock_model.predict_proba.return_value = np.array([[0.3, 0.7]])

        with patch("src.tools.predict.store") as mock_store:
            mock_store.is_model_loaded.return_value = True
            mock_store.model = mock_model
            mock_store.global_avg_session = 30.0
            mock_store.feature_names = [
                "Age", "PlayTimeHours", "SessionsPerWeek",
                "AvgSessionDurationMinutes", "PlayerLevel",
                "AchievementsUnlocked", "InGamePurchases",
                "playtime_per_session", "weekly_activity_intensity",
                "session_engagement_score", "level_efficiency",
                "achievement_rate", "purchase_per_hour", "activity_score",
                "Gender", "Location", "GameGenre", "GameDifficulty",
            ]
            mock_store.prepare_features.return_value = pd.DataFrame(
                np.random.randn(1, 18),
                columns=[f"f{i}" for i in range(18)],
            )
            mock_store.get_shap_values.return_value = np.random.randn(1, 18)

            from src.tools.predict import predict_churn

            result = await predict_churn(**sample_player_data)
            data = json.loads(result)

            assert "churn_probability" in data
            assert "risk_level" in data
            assert "recommended_actions" in data
            assert 0 <= data["churn_probability"] <= 1
            assert data["risk_level"] in ["low", "medium", "high", "critical"]

    @pytest.mark.asyncio
    async def test_batch_predict(self, sample_player_data):
        """배치 예측 테스트."""
        mock_model = MagicMock()
        mock_model.predict_proba.return_value = np.array([[0.4, 0.6]])

        with patch("src.tools.predict.store") as mock_store:
            mock_store.is_model_loaded.return_value = True
            mock_store.model = mock_model
            mock_store.global_avg_session = 30.0
            mock_store.feature_names = [
                "Age", "PlayTimeHours", "SessionsPerWeek",
                "AvgSessionDurationMinutes", "PlayerLevel",
                "AchievementsUnlocked", "InGamePurchases",
                "playtime_per_session", "weekly_activity_intensity",
                "session_engagement_score", "level_efficiency",
                "achievement_rate", "purchase_per_hour", "activity_score",
                "Gender", "Location", "GameGenre", "GameDifficulty",
            ]
            mock_store.prepare_features.return_value = pd.DataFrame(
                np.random.randn(1, 18),
                columns=[f"f{i}" for i in range(18)],
            )
            mock_store.get_shap_values.return_value = np.random.randn(1, 18)

            from src.tools.predict import batch_predict

            players = [sample_player_data, sample_player_data]
            result = await batch_predict(players=players)
            data = json.loads(result)

            assert data["summary"]["total"] == 2
            assert len(data["predictions"]) == 2


# ============================================================
# cohort 분석 테스트
# ============================================================

class TestAnalyzeCohort:
    """analyze_cohort 도구 테스트."""

    @pytest.mark.asyncio
    async def test_cohort_by_genre(self, sample_dataframe):
        """장르별 코호트 분석."""
        with patch("src.tools.cohort.store") as mock_store:
            mock_store.is_data_loaded.return_value = True
            mock_store.dataframe = sample_dataframe
            from src.tools.cohort import analyze_cohort

            result = await analyze_cohort(group_by="GameGenre")
            data = json.loads(result)

            assert data["group_by"] == "GameGenre"
            assert "cohorts" in data
            assert len(data["cohorts"]) > 0

    @pytest.mark.asyncio
    async def test_cohort_by_difficulty(self, sample_dataframe):
        """난이도별 코호트 분석."""
        with patch("src.tools.cohort.store") as mock_store:
            mock_store.is_data_loaded.return_value = True
            mock_store.dataframe = sample_dataframe
            from src.tools.cohort import analyze_cohort

            result = await analyze_cohort(group_by="GameDifficulty")
            data = json.loads(result)

            assert "Easy" in data["cohorts"] or "Medium" in data["cohorts"] or "Hard" in data["cohorts"]

    @pytest.mark.asyncio
    async def test_cohort_with_filter(self, sample_dataframe):
        """필터 적용된 코호트 분석."""
        with patch("src.tools.cohort.store") as mock_store:
            mock_store.is_data_loaded.return_value = True
            mock_store.dataframe = sample_dataframe
            from src.tools.cohort import analyze_cohort

            result = await analyze_cohort(
                group_by="GameDifficulty",
                filters={"GameGenre": "RPG"},
            )
            data = json.loads(result)

            assert data["filters_applied"]["GameGenre"] == "RPG"
            assert data["total_players"] <= 100

    @pytest.mark.asyncio
    async def test_cohort_with_summary(self, sample_dataframe):
        """요약 통계 포함 테스트."""
        with patch("src.tools.cohort.store") as mock_store:
            mock_store.is_data_loaded.return_value = True
            mock_store.dataframe = sample_dataframe
            from src.tools.cohort import analyze_cohort

            result = await analyze_cohort(include_summary=True)
            data = json.loads(result)

            assert "summary" in data
            assert "overall_churn_rate" in data["summary"]
            assert "churn_ranking" in data["summary"]


# ============================================================
# drift 탐지 테스트
# ============================================================

class TestDetectDrift:
    """detect_drift 도구 테스트."""

    @pytest.mark.asyncio
    async def test_detect_drift_no_drift(self, sample_dataframe):
        """동일 분포에서 드리프트 미감지 테스트."""
        with patch("src.tools.drift.store") as mock_store:
            mock_store.is_data_loaded.return_value = True
            mock_store.dataframe = sample_dataframe
            from src.tools.drift import detect_drift

            result = await detect_drift(reference_ratio=0.5)
            data = json.loads(result)

            assert "overall_status" in data
            assert "drifted_features" in data
            assert data["total_features_analyzed"] > 0

    @pytest.mark.asyncio
    async def test_detect_drift_with_specific_features(self, sample_dataframe):
        """특정 피처만 분석 테스트."""
        with patch("src.tools.drift.store") as mock_store:
            mock_store.is_data_loaded.return_value = True
            mock_store.dataframe = sample_dataframe
            from src.tools.drift import detect_drift

            result = await detect_drift(
                features=["PlayTimeHours", "PlayerLevel"],
            )
            data = json.loads(result)

            assert data["total_features_analyzed"] == 2

    @pytest.mark.asyncio
    async def test_detect_drift_includes_psi(self, sample_dataframe):
        """PSI 포함 테스트."""
        with patch("src.tools.drift.store") as mock_store:
            mock_store.is_data_loaded.return_value = True
            mock_store.dataframe = sample_dataframe
            from src.tools.drift import detect_drift

            result = await detect_drift(include_psi=True)
            data = json.loads(result)

            for feat_name, detail in data["details"].items():
                assert "psi" in detail
                assert "value" in detail["psi"]
                assert "interpretation" in detail["psi"]


# ============================================================
# features 유틸리티 테스트
# ============================================================

class TestFeatureEngineering:
    """피처 엔지니어링 테스트."""

    def test_engineer_single(self, sample_player_data):
        """단일 유저 피처 엔지니어링."""
        from src.utils.features import engineer_single

        result = engineer_single(sample_player_data, global_avg_session=30.0)

        assert "playtime_per_session" in result
        assert "weekly_activity_intensity" in result
        assert "session_engagement_score" in result
        assert "level_efficiency" in result
        assert "achievement_rate" in result
        assert "purchase_per_hour" in result
        assert "activity_score" in result

        # 값 검증
        assert result["playtime_per_session"] == 120.5 / 5
        assert result["weekly_activity_intensity"] == 5 * 45.0
        assert result["session_engagement_score"] == 45.0 / 30.0

    def test_engineer_features_dataframe(self, sample_dataframe):
        """DataFrame 피처 엔지니어링 (이미 적용된 상태 검증)."""
        assert "playtime_per_session" in sample_dataframe.columns
        assert "activity_score" in sample_dataframe.columns
        assert "level_efficiency" in sample_dataframe.columns
