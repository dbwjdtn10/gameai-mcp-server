"""MCP Resources 테스트."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest

# 프로젝트 루트를 sys.path에 추가
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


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

    from src.utils.features import engineer_features
    df = engineer_features(df)
    return df


class TestSchemaResource:
    """gameai://schema 리소스 테스트."""

    @pytest.mark.asyncio
    async def test_schema_returns_valid_json(self):
        """스키마 리소스가 유효한 JSON을 반환하는지 확인."""
        from src.resources.info import get_schema

        result = await get_schema()
        data = json.loads(result)

        assert "dataset" in data
        assert "original_features" in data
        assert "derived_features" in data
        assert "feature_groups" in data

    @pytest.mark.asyncio
    async def test_schema_has_all_original_features(self):
        """모든 원본 피처가 포함되어 있는지 확인."""
        from src.resources.info import get_schema

        result = await get_schema()
        data = json.loads(result)

        expected = [
            "Age", "Gender", "Location", "GameGenre", "GameDifficulty",
            "PlayTimeHours", "SessionsPerWeek", "AvgSessionDurationMinutes",
            "PlayerLevel", "AchievementsUnlocked", "InGamePurchases",
        ]
        for feat in expected:
            assert feat in data["original_features"]

    @pytest.mark.asyncio
    async def test_schema_has_target_info(self):
        """타겟 정보가 포함되어 있는지 확인."""
        from src.resources.info import get_schema

        result = await get_schema()
        data = json.loads(result)

        assert data["target"]["name"] == "is_churned"


class TestModelInfoResource:
    """gameai://model-info 리소스 테스트."""

    @pytest.mark.asyncio
    async def test_model_info_returns_valid_json(self):
        """모델 정보가 유효한 JSON을 반환하는지 확인."""
        with patch("src.resources.info.store") as mock_store:
            mock_store.is_model_loaded.return_value = False
            from src.resources.info import get_model_info

            result = await get_model_info()
            data = json.loads(result)

            assert data["model"]["type"] == "XGBClassifier"
            assert data["model"]["performance"]["auc_roc"] == 0.9409

    @pytest.mark.asyncio
    async def test_model_info_with_loaded_model(self):
        """모델 로딩 상태에서 피처 중요도 포함 확인."""
        mock_model = MagicMock()
        mock_model.feature_importances_ = np.array([0.1, 0.2, 0.3, 0.05, 0.15, 0.05, 0.05, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.005, 0.005, 0.005, 0.005])

        with patch("src.resources.info.store") as mock_store:
            mock_store.is_model_loaded.return_value = True
            mock_store.model = mock_model
            mock_store.feature_names = [
                "Age", "PlayTimeHours", "SessionsPerWeek",
                "AvgSessionDurationMinutes", "PlayerLevel",
                "AchievementsUnlocked", "InGamePurchases",
                "playtime_per_session", "weekly_activity_intensity",
                "session_engagement_score", "level_efficiency",
                "achievement_rate", "purchase_per_hour", "activity_score",
                "Gender", "Location", "GameGenre", "GameDifficulty",
            ]

            from src.resources.info import get_model_info

            result = await get_model_info()
            data = json.loads(result)

            assert "feature_importance" in data


class TestDashboardSummaryResource:
    """gameai://dashboard-summary 리소스 테스트."""

    @pytest.mark.asyncio
    async def test_dashboard_summary_no_data(self):
        """데이터 없는 경우 에러 메시지."""
        with patch("src.resources.info.store") as mock_store:
            mock_store.is_data_loaded.return_value = False
            from src.resources.info import get_dashboard_summary

            result = await get_dashboard_summary()
            data = json.loads(result)

            assert "error" in data

    @pytest.mark.asyncio
    async def test_dashboard_summary_with_data(self, sample_dataframe):
        """데이터가 있는 경우 통계 반환 확인."""
        with patch("src.resources.info.store") as mock_store:
            mock_store.is_data_loaded.return_value = True
            mock_store.dataframe = sample_dataframe
            mock_store.is_segmenter_loaded.return_value = False
            from src.resources.info import get_dashboard_summary

            result = await get_dashboard_summary()
            data = json.loads(result)

            assert "total_players" in data
            assert data["total_players"] == 100
            assert "churn_stats" in data
            assert "feature_statistics" in data
            assert "genre_distribution" in data
            assert "difficulty_distribution" in data
            assert "gender_distribution" in data
