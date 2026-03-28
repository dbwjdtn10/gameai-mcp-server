"""모델 및 데이터 로딩 모듈.

GameAI_Analytics의 학습된 모델(.joblib)과 데이터(CSV)를 로딩한다.
싱글턴 패턴으로 한 번만 로딩하고 캐시한다.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config.settings import (
    BEST_MODEL_PATH,
    FEATURE_NAMES_PATH,
    GAMING_BEHAVIOR_CSV,
    PREPROCESSOR_PATH,
    SEGMENTER_PATH,
)
from src.utils.features import engineer_features

logger = logging.getLogger(__name__)


class ModelStore:
    """모델과 데이터를 메모리에 캐시하는 싱글턴 스토어."""

    _instance: ModelStore | None = None

    def __new__(cls) -> ModelStore:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        self._model: Any = None
        self._preprocessor: Any = None
        self._segmenter_data: dict | None = None
        self._feature_names: list[str] | None = None
        self._dataframe: pd.DataFrame | None = None
        self._shap_explainer: Any = None
        self._global_avg_session: float = 30.0

    @property
    def model(self) -> Any:
        """XGBoost 이탈 예측 모델."""
        if self._model is None:
            self._load_model()
        return self._model

    @property
    def preprocessor(self) -> Any:
        """전처리 파이프라인 (ColumnTransformer 등)."""
        if self._preprocessor is None:
            self._load_preprocessor()
        return self._preprocessor

    @property
    def segmenter(self) -> dict:
        """세그먼트 모델 데이터 {model, scaler, cluster_map}."""
        if self._segmenter_data is None:
            self._load_segmenter()
        return self._segmenter_data

    @property
    def feature_names(self) -> list[str]:
        """모델에 사용된 피처 이름 목록."""
        if self._feature_names is None:
            self._load_feature_names()
        return self._feature_names

    @property
    def dataframe(self) -> pd.DataFrame:
        """원본 게임 유저 데이터 (파생 피처 포함)."""
        if self._dataframe is None:
            self._load_data()
        return self._dataframe

    @property
    def global_avg_session(self) -> float:
        """전체 평균 세션 길이 (분). 데이터 로딩 후 설정됨."""
        if self._dataframe is None:
            self._load_data()
        return self._global_avg_session

    @property
    def shap_explainer(self) -> Any:
        """SHAP TreeExplainer."""
        if self._shap_explainer is None:
            self._init_shap()
        return self._shap_explainer

    def _load_model(self) -> None:
        """XGBoost 모델 로딩."""
        if not BEST_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"모델 파일을 찾을 수 없습니다: {BEST_MODEL_PATH}\n"
                "GameAI_Analytics에서 학습을 먼저 실행하세요: python scripts/train.py"
            )
        self._model = joblib.load(BEST_MODEL_PATH)
        logger.info("XGBoost 모델 로딩 완료: %s", BEST_MODEL_PATH)

    def _load_preprocessor(self) -> None:
        """전처리 파이프라인 로딩."""
        if not PREPROCESSOR_PATH.exists():
            logger.warning(
                "전처리 파이프라인 파일 없음: %s. 수동 인코딩을 사용합니다.",
                PREPROCESSOR_PATH,
            )
            self._preprocessor = None
            return
        self._preprocessor = joblib.load(PREPROCESSOR_PATH)
        logger.info("전처리 파이프라인 로딩 완료: %s", PREPROCESSOR_PATH)

    def _load_segmenter(self) -> None:
        """세그먼트 모델 로딩."""
        if not SEGMENTER_PATH.exists():
            raise FileNotFoundError(
                f"세그먼트 모델을 찾을 수 없습니다: {SEGMENTER_PATH}\n"
                "GameAI_Analytics에서 세그먼트 학습을 먼저 실행하세요: python scripts/segment.py"
            )
        self._segmenter_data = joblib.load(SEGMENTER_PATH)
        logger.info("세그먼트 모델 로딩 완료: %s", SEGMENTER_PATH)

    def _load_feature_names(self) -> None:
        """피처 이름 파일 로딩."""
        if FEATURE_NAMES_PATH.exists():
            with open(FEATURE_NAMES_PATH, "r") as f:
                self._feature_names = [line.strip() for line in f if line.strip()]
            logger.info("피처 이름 %d개 로딩 완료", len(self._feature_names))
        else:
            # 기본값 사용
            self._feature_names = [
                "Age", "PlayTimeHours", "SessionsPerWeek",
                "AvgSessionDurationMinutes", "PlayerLevel", "AchievementsUnlocked",
                "InGamePurchases", "playtime_per_session", "weekly_activity_intensity",
                "session_engagement_score", "level_efficiency", "achievement_rate",
                "purchase_per_hour", "activity_score",
                "Gender", "Location", "GameGenre", "GameDifficulty",
            ]
            logger.warning("피처 이름 파일 없음, 기본값 사용: %s", FEATURE_NAMES_PATH)

    def _load_data(self) -> None:
        """CSV 데이터 로딩 및 피처 엔지니어링."""
        if not GAMING_BEHAVIOR_CSV.exists():
            raise FileNotFoundError(
                f"데이터 파일을 찾을 수 없습니다: {GAMING_BEHAVIOR_CSV}\n"
                "GameAI_Analytics/data/raw/gaming_behavior/ 디렉토리에 "
                "online_gaming_behavior_dataset.csv 파일이 필요합니다."
            )
        df = pd.read_csv(GAMING_BEHAVIOR_CSV)
        logger.info("데이터 로딩 완료: %d rows x %d cols", len(df), len(df.columns))

        # EngagementLevel -> is_churned 변환 (Low=1, else=0)
        if "EngagementLevel" in df.columns and "is_churned" not in df.columns:
            df["is_churned"] = (df["EngagementLevel"] == "Low").astype(int)

        # 전체 평균 세션 길이 저장 (피처 엔지니어링에 사용)
        self._global_avg_session = float(df["AvgSessionDurationMinutes"].mean())

        # 파생 피처 생성
        df = engineer_features(df)
        self._dataframe = df
        logger.info("피처 엔지니어링 완료. 총 컬럼: %d", len(df.columns))

    def _init_shap(self) -> None:
        """SHAP explainer 초기화."""
        import shap

        model = self.model
        self._shap_explainer = shap.TreeExplainer(model)
        logger.info("SHAP TreeExplainer 초기화 완료")

    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """모델 입력용 피처 준비.

        전처리 파이프라인이 있으면 사용하고, 없으면 LabelEncoder로 인코딩.
        원본 train.py가 LabelEncoder를 사용하므로 동일한 방식으로 인코딩해야 한다.

        Args:
            df: 파생 피처가 포함된 DataFrame

        Returns:
            모델 입력 형태의 DataFrame
        """
        feature_names = self.feature_names

        if self._preprocessor is not None:
            try:
                return pd.DataFrame(
                    self.preprocessor.transform(df),
                    columns=self.preprocessor.get_feature_names_out(),
                )
            except Exception:
                logger.warning("전처리 파이프라인 실패, 수동 인코딩으로 전환")

        # LabelEncoder 기반 인코딩 (train.py와 동일)
        # LabelEncoder는 알파벳 순으로 정렬하므로, 학습 시와 동일한 매핑을 사용.
        # 학습 데이터의 카테고리를 알파벳순으로 정렬한 것이 LabelEncoder의 classes_.
        label_mappings = {
            "Gender": {"Female": 0, "Male": 1},
            "Location": {"Asia": 0, "Europe": 1, "Other": 2, "USA": 3},
            "GameGenre": {"Action": 0, "RPG": 1, "Simulation": 2, "Sports": 3, "Strategy": 4},
            "GameDifficulty": {"Easy": 0, "Hard": 1, "Medium": 2},
        }

        result = df.copy()
        for col, mapping in label_mappings.items():
            if col in result.columns and result[col].dtype == "object":
                result[col] = result[col].map(mapping).fillna(0).astype(int)

        # 피처 이름 순서에 맞게 정렬하여 반환
        available = [c for c in feature_names if c in result.columns]
        return result[available]

    def get_shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """SHAP 값을 계산한다.

        Args:
            X: 모델 입력 피처 DataFrame

        Returns:
            SHAP 값 배열 (n_samples, n_features)
        """
        explainer = self.shap_explainer
        shap_values = explainer.shap_values(X)
        # 이진 분류의 경우 양성 클래스 SHAP 값 반환
        if isinstance(shap_values, list):
            return shap_values[1]
        return shap_values

    def is_model_loaded(self) -> bool:
        """모델이 로딩 가능한 상태인지 확인."""
        return BEST_MODEL_PATH.exists()

    def is_data_loaded(self) -> bool:
        """데이터 파일이 존재하는지 확인."""
        return GAMING_BEHAVIOR_CSV.exists()

    def is_segmenter_loaded(self) -> bool:
        """세그먼트 모델이 존재하는지 확인."""
        return SEGMENTER_PATH.exists()


# 글로벌 인스턴스
store = ModelStore()
