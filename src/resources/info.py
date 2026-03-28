"""MCP Resources: 데이터 스키마, 모델 정보, 대시보드 요약."""

from __future__ import annotations

import json
import logging

import numpy as np

from config.settings import (
    CATEGORICAL_FEATURES,
    DERIVED_FEATURES,
    FEATURE_SCHEMA,
    MODEL_META,
    NUMERIC_FEATURES,
    SEGMENT_FEATURES,
    SEGMENT_LABELS,
)
from src.models.loader import store

logger = logging.getLogger(__name__)


async def get_schema() -> str:
    """데이터 스키마 및 피처 설명을 반환한다.

    원본 피처 11개와 파생 피처 8개의 타입, 범위, 설명을 포함.

    Returns:
        JSON 문자열
    """
    result = {
        "dataset": "Online Gaming Behavior Dataset",
        "total_rows": MODEL_META["training_rows"],
        "target": {
            "name": MODEL_META["target"],
            "definition": MODEL_META["target_definition"],
            "type": "binary (0=active, 1=churned)",
        },
        "original_features": FEATURE_SCHEMA,
        "derived_features": DERIVED_FEATURES,
        "feature_groups": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
            "segment_features": SEGMENT_FEATURES,
        },
    }
    return json.dumps(result, ensure_ascii=False, indent=2)


async def get_model_info() -> str:
    """모델 메타정보를 반환한다.

    모델 타입, 성능 지표, 피처 중요도(XGBoost 내장), SHAP 기반 피처 중요도를
    포함한다.

    Returns:
        JSON 문자열
    """
    result = {
        "model": {
            "type": MODEL_META["type"],
            "description": MODEL_META["description"],
            "performance": {
                "auc_roc": MODEL_META["auc"],
            },
        },
        "training_info": {
            "dataset_rows": MODEL_META["training_rows"],
            "target": MODEL_META["target"],
            "target_definition": MODEL_META["target_definition"],
        },
        "segmentation": {
            "algorithm": "K-Means (k=4)",
            "segments": {
                name: info["description"]
                for name, info in SEGMENT_LABELS.items()
            },
        },
    }

    # 모델이 로딩 가능하면 피처 중요도 추가
    if store.is_model_loaded():
        try:
            model = store.model
            feature_names = store.feature_names

            # XGBoost 내장 피처 중요도
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
                feat_imp = {}
                for i, imp in enumerate(importances):
                    fname = feature_names[i] if i < len(feature_names) else f"feature_{i}"
                    feat_imp[fname] = round(float(imp), 6)
                # 중요도 순으로 정렬
                feat_imp = dict(
                    sorted(feat_imp.items(), key=lambda x: x[1], reverse=True)
                )
                result["feature_importance"] = feat_imp
        except Exception as e:
            result["feature_importance_error"] = str(e)
    else:
        result["model_status"] = "모델 파일이 아직 생성되지 않았습니다. GameAI_Analytics에서 학습을 실행하세요."

    return json.dumps(result, ensure_ascii=False, indent=2)


async def get_dashboard_summary() -> str:
    """전체 데이터 요약 통계를 반환한다.

    이탈율, 세그먼트 분포, 주요 피처 통계, 장르/난이도별 요약을 포함.

    Returns:
        JSON 문자열
    """
    if not store.is_data_loaded():
        return json.dumps({
            "error": "데이터 파일을 찾을 수 없습니다.",
            "hint": "GameAI_Analytics/data/raw/gaming_behavior/ 디렉토리에 CSV 파일이 필요합니다.",
        }, ensure_ascii=False, indent=2)

    df = store.dataframe

    # 기본 통계
    summary = {
        "total_players": int(len(df)),
    }

    # 이탈 통계
    if "is_churned" in df.columns:
        summary["churn_stats"] = {
            "total_churned": int(df["is_churned"].sum()),
            "churn_rate": round(float(df["is_churned"].mean()), 4),
            "active_players": int((df["is_churned"] == 0).sum()),
        }

    # 주요 피처 통계
    key_features = [
        "PlayTimeHours", "SessionsPerWeek", "AvgSessionDurationMinutes",
        "PlayerLevel", "AchievementsUnlocked", "InGamePurchases", "activity_score",
    ]
    feature_stats = {}
    for col in key_features:
        if col in df.columns:
            feature_stats[col] = {
                "mean": round(float(df[col].mean()), 2),
                "median": round(float(df[col].median()), 2),
                "std": round(float(df[col].std()), 2),
                "min": round(float(df[col].min()), 2),
                "max": round(float(df[col].max()), 2),
            }
    summary["feature_statistics"] = feature_stats

    # 장르별 분포
    if "GameGenre" in df.columns:
        genre_stats = {}
        for genre, group in df.groupby("GameGenre"):
            gs = {
                "count": int(len(group)),
                "ratio": round(len(group) / len(df), 4),
            }
            if "is_churned" in group.columns:
                gs["churn_rate"] = round(float(group["is_churned"].mean()), 4)
            genre_stats[str(genre)] = gs
        summary["genre_distribution"] = genre_stats

    # 난이도별 분포
    if "GameDifficulty" in df.columns:
        diff_stats = {}
        for diff, group in df.groupby("GameDifficulty"):
            ds = {
                "count": int(len(group)),
                "ratio": round(len(group) / len(df), 4),
            }
            if "is_churned" in group.columns:
                ds["churn_rate"] = round(float(group["is_churned"].mean()), 4)
            diff_stats[str(diff)] = ds
        summary["difficulty_distribution"] = diff_stats

    # 성별 분포
    if "Gender" in df.columns:
        gender_stats = {}
        for gender, group in df.groupby("Gender"):
            gs = {
                "count": int(len(group)),
                "ratio": round(len(group) / len(df), 4),
            }
            if "is_churned" in group.columns:
                gs["churn_rate"] = round(float(group["is_churned"].mean()), 4)
            gender_stats[str(gender)] = gs
        summary["gender_distribution"] = gender_stats

    # 연령대별 분포
    if "age_group" in df.columns:
        age_stats = {}
        for age_g, group in df.groupby("age_group", observed=True):
            ags = {
                "count": int(len(group)),
                "ratio": round(len(group) / len(df), 4),
            }
            if "is_churned" in group.columns:
                ags["churn_rate"] = round(float(group["is_churned"].mean()), 4)
            age_stats[str(age_g)] = ags
        summary["age_distribution"] = age_stats

    # 세그먼트 분포 (세그먼트 모델이 있는 경우)
    if store.is_segmenter_loaded():
        try:
            seg_data = store.segmenter
            kmeans = seg_data["model"]
            scaler = seg_data["scaler"]
            cluster_map = seg_data["cluster_map"]

            X = df[SEGMENT_FEATURES].values
            X_scaled = scaler.transform(X)
            clusters = kmeans.predict(X_scaled)

            seg_counts = {}
            for cid in np.unique(clusters):
                sname = cluster_map.get(int(cid), f"cluster_{cid}")
                mask = clusters == cid
                seg_counts[sname] = {
                    "count": int(mask.sum()),
                    "ratio": round(float(mask.sum()) / len(df), 4),
                }
                if "is_churned" in df.columns:
                    seg_counts[sname]["churn_rate"] = round(
                        float(df.loc[mask, "is_churned"].mean()), 4
                    )

            summary["segment_distribution"] = seg_counts
        except Exception as e:
            summary["segment_distribution_error"] = str(e)

    return json.dumps(summary, ensure_ascii=False, indent=2)
