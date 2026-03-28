"""detect_drift 도구: 데이터 드리프트 탐지."""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from scipy import stats

from config.settings import DRIFT_THRESHOLD, NUMERIC_FEATURES, PSI_THRESHOLDS
from src.models.loader import store

logger = logging.getLogger(__name__)


def _ks_test(ref: np.ndarray, cur: np.ndarray, threshold: float) -> dict:
    """KS 검정 수행."""
    ks_stat, p_value = stats.ks_2samp(ref, cur)
    return {
        "statistic": round(float(ks_stat), 6),
        "p_value": round(float(p_value), 6),
        "drifted": bool(p_value < threshold),
    }


def _calculate_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index (PSI) 계산.

    PSI < 0.1: 변화 없음
    0.1 <= PSI < 0.2: 약간 변화
    PSI >= 0.2: 유의미한 변화
    """
    eps = 1e-4

    breakpoints = np.linspace(
        min(reference.min(), current.min()),
        max(reference.max(), current.max()),
        n_bins + 1,
    )

    ref_counts = np.histogram(reference, bins=breakpoints)[0] / len(reference)
    cur_counts = np.histogram(current, bins=breakpoints)[0] / len(current)

    ref_counts = np.maximum(ref_counts, eps)
    cur_counts = np.maximum(cur_counts, eps)

    psi = np.sum((cur_counts - ref_counts) * np.log(cur_counts / ref_counts))
    return float(psi)


def _interpret_psi(psi: float) -> str:
    """PSI 값 해석."""
    if psi < PSI_THRESHOLDS["no_change"]:
        return "변화 없음 (안정적)"
    elif psi < PSI_THRESHOLDS["slight_change"]:
        return "약간의 변화 (모니터링 필요)"
    else:
        return "유의미한 변화 (재학습 권장)"


async def detect_drift(
    reference_ratio: float = 0.5,
    features: list[str] | None = None,
    threshold: float | None = None,
    include_psi: bool = True,
) -> str:
    """데이터 드리프트를 탐지한다.

    전체 데이터를 기준 데이터(전반부)와 최근 데이터(후반부)로 나누어
    KS 검정과 PSI로 피처별 분포 변화를 분석한다.

    Args:
        reference_ratio: 기준 데이터 비율 (기본 0.5 = 전반 50% vs 후반 50%).
                         0.7이면 앞 70%가 기준, 뒤 30%가 최근 데이터.
        features: 분석할 수치형 피처 목록 (기본: 전체 수치형 피처).
                  예: ["PlayTimeHours", "SessionsPerWeek", "activity_score"]
        threshold: KS 검정 p-value 임계치 (기본 0.05).
                   낮을수록 드리프트 탐지 기준이 엄격해진다.
        include_psi: PSI(Population Stability Index) 포함 여부 (기본 True).

    Returns:
        드리프트 분석 결과 JSON 문자열
    """
    if threshold is None:
        threshold = DRIFT_THRESHOLD

    if not store.is_data_loaded():
        return json.dumps({
            "error": "데이터 파일을 찾을 수 없습니다.",
            "hint": "GameAI_Analytics/data/raw/gaming_behavior/ 디렉토리에 CSV 파일이 필요합니다.",
        }, ensure_ascii=False, indent=2)

    df = store.dataframe

    # 기준/최근 데이터 분할
    split_idx = int(len(df) * reference_ratio)
    reference_df = df.iloc[:split_idx]
    current_df = df.iloc[split_idx:]

    if len(reference_df) == 0 or len(current_df) == 0:
        return json.dumps({
            "error": "기준 또는 최근 데이터가 비어 있습니다. reference_ratio를 조정하세요.",
        }, ensure_ascii=False, indent=2)

    # 분석 대상 피처
    target_features = features if features else [
        f for f in NUMERIC_FEATURES if f in df.columns
    ]

    # 피처별 드리프트 분석
    details = {}
    drifted_features = []

    for feat in target_features:
        if feat not in reference_df.columns or feat not in current_df.columns:
            continue

        ref_vals = reference_df[feat].dropna().values
        cur_vals = current_df[feat].dropna().values

        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue

        # KS 검정
        ks_result = _ks_test(ref_vals, cur_vals, threshold)

        feat_detail = {
            "ks_test": ks_result,
            "reference_stats": {
                "mean": round(float(ref_vals.mean()), 4),
                "std": round(float(ref_vals.std()), 4),
                "median": round(float(np.median(ref_vals)), 4),
            },
            "current_stats": {
                "mean": round(float(cur_vals.mean()), 4),
                "std": round(float(cur_vals.std()), 4),
                "median": round(float(np.median(cur_vals)), 4),
            },
        }

        # PSI
        if include_psi:
            psi_val = _calculate_psi(ref_vals, cur_vals)
            feat_detail["psi"] = {
                "value": round(psi_val, 6),
                "interpretation": _interpret_psi(psi_val),
            }

        if ks_result["drifted"]:
            drifted_features.append(feat)

        details[feat] = feat_detail

    total_features = len(details)
    drift_ratio = len(drifted_features) / max(total_features, 1)

    # 전체 판정
    if drift_ratio == 0:
        overall_status = "안정 - 드리프트 미감지"
    elif drift_ratio < 0.3:
        overall_status = "주의 - 일부 피처에서 드리프트 감지"
    elif drift_ratio < 0.6:
        overall_status = "경고 - 다수 피처에서 드리프트 감지, 모니터링 강화 필요"
    else:
        overall_status = "위험 - 대부분의 피처에서 드리프트 감지, 모델 재학습 권장"

    result = {
        "overall_status": overall_status,
        "reference_size": int(len(reference_df)),
        "current_size": int(len(current_df)),
        "reference_ratio": reference_ratio,
        "threshold": threshold,
        "total_features_analyzed": total_features,
        "drifted_feature_count": len(drifted_features),
        "drift_ratio": round(drift_ratio, 4),
        "drifted_features": drifted_features,
        "details": details,
    }

    return json.dumps(result, ensure_ascii=False, indent=2)
