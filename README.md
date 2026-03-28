# GameAI MCP Server

GameAI_Analytics ML 시스템을 **Claude Desktop / Claude Code**에서 자연어로 분석할 수 있게 하는 **MCP(Model Context Protocol) 서버**입니다.

"이번 달 이탈 위험 높은 유저 분석해줘", "RPG 장르 유저 코호트 분석 보여줘" 같은 자연어 요청을 Claude에서 바로 실행할 수 있습니다.

## 사용 사례

```
사용자: 레벨 50 이상인 RPG 유저 중 이탈 위험이 높은 유저를 찾아줘
Claude: [tool_query_players + tool_predict_churn 호출]
        RPG 장르, 레벨 50+ 유저 23명 중 이탈 위험 high/critical 등급은 7명입니다.
        주요 위험 요인: 낮은 주간 세션 수, 구매 빈도 감소...

사용자: 난이도별 이탈율 비교 분석해줘
Claude: [tool_analyze_cohort 호출]
        Easy: 32.1%, Medium: 33.8%, Hard: 34.2%
        Hard 난이도에서 이탈율이 가장 높으며...

사용자: 이 유저의 세그먼트를 분류해줘 - 25세 남성, RPG, 120시간 플레이
Claude: [tool_classify_segment 호출]
        세그먼트: hardcore
        전략: VIP 보상 프로그램, 경쟁 콘텐츠 제공...
```

## 아키텍처

```
┌─────────────────────┐     MCP (stdio)     ┌──────────────────────┐
│                     │◄───────────────────►│                      │
│   Claude Desktop    │                     │  GameAI MCP Server   │
│   / Claude Code     │                     │                      │
│                     │                     │  ┌─── Tools ───────┐ │
│  "이탈 위험 유저    │  tool_predict_churn  │  │ query_players   │ │
│   분석해줘"        │────────────────────►│  │ predict_churn   │ │
│                     │                     │  │ batch_predict   │ │
│  자연어 요청 ──►    │  tool_analyze_cohort │  │ classify_segment│ │
│  구조화된 결과 ◄──  │────────────────────►│  │ analyze_cohort  │ │
│                     │                     │  │ detect_drift    │ │
│                     │  resource://schema   │  └─────────────────┘ │
│                     │────────────────────►│  ┌── Resources ──────────────┐ │
│                     │                     │  │ gameai://schema             │ │
└─────────────────────┘                     │  │ gameai://model-info         │ │
                                            │  │ gameai://dashboard-summary  │ │
                                            │  └────────────────────────────┘ │
                                            │         │            │
                                            │         ▼            │
                                            │  ┌── GameAI_Analytics│
                                            │  │ XGBoost model    │ │
                                            │  │ K-Means segmenter│ │
                                            │  │ 40K rows CSV     │ │
                                            │  │ SHAP explainer   │ │
                                            │  └──────────────────┘│
                                            └──────────────────────┘
```

## 설치

### 1. 의존성 설치

```bash
cd gameai-mcp-server
pip install -e .
```

또는:

```bash
pip install -r requirements.txt
```

### 2. GameAI_Analytics 준비

이 서버는 GameAI_Analytics 프로젝트의 학습된 모델과 데이터를 참조합니다.

```bash
# GameAI_Analytics에서 모델 학습 (아직 안 했다면)
cd D:/workspace/GameAI_Analytics
python scripts/train.py      # XGBoost 모델 학습 -> models/best_model.joblib
python scripts/segment.py    # K-Means 세그먼트 -> models/segmenter.joblib
```

기본 경로: `D:/workspace/GameAI_Analytics`

환경 변수로 오버라이드 가능:

```bash
export GAMEAI_ROOT=/your/path/to/GameAI_Analytics
```

### 3. 서버 실행 (단독 테스트)

```bash
python -m src.server
```

## Claude Desktop 설정

`claude_desktop_config.json`에 다음을 추가합니다:

**Windows:**
```json
{
  "mcpServers": {
    "gameai": {
      "command": "python",
      "args": ["-m", "src.server"],
      "cwd": "D:/workspace/gameai-mcp-server",
      "env": {
        "GAMEAI_ROOT": "D:/workspace/GameAI_Analytics"
      }
    }
  }
}
```

**macOS/Linux:**
```json
{
  "mcpServers": {
    "gameai": {
      "command": "python",
      "args": ["-m", "src.server"],
      "cwd": "/path/to/gameai-mcp-server",
      "env": {
        "GAMEAI_ROOT": "/path/to/GameAI_Analytics"
      }
    }
  }
}
```

## MCP Tools

### 1. `tool_query_players`
조건으로 유저를 검색합니다.

| 파라미터 | 타입 | 설명 |
|---------|------|------|
| genre | str | 게임 장르 (Action/RPG/Strategy/Sports/Simulation) |
| difficulty | str | 난이도 (Easy/Medium/Hard) |
| min_level, max_level | int | 레벨 범위 |
| min_playtime, max_playtime | float | 플레이 시간 범위 |
| min_age, max_age | int | 나이 범위 |
| gender | str | 성별 (Male/Female) |
| location | str | 지역 |
| is_churned | bool | 이탈 여부 |
| sort_by | str | 정렬 기준 컬럼 |
| limit | int | 최대 반환 수 (기본 20) |

### 2. `tool_predict_churn`
단일 유저의 이탈 확률을 예측합니다. XGBoost(AUC 0.9409) 모델과 SHAP 기반 설명을 제공합니다.

- 위험 등급: low(0-30%) / medium(30-60%) / high(60-80%) / critical(80%+)
- SHAP Top 5 위험 요인
- 등급별 추천 리텐션 액션

### 3. `tool_batch_predict`
여러 유저를 배치로 예측하고 통계 요약을 제공합니다.

- 평균/중앙값/표준편차 이탈 확률
- 위험 등급 분포
- 개별 예측 + SHAP 설명

### 4. `tool_classify_segment`
K-Means 모델로 유저를 4가지 세그먼트로 분류합니다.

| 세그먼트 | 설명 | 리텐션 전략 |
|---------|------|------------|
| hardcore | 높은 플레이타임/레벨/구매 | VIP 보상, 경쟁 콘텐츠 |
| casual | 낮은 세션, 간헐적 접속 | 일일 미션, 로그인 보상 |
| at_risk | 활동 감소 추세 | 복귀 보상, 맞춤 알림 |
| new_user | 낮은 레벨, 짧은 플레이 | 튜토리얼, 멘토 매칭 |

### 5. `tool_analyze_cohort`
장르별, 난이도별, 연령대별 코호트 분석을 수행합니다.

- 그룹별 이탈율, 평균 활동 통계
- 이탈율 순위 랭킹
- 필터 조합 지원

### 6. `tool_detect_drift`
KS 검정 + PSI로 데이터 드리프트를 탐지합니다.

- 피처별 KS statistic, p-value
- PSI 값 및 해석
- 전체 드리프트 상태 판정

## MCP Resources

| URI | 설명 |
|-----|------|
| `gameai://schema` | 데이터 스키마 + 피처 설명 (원본 11개 + 파생 8개) |
| `gameai://model-info` | 모델 타입, AUC 성능, 피처 중요도 |
| `gameai://dashboard-summary` | 전체 요약 통계 (이탈율, 분포, 피처 통계) |

## 기술 스택

- **Python 3.11+**
- **mcp** (Model Context Protocol SDK) - MCP 서버 프레임워크
- **pandas, numpy** - 데이터 처리
- **joblib** - 모델 직렬화/로딩
- **scikit-learn** - 전처리, K-Means 세그먼트
- **xgboost** - 이탈 예측 모델
- **shap** - 모델 해석
- **scipy** - KS 검정 드리프트 탐지

## 테스트

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

## 프로젝트 구조

```
gameai-mcp-server/
├── README.md
├── pyproject.toml
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── server.py              # MCP 서버 메인
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── query.py           # query_players
│   │   ├── predict.py         # predict_churn, batch_predict
│   │   ├── segment.py         # classify_segment
│   │   ├── cohort.py          # analyze_cohort
│   │   └── drift.py           # detect_drift
│   ├── resources/
│   │   ├── __init__.py
│   │   └── info.py            # schema, model-info, dashboard-summary
│   ├── models/
│   │   ├── __init__.py
│   │   └── loader.py          # 모델 & 데이터 로딩
│   └── utils/
│       ├── __init__.py
│       └── features.py        # 피처 엔지니어링
├── config/
│   ├── __init__.py
│   └── settings.py            # 경로/설정
└── tests/
    ├── __init__.py
    ├── test_tools.py
    └── test_resources.py
```
