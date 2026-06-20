# ArtStyle AI

WikiArt 데이터셋으로 파인튜닝한 **ConvNeXt** 모델이 회화 **기법(화풍)** 을 예측하고, **OpenAI GPT** 가 그 결과를 한국어로 설명하는 Django 웹 애플리케이션입니다.

---

## 주요 기능

- **27개 WikiArt 화풍 분류** — 인상주의, 큐비즘, 바로크, 우키요에 등
- **ConvNeXt 파인튜닝 파이프라인** — Tiny / Base / XL(384) 모델 지원
- **GPT 기법 설명** — 예측 결과를 바탕으로 미술사적 배경·특징·대표 작가 소개
- **드래그 앤 드롭 UI** — HTML / CSS / JavaScript 기반 단일 페이지

---

## 동작 흐름

```mermaid
flowchart LR
    A[이미지 업로드] --> B[ConvNeXt 분류]
    B --> C[Top-K 화풍 + 신뢰도]
    C --> D[GPT 설명 생성]
    D --> E[웹 결과 표시]
```

1. 사용자가 그림 이미지를 업로드합니다.
2. `StyleClassifier`가 ConvNeXt로 화풍을 예측합니다.
3. 상위 후보와 신뢰도를 반환합니다.
4. GPT API가 예측 기법을 한국어로 설명합니다. (API 키 없으면 기본 안내 문구)

---

## 기술 스택

| 구분 | 기술 |
|------|------|
| 웹 | Django 5, HTML/CSS/JS |
| 딥러닝 | PyTorch, torchvision, timm |
| 분류 모델 | ConvNeXt (Tiny / Base / XL 384) |
| 설명 생성 | OpenAI API (`gpt-4o-mini` 기본) |
| 데이터 | [Kaggle WikiArt (`steubk/wikiart`)](https://www.kaggle.com/datasets/steubk/wikiart) |

---

## 프로젝트 구조

```
dl_project/
├── manage.py
├── requirements.txt
├── .env.example              # 환경 변수 템플릿
├── run_server.bat            # 웹 서버 실행
├── train.bat                 # ConvNeXt-Tiny 학습
├── train_convnext.bat        # ConvNeXt-Base 학습
├── train_convnext_xl.bat     # ConvNeXt-XL (간단 설정)
├── train_best.bat            # ConvNeXt-XL 최고 정확도 학습 (권장)
├── config/                   # Django 설정
├── artstyle/                 # 웹 앱
│   ├── views.py
│   ├── services/
│   │   ├── classifier.py     # ConvNeXt 추론
│   │   └── gpt_explainer.py  # GPT 설명
│   ├── templates/
│   └── static/
├── training/                 # 학습 코드
│   ├── train_best.py         # EMA + Mixup + TTA 고급 학습
│   ├── finetune_convnext_wikiart.py
│   ├── dataset.py
│   ├── models.py
│   ├── utils.py
│   └── config*.yaml
├── scripts/
│   └── verify_data.py        # 학습 전 데이터 검증
├── models/                   # 학습된 체크포인트 (git 제외)
└── data/wikiart/             # 로컬 데이터 (git 제외)
```

> `models/`, `data/`, `.env`, `*.pt` 파일은 `.gitignore`에 포함되어 GitHub에는 코드만 올라갑니다.  
> 웹 실행 전 **학습을 직접 수행**하거나, 학습된 `best_model.pt`를 `models/` 아래에 배치해야 합니다.

---

## 사전 요구 사항

### 소프트웨어

- **Python 3.10+**
- **CUDA 지원 GPU** (학습 및 고속 추론 권장)
- **OpenAI API 키** (GPT 설명 기능, 선택)

### 하드웨어 (권장)

| 작업 | VRAM |
|------|------|
| ConvNeXt-Tiny 학습 (224px) | 8GB+ |
| ConvNeXt-XL 384 학습 | 16GB+ (batch 2, gradient accumulation) |
| ConvNeXt-XL 384 추론 | 8GB+ |

### 디스크

- WikiArt 전체 데이터: **약 30GB+** (압축 해제 후 ~80k 이미지)
- ConvNeXt-XL 체크포인트: **약 1.4GB**

---

## 설치

### 1. 저장소 클론 및 가상환경

```powershell
git clone <your-repo-url> dl_project
cd dl_project

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. PyTorch GPU 버전 (CUDA)

CPU 전용 PyTorch가 설치된 경우 GPU 버전으로 교체하세요.

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

CUDA 사용 여부 확인:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 3. 환경 변수

```powershell
copy .env.example .env
```

`.env` 파일을 편집합니다.

```env
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini

DJANGO_SECRET_KEY=change-me-to-a-random-secret-key
DJANGO_DEBUG=True

MODEL_CHECKPOINT=models/convnext_xl_384_wikiart_style/best_model.pt
LABEL_MAP=models/convnext_xl_384_wikiart_style/label_map.json
```

---

## WikiArt 데이터 준비

1. [Kaggle WikiArt](https://www.kaggle.com/datasets/steubk/wikiart)에서 `archive.zip`을 다운로드합니다.
2. 원하는 경로에 압축을 해제합니다. (예: `D:/dl_project_data/wikiart/`)
3. 아래 구조가 되어야 합니다.

```
wikiart/
├── classes.csv          # 메타데이터 (genre 컬럼 = 화풍 라벨)
├── wclasses.csv
├── Abstract Expressionism/
├── Impressionism/
└── ...                  # 27개 스타일 폴더
```

4. `training/config.yaml` (및 다른 config)의 `data.root_dir`를 실제 경로로 수정합니다.

```yaml
data:
  root_dir: D:/dl_project_data/wikiart
  label_column: genre
  metadata_csv: classes.csv
```

5. 데이터 검증:

```powershell
python scripts/verify_data.py
```

---

## 모델 학습

### 학습 스크립트 비교

| 스크립트 | 모델 | 입력 크기 | 설정 파일 | 용도 |
|----------|------|-----------|-----------|------|
| `train.bat` | ConvNeXt-Tiny | 224 | `config.yaml` | 빠른 실험 |
| `train_convnext.bat` | ConvNeXt-Base | 224 | `config_convnext_base.yaml` | 중간 성능 |
| `train_convnext_xl.bat` | ConvNeXt-XL | 384 | `config_convnext_xl_384.yaml` | XL 기본 학습 |
| **`train_best.bat`** | **ConvNeXt-XL (IN-22K)** | **384** | **`config_best.yaml`** | **최고 정확도 (권장)** |

### ConvNeXt-Tiny (빠른 시작)

```powershell
train.bat
```

출력: `models/convnext_tiny_wikiart_style/best_model.pt`

### ConvNeXt-XL 최고 정확도 (권장)

`train_best.py`는 아래 기법을 사용합니다.

- 2단계 학습 (분류 head → 전체 fine-tune)
- Layer-wise LR decay
- Mixup / CutMix
- EMA (CPU 저장으로 VRAM 절약)
- TTA (수평 뒤집기) 검증
- RandAugment + Random Erasing
- Long-tail 대응 (WeightedSampler + class weights)

```powershell
train_best.bat
```

또는:

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
python training/train_best.py --config training/config_best.yaml
```

출력:

```
models/convnext_xl_384_wikiart_style/
├── best_model.pt
├── label_map.json
├── history.json
└── summary.json
```

학습 후 `.env`의 `MODEL_CHECKPOINT`, `LABEL_MAP` 경로를 위 출력 폴더로 맞춥니다.

### 참고 성능 (Tiny, 검증 완료 예시)

| 모델 | Val Acc | Test Acc |
|------|---------|----------|
| ConvNeXt-Tiny | ~56.0% | ~57.0% |

XL 모델 성능은 학습 epoch·GPU 메모리·조기 종료 여부에 따라 달라집니다. `summary.json` 또는 체크포인트의 `val_acc`를 확인하세요.

---

## 웹 앱 실행

```powershell
run_server.bat
```

브라우저에서 [http://127.0.0.1:8000](http://127.0.0.1:8000) 접속

> 모델 경로를 변경한 경우 Django 서버를 **재시작**해야 새 체크포인트가 로드됩니다.  
> XL 모델(~1.4GB)은 첫 요청 시 로딩에 수 초~十数 초가 걸릴 수 있습니다.

### API

| Method | URL | 설명 |
|--------|-----|------|
| `GET` | `/` | 메인 UI |
| `POST` | `/api/analyze/` | 이미지 업로드 → 분류 + GPT 설명 |
| `GET` | `/api/health/` | 모델 로드 상태 확인 |

**`POST /api/analyze/`**

- Content-Type: `multipart/form-data`
- 필드: `image` (JPG/PNG/WEBP, 최대 10MB)

**응답 예시:**

```json
{
  "model_ready": true,
  "style_en": "Impressionism",
  "style_ko": "인상주의",
  "confidence": 82.5,
  "top_k": [
    {"style": "Impressionism", "style_ko": "인상주의", "confidence": 82.5}
  ],
  "explanation": "...",
  "gpt_used": true
}
```

---

## 분류 클래스 (27)

Abstract Expressionism, Action painting, Analytical Cubism, Art Nouveau Modern, Baroque, Color Field Painting, Contemporary Realism, Cubism, Early Renaissance, Expressionism, Fauvism, High Renaissance, Impressionism, Mannerism Late Renaissance, Minimalism, Naive Art Primitivism, New Realism, Northern Renaissance, Pointillism, Pop Art, Post Impressionism, Realism, Rococo, Romanticism, Symbolism, Synthetic Cubism, Ukiyo e

---

## 환경 변수

| 변수 | 설명 | 기본값 |
|------|------|--------|
| `OPENAI_API_KEY` | OpenAI API 키 | (없으면 GPT fallback) |
| `OPENAI_MODEL` | GPT 모델명 | `gpt-4o-mini` |
| `DJANGO_SECRET_KEY` | Django 시크릿 | 개발용 기본값 |
| `DJANGO_DEBUG` | 디버그 모드 | `True` |
| `MODEL_CHECKPOINT` | `.pt` 체크포인트 경로 | `models/convnext_xl_384_wikiart_style/best_model.pt` |
| `LABEL_MAP` | `label_map.json` 경로 | 동일 폴더 |

---

## 문제 해결

### GPU OOM (ConvNeXt-XL 384)

16GB VRAM에서 OOM이 나면 `training/config_best.yaml`을 조정하세요.

```yaml
training:
  batch_size: 2              # 1로 더 줄일 수 있음
  eval_batch_size: 2
  gradient_accumulation_steps: 16   # batch 1이면 32
  ema:
    on_cpu: true               # EMA를 CPU에 저장
```

`train_best.bat`은 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`를 설정합니다.

### 모델 파일 없음 (503)

웹 UI에 "모델 대기 중"이 표시되면:

1. 학습을 완료했는지 확인
2. `.env`의 `MODEL_CHECKPOINT` 경로가 올바른지 확인
3. 서버 재시작

### GPT 설명이 나오지 않음

`.env`에 유효한 `OPENAI_API_KEY`가 없으면 기본 안내 문구만 표시됩니다. 분류 기능은 API 키 없이도 동작합니다.

### C 드라이브 용량 부족

WikiArt(~30GB)는 **별도 드라이브**에 압축 해제하고 YAML의 `root_dir`만 해당 경로로 지정하세요.

---

## GitHub 업로드 시 참고

다음은 저장소에 포함되지 않습니다 (`.gitignore`).

- `venv/`
- `.env` (API 키 포함 — **절대 커밋하지 마세요**)
- `models/*.pt` (대용량)
- `data/wikiart/` (대용량)
- `media/uploads/`

GitHub에 올릴 때는 `.env.example`만 포함하고, README의 설치·학습 절차를 따라 각자 환경을 구성하도록 안내하면 됩니다.

---

## 라이선스 및 데이터 출처

- **WikiArt** 데이터셋: [Kaggle steubk/wikiart](https://www.kaggle.com/datasets/steubk/wikiart) — 사용 전 Kaggle/원저작자 라이선스를 확인하세요.
- **ConvNeXt**: timm / torchvision 사전학습 가중치 사용
- **OpenAI API**: 별도 이용 약관 및 요금 적용

---

## 개발 메모

- 분류 라벨은 `classes.csv`의 `genre` 컬럼(예: `['Impressionism']`)에서 파싱합니다.
- 클래스당 최소 50샘플 미만인 희귀 화풍은 학습에서 제외됩니다 (`min_samples_per_class`).
- 웹 추론은 GPU가 있으면 자동 사용하며, AMP(`autocast`)를 적용합니다.

---

**ArtStyle AI** — 그림 한 장으로 화풍을 읽고, GPT가 설명해 줍니다.
