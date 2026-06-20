"""GPT API로 예술 기법(화풍) 설명 생성."""

from __future__ import annotations

from django.conf import settings
from openai import OpenAI


STYLE_NAME_KO = {
    "Impressionism": "인상주의",
    "Realism": "사실주의",
    "Romanticism": "낭만주의",
    "Expressionism": "표현주의",
    "Post Impressionism": "후기 인상주의",
    "Symbolism": "상징주의",
    "Art Nouveau Modern": "아르누보",
    "Baroque": "바로크",
    "Abstract Expressionism": "추상 표현주의",
    "Northern Renaissance": "북부 르네상스",
    "Naive Art Primitivism": "나이브·원시주의",
    "Cubism": "입체주의(큐비즘)",
    "Rococo": "로코코",
    "Color Field Painting": "색면 회화",
    "Pop Art": "팝 아트",
    "Early Renaissance": "르네상스 초기",
    "High Renaissance": "고전 르네상스",
    "Minimalism": "미니멀리즘",
    "Mannerism Late Renaissance": "매너리즘",
    "Ukiyo e": "우키요에",
    "Fauvism": "야수파",
    "Pointillism": "점묘법",
    "Contemporary Realism": "현대 사실주의",
    "New Realism": "신 사실주의",
    "Synthetic Cubism": "합성 큐비즘",
    "Analytical Cubism": "분석적 큐비즘",
    "Action painting": "액션 페인팅",
}


def get_style_korean(style_en: str) -> str:
    return STYLE_NAME_KO.get(style_en, style_en)


def _has_valid_openai_key() -> bool:
    key = (settings.OPENAI_API_KEY or "").strip()
    if not key:
        return False
    placeholders = {"your_openai_api_key_here", "sk-your-key-here", "changeme"}
    return key.lower() not in placeholders and not key.startswith("your_ope")


def _fallback_explanation(style_en: str, style_ko: str, confidence: float) -> dict:
    return {
        "style_en": style_en,
        "style_ko": style_ko,
        "confidence": confidence,
        "explanation": (
            f"이 작품은 **{style_ko}**({style_en}) 기법일 가능성이 "
            f"{confidence:.1f}%입니다.\n\n"
            "GPT 상세 설명을 받으려면 `.env` 파일에 유효한 `OPENAI_API_KEY`를 설정하세요."
        ),
        "gpt_used": False,
    }


def explain_art_style(style_en: str, confidence: float, top_k: list[dict]) -> dict:
    """
    GPT로 예측된 기법 설명 생성.
    API 키가 없으면 기본 텍스트 반환.
    """
    style_ko = get_style_korean(style_en)
    alt_styles = ", ".join(
        f"{get_style_korean(item['style'])} ({item['confidence']}%)" for item in top_k[1:4]
    )

    if not _has_valid_openai_key():
        return _fallback_explanation(style_en, style_ko, confidence)

    try:
        client = OpenAI(api_key=settings.OPENAI_API_KEY)
        prompt = f"""당신은 미술사 전문가입니다. ConvNeXt 모델이 다음 그림의 예술 기법(화풍)을 예측했습니다.

- 1순위 예측: {style_en} ({style_ko}), 신뢰도 {confidence:.1f}%
- 기타 후보: {alt_styles or '없음'}

다음 형식으로 한국어로 답변하세요:
1. **{style_ko}**란 무엇인지 (2~3문장)
2. 이 기법의 **대표적 특징** (붓터치, 색감, 구도, 재료 등) 3가지 bullet
3. **대표 작가·작품** 2~3개
4. 업로드된 이미지가 이 기법으로 보일 수 있는 **시각적 근거** (2문장, 모델 예측을 전제로)

전문적이지만 일반인도 이해하기 쉽게 작성하세요."""

        response = client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "미술사와 회화 기법을 설명하는 친절한 큐레이터입니다.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.7,
            max_tokens=900,
        )

        explanation = response.choices[0].message.content or ""
        return {
            "style_en": style_en,
            "style_ko": style_ko,
            "confidence": confidence,
            "explanation": explanation.strip(),
            "gpt_used": True,
        }
    except Exception:
        return _fallback_explanation(style_en, style_ko, confidence)
