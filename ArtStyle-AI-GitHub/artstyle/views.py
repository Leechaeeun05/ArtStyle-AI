from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST

from artstyle.services.classifier import StyleClassifier
from artstyle.services.gpt_explainer import explain_art_style, get_style_korean


@require_GET
def index(request):
    classifier = StyleClassifier.get()
    return render(
        request,
        "artstyle/index.html",
        {
            "model_ready": classifier.model_loaded,
            "model_message": classifier.load_error,
        },
    )


@csrf_exempt
@require_POST
def analyze(request):
    uploaded = request.FILES.get("image")
    if not uploaded:
        return JsonResponse({"error": "이미지 파일을 업로드해주세요."}, status=400)

    content_type = uploaded.content_type or ""
    if not content_type.startswith("image/"):
        return JsonResponse({"error": "이미지 파일만 업로드할 수 있습니다."}, status=400)

    image_bytes = uploaded.read()
    if len(image_bytes) > 10 * 1024 * 1024:
        return JsonResponse({"error": "파일 크기는 10MB 이하여야 합니다."}, status=400)

    classifier = StyleClassifier.get()
    prediction = classifier.predict(image_bytes)

    if not prediction.model_loaded:
        return JsonResponse(
            {
                "error": prediction.message,
                "model_ready": False,
            },
            status=503,
        )

    explanation = explain_art_style(
        prediction.style,
        prediction.confidence,
        prediction.top_k,
    )

    top_k = [
        {
            **item,
            "style_ko": get_style_korean(item["style"]),
        }
        for item in prediction.top_k
    ]

    return JsonResponse(
        {
            "model_ready": True,
            "style_en": prediction.style,
            "style_ko": get_style_korean(prediction.style),
            "confidence": prediction.confidence,
            "top_k": top_k,
            "explanation": explanation["explanation"],
            "gpt_used": explanation["gpt_used"],
        }
    )


@require_GET
def health(request):
    classifier = StyleClassifier.get()
    return JsonResponse(
        {
            "status": "ok",
            "model_ready": classifier.model_loaded,
            "message": classifier.load_error if not classifier.model_loaded else "ready",
        }
    )
