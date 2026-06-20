import secrets
from pathlib import Path

from dotenv import dotenv_values

local = dotenv_values(".env")
lines = [
    f"OPENAI_API_KEY={local.get('OPENAI_API_KEY', '')}",
    f"OPENAI_MODEL={local.get('OPENAI_MODEL', 'gpt-4o-mini')}",
    f"DJANGO_SECRET_KEY={secrets.token_urlsafe(48)}",
    "DJANGO_DEBUG=False",
    "ALLOWED_HOSTS=3.34.5.133,localhost,127.0.0.1",
    "MODEL_CHECKPOINT=models/convnext_tiny_wikiart_style/best_model.pt",
    "LABEL_MAP=models/convnext_tiny_wikiart_style/label_map.json",
]
Path("deploy/.env.production").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("ok")
