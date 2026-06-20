from dotenv import dotenv_values

e = dotenv_values(".env")
k = (e.get("OPENAI_API_KEY") or "").strip()
print("key_len", len(k))
print("model", e.get("OPENAI_MODEL"))
