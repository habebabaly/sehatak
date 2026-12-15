"""الاتصال بنموذج الذكاء الاصطناعي.

Gemini بنكلمه بالـ API الأصلي والمفتاح في هيدر x-goog-api-key.
أي مزود تاني بنكلمه بالصيغة المتوافقة مع OpenAI.
"""
import httpx

GEMINI = "https://generativelanguage.googleapis.com/v1beta"


def is_gemini(base: str) -> bool:
    return "generativelanguage.googleapis.com" in base


def ask(key: str, base: str, model: str, messages: list, json_mode: bool = False) -> str:
    if is_gemini(base):
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        body = {
            "contents": [
                {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                for m in messages if m["role"] != "system"
            ]
        }
        # حرارة معتدلة عشان الرد يبقى طبيعي ومش حرفي، ونخلي الإخراج JSON سليم
        body["generationConfig"] = {"temperature": 0.8, "topP": 0.95}
        if json_mode:
            body["generationConfig"]["responseMimeType"] = "application/json"
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        r = httpx.post(f"{GEMINI}/models/{model}:generateContent",
                       headers={"x-goog-api-key": key}, json=body, timeout=30)
        r.raise_for_status()
        parts = r.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))

    r = httpx.post(base.rstrip("/") + "/chat/completions", headers={"Authorization": f"Bearer {key}"},
                   json={"model": model, "messages": messages, "temperature": 0.8}, timeout=30)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def list_models(key: str, base: str) -> list:
    if is_gemini(base):
        r = httpx.get(f"{GEMINI}/models?pageSize=200", headers={"x-goog-api-key": key}, timeout=30)
        r.raise_for_status()
        return [m["name"].removeprefix("models/") for m in r.json()["models"]]
    r = httpx.get(base.rstrip("/") + "/models", headers={"Authorization": f"Bearer {key}"}, timeout=30)
    r.raise_for_status()
    return [m["id"] for m in r.json()["data"]]
