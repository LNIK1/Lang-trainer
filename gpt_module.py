#!/usr/bin/env python3
"""
gpt_module.py (updated)

Изменения:
- При предзагрузке и инициализации pipeline принудительно отключаем CUDA для процесса:
  удаляем CUDA_VISIBLE_DEVICES и ставим TRANSFORMERS_NO_CUDA=1.
- Инициализация pipeline происходит с device=-1 (CPU) и кешируется.
- preload_local_model выполняет безопасную инициализируемую попытку и возвращает (ok, error).
- ask_gpt использует кеш pipeline, аккуратно обрабатывает ошибки и возвращает диагностические сообщения,
  не выбрасывая необработанные исключения наружу.
"""
import json
import os
from typing import Optional, Tuple

# Local config import (optional)
try:
    from config import HUGGINGFACE_API_TOKEN as CONFIG_HF_TOKEN
    from config import HUGGINGFACE_MODEL as CONFIG_HF_MODEL
    from config import USE_HF as CONFIG_USE_HF
except Exception:
    CONFIG_HF_TOKEN = None
    CONFIG_HF_MODEL = None
    CONFIG_USE_HF = False

DEFAULT_HF_MODEL = CONFIG_HF_MODEL or "Qwen/Qwen2.5-0.5B-Instruct"
USE_HF_BY_CONFIG = bool(CONFIG_USE_HF)

LOCAL_FALLBACK_MODELS = ["distilgpt2", "sshleifer/tiny-gpt2"]
HF_FALLBACK_PUBLIC = "openai-community/gpt2"

# global state
LOCAL_HAS_TRANSFORMERS = False
LOCAL_IMPORT_ERROR = None

_PIPELINE = None
_PIPELINE_MODEL = None

# Try light import to detect obvious missing deps early
try:
    import torch  # type: ignore
    from transformers import pipeline as _dummy_pipeline  # type: ignore
    LOCAL_HAS_TRANSFORMERS = True
except Exception as e:
    LOCAL_HAS_TRANSFORMERS = False
    LOCAL_IMPORT_ERROR = e

def _get_hf_token():
    return CONFIG_HF_TOKEN or os.getenv("HUGGINGFACE_API_TOKEN")

def _hf_request(prompt: str, hf_token: str, model: str, max_tokens: int = 256, timeout: int = 30):
    import requests
    url = f"https://api-inference.huggingface.co/models/{model}"
    headers = {"Authorization": f"Bearer {hf_token}", "Content-Type": "application/json"}
    payload = {"inputs": prompt, "parameters": {"max_new_tokens": max_tokens, "return_full_text": False}}
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    if resp.status_code == 200:
        try:
            return resp.json()
        except Exception:
            return resp.text
    else:
        try:
            body = resp.json()
        except Exception:
            body = resp.text
        raise RuntimeError(f"Hugging Face API error {resp.status_code}: {body}")

def _parse_hf_response(resp):
    if isinstance(resp, dict) and "error" in resp:
        return f"Error from HF API: {resp.get('error')}"
    if isinstance(resp, list):
        first = resp[0] if resp else {}
        if isinstance(first, dict):
            for key in ("generated_text", "text", "content", "summary_text"):
                if key in first:
                    return first.get(key, "")
            return json.dumps(first, ensure_ascii=False)
        return "\n".join(str(x) for x in resp)
    if isinstance(resp, dict):
        for key in ("generated_text", "text", "content", "summary_text"):
            if key in resp:
                return resp.get(key, "")
        if "choices" in resp and isinstance(resp["choices"], list) and resp["choices"]:
            c = resp["choices"][0]
            if isinstance(c, dict) and "text" in c:
                return c["text"]
        return json.dumps(resp, ensure_ascii=False)
    return str(resp)

def _force_disable_cuda_env():
    """
    Убираем переменные окружения, которые могут привести к инициализации CUDA/different DLLs.
    Ставим TRANSFORMERS_NO_CUDA=1 чтобы transformers не пытался использовать CUDA.
    """
    try:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    except Exception:
        pass
    # Also force transformers to not try CUDA
    os.environ["TRANSFORMERS_NO_CUDA"] = "1"

def _init_local_pipeline(model_id: str):
    """
    Инициализация/кеширование pipeline для локальной генерации.
    Может выбросить RuntimeError с информативным сообщением.
    """
    global _PIPELINE, _PIPELINE_MODEL, LOCAL_HAS_TRANSFORMERS, LOCAL_IMPORT_ERROR

    if not LOCAL_HAS_TRANSFORMERS:
        raise RuntimeError(f"Local generation dependencies missing: {LOCAL_IMPORT_ERROR!r}")

    if _PIPELINE and _PIPELINE_MODEL == model_id:
        return _PIPELINE

    # Ensure CUDA is disabled for this process before importing heavy modules
    _force_disable_cuda_env()

    try:
        # local import; if this fails we'll capture and store error
        from transformers import pipeline as _pipeline
        import torch
    except Exception as e:
        LOCAL_HAS_TRANSFORMERS = False
        LOCAL_IMPORT_ERROR = e
        raise RuntimeError(f"Local generation dependencies missing at import: {e!r}")

    # force CPU device
    try:
        device = -1
    except Exception:
        device = -1

    try:
        p = _pipeline("text-generation", model=model_id, device=device)
        _PIPELINE = p
        _PIPELINE_MODEL = model_id
        return _PIPELINE
    except OSError as e:
        # native DLL init errors (WinError 1114) will appear here
        LOCAL_HAS_TRANSFORMERS = False
        LOCAL_IMPORT_ERROR = e
        raise RuntimeError(
            "Local model load failed (OS error). Possible causes: wrong torch build (CUDA vs CPU), "
            "missing VC++ redistributable, GPU power-management interfering. Error: "
            f"{e!r}"
        ) from e
    except Exception as e:
        LOCAL_HAS_TRANSFORMERS = False
        LOCAL_IMPORT_ERROR = e
        raise RuntimeError(f"Local model load failed: {e!r}") from e

def preload_local_model(model_id: Optional[str] = None) -> Tuple[bool, Optional[Exception]]:
    """
    Попытаться заранее загрузить локальную модель (pipeline) в основном потоке.
    Возвращает (True, None) при успехе или (False, Exception) при ошибке.
    Не выбрасывает исключения наружу.
    """
    global LOCAL_HAS_TRANSFORMERS, LOCAL_IMPORT_ERROR, _PIPELINE, _PIPELINE_MODEL

    model_id = model_id or (LOCAL_FALLBACK_MODELS[0] if LOCAL_FALLBACK_MODELS else None)
    if not model_id:
        return False, RuntimeError("No local fallback models configured.")

    # force disable CUDA env for preload
    _force_disable_cuda_env()

    if not LOCAL_HAS_TRANSFORMERS:
        # try to re-import dependencies now (maybe they were missing at module import time)
        try:
            import torch  # type: ignore
            from transformers import pipeline as _dummy  # type: ignore
            LOCAL_HAS_TRANSFORMERS = True
        except Exception as e:
            LOCAL_HAS_TRANSFORMERS = False
            LOCAL_IMPORT_ERROR = e
            return False, e

    try:
        _init_local_pipeline(model_id)
        return True, None
    except Exception as e:
        return False, e

def _try_local_generation(prompt: str, max_new_tokens: int = 150):
    """
    Пытаемся сгенерировать локально, перебирая LOCAL_FALLBACK_MODELS.
    Возвращаем (text, None) при успехе или (None, error_text) при неудаче.
    """
    if not LOCAL_HAS_TRANSFORMERS:
        return None, f"Local generation dependencies missing: {LOCAL_IMPORT_ERROR!r}"
    last_err = None
    for model_id in LOCAL_FALLBACK_MODELS:
        try:
            p = _init_local_pipeline(model_id)
            out = p(prompt, max_new_tokens=max_new_tokens, do_sample=False)
            if isinstance(out, list) and out:
                first = out[0]
                if isinstance(first, dict) and ("generated_text" in first or "text" in first):
                    return first.get("generated_text") or first.get("text") or str(first), None
                return str(first), None
            return str(out), None
        except Exception as e:
            last_err = e
            continue
    return None, f"Local generation failed for all fallback models. Last error: {last_err!r}"

def ask_gpt(prompt: str,
            use_hf: Optional[bool] = None,
            hf_token: Optional[str] = None,
            model: Optional[str] = None,
            level: str = "B1",
            style: str = "dialogue",
            target_language: str = "English") -> str:
    """
    Основная точка входа: сначала HF (если включён), иначе локальная генерация.
    Всегда возвращает строку — либо ответ модели, либо диагностическое сообщение.
    """
    system_prompt = (f"You are a language teacher for {target_language}. The student level is {level}. "
                     f"Teaching style: {style}. Create exercises or give corrective feedback appropriate to the level.\n\nUser prompt:\n{prompt}")

    if use_hf is None:
        use_hf = bool(USE_HF_BY_CONFIG)

    token = hf_token or _get_hf_token()
    model_to_use = model or DEFAULT_HF_MODEL

    # If HF requested and token exists -> try HF
    if use_hf and token:
        try:
            resp = _hf_request(system_prompt, hf_token=token, model=model_to_use, max_tokens=512)
            return _parse_hf_response(resp)
        except Exception as e:
            try:
                resp2 = _hf_request(system_prompt, hf_token=token, model=HF_FALLBACK_PUBLIC, max_tokens=200)
                parsed = _parse_hf_response(resp2)
                return ("Warning: requested HF model unavailable or returned error. "
                        "Fallback to public HF model succeeded:\n\n" + parsed)
            except Exception:
                local_out, local_err = _try_local_generation(prompt=system_prompt, max_new_tokens=200)
                if local_out:
                    return "(Local fallback) " + local_out
                return f"Error: HF request failed and local fallback failed: {e} / {local_err}"

    # Otherwise: use local generation directly
    local_out, local_err = _try_local_generation(prompt=system_prompt, max_new_tokens=200)
    if local_out:
        return local_out

    diag = f"Local generation failed: {local_err}. To fix: reinstall CPU-only torch, install Visual C++ Redistributable (x64), ensure you run the app with the project's venv python (use run_app.bat), and set NVIDIA Power Management to 'Prefer maximum performance'."
    if not LOCAL_HAS_TRANSFORMERS:
        diag += f"\nLocal import error detail: {LOCAL_IMPORT_ERROR!r}"
    return diag