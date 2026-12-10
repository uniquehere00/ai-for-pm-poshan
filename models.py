"""Multi-model food-identification client (Gemini fallback chain + optional Groq fallback)."""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
from typing import Any

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from PIL import Image

from prompts import RESPONSE_SCHEMA, build_prompt
from utils import to_pixels

logger = logging.getLogger(__name__)

# Ordered Gemini vision models tried when earlier models hit transient 503/504/429/timeout.
GEMINI_MODELS: tuple[tuple[str, str], ...] = (
    ("gemini-3.5-flash-lite", "MINIMAL"),
    ("gemini-3.6-flash", "MINIMAL"),
    ("gemini-3.5-flash", "MINIMAL"),
    ("gemini-3.8-flash", "LOW"),
)
MODEL_NAME = GEMINI_MODELS[0][0]

DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

MAX_DETECTIONS = 25
REQUEST_TIMEOUT_MS = 20_000
GROQ_TIMEOUT_SECONDS = 30


class DetectionError(Exception):
    """Plain-language error raised when food detection cannot complete."""


def _extract_response_text(response: Any) -> str:
    """Safely extract text from a Gemini response or raise DetectionError if blocked/empty."""
    candidates = getattr(response, "candidates", None)
    if candidates:
        finish_reason = getattr(candidates[0], "finish_reason", None)
        finish_name = getattr(finish_reason, "name", str(finish_reason or ""))
        if "SAFETY" in finish_name.upper() or "BLOCK" in finish_name.upper():
            raise DetectionError(
                "The image could not be analyzed because the response was blocked by safety filters."
            )

    text = getattr(response, "text", None)
    if not text or not str(text).strip():
        raise DetectionError(
            "The AI service returned an empty response. Please try again with a clearer photo."
        )
    return str(text).strip()


def _strip_json_wrappers(raw_text: str) -> str:
    """Remove optional <think> blocks or markdown ```json fences around JSON output."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned


def _parse_and_validate(raw_text: str, width: int, height: int) -> list[dict[str, Any]]:
    """Parse JSON detections (list or {'items': [...]}) and validate labels & boxes."""
    cleaned_text = _strip_json_wrappers(raw_text)
    try:
        payload = json.loads(cleaned_text)
    except json.JSONDecodeError as exc:
        logger.error("Invalid JSON returned by model: %s", exc)
        raise DetectionError(
            "Received an unreadable response from the AI service. Please try again."
        ) from exc

    if isinstance(payload, dict) and isinstance(payload.get("items"), list):
        payload = payload["items"]

    if not isinstance(payload, list):
        logger.error("Expected JSON list from model, got %s", type(payload).__name__)
        raise DetectionError(
            "Received an unexpected response format from the AI service. Please try again."
        )

    validated: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue

        raw_label = str(item.get("label", "")).strip()
        if not raw_label:
            continue
        # Preserve specific food names for dishes outside the 19-item menu
        # rather than collapsing them to "Other Food Item".
        label = raw_label

        box_2d = item.get("box_2d")
        if to_pixels(box_2d, width, height) is None:
            continue

        ymin, xmin, ymax, xmax = (
            max(0, min(1000, round(float(v)))) for v in box_2d
        )
        validated.append(
            {
                "label": label,
                "box_2d": [min(ymin, ymax), min(xmin, xmax), max(ymin, ymax), max(xmin, xmax)],
            }
        )

        if len(validated) >= MAX_DETECTIONS:
            break

    return validated


def _classify_api_error(exc: Exception, provider: str = "Gemini") -> DetectionError:
    """Map SDK/network exceptions to clear user-facing messages without leaking secrets."""
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    combined = f"{type(exc).__name__} {exc}".lower()

    if status_code == 429 or "quota" in combined or "rate limit" in combined or "resource_exhausted" in combined:
        return DetectionError(
            f"{provider} API rate limit or quota reached (429). Please wait a moment and try again."
        )
    if status_code in (401, 403) or "api key" in combined or "permission" in combined or "unauthenticated" in combined:
        return DetectionError(
            f"Invalid or unauthorized {provider.upper()}_API_KEY. Please verify your key in .env."
        )
    if status_code in (400, 404) or "model_not_found" in combined or "does not exist" in combined:
        return DetectionError(
            f"{provider} rejected the model or request ({status_code or '400/404'}). Please check the configured model name."
        )
    if status_code in (500, 502, 503, 504) or "unavailable" in combined or "high demand" in combined or "overloaded" in combined:
        return DetectionError(
            f"{provider} is currently experiencing high demand (503). Please wait a few seconds and click Analyze again."
        )
    if "timeout" in combined or "timed out" in combined or "deadline" in combined:
        return DetectionError(
            f"The request timed out waiting for {provider}. Please try again in a moment."
        )
    return DetectionError(
        f"Could not reach the {provider} service. Please check your network connection and try again."
    )


def _is_auth_error(exc: Exception) -> bool:
    """Return True if an exception indicates a bad/unauthorized API key."""
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    combined = f"{type(exc).__name__} {exc}".lower()
    return status_code in (401, 403) or "api key" in combined or "unauthenticated" in combined


def _encode_jpeg_bytes(image: Image.Image) -> bytes:
    """Encode a PIL image as compact JPEG bytes."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=85, optimize=True)
    return buf.getvalue()


def _detect_with_gemini(
    jpeg_bytes: bytes,
    width: int,
    height: int,
    client: Any,
) -> list[dict[str, Any]]:
    """Try the ordered Gemini model chain until one succeeds or all fail."""
    image_part = types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg")
    prompt_text = build_prompt()
    last_error: DetectionError | None = None

    for model_name, thinking_level in GEMINI_MODELS:
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=RESPONSE_SCHEMA,
            thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
        )
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=[image_part, prompt_text],
                config=config,
            )
            raw_text = _extract_response_text(response)
            results = _parse_and_validate(raw_text, width, height)
            print(f"[models] Food detection succeeded with Gemini model: {model_name}")
            logger.info("Food detection succeeded with Gemini model %s", model_name)
            return results
        except DetectionError as exc:
            logger.warning("Gemini model %s returned invalid output: %s", model_name, exc)
            last_error = exc
        except genai_errors.APIError as exc:
            logger.warning("Gemini model %s API error (%s)", model_name, getattr(exc, "code", "unknown"))
            last_error = _classify_api_error(exc, provider="Gemini")
            if _is_auth_error(exc):
                break
        except Exception as exc:  # noqa: BLE001 - handle network/timeout cleanly
            logger.warning("Gemini model %s failed: %s", model_name, type(exc).__name__)
            last_error = _classify_api_error(exc, provider="Gemini")

    assert last_error is not None
    raise last_error


def _get_secret(name: str, default: str = "") -> str:
    """Read a secret from environment variables (.env) or Streamlit st.secrets."""
    env_val = os.getenv(name, "").strip()
    if env_val:
        return env_val

    try:
        import streamlit as st

        secret_val = st.secrets.get(name, "")
        if secret_val:
            return str(secret_val).strip()
    except Exception:  # noqa: BLE001 - st.secrets may be unconfigured in local/test runs
        pass

    return default


def _detect_with_groq(
    jpeg_bytes: bytes,
    width: int,
    height: int,
    api_key: str,
) -> list[dict[str, Any]]:
    """Fallback food detection using Groq's OpenAI-compatible vision endpoint."""
    groq_model = _get_secret("GROQ_MODEL", DEFAULT_GROQ_MODEL) or DEFAULT_GROQ_MODEL
    b64_image = base64.b64encode(jpeg_bytes).decode("ascii")
    prompt_text = (
        f"{build_prompt()}\n"
        'Return ONLY a JSON object with a single key "items": '
        '{"items": [{"label": "<exact allowed label>", "box_2d": [ymin, xmin, ymax, xmax], "visual_note": "<short cue>"}]}. '
        'If there is no edible food, return {"items": []}.'
    )

    try:
        resp = requests.post(
            GROQ_CHAT_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": groq_model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt_text},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"},
                            },
                        ],
                    }
                ],
            },
            timeout=GROQ_TIMEOUT_SECONDS,
        )
    except requests.Timeout as exc:
        logger.warning("Groq request timed out")
        raise DetectionError(
            "The request timed out waiting for Groq. Please try again in a moment."
        ) from exc
    except requests.RequestException as exc:
        logger.warning("Groq request error: %s", type(exc).__name__)
        raise DetectionError(
            "Could not reach the Groq service. Please check your network connection and try again."
        ) from exc

    if resp.status_code != 200:
        logger.warning("Groq API error (%s): %s", resp.status_code, resp.text[:250])
        fake_exc = type("GroqHTTPError", (Exception,), {"status_code": resp.status_code})(resp.text[:200])
        raise _classify_api_error(fake_exc, provider="Groq")

    try:
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise DetectionError(
            "Received an unexpected response format from Groq. Please try again."
        ) from exc

    results = _parse_and_validate(str(content), width, height)
    print(f"[models] Food detection succeeded with Groq model: {groq_model}")
    logger.info("Food detection succeeded with Groq fallback model %s", groq_model)
    return results


def detect_food(
    image: Image.Image,
    client: Any | None = None,
) -> list[dict[str, Any]]:
    """Run food identification using Gemini models first, then Groq if configured.

    Args:
        image: RGB Pillow Image already oriented and sized by utils.load_image.
        client: Optional pre-built google.genai.Client (used for offline tests).

    Returns:
        A validated list of {"label": str, "box_2d": [ymin, xmin, ymax, xmax]} dicts.
        Returns [] when no food is detected.

    Raises:
        DetectionError: When neither Gemini nor Groq can complete detection.
    """
    jpeg_bytes = _encode_jpeg_bytes(image)
    width, height = image.size

    if client is not None:
        return _detect_with_gemini(jpeg_bytes, width, height, client)

    load_dotenv()
    gemini_key = _get_secret("GEMINI_API_KEY")
    groq_key = _get_secret("GROQ_API_KEY")

    if not gemini_key and not groq_key:
        raise DetectionError(
            "GEMINI_API_KEY is missing. Add it to .env (local) or Streamlit Secrets (cloud deployment)."
        )

    gemini_error: DetectionError | None = None
    if gemini_key:
        gemini_client = genai.Client(
            api_key=gemini_key,
            http_options=types.HttpOptions(
                timeout=REQUEST_TIMEOUT_MS,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        try:
            return _detect_with_gemini(jpeg_bytes, width, height, gemini_client)
        except DetectionError as exc:
            gemini_error = exc
            if not groq_key:
                raise

    if groq_key:
        try:
            return _detect_with_groq(jpeg_bytes, width, height, groq_key)
        except DetectionError as groq_exc:
            if gemini_error is not None:
                raise DetectionError(f"{gemini_error} (Groq fallback also failed: {groq_exc})") from groq_exc
            raise

    assert gemini_error is not None
    raise gemini_error
