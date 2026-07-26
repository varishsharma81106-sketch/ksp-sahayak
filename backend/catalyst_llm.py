"""
Thin client for Zoho Catalyst QuickML - LLM Serving, model GLM-4.7-Flash.
Plain chat completion only (no native tool-calling) - the multi-turn
tool-result schema kept rejecting requests with undocumented validation
errors, so app.py drives a manual "decide filters -> query -> answer"
prompt loop instead. Simpler and fully within the confirmed-working schema.
"""
import os
import time
import json
import requests

KSP_ACCOUNTS_URL = os.environ.get("KSP_ACCOUNTS_URL", "https://accounts.zoho.in")
KSP_CLIENT_ID = os.environ.get("KSP_CLIENT_ID", "")
KSP_CLIENT_SECRET = os.environ.get("KSP_CLIENT_SECRET", "")
KSP_REFRESH_TOKEN = os.environ.get("KSP_REFRESH_TOKEN", "")
KSP_ORG_ID = os.environ.get("KSP_ORG_ID", "")
KSP_LLM_ENDPOINT = os.environ.get("KSP_LLM_ENDPOINT", "")

MODEL_NAME = os.environ.get("QUICKML_MODEL_NAME", "qwen2.5-14b-instruct")

_token_cache = {"access_token": None, "expires_at": 0}


class CatalystLLMError(Exception):
    pass


def _get_access_token():
    now = time.time()
    if _token_cache["access_token"] and now < _token_cache["expires_at"] - 60:
        return _token_cache["access_token"]

    if not (KSP_CLIENT_ID and KSP_CLIENT_SECRET and KSP_REFRESH_TOKEN):
        raise CatalystLLMError(
            "Missing KSP_CLIENT_ID / KSP_CLIENT_SECRET / KSP_REFRESH_TOKEN."
        )

    try:
        resp = requests.post(
            f"{KSP_ACCOUNTS_URL}/oauth/v2/token",
            params={
                "refresh_token": KSP_REFRESH_TOKEN,
                "client_id": KSP_CLIENT_ID,
                "client_secret": KSP_CLIENT_SECRET,
                "grant_type": "refresh_token",
            },
            timeout=15,
        )
    except requests.RequestException as e:
        raise CatalystLLMError(f"Could not reach Zoho accounts endpoint: {e}")

    try:
        data = resp.json()
    except ValueError:
        raise CatalystLLMError(
            f"OAuth token refresh returned non-JSON (status {resp.status_code}): {resp.text[:300]}"
        )
    if resp.status_code != 200 or "access_token" not in data:
        raise CatalystLLMError(f"OAuth token refresh failed (status {resp.status_code}): {data}")

    _token_cache["access_token"] = data["access_token"]
    _token_cache["expires_at"] = now + int(data.get("expires_in", 3600))
    return _token_cache["access_token"]


def chat(system_prompt, user_content, temperature=0.2, max_tokens=800):
    """
    Plain single-turn chat call - no tools param, no multi-turn tool-result
    messages. Returns the model's plain text reply (str).
    """
    if not KSP_LLM_ENDPOINT:
        raise CatalystLLMError("KSP_LLM_ENDPOINT is not set.")
    if not KSP_ORG_ID:
        raise CatalystLLMError("KSP_ORG_ID is not set.")

    token = _get_access_token()

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Zoho-oauthtoken {token}",
        "CATALYST-ORG": KSP_ORG_ID,
    }

    try:
        resp = requests.post(KSP_LLM_ENDPOINT, headers=headers, json=payload, timeout=45)
    except requests.RequestException as e:
        raise CatalystLLMError(f"Could not reach Catalyst LLM Serving endpoint: {e}")

    if resp.status_code != 200:
        raise CatalystLLMError(f"LLM Serving call failed ({resp.status_code}): {resp.text[:500]}")

    try:
        data = resp.json()
    except ValueError:
        raise CatalystLLMError(f"LLM Serving returned non-JSON: {resp.text[:300]}")
    if "response" in data:
        return data["response"] or ""
    try:
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        raise CatalystLLMError(f"Unexpected response shape: {json.dumps(data)[:500]}")
