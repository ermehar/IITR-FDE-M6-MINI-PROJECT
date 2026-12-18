# llm_helper.py
# Small helper to call the LLM (Groq or Gemini). Every call (also retries)
# is written to results/llm_call_log.csv so I can count my budget.

import os
import time
import csv
from datetime import datetime

import requests
from dotenv import load_dotenv

import config

load_dotenv()  # reads the api keys from .env file
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
GROQ_KEY = os.getenv("GROQ_API_KEY")

LOG_FILE = os.path.join(config.RESULTS_DIR, "llm_call_log.csv")


def count_calls_so_far():
    # count how many lines are in my call log
    if not os.path.exists(LOG_FILE):
        return 0
    with open(LOG_FILE) as f:
        return sum(1 for line in f) - 1  # minus header


def log_call(task, model, status):
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    new_file = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["time", "task", "model", "status"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"), task, model, status])


def _send_groq(prompt, model, json_mode):
    url = "https://api.groq.com/openai/v1/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
    }
    if "gpt-oss" in model:
        body["reasoning_effort"] = "low"   # keep it short and cheap
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    resp = requests.post(url, headers={"Authorization": f"Bearer {GROQ_KEY}"}, json=body, timeout=60)
    text = None
    if resp.status_code == 200:
        text = resp.json()["choices"][0]["message"]["content"] or ""
    return resp, text


def _send_gemini(prompt, model, json_mode):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0},
    }
    if json_mode:
        body["generationConfig"]["responseMimeType"] = "application/json"
    resp = requests.post(url, params={"key": GEMINI_KEY}, json=body, timeout=60)
    text = None
    if resp.status_code == 200:
        try:
            text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError):
            text = ""  # empty / blocked answer
    return resp, text


def llm_call(prompt, task="unknown", provider=None, model=None, max_retries=2, json_mode=False):
    """Send one prompt and return the text answer (or None if all tries failed).
    If it fails, it waits and tries again (max 2 retries). Every try is counted."""
    provider = provider or config.LLM_PROVIDER
    model = model or config.LLM_MODEL

    for attempt in range(max_retries + 1):
        if count_calls_so_far() >= config.CALL_BUDGET:
            raise Exception("STOP! Call budget reached. Do not call any more.")
        try:
            if provider == "groq":
                resp, text = _send_groq(prompt, model, json_mode)
            else:
                resp, text = _send_gemini(prompt, model, json_mode)
        except Exception as e:
            log_call(task, model, "network_error")
            print("network error:", e)
            time.sleep(5)
            continue

        if resp.status_code == 200:
            log_call(task, model, "ok")
            return text.strip()

        log_call(task, model, f"error_{resp.status_code}")
        print(f"Error {resp.status_code}: {resp.text[:200]}")
        time.sleep(30 if resp.status_code == 429 else 5)  # 429 = rate limit, wait longer

    return None
