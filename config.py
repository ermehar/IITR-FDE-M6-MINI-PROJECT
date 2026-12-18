# config.py
# All my settings are here in one place, so if a model name changes
# I only have to edit this one file.

LEARNER_ID = "yashwantmehar-iitr-fde"

# LLM settings (free tier models change a lot, so keep it here)
# I started with Gemini but its free limit is only 20 requests per day,
# which is not enough for 40 eval complaints. So my main router is on Groq.
LLM_PROVIDER = "groq"                      # "groq" or "google_ai_studio"
LLM_MODEL = "openai/gpt-oss-120b"

# fallback if Groq is down / limit reached
FALLBACK_PROVIDER = "google_ai_studio"
FALLBACK_MODEL = "gemini-2.5-flash-lite"

# model used to screen complaint text for injected instructions (A2)
SCREEN_PROVIDER = "groq"
SCREEN_MODEL = "meta-llama/llama-prompt-guard-2-86m"

# Daily limits I noted from the limits screens (Day 1)
DAILY_REQUEST_LIMIT = {
    "gemini-2.5-flash-lite": "RPM 10, TPM 250K, RPD 20 (aistudio.google.com/rate-limit)",
    "openai/gpt-oss-120b": "RPM 10, RPD 100, TPM 8K, TPD 200K (console.groq.com/settings/limits)",
}

# My call budget (Tier A hard cap from the brief is 150)
CALL_BUDGET = 150

# Same seed everywhere so I get same results every time
SEED = 42

# Files
SAMPLE_FILE = "data/halden_sample.csv"
EVAL40_FILE = "data/eval40.csv"
DRIFT_FILE = "data/drift_window.csv"
RESULTS_DIR = "results"

# The 8 desks (exact names)
DESKS = [
    "Credit reporting",
    "Debt collection",
    "Cards",
    "Bank and transfers",
    "Mortgage",
    "Student loan",
    "Vehicle loan",
    "Other lending",
]

# MLflow saves run info in mlflow.db (sqlite) and files (artifacts) in mlruns/ folder
MLFLOW_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT = "halden-complaint-router"
