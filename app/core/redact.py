import re

SECRET_PATTERN = re.compile(r"(bearer\s+[a-z0-9\-.~+/]+=*|sk-[a-z0-9]{20,})", re.IGNORECASE)
# Bounded repeats: with open-ended ones, 30 KB of plain letters took 5 seconds.
EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,255}\.[A-Za-z]{2,24}")

def redact(text: str) -> str:
    """Redacts sensitive information like API keys and emails from a string."""
    text = SECRET_PATTERN.sub("[REDACTED_TOKEN]", text)
    text = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)
    return text
