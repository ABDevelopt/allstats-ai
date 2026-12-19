"""Shared SFT schema and prompt identities. No torch dependency."""
import hashlib
import re

SYSTEM = (
    "Anda adalah Allstats AI, asisten statistik resmi Indonesia yang membantu analisis data BPS, "
    "penalaran kuantitatif, pemrograman, dan instruksi umum secara akurat serta jujur."
)
CONTROL = re.compile(r"<\|(?:system|user|assistant|end)\|>", re.I)


def valid_dialog(messages):
    if not isinstance(messages, list) or len(messages) < 2:
        return False
    expected = "user"
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            return False
        role, text = msg.get("role"), msg.get("content")
        if not isinstance(text, str) or not text.strip() or CONTROL.search(text):
            return False
        if i == 0 and role == "system":
            continue
        if role != expected:
            return False
        expected = "assistant" if role == "user" else "user"
    return expected == "user" and messages[-1]["role"] == "assistant"


def turn_keys(messages):
    """Hash each supervised prompt, ignoring system variants and retaining history."""
    history = hashlib.sha256()
    for msg in messages:
        if msg["role"] == "system":
            continue
        text = " ".join(msg["content"].split()).encode()
        if msg["role"] == "assistant":
            yield history.digest()
        history.update(len(text).to_bytes(8, "big"))
        history.update(text)
