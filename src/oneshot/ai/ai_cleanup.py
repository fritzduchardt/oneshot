import json
import logging
import re

_TICKS_WITH_LANGUAGE_IDENTIFIER = re.compile(r"^```[a-zA-Z]*\n")
_TICKS_WITHOUT_LANGUAGE_IDENTIFIER = re.compile(r"^```")
_TRAILING_TICKS = re.compile(r"\n?```$")

def clean_llm_response(response: str | None) -> str:
    """Clean raw LLM output and return a trimmed, balanced result."""
    if response is None:
        return ""

    text = response.strip()
    if not text:
        return ""

    text, filename = _remove_filename_lines(text)
    # starting backticks
    if _TICKS_WITH_LANGUAGE_IDENTIFIER.match(text):
        text = _TICKS_WITH_LANGUAGE_IDENTIFIER.sub("", text, count=1)
    if _TICKS_WITHOUT_LANGUAGE_IDENTIFIER.match(text):
        text = _TICKS_WITHOUT_LANGUAGE_IDENTIFIER.sub("", text, count=1)
    # trailing backticks
    if _TRAILING_TICKS.search(text):
        text = _TRAILING_TICKS.sub("", text, count=1)
    # normalize brackets
    if text.endswith("] ]") or text.endswith("]]"):
        text = text[:-1].strip()
    if text.startswith("[ [") or text.startswith("[["):
        text = text[:-1].strip()

    text = _try_fix_json(text)
    return f"{filename}{text.strip()}"


def _remove_filename_lines(text: str) -> tuple[str, str]:
    """Remove metadata lines starting with FILENAME:."""
    lines = text.split("\n")
    res = []
    filename = ""
    for line in lines:
        if line.startswith("FILENAME:"):
            filename = f"{line}\n"
            continue
        res.append(line)
    return "\n".join(res).strip(), filename


def _try_fix_json(text: str) -> str:
    """Fix json on text that starts with [ but does not end with it by adding extra ] at end and trying to convert to json."""
    stripped_text = text.strip()
    if stripped_text.startswith("[") and not stripped_text.endswith("]"):
        candidate = f"{stripped_text}]"
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            return text
    return text
