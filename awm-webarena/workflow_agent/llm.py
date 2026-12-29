"""Calls to the language model server."""
import os
from functools import cache

import openai

PAGE_CHARS = 40_000  # longest page text sent to the model (about 13k tokens)
THINK = False  # Qwen's native thinking mode, set by run.py --think


@cache
def client():
    return openai.OpenAI(
        base_url=os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1"),
        api_key=os.environ.get("LLM_API_KEY", "none"),
        timeout=600,
    )


@cache
def model_name():
    """The model the server is running (or LLM_MODEL)."""
    return os.environ.get("LLM_MODEL") or client().models.list().data[0].id


def chat(messages, max_tokens=1024):
    reply = client().chat.completions.create(
        model=model_name(),
        messages=messages,
        temperature=0,
        max_tokens=max_tokens + (8192 if THINK else 0),
        extra_body={"chat_template_kwargs": {"enable_thinking": THINK}},
    )
    return (reply.choices[0].message.content or "").split("</think>")[-1].strip()


def chat_with_page(build_messages, page, max_tokens=1024):
    """Call the model, shortening the page until the prompt fits its context."""
    limit = PAGE_CHARS
    while True:
        messages = build_messages(shorten(page, limit))
        try:
            return messages, chat(messages, max_tokens)
        except openai.BadRequestError as e:
            if "context" not in str(e).lower() or limit < 1000:
                raise
            limit = min(limit, len(page)) // 2


def shorten(text, limit):
    """Cut the middle of a long page: menus are at the top, sidebar links at the end."""
    if len(text) <= limit:
        return text
    end = limit // 4
    return f"{text[: limit - end]}\n... (middle of the page removed) ...\n{text[-end:]}"
