import logging
from datetime import datetime
from typing import Any

import weaviate
from langchain_anthropic import ChatAnthropic
from langchain_deepseek import ChatDeepSeek
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_xai import ChatXAI
from weaviate.collections.classes.internal import Object
from weaviate.connect import ConnectionParams

from . import anthropic_utils as anthropic, nvidia_utils
from . import deepseek_utils, gemini_utils, openai_utils, openrouter_utils, xai_utils
from . import langchain as lc
from ..pattern import pattern as p

logging.getLogger("httpx2").setLevel(logging.WARNING)


async def complete(pattern_name: str, pattern_content: str, stdin: str, prompt: str, model: str, with_mcp: bool, weaviate_host: str, weaviate_port: int, weaviate_grpc_host: str, weaviate_grpc_port: int) -> tuple[str, dict]:
    if not pattern_content:
        return "", {}

    logging.info(f"Calling model: {model}")
    logging.info(f"Using pattern: {pattern_name}")
    metadata = {"pattern": pattern_name, "model": model}
    before = datetime.now()
    if with_mcp:
        llm_resp, input_tokens, output_tokens = await lc.call_ai_with_tools(model, p.create_complete_pattern(model, pattern_name, pattern_content), p.create_complete_prompt(prompt, stdin))
        metadata["mcp"] = "true"
    else:
        llm_resp, input_tokens, output_tokens = await lc.call_ai_with_websearch(model, p.create_complete_pattern(model, pattern_name, pattern_content), p.create_complete_prompt(prompt, stdin))

    duration_seconds = (datetime.now() - before).seconds
    if duration_seconds:
        tps = round(output_tokens / duration_seconds, 3)
        logging.info(f"Duration: {duration_seconds}s, TPS: {tps}")
        metadata["duration"] = f"{duration_seconds}s"
        metadata["input-tokens"] = str(input_tokens)
        metadata["output-tokens"] = str(output_tokens)
        metadata["tps"] = str(tps)

    return llm_resp, metadata


async def call_weaviate(weaviate_host: str, weaviate_port: int, weaviate_grpc_host: str, weaviate_grpc_port: int, collection: str, prompt: str, limit: int = 1) -> list[Object[Any, Any]]:
    async with weaviate.use_async(
        connection_params=ConnectionParams.from_params(
            http_host=weaviate_host,
            http_port=weaviate_port,
            http_secure=False,
            grpc_host=weaviate_grpc_host,
            grpc_port=weaviate_grpc_port,
            grpc_secure=False,
        ),
    ) as client:
        pattern = client.collections.use(collection)

        if collection == "PatternFile":
            prompt = " ".join(prompt.split(maxsplit=2)[:2])
            logging.info(f"Prompt: {prompt}")
            response = await pattern.query.bm25(query=prompt, query_properties=["path", "content"], limit=limit)
        else:
            from weaviate.collections.classes.grpc import MetadataQuery

            response = await pattern.query.near_text(
                query=prompt,
                limit=limit,
                certainty=0.6,
                return_metadata=MetadataQuery(distance=True),
            )

        return response.objects


def list_models() -> list[str]:
    models = []
    models.extend(openai_utils.list_models())
    models.extend(anthropic.list_models())
    # models.extend(xai_utils.list_models())
    models.extend(gemini_utils.list_models())
    # models.extend(deepseek_utils.list_models())
    # models.extend(openrouter_utils.list_models())
    # models.extend(nvidia_utils.list_models())
    filter_prefixes = [
        "gpt-6",
        "claude-",
        "grok-4",
        "gemini-3",
        "gemini-4",
        "deepseek",
        "openai",
    ]
    blacklisted_words = [
        "gpt-5.1",
        "gpt-5.2",
        "gpt-5.3",
        "gpt-5.4",
        "gpt-5.5",
        "gpt-5-",
        "-chat",
        "-mini",
        "-nano",
        "2025",
        "2026",
        "opus",
        "haiku",
        "sonnet",
        "banana",
        "omni",
        "transcribe",
        "tts",
        "robotics",
        "embedding",
        "native",
        "live",
        "decision",
        "grok-4-1",
        "grok-4-2",
        "grok-4.3",
        "grok-4-0709",
        "gemini-3.1",
        "gemini-2",
        "video",
        "image",
        "healthcare",
    ]

    filtered_models = [m for m in models if m.strip().startswith(tuple(filter_prefixes))]
    filtered_models = [m for m in filtered_models if not any(word in m for word in blacklisted_words)]
    return filtered_models


def count_tokens(text: str) -> int:
    import tiktoken

    encoding = tiktoken.get_encoding("o200k_base")

    return len(encoding.encode(text))


# Anthropic 4 Opus: Input $5/1M tokens, Output $25/1M tokens
def get_anthropic(model: str) -> ChatAnthropic:
    return ChatAnthropic(model=model)


# OpenAI GPT 5.5: Input $5/1M tokens, Output $30/1M tokens
def get_gpt5_5() -> ChatOpenAI:
    return ChatOpenAI(model="gpt-5.5")


# OpenAI GPT 5.4: Input $2.5/1M tokens, Output $15/1M tokens
def get_gpt5_4() -> ChatOpenAI:
    return ChatOpenAI(model="gpt-5.4")


# Gemini 3 Pro: Input $2/1M tokens, Output $12/1M tokens
def get_gemini_pro() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model="gemini-3.1-pro-preview")


# Gemini 3 Flash: Input $1.5/1M tokens, Output $9/1M tokens
def get_gemini_flash() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model="gemini-3.5-flash")


# DeepSeek V4 Flash: Input $0.028/1M tokens, Output $0.87/1M tokens
def get_deepseek(model: str) -> ChatDeepSeek:
    return ChatDeepSeek(model=model)


# Generic OpenAI method
def get_openai(model: str) -> ChatOpenAI:
    return ChatOpenAI(model=model)


# Generic xAI method
def get_xai(model: str) -> ChatXAI:
    return ChatXAI(model=model)


# Generic Gemini method
def get_gemini(model: str) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=model)


def get_model(model: str) -> Any:
    """Returns a LangChain chat model instance based on the model name string.

    Delegates to specialized methods (e.g., get_gpt5_4, get_anthropic) when
    the model matches known prefixes. Raises ValueError for unknown models.
    """
    if model.startswith("gpt"):
        return get_openai(model)
    elif model.startswith("claude-"):
        return get_anthropic(model)
    elif model.startswith("gemini"):
        return get_gemini(model)
    elif model.startswith("deepseek"):
        return get_deepseek(model)
    elif model.startswith("grok") or model.startswith("xai"):
        return get_xai(model)
    else:
        raise ValueError(f"Unsupported model: {model}")
