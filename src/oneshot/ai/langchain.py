import logging
import os
import warnings

from langchain import messages, agents

from ..utils import tavily

warnings.filterwarnings(
    "ignore",
    message=r".*Core Pydantic V1 functionality isn't compatible with Python 3\.14 or greater.*",
    category=UserWarning,
    module=r"langchain_core\._api\.deprecation",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("google_genai.models").setLevel(logging.ERROR)

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.callbacks import CallbackContext
from langchain.chat_models import init_chat_model, BaseChatModel
from ..message_queue import q

MAX_INPUT_TOKENS_MCP = 20000
MAX_INPUT_TOKENS_CLI = 200000
MAX_OUTPUT_TOKENS_MCP = 20000
MAX_OUTPUT_TOKENS_CLI = -1

_tools_cache = None


async def _get_cached_tools():
    """Return cached tools or fetch and cache them."""
    global _tools_cache
    if _tools_cache is None:
        _tools_cache = await client.get_tools()
    return _tools_cache


async def progress_handler(
        progress: float,
        total: float | None,
        message: str | None,
        context: CallbackContext,
) -> None:
    if total:
        pct = (progress / total) * 100
        logging.debug(f"[{context.tool_name}] {pct:.1f}% - {message}")


async def log_handler(
        params,
        context: CallbackContext,
) -> None:
    logging.debug(f"Notification from: {context.tool_name}\n{params.data}")
    data = {
        "message": params.data,
        "basepath": "",
        "image": "",
    }
    q.put_nowait(data)


client = MultiServerMCPClient(
    {
        "finclaw": {
            "transport": "http",
            "url": f"{os.environ.get('MCP_URL_FINCLAW')}/mcp",
        },
    },
    # callbacks=Callbacks(
    #     on_logging_message=log_handler,
    #     on_progress=progress_handler,
    # ),
)

async def call_ai_with_websearch(model: str, pattern: str, prompt: str) -> tuple[str, int, int]:
    try:
        logging.info(f"Calling: {model} with web search")
        model = _create_model(model)
        msgs = _create_messages(prompt)
        agent = _create_agent(model, pattern, tools=[tavily.web_search])
        resp = agent.invoke(msgs) # noqa
        return _evaluate_response(resp)
    except Exception as e:
        msg = f"Failed to call model with web search: {e}"
        logging.error(msg, exc_info=True)
        return msg, 0 , 0


async def call_ai(model: str, pattern: str, prompt: str) -> tuple[str, int, int]:
    try:
        logging.info("Calling AI without tools")
        model = _create_model(model)
        msgs = _create_messages(prompt)
        agent = _create_agent(model, pattern)
        response = await agent.ainvoke(msgs) # noqa
        return _evaluate_response(response)
    except Exception as e:
        msg = f"Failed to call LLM: {e}"
        logging.error(msg, exc_info=True)
        return msg, 0 , 0


async def call_ai_only_tools(model: str, prompt: str, tool_name: str) -> str | None:
    try:
        available_tools = await _get_cached_tools()
        logging.info("Calling AI with tools only")
        logging.info(f"Available tools: {[tool.name for tool in available_tools]}")
        model = _create_model(model)
        # bind only the requested tool so the model is forced to call it
        matching_tools = [tool for tool in available_tools if tool.name == tool_name]
        llm_with_tools = model.bind_tools(matching_tools)
        msg = _create_messages(f"Use tool call to: {tool_name} in order to: {prompt}")
        response = await llm_with_tools.ainvoke(msg)
        _evaluate_response(response) # noqa
        for call in response.tool_calls:
            for tool in matching_tools:
                if tool.name == tool_name:
                    result = await tool.ainvoke(call["args"])
                    return str(result)
        return f"Tool not found: {tool_name}"
    except BaseException as e:
        logging.error(f"Failure to call MCP Server or LLM: {e}", exc_info=True)
        return f"Failed on call to MCP Server and / or LLM: {e}"


async def call_ai_with_tools(model: str, pattern: str, prompt: str) -> tuple[str, int, int]:
    try:
        remote_tools = await _get_cached_tools()
        all_tools = tavily.web_search + remote_tools
        model = _create_model(model)
        msgs = _create_messages(prompt)
        agent = _create_agent(model, pattern, all_tools)
        logging.info(f"Run with tools: {[tool.name for tool in all_tools]}")
        response = await agent.ainvoke(msgs) # noqa
        return _evaluate_response(response)
    except Exception as e:
        logging.error(f"Failure to call MCP Server", exc_info=True)
        return f"Failed on call to MCP Server and / or LLM. Check logs: {e}", -1, -1


def _create_agent(model: BaseChatModel, pattern: str, tools = None):
    return agents.create_agent(model=model, system_prompt=pattern, tools=tools)


def _evaluate_response(response) -> tuple[str, int, int]:
    last_message = response["messages"][-1]
    response_text = last_message.content[-1]["text"].strip()
    usage_metadata = last_message.usage_metadata
    input_tokens = usage_metadata["input_tokens"]
    logging.info(f"Input tokens: {input_tokens}")
    output_tokens = usage_metadata["output_tokens"]
    logging.info(f"Output tokens: {output_tokens}")
    logging.debug(f"Raw response:\n{response_text}")
    return response_text, input_tokens, output_tokens


def _create_model(model: str) -> BaseChatModel:
    provider = "openai"
    if model.startswith("gemini"):
        provider = "google_genai"
    elif model.startswith("claude"):
        provider = "anthropic"
    return init_chat_model(model, model_provider=provider)


def _create_messages(prompt: str) -> dict:
    return {
        "messages": [
            messages.HumanMessage(prompt),
        ]
    }
