from typing import Any
from langchain import tools
import tavily
import logging

_tavily_client: tavily.TavilyClient | None = None


def _get_tavily_client() -> tavily.TavilyClient:
    global _tavily_client
    if _tavily_client is None:
        _tavily_client = tavily.TavilyClient()
    return _tavily_client


@tools.tool
def web_search(query: str) -> dict[str, Any]:
    """search the web for query"""
    client = _get_tavily_client()
    logging.info(f"Executing web search for: {query}")
    reply = client.search(query)
    return reply
