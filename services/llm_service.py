import logging

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.utilities.tavily_search import TavilySearchAPIWrapper
from langchain_core.messages import HumanMessage, SystemMessage

from config import SEARCH_KEYWORDS


def should_search(q: str) -> bool:
    return any(kw in q.lower() for kw in SEARCH_KEYWORDS)


def web_search(query: str, api_key: str, max_results: int = 3) -> str:
    if not api_key:
        logging.warning("Web search skipped because no Tavily API key is configured")
        return ""
    try:
        wrapper = TavilySearchAPIWrapper(tavily_api_key=api_key)
        tool = TavilySearchResults(max_results=max_results, api_wrapper=wrapper)
        results = tool.invoke({"query": query})
        if not results:
            return ""
        return "\n\n".join(
            f"[{index}] {result.get('title', '')}\n"
            f"URL: {result.get('url', '')}\n"
            f"Summary: {result.get('content', '').strip()}"
            for index, result in enumerate(results, start=1)
        )
    except Exception as exc:
        logging.warning("Web search failed: %s", exc)
        return ""


def get_llm_response(
    user_query: str,
    system_prompt: str,
    chat_history: list,
    llm,
) -> str:
    messages = [SystemMessage(content=system_prompt)]
    messages.extend(chat_history)
    messages.append(HumanMessage(content=user_query))
    return llm.invoke(messages).content.strip()


def summarize_conversation(chat_history: list, llm) -> str:
    if not chat_history:
        return "No conversation to summarize yet."
    history_text = "\n".join(
        f"{'User' if isinstance(message, HumanMessage) else 'Diya'}: {message.content}"
        for message in chat_history
    )
    result = llm.invoke(
        "Summarize this voice conversation in 2-3 clear sentences concisely.\n\n"
        f"Conversation:\n{history_text}"
    )
    return result.content.strip()