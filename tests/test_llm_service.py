from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import services.llm_service as llm_service


class FakeLLM:
    def __init__(self, content: str) -> None:
        self.content = content
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return AIMessage(content=self.content)


def test_search_intent_detection():
    assert llm_service.should_search("What is the latest cricket score?")
    assert not llm_service.should_search("Tell me a short bedtime story")


def test_response_uses_prompt_history_and_user_query():
    llm = FakeLLM("Hello there.")
    history = [HumanMessage(content="Hi"), AIMessage(content="Hello!")]

    response = llm_service.get_llm_response("How are you?", "System prompt", history, llm)

    assert response == "Hello there."
    assert isinstance(llm.messages[0], SystemMessage)
    assert llm.messages[0].content == "System prompt"
    assert llm.messages[1:3] == history
    assert isinstance(llm.messages[3], HumanMessage)
    assert llm.messages[3].content == "How are you?"


def test_web_search_passes_key_to_wrapper(monkeypatch):
    received = {}

    class FakeWrapper:
        def __init__(self, tavily_api_key):
            received["api_key"] = tavily_api_key

    class FakeTool:
        def __init__(self, max_results, api_wrapper):
            received["max_results"] = max_results
            received["wrapper"] = api_wrapper

        def invoke(self, request):
            received["request"] = request
            return [{"title": "Result", "url": "https://example.test", "content": "Summary"}]

    monkeypatch.setattr(llm_service, "TavilySearchAPIWrapper", FakeWrapper)
    monkeypatch.setattr(llm_service, "TavilySearchResults", FakeTool)

    result = llm_service.web_search("latest news", "test-key", max_results=5)

    assert received["api_key"] == "test-key"
    assert received["max_results"] == 5
    assert received["request"] == {"query": "latest news"}
    assert "Summary: Summary" in result