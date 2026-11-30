from eug_dpo.generate import strip_reasoning


def test_strip_reasoning():
    assert strip_reasoning("Hello.") == ("Hello.", False)
    assert strip_reasoning("<think>\nplan\n</think>\n\nAnswer") == ("Answer", True)
    # opening tag in the prompt prefix (thinking on): only the closing tag reaches the output
    assert strip_reasoning("plan\n</think>\n\nAnswer") == ("Answer", True)
    # empty block (thinking off, model repeats the prefix)
    assert strip_reasoning("<think>\n\n</think>\n\nAnswer") == ("Answer", True)


def test_judge_rejected_request_is_unparsed(monkeypatch):
    import httpx
    import openai

    from eug_dpo import judge

    class Client:
        def __init__(self, **kw):
            self.chat = type("C", (), {"completions": self})

        def create(self, **kw):
            req = httpx.Request("POST", "http://x/v1/chat/completions")
            raise openai.BadRequestError("maximum context length is 8192 tokens",
                                         response=httpx.Response(400, request=req), body=None)

    monkeypatch.setattr(openai, "OpenAI", Client)
    j = judge.make_openai_judge("http://x/v1", "m", "{prompt} {response}", "EMPTY")
    label, expl = j({"prompt": "p", "response": "loop " * 10})
    assert label == "unparsed" and "rejected" in expl
