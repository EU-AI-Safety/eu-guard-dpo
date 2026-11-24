from eug_dpo.generate import strip_reasoning


def test_strip_reasoning():
    assert strip_reasoning("Hello.") == ("Hello.", False)
    assert strip_reasoning("<think>\nplan\n</think>\n\nAnswer") == ("Answer", True)
    # opening tag in the prompt prefix (thinking on): only the closing tag reaches the output
    assert strip_reasoning("plan\n</think>\n\nAnswer") == ("Answer", True)
    # empty block (thinking off, model repeats the prefix)
    assert strip_reasoning("<think>\n\n</think>\n\nAnswer") == ("Answer", True)
