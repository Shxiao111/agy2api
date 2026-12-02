"""裸 Gemini 4 模型名与 OpenAI reasoning_effort 解析回归测试。"""
import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.converter.antigravity_fix import normalize_antigravity_request, resolve_profile
from src.converter.openai2gemini import convert_openai_to_gemini_request
from src.models import OpenAIChatCompletionRequest, model_to_dict
from src.router.antigravity import openai as openai_router


def test_resolve_profile_bare_gemini4_defaults_and_efforts():
    assert resolve_profile("gemini-4-hydrogen").upstream == "gemini-4-hydrogen-high"
    assert resolve_profile("gemini-4-carbon").upstream == "gemini-4-carbon-high"
    assert resolve_profile("gemini-4-neon", thinking_level="xhigh").upstream == "gemini-4-neon-xhigh"
    assert resolve_profile("gemini-4-hydrogen", thinking_level="extra").upstream == "gemini-4-hydrogen-xhigh"
    assert resolve_profile("gemini-4-hydrogen", thinking_level="LOW").upstream == "gemini-4-hydrogen-low"
    assert resolve_profile("gemini-4-argon", thinking_level="medium").upstream == "gemini-4-argon-medium"
    # carbon / argon 无 xhigh，回落到 high
    assert resolve_profile("gemini-4-carbon", thinking_level="xhigh").upstream == "gemini-4-carbon-high"
    assert resolve_profile("gemini-4-argon", thinking_level="max").upstream == "gemini-4-argon-high"
    # 已带档位后缀的模型不受 thinking_level 影响
    assert resolve_profile("gemini-4-hydrogen-medium", thinking_level="high").upstream == "gemini-4-hydrogen-medium"


async def test_openai_bare_gemini4_with_reasoning_effort_and_extra_fields():
    req = OpenAIChatCompletionRequest(
        model="gemini-4-hydrogen",
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort="xhigh",
        max_completion_tokens=1024,
        stop="END",
        stream_options={"include_usage": True},
    )
    gemini_req = await convert_openai_to_gemini_request(model_to_dict(req))
    gemini_req["model"] = req.model

    normalized = await normalize_antigravity_request(gemini_req)
    assert normalized["model"] == "gemini-4-hydrogen-xhigh"
    assert "_thinking_level" not in normalized
    assert normalized["generationConfig"]["maxOutputTokens"] == 1024
    assert "thinkingLevel" not in normalized["generationConfig"].get("thinkingConfig", {})


async def test_openai_reasoning_effort_does_not_leak_into_non_gemini4():
    req = OpenAIChatCompletionRequest(
        model="claude-sonnet-4-6",
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort="high",
    )
    gemini_req = await convert_openai_to_gemini_request(model_to_dict(req))
    gemini_req["model"] = req.model

    normalized = await normalize_antigravity_request(gemini_req)
    assert normalized["model"] == "claude-sonnet-4-6"
    assert "_thinking_level" not in normalized
    assert "thinkingConfig" not in normalized["generationConfig"]


def test_openai_route_resolves_bare_gemini4_and_preserves_client_model(monkeypatch):
    captured = {}

    async def fake_stream_request(*, body, native=False, headers=None, log_ctx=None):
        captured["body"] = body
        captured["log_ctx"] = log_ctx
        yield (
            "data: "
            + json.dumps(
                {
                    "response": {
                        "candidates": [
                            {
                                "content": {
                                    "role": "model",
                                    "parts": [{"text": "hello"}],
                                },
                                "finishReason": "STOP",
                            }
                        ]
                    }
                }
            )
            + "\n\n"
        )
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(openai_router, "stream_request", fake_stream_request)

    app = FastAPI()
    app.include_router(openai_router.router)
    app.dependency_overrides[openai_router.authenticate_bearer] = lambda: "test-token"

    client = TestClient(app)
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "gemini-4-carbon",
            "reasoning_effort": "high",
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )

    assert resp.status_code == 200
    assert captured["body"]["model"] == "gemini-4-carbon-high"
    assert captured["log_ctx"]["client_model"] == "gemini-4-carbon"
    assert '"model": "gemini-4-carbon"' in resp.text
    assert '"content": "hello"' in resp.text
