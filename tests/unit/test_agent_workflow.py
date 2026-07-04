from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.adk.runners import InMemoryRunner
from google.genai import types

from app.agent import app


def create_mock_response(text: str) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[types.Part(text=text)]
                ),
                finish_reason="STOP"
            )
        ],
        model_version="gemini-flash-latest"
    )


def reset_model_clients():
    from app.agent import classifier_agent, faq_agent
    for agent in [classifier_agent, faq_agent]:
        if "api_client" in agent.model.__dict__:
            del agent.model.api_client


@pytest.mark.asyncio
async def test_shipping_query_routing():
    reset_model_clients()
    # We patch Client so it doesn't try to access Vertex AI or network APIs
    with patch("google.genai.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.vertexai = False # Force Gemini API path

        # Set up a mock async response for classifier_agent
        mock_response_classifier = create_mock_response('{"is_shipping_related": true, "user_query": "What are the rates to ship?"}')

        # Set up a mock async response for shipping_faq_agent
        mock_response_faq = create_mock_response("Shipping rates start at $5.00.")

        # The Client.aio.models.generate_content mock
        mock_generate_content = AsyncMock()
        mock_generate_content.side_effect = [
            mock_response_classifier,  # First call (classifier_agent)
            mock_response_faq,         # Second call (shipping_faq_agent)
        ]
        mock_client.aio.models.generate_content = mock_generate_content

        runner = InMemoryRunner(app=app)
        session = await runner.session_service.create_session(
            app_name="app", user_id="test_user"
        )

        message = types.Content(
            role="user", parts=[types.Part.from_text(text="What are the rates to ship?")]
        )

        texts = []
        async for event in runner.run_async(
            user_id="test_user",
            session_id=session.id,
            new_message=message,
        ):
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text:
                        texts.append(part.text)

        assert len(texts) > 0
        # The final text should be the FAQ answer
        assert any("rates start at $5.00" in t for t in texts)


@pytest.mark.asyncio
async def test_unrelated_query_routing():
    reset_model_clients()
    with patch("google.genai.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.vertexai = False

        # Set up a mock async response for classifier_agent (unrelated query)
        mock_response_classifier = create_mock_response('{"is_shipping_related": false, "user_query": "Can you write some code?"}')

        mock_generate_content = AsyncMock(return_value=mock_response_classifier)
        mock_client.aio.models.generate_content = mock_generate_content

        runner = InMemoryRunner(app=app)
        session = await runner.session_service.create_session(
            app_name="app", user_id="test_user"
        )

        message = types.Content(
            role="user", parts=[types.Part.from_text(text="Can you write some code?")]
        )

        texts = []
        async for event in runner.run_async(
            user_id="test_user",
            session_id=session.id,
            new_message=message,
        ):
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text:
                        texts.append(part.text)

        assert len(texts) > 0
        # The final text should be the polite decline message
        assert any("only answer questions related to shipping" in t for t in texts)
