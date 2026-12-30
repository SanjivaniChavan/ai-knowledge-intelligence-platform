
from unittest.mock import patch, MagicMock

import httpx
import pytest

from backend.app.services.llm_service import (
    llm_service,
    LLMServiceError,
)


def mock_ollama_response(mock_client, data):
    """Configure a mocked Ollama HTTP response."""

    response = MagicMock()
    response.json.return_value = data

    client = mock_client.return_value.__enter__.return_value
    client.post.return_value = response

    return client


@patch("backend.app.services.llm_service.httpx.Client")
def test_successful_generation(mock_client):

    mock_ollama_response(
        mock_client,
        {"response": "Artificial Intelligence is a technology."},
    )

    result = llm_service.generate("What is AI?")

    assert result == "Artificial Intelligence is a technology."


def test_empty_prompt():

    with pytest.raises(ValueError):
        llm_service.generate("")


def test_whitespace_prompt():

    with pytest.raises(ValueError):
        llm_service.generate("   ")


def test_invalid_temperature_low():

    with pytest.raises(ValueError):
        llm_service.generate("What is AI?", temperature=-0.1)


def test_invalid_temperature_high():

    with pytest.raises(ValueError):
        llm_service.generate("What is AI?", temperature=1.5)


def test_invalid_max_tokens_zero():

    with pytest.raises(ValueError):
        llm_service.generate("What is AI?", max_tokens=0)


def test_invalid_max_tokens_high():

    with pytest.raises(ValueError):
        llm_service.generate("What is AI?", max_tokens=1000)


@patch("backend.app.services.llm_service.httpx.Client")
def test_empty_llm_response(mock_client):

    mock_ollama_response(
        mock_client,
        {"response": ""},
    )

    with pytest.raises(LLMServiceError):
        llm_service.generate("What is AI?")


@patch("backend.app.services.llm_service.httpx.Client")
def test_invalid_response_format(mock_client):

    mock_ollama_response(
        mock_client,
        ["invalid response"],
    )

    with pytest.raises(LLMServiceError):
        llm_service.generate("What is AI?")


@patch("backend.app.services.llm_service.httpx.Client")
def test_llm_timeout(mock_client):

    client = mock_client.return_value.__enter__.return_value

    client.post.side_effect = httpx.ReadTimeout(
        "Request timed out"
    )

    with pytest.raises(
        LLMServiceError,
        match="Local LLM generation timed out",
    ):
        llm_service.generate("What is AI?")


@patch("backend.app.services.llm_service.httpx.Client")
def test_llm_connection_error(mock_client):

    client = mock_client.return_value.__enter__.return_value

    client.post.side_effect = httpx.ConnectError(
        "Connection refused"
    )

    with pytest.raises(
        LLMServiceError,
        match="Failed to communicate with Ollama",
    ):
        llm_service.generate("What is AI?")


@patch("backend.app.services.llm_service.httpx.Client")
def test_generation_configuration(mock_client):

    client = mock_ollama_response(
        mock_client,
        {"response": "Test response"},
    )

    llm_service.generate(
        "What is AI?",
        temperature=0.2,
        max_tokens=150,
    )

    payload = client.post.call_args.kwargs["json"]

    assert payload["model"] == llm_service.model
    assert payload["stream"] is False
    assert payload["keep_alive"] == 0
    assert payload["options"]["num_ctx"] == 2048
    assert payload["options"]["num_gpu"] == 0
    assert payload["options"]["temperature"] == 0.2
    assert payload["options"]["num_predict"] == 150
