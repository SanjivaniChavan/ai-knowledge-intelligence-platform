
import logging

import httpx

from backend.app.core.config import settings


logger = logging.getLogger(__name__)


class LLMServiceError(RuntimeError):
    """Raised when local LLM generation fails."""


class LLMService:
    """Manage local LLM communication through Ollama."""

    def __init__(self):
        self.base_url = settings.OLLAMA_BASE_URL.rstrip("/")
        self.model = settings.LLM_MODEL
        self.timeout = 180.0

    def generate(
        self,
        prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 256,
    ) -> str:
        """Generate a response using the local LLM."""

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if not 0 <= temperature <= 1:
            raise ValueError(
                "Temperature must be between 0 and 1."
            )

        if not 1 <= max_tokens <= 512:
            raise ValueError(
                "Max tokens must be between 1 and 512."
            )

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": 0,
            "options": {
                "temperature": temperature,
                "num_ctx": 2048,
                "num_gpu": 0,
                "num_predict": max_tokens,
            },
        }

        logger.info(
            "Generating response using model: %s",
            self.model,
        )

        try:
            with httpx.Client(
                timeout=self.timeout
            ) as client:
                response = client.post(
                    f"{self.base_url}/api/generate",
                    json=payload,
                )

                response.raise_for_status()

                result = response.json()

            if not isinstance(result, dict):
                raise LLMServiceError(
                    "Invalid response from Ollama."
                )

            generated_text = result.get("response")

            if (
                not isinstance(generated_text, str)
                or not generated_text.strip()
            ):
                raise LLMServiceError(
                    "The LLM returned an empty response."
                )

            logger.info(
                "LLM response generated successfully"
            )

            return generated_text.strip()

        except httpx.TimeoutException as exc:
            logger.exception("LLM request timed out")

            raise LLMServiceError(
                "Local LLM generation timed out."
            ) from exc

        except httpx.HTTPError as exc:
            logger.exception("Ollama API request failed")

            raise LLMServiceError(
                "Failed to communicate with Ollama."
            ) from exc

        except ValueError as exc:
            logger.exception("Invalid Ollama response")

            raise LLMServiceError(
                "Failed to decode the LLM response."
            ) from exc


llm_service = LLMService()
