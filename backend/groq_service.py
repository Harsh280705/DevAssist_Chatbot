import logging

from groq import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    NotFoundError,
    RateLimitError,
)

logger = logging.getLogger("devassist.groq")


class GroqRateLimitError(Exception):
    pass


class GroqAuthenticationError(Exception):
    pass


class GroqModelNotFoundError(Exception):
    pass


class GroqService:
    def __init__(self, api_key, model):
        self.api_key = api_key
        self.model = model
        self.client = None
        if api_key:
            try:
                from groq import AsyncGroq

                self.client = AsyncGroq(api_key=api_key)
            except Exception as exc:  # pragma: no cover - defensive
                logger.error("Failed to initialize Groq client: %s", exc)
                self.client = None

    @property
    def available(self):
        return self.client is not None

    async def stream_chat(self, messages):
        if not self.client:
            raise RuntimeError("GROQ_API_KEY is not configured")
        try:
            stream = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=True,
            )
            async for chunk in stream:
                try:
                    delta = chunk.choices[0].delta.content
                except (AttributeError, IndexError, KeyError, TypeError):
                    delta = None
                if delta:
                    yield delta
        except RateLimitError as exc:
            logger.warning("Groq rate limit: %s", exc)
            raise GroqRateLimitError("Traffic is high. Please wait 10 seconds before asking again.")
        except AuthenticationError as exc:
            logger.error("Groq authentication failed: %s", exc)
            raise
        except NotFoundError as exc:
            logger.error("Groq model not found: %s", exc)
            raise
        except APITimeoutError as exc:
            logger.error("Groq provider timeout: %s", exc)
            raise
        except APIConnectionError as exc:
            logger.error("Groq connection error: %s", exc)
            raise
        except APIStatusError as exc:
            logger.error("Groq API status error: %s", exc)
            raise
        except APIError as exc:
            logger.error("Groq API error: %s", exc)
            raise
