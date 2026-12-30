import logging
from threading import Lock

from sentence_transformers import SentenceTransformer

from backend.app.core.config import settings


logger = logging.getLogger(__name__)


class EmbeddingService:
    """Generate vector embeddings using a local model."""

    def __init__(self):
        self.model_name = settings.EMBEDDING_MODEL
        self.embedding_dimension = 384
        self._model = None
        self._lock = Lock()

    def _load_model(self) -> SentenceTransformer:
        """Load the embedding model only when required."""

        with self._lock:
            if self._model is None:
                logger.info(
                    "Loading embedding model: %s",
                    self.model_name,
                )

                model = SentenceTransformer(
                    self.model_name,
                    device="cpu",
                )

                if (
                    model.get_embedding_dimension()
                    != self.embedding_dimension
                ):
                    raise ValueError(
                        "Unexpected embedding dimension."
                    )

                self._model = model

                logger.info(
                    "Embedding model loaded successfully"
                )

        return self._model

    def generate_embedding(
        self,
        text: str,
    ) -> list[float]:
        """Generate an embedding for a single text."""

        if not text or not text.strip():
            raise ValueError("Text cannot be empty.")

        model = self._load_model()

        embedding = model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        return embedding.tolist()

    def generate_embeddings(
        self,
        texts: list[str],
        batch_size: int = 32,
    ) -> list[list[float]]:
        """Generate embeddings for multiple texts."""

        if not texts:
            return []

        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        if any(not text.strip() for text in texts):
            raise ValueError("Texts cannot contain empty values.")

        model = self._load_model()

        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        logger.info(
            "Generated embeddings for %d texts",
            len(texts),
        )

        return embeddings.tolist()


embedding_service = EmbeddingService()