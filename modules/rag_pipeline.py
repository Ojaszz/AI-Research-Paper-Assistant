"""RAG pipeline: retrieval + answer generation grounded in documents."""

from typing import List, Optional, Tuple

from .embedding_engine import EmbeddingEngine
from .vector_store import VectorStore


class RAGPipeline:
    """Retrieve relevant chunks and generate grounded answers."""

    def __init__(self, vector_store: VectorStore,
                 embedding_engine: EmbeddingEngine,
                 llm_provider=None):
        self.vector_store = vector_store
        self.embedding_engine = embedding_engine
        self.llm_provider = llm_provider

    def set_llm_provider(self, llm_provider) -> None:
        self.llm_provider = llm_provider

    def retrieve(self, query: str, top_k: int = 5) -> List[dict]:
        """Retrieve top_k chunks most relevant to the query."""
        if not query or not query.strip():
            return []
        query_embedding = self.embedding_engine.embed_query(query)
        if not query_embedding:
            return []
        return self.vector_store.search(query_embedding, top_k=top_k)

    # Maximum characters of source context to feed the LLM. flan-t5-base
    # accepts ~1024 input tokens (~2000+ chars), so give it enough room to
    # see several chunks without truncating away the answer.
    MAX_CONTEXT_CHARS = 3000

    def _truncate_context(self, context_parts: List[str]) -> str:
        """Join context parts, truncating each chunk to fit the model window.

        Distributes the character budget across chunks so early chunks don't
        crowd out later ones that may hold the answer.
        """
        budget_per_chunk = max(200, self.MAX_CONTEXT_CHARS // len(context_parts))
        truncated: List[str] = []
        for part in context_parts:
            if len(part) > budget_per_chunk:
                part = part[:budget_per_chunk].rsplit(" ", 1)[0]
                part += "..."
            truncated.append(part)
        context = "\n\n".join(truncated)
        if len(context) > self.MAX_CONTEXT_CHARS:
            context = context[: self.MAX_CONTEXT_CHARS].rsplit("\n", 1)[0]
            context += "\n\n[...context truncated...]"
        return context

    def generate_answer(self, query: str, top_k: int = 5
                        ) -> Tuple[str, List[dict]]:
        """Generate an answer grounded in retrieved chunks.

        Returns (answer_text, sources). If no chunks are found or the LLM
        provider is unavailable, returns an honest message.
        """
        sources = self.retrieve(query, top_k=top_k)

        if not sources:
            return (
                "I couldn't find any relevant information in the uploaded "
                "documents to answer your question.",
                [],
            )

        context_parts = []
        for i, src in enumerate(sources, 1):
            page = src.get("page", "?")
            text = src.get("text", "")
            context_parts.append(f"[Source {i}] (Page {page}):\n{text}")
        context = self._truncate_context(context_parts)

        prompt = (
            "You are a research assistant. Answer the question using ONLY the "
            "information in the sources below. Do not use outside knowledge. "
            "If the sources do not contain enough information to answer the "
            "question, say exactly: 'Not enough information in the sources to "
            "answer this question.'\n"
            "Always cite page numbers in your answer like '(Page X)' when a "
            "fact comes from a specific source page.\n\n"
            f"Question: {query}\n\n"
            f"Sources:\n{context}\n\n"
            "Answer:"
        )

        if self.llm_provider is not None:
            try:
                answer = self.llm_provider.generate(prompt)
                if answer:
                    return answer, sources
            except Exception as exc:
                return (
                    f"LLM generation failed: {exc}. "
                    f"Showing retrieved passages instead:",
                    sources,
                )

        # Fallback: return a grounded summary of retrieved passages without
        # fabricating an LLM-generated answer.
        fallback = (
            "Based on the uploaded documents, here are the most relevant "
            "passages found:\n\n"
        )
        for i, src in enumerate(sources, 1):
            fallback += (
                f"{i}. (Page {src.get('page', '?')}) "
                f"{src.get('text', '')[:500]}...\n\n"
            )
        if self.llm_provider is not None:
            fallback += (
                "The LLM provider did not return a generated answer. "
                "Shown above are the retrieved source passages instead."
            )
        else:
            fallback += (
                "No LLM provider is configured. Set an LLM provider to generate "
                "a synthesized answer from these passages."
            )
        return fallback, sources
