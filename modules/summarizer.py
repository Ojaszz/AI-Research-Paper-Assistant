"""Structured research paper summarization."""

from typing import List, Optional


class Summarizer:
    """Generate structured summaries of research papers."""

    SECTIONS = [
        "Research objective",
        "Abstract summary",
        "Problem statement",
        "Proposed methodology",
        "Algorithms used",
        "Dataset information",
        "Results and findings",
        "Limitations",
        "Future research directions",
    ]

    def __init__(self, llm_provider=None):
        self.llm_provider = llm_provider

    def set_llm_provider(self, llm_provider) -> None:
        self.llm_provider = llm_provider

    def _build_section_prompt(self, text: str, section: str,
                              summary_type: str) -> str:
        type_instructions = {
            "Short": (
                "Write 1-2 concise paragraphs covering the key points."
            ),
            "Detailed": (
                "Write at least 2-3 detailed paragraphs covering all "
                "relevant information. Be thorough and specific."
            ),
            "Bullet-point": (
                "Present the information as clear bullet points. "
                "Include at least 5-8 bullet points where possible."
            ),
            "Beginner-friendly": (
                "Explain in simple, beginner-friendly language. Avoid jargon "
                "or explain any technical terms you use. Write at least "
                "2-3 paragraphs."
            ),
        }
        instruction = type_instructions.get(
            summary_type, type_instructions["Detailed"]
        )

        return (
            f"You are an academic research assistant. Extract and write about "
            f"the '{section}' from the following research paper text.\n\n"
            f"{instruction}\n\n"
            f"If the paper does not mention this, say so explicitly.\n\n"
            f"Paper text:\n{text}\n\n{section}:"
        )

    def _generate_single(self, prompt: str) -> str:
        """Generate text using the configured LLM provider."""
        if self.llm_provider is None:
            return ""
        try:
            answer = self.llm_provider.generate(prompt)
            return answer or ""
        except Exception:
            return ""

    def summarize(self, text: str, summary_type: str = "Detailed") -> str:
        """Return a structured summary of the paper text."""
        if not text or not text.strip():
            return "No text available to summarize."

        if self.llm_provider is None:
            # Fallback: structural template only.
            lines = [f"## {summary_type} Summary (No LLM configured)"]
            lines.append(
                "\nAn LLM provider is not configured, so a generated summary "
                "is not available. Below is the structure the summary would "
                "follow:\n"
            )
            for section in self.SECTIONS:
                lines.append(
                    f"### {section}\nNot available — no LLM provider "
                    f"configured.\n"
                )
            return "\n".join(lines)

        # Generate each section separately for guaranteed length and quality.
        lines = [f"## {summary_type} Summary"]
        lines.append(
            "\nGenerated section by section using a local language model.\n"
        )

        for section in self.SECTIONS:
            prompt = self._build_section_prompt(text, section, summary_type)
            section_text = self._generate_single(prompt)
            if section_text.strip():
                lines.append(f"### {section}\n{section_text.strip()}\n")
            else:
                lines.append(
                    f"### {section}\nNot mentioned in this paper or model "
                    f"returned no output.\n"
                )

        return "\n".join(lines)
