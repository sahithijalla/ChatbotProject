import os
from typing import List, Dict
from huggingface_hub import InferenceClient


class HFChat:
    """
    Wrapper around Hugging Face InferenceClient for Mistral-7B-Instruct-v0.2
    Returns plain clean answers (no special tokens).
    """

    def __init__(self, token: str | None = None):
        self.model = "mistralai/Mistral-7B-Instruct-v0.2"
        self.token = token or os.getenv("HUGGINGFACE_API_TOKEN", "")
        self.client = InferenceClient(api_key=self.token)

    def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_tokens: int = 512,
    ) -> str:
        """
        Simple chat: send messages as-is, return plain text.
        """
        try:
            result = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
            )
            return result.choices[0].message.content.strip()
        except Exception as e:
            return f"[Error contacting model: {e}]"
