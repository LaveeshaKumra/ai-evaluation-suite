"""Local LLM-as-judge for DeepEval, backed by Ollama."""
import os

# opt out before deepeval is imported anywhere
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

import ollama
from pydantic import BaseModel
from deepeval.models import DeepEvalBaseLLM

from src.config import settings


class OllamaJudge(DeepEvalBaseLLM):
    def __init__(self, model: str | None = None):
        self.model_name = model or settings.judge_model
        self._client = ollama.Client(host=settings.ollama_base_url)

    def load_model(self):
        return self._client

    def generate(self, prompt: str, schema: type[BaseModel] | None = None):
        kwargs = {"options": {"temperature": 0}}
        if schema is not None:
            kwargs["format"] = schema.model_json_schema()

        response = self._client.chat(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        content = response["message"]["content"]
        return schema.model_validate_json(content) if schema is not None else content

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None):
        return self.generate(prompt, schema)

    def get_model_name(self) -> str:
        return f"ollama:{self.model_name}"
