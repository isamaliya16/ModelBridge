"""Provider abstraction: shared data types and the interface every provider implements."""
from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Iterator

from utils.error_handler import ProviderError, from_exception

CAP_TEMPERATURE, CAP_TOP_P = "temperature", "top_p"
CAP_FREQ, CAP_PRES = "frequency_penalty", "presence_penalty"
CAP_SYSTEM, CAP_MAX_TOKENS = "system_prompt", "max_tokens"


@dataclass(frozen=True)
class ChatMessage:
    role: str  # "user" | "assistant"
    content: str


@dataclass
class ModelInfo:
    id: str
    name: str
    provider: str
    context_window: int | None = None
    max_output_tokens: int | None = None
    supports_streaming: bool = True
    capabilities: dict[str, bool] = field(default_factory=dict)
    description: str = ""
    source: str = "api"  # "api" | "fallback"
    notes: str = ""
    deprecated: bool = False

    def supports(self, cap: str) -> bool:
        return bool(self.capabilities.get(cap, False))


@dataclass
class GenerationParams:
    temperature: float | None = 0.7
    top_p: float | None = 1.0
    max_tokens: int | None = 2048
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    system_prompt: str = ""
    stream: bool = True

    def for_model(self, model: ModelInfo) -> "GenerationParams":
        """Copy with every setting the model does not support neutralised."""
        return replace(
            self,
            temperature=self.temperature if model.supports(CAP_TEMPERATURE) else None,
            top_p=self.top_p if model.supports(CAP_TOP_P) else None,
            max_tokens=self.max_tokens if model.supports(CAP_MAX_TOKENS) else None,
            frequency_penalty=self.frequency_penalty if model.supports(CAP_FREQ) else 0.0,
            presence_penalty=self.presence_penalty if model.supports(CAP_PRES) else 0.0,
            system_prompt=self.system_prompt if model.supports(CAP_SYSTEM) else "",
            stream=self.stream and model.supports_streaming,
        )


@dataclass
class Usage:
    """Token counts exactly as reported by the provider (any field may be missing)."""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    @property
    def reported(self) -> bool:
        return any(v is not None for v in (self.prompt_tokens, self.completion_tokens, self.total_tokens))


@dataclass
class StreamChunk:
    text: str = ""
    usage: Usage | None = None
    finish_reason: str | None = None


@dataclass
class GenerationResult:
    text: str
    usage: Usage | None = None
    finish_reason: str | None = None


class BaseProvider(ABC):
    id: ClassVar[str]
    label: ClassVar[str]

    def __init__(self, api_key: str, *, timeout: float = 60.0, http_client: Any = None):
        self.timeout = timeout
        self._client = self._create_client(api_key, timeout, http_client)

    def __repr__(self) -> str:  # never include the key
        return f"<{type(self).__name__}>"

    @abstractmethod
    def _create_client(self, api_key: str, timeout: float, http_client: Any) -> Any: ...

    @abstractmethod
    def capabilities_for(self, model_id: str) -> tuple[dict[str, bool], bool, str]:
        """(capabilities, supports_streaming, note) inferred when the API does not report them."""

    @abstractmethod
    def list_models(self) -> list[ModelInfo]: ...

    @abstractmethod
    def generate(self, messages: list[ChatMessage], model: ModelInfo, params: GenerationParams) -> GenerationResult: ...

    @abstractmethod
    def stream(self, messages: list[ChatMessage], model: ModelInfo, params: GenerationParams) -> Iterator[StreamChunk]: ...

    def validate(self) -> int:
        """Cheap credential check (a model listing costs no tokens). Returns the model count."""
        return len(self.list_models())

    def fallback_model(self, model_id: str) -> ModelInfo:
        caps, streaming, note = self.capabilities_for(model_id)
        return ModelInfo(model_id, model_id, self.id, supports_streaming=streaming, capabilities=caps,
                         source="fallback", notes=f"Fallback entry; not verified by the API. {note}".strip())

    def close(self) -> None:
        closer = getattr(self._client, "close", None)
        if callable(closer):
            try:
                closer()
            except Exception:
                pass

    @contextmanager
    def _errors(self):
        try:
            yield
        except ProviderError:
            raise
        except Exception as exc:
            raise from_exception(self.id, exc) from exc

    @staticmethod
    def _fold_system(messages: list[ChatMessage], system: str) -> list[ChatMessage]:
        """For models without a system role: prepend the instruction to the first user turn."""
        if not system:
            return messages
        out, done = [], False
        for m in messages:
            if m.role == "user" and not done:
                m, done = ChatMessage("user", f"{system}\n\n{m.content}"), True
            out.append(m)
        return out
