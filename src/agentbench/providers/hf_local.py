"""Local Hugging Face models: embedding and reranking.

Deliberately NOT a chat backend. Ollama and the OpenAI-compatible adapter
already serve generative models well, and duplicating that here would add a
second way to do the same thing. What neither can do is run an encoder — and
encoders are what most of the ranking-shaped capabilities actually want.

Placement is native here in a way it is not over HTTP: `device` selects cpu or
cuda directly, and `observed_device` reports where the weights really landed,
so a `cuda` request that silently fell back is visible rather than assumed.

torch and transformers are an optional extra (`pip install -e '.[hf]'`) because
they are ~2.5GB and nothing else in the harness needs them.
"""

from __future__ import annotations

import time

from .base import Embedding, Message, Ranking

_MISSING = (
    "hugging face backends need the optional extra: `uv sync --extra hf` "
    "(installs torch + transformers)"
)


def _torch():
    try:
        import torch
    except ModuleNotFoundError as e:  # pragma: no cover - environment dependent
        raise RuntimeError(_MISSING) from e
    return torch


def resolve_device(device: str) -> str:
    """Translate a harness placement into a valid PyTorch device.

    ``gpu`` is the harness-wide spelling used by the TUI and CLI; PyTorch calls
    the same device ``cuda``. Hybrid layer placement is Ollama-specific, so it
    is rejected here rather than reaching ``model.to()`` as a bogus device.
    """
    requested = (device or "auto").strip().lower()
    if requested == "gpu":
        requested = "cuda"
    if requested.startswith("hybrid:"):
        raise ValueError("hybrid placement is only supported by Ollama; use cpu or gpu for Hugging Face")
    if requested == "auto":
        return "cuda" if _torch().cuda.is_available() else "cpu"
    if requested == "cpu":
        return "cpu"
    if requested == "cuda" or requested.startswith("cuda:"):
        if not _torch().cuda.is_available():
            raise RuntimeError("device='cuda' requested but torch reports no CUDA device")
        return requested
    raise ValueError(f"unknown Hugging Face device {device!r} (auto|cpu|gpu|cuda[:N])")


class HFEmbedder:
    """Sentence embeddings from a local Hugging Face encoder."""

    roles = ("embedding",)

    def __init__(
        self,
        name: str,
        model: str,
        device: str = "auto",
        revision: str = "",
        max_length: int = 512,
        batch_size: int = 16,
        pooling: str = "mean",
        query_prefix: str = "",
        doc_prefix: str = "",
    ) -> None:
        self.name = name
        self.model = model
        self.device_requested = device
        self.revision = revision
        self.max_length = max_length
        self.batch_size = batch_size
        if pooling not in ("mean", "last_token"):
            raise ValueError("pooling must be 'mean' or 'last_token'")
        self.pooling = pooling
        # Asymmetric models (Qwen3-Embedding among them) expect the query and
        # the document to be marked differently; with both blank this is a
        # plain symmetric encoder.
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self._m = None
        self._tok = None

    def _load(self):
        if self._m is not None:
            return
        torch = _torch()
        from transformers import AutoModel, AutoTokenizer

        self.device = resolve_device(self.device_requested)
        kwargs = {"revision": self.revision} if self.revision else {}
        self._tok = AutoTokenizer.from_pretrained(self.model, **kwargs)
        self._m = AutoModel.from_pretrained(
            self.model, torch_dtype=torch.float16 if self.device.startswith("cuda") else torch.float32,
            **kwargs,
        ).to(self.device).eval()

    def embed(self, texts: list[str], *, is_query: bool = False) -> Embedding:
        t0 = time.perf_counter()
        try:
            self._load()
            torch = _torch()
            prefix = self.query_prefix if is_query else self.doc_prefix
            todo = [prefix + t for t in texts]
            out: list[list[float]] = []
            with torch.no_grad():
                for i in range(0, len(todo), self.batch_size):
                    batch = todo[i : i + self.batch_size]
                    enc = self._tok(
                        batch, padding=True, truncation=True,
                        max_length=self.max_length, return_tensors="pt",
                    ).to(self.device)
                    hidden = self._m(**enc).last_hidden_state
                    mask = enc["attention_mask"]
                    if self.pooling == "mean":
                        # Padding tokens must not drag the vector toward their
                        # embedding, which is the usual encoder pooling rule.
                        weights = mask.unsqueeze(-1).to(hidden.dtype)
                        pooled = (hidden * weights).sum(1) / weights.sum(1).clamp(min=1e-9)
                    else:
                        # Qwen3 embeddings use the final non-padding hidden
                        # state, rather than a sentence-transformer mean.
                        last = mask.sum(dim=1) - 1
                        pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
                    pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                    out.extend(pooled.float().cpu().tolist())
            return Embedding(vectors=out, model=self.model,
                             latency_ms=(time.perf_counter() - t0) * 1000)
        except Exception as e:  # noqa: BLE001
            return Embedding([], self.model, (time.perf_counter() - t0) * 1000,
                             error=f"{type(e).__name__}: {e}")

    def observed_device(self) -> str:
        try:
            return str(next(self._m.parameters()).device) if self._m is not None else "unloaded"
        except Exception:  # noqa: BLE001
            return "unknown"

    def placement_observed(self) -> dict:
        observed = self.observed_device()
        return {
            "placement_requested": self.device_requested,
            "placement_observed": "gpu" if observed.startswith("cuda") else observed,
            "gpu_fraction": 1.0 if observed.startswith("cuda") else 0.0,
        }

    def complete(self, messages: list[Message], **kw):  # pragma: no cover - guard
        raise TypeError(f"{self.name} is an embedding model; it cannot answer a chat prompt")


class HFReranker:
    """Cross-encoder relevance scoring for classifier and Qwen3 checkpoints."""

    roles = ("reranking",)
    _QWEN3_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
    _QWEN3_PREFIX = (
        '<|im_start|>system\nJudge whether the Document meets the requirements based on '
        'the Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
        "<|im_end|>\n<|im_start|>user\n"
    )
    _QWEN3_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(
        self,
        name: str,
        model: str,
        device: str = "auto",
        revision: str = "",
        max_length: int = 512,
        batch_size: int = 8,
        protocol: str = "auto",
        instruction: str = _QWEN3_INSTRUCTION,
    ) -> None:
        self.name = name
        self.model = model
        self.device_requested = device
        self.revision = revision
        self.max_length = max_length
        self.batch_size = batch_size
        if protocol not in ("auto", "sequence_classification", "qwen3"):
            raise ValueError("protocol must be auto, sequence_classification, or qwen3")
        self.protocol = (
            "qwen3" if protocol == "auto" and "qwen3-reranker" in model.lower()
            else "sequence_classification" if protocol == "auto" else protocol
        )
        self.instruction = instruction
        self._m = None
        self._tok = None

    def _load(self):
        if self._m is not None:
            return
        torch = _torch()
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        self.device = resolve_device(self.device_requested)
        kwargs = {"revision": self.revision} if self.revision else {}
        self._tok = AutoTokenizer.from_pretrained(self.model, **kwargs)
        if self.protocol == "qwen3":
            self._tok.padding_side = "left"
            self._tok.pad_token = self._tok.eos_token
            loader = AutoModelForCausalLM
        else:
            loader = AutoModelForSequenceClassification
        self._m = loader.from_pretrained(
            self.model, torch_dtype=torch.float16 if self.device.startswith("cuda") else torch.float32,
            **kwargs,
        ).to(self.device).eval()

    def _qwen3_scores(self, query: str, documents: list[str], torch) -> list[float]:
        prefix = self._tok.encode(self._QWEN3_PREFIX, add_special_tokens=False)
        suffix = self._tok.encode(self._QWEN3_SUFFIX, add_special_tokens=False)
        content = [
            f"<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: {document}"
            for document in documents
        ]
        encoded = self._tok(
            content, padding=False, truncation=True, return_attention_mask=False,
            max_length=max(1, self.max_length - len(prefix) - len(suffix)),
        )
        inputs = self._tok.pad(
            {"input_ids": [prefix + ids + suffix for ids in encoded["input_ids"]]},
            padding=True, return_tensors="pt",
        ).to(self.device)
        logits = self._m(**inputs).logits[:, -1, :]
        false_id = self._tok.convert_tokens_to_ids("no")
        true_id = self._tok.convert_tokens_to_ids("yes")
        yes_no = torch.stack([logits[:, false_id], logits[:, true_id]], dim=1)
        return torch.nn.functional.softmax(yes_no, dim=1)[:, 1].float().cpu().tolist()

    def rerank(self, query: str, documents: list[str]) -> Ranking:
        t0 = time.perf_counter()
        try:
            self._load()
            torch = _torch()
            scores: list[float] = []
            with torch.no_grad():
                for i in range(0, len(documents), self.batch_size):
                    batch = documents[i : i + self.batch_size]
                    if self.protocol == "qwen3":
                        scores.extend(self._qwen3_scores(query, batch, torch))
                    else:
                        enc = self._tok(
                            [query] * len(batch), batch, padding=True, truncation=True,
                            max_length=self.max_length, return_tensors="pt",
                        ).to(self.device)
                        logits = self._m(**enc).logits
                        col = logits[:, -1] if logits.shape[-1] > 1 else logits.squeeze(-1)
                        scores.extend(col.float().cpu().tolist())
            return Ranking(scores=scores, model=self.model,
                           latency_ms=(time.perf_counter() - t0) * 1000)
        except Exception as e:  # noqa: BLE001
            return Ranking([], self.model, (time.perf_counter() - t0) * 1000,
                           error=f"{type(e).__name__}: {e}")

    def observed_device(self) -> str:
        try:
            return str(next(self._m.parameters()).device) if self._m is not None else "unloaded"
        except Exception:  # noqa: BLE001
            return "unknown"

    def placement_observed(self) -> dict:
        observed = self.observed_device()
        return {
            "placement_requested": self.device_requested,
            "placement_observed": "gpu" if observed.startswith("cuda") else observed,
            "gpu_fraction": 1.0 if observed.startswith("cuda") else 0.0,
        }
