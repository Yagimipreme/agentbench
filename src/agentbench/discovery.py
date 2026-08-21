"""Find models that are actually running, without being told about them.

`models.toml` is the declared set; this is the observed one. A local server is
started and stopped constantly, so the useful question at TUI-open time is not
"what did you configure" but "what can you talk to right now".
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import httpx

from .providers import Provider, build

# Endpoints worth probing on a developer box. Cheap: one short GET each.
OLLAMA_DEFAULT = "http://localhost:11434"
OPENAI_COMPAT_PORTS = (8001, 8080, 1234, 5000)  # vLLM, llama.cpp, LM Studio, misc


@dataclass
class Detected:
    name: str
    kind: str
    model: str
    base_url: str
    source: str  # "detected" | "configured"
    detail: str = ""
    revision: str = ""
    spec: dict = field(default_factory=dict)

    def to_spec(self, placement: str = "auto") -> dict:
        spec = dict(self.spec) if self.spec else {"kind": self.kind, "model": self.model}
        spec.update(kind=self.kind, model=self.model)
        # Local HF backends load from the cache and take a device, not a URL.
        if self.kind.startswith("hf-"):
            if self.revision:
                spec["revision"] = self.revision
            return spec | ({"device": placement} if placement not in ("auto", "") else {})
        spec["base_url"] = self.base_url
        if self.kind == "openai":
            spec.setdefault("api_key_env", "OPENAI_API_KEY")
        # Only Ollama exposes layer placement; other backends decide for
        # themselves and would reject the kwarg.
        if self.kind == "ollama" and placement != "auto":
            spec["placement"] = placement
        return spec

    def provider(self, placement: str = "auto") -> Provider:
        return build(self.name, self.to_spec(placement))

    def as_kind(self, kind: str) -> Detected:
        """The same model, tried as a different backend.

        The probe needs this: a cached HF repo could be an embedder or a
        reranker and the directory name is only a hint, so both are attempted.
        """
        spec = dict(self.spec)
        if kind == "hf-reranker":
            for option in ("query_prefix", "doc_prefix", "pooling"):
                spec.pop(option, None)
        elif kind == "hf-embedding":
            for option in ("protocol", "instruction"):
                spec.pop(option, None)
        return replace(self, kind=kind, spec=spec)


def detect_ollama(base_url: str = OLLAMA_DEFAULT, timeout: float = 2.0) -> list[Detected]:
    try:
        r = httpx.get(f"{base_url}/api/tags", timeout=timeout)
        r.raise_for_status()
    except Exception:  # noqa: BLE001 - absence is the normal case, not an error
        return []
    out = []
    for m in r.json().get("models", []):
        details = m.get("details") or {}
        size_gb = (m.get("size") or 0) / 1e9
        out.append(
            Detected(
                name=m["name"],
                kind="ollama",
                model=m["name"],
                base_url=base_url,
                source="detected",
                detail=f"{details.get('parameter_size', '?')}, {size_gb:.1f}GB",
            )
        )
    return out


def detect_openai_compat(ports=OPENAI_COMPAT_PORTS, timeout: float = 1.0) -> list[Detected]:
    """Probe /v1/models on the usual local-server ports.

    Guarded tightly: a dev box runs unrelated things on 8080, and only a
    response that actually parses as a model list counts as a hit.
    """
    out = []
    for port in ports:
        base = f"http://localhost:{port}/v1"
        try:
            r = httpx.get(f"{base}/models", timeout=timeout)
            if r.status_code != 200:
                continue
            data = r.json()
        except Exception:  # noqa: BLE001, S112 - an unrelated service on this port is the norm
            continue
        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list):
            continue
        for m in items:
            mid = m.get("id") if isinstance(m, dict) else None
            if not mid:
                continue
            out.append(
                Detected(
                    name=f"{mid}@{port}",
                    kind="openai",
                    model=mid,
                    base_url=base,
                    source="detected",
                    detail=f"openai-compatible :{port}",
                )
            )
    return out


def _hf_snapshot_complete(snapshot: Path) -> bool:
    """Whether a cached snapshot has loadable weights and a tokenizer.

    Hugging Face leaves metadata behind before a download completes. A config
    alone is not a model; a sharded index is complete only when every referenced
    shard is present and nonempty.
    """
    if not (snapshot / "config.json").is_file():
        return False
    tokenizer = [
        snapshot / "tokenizer.json", snapshot / "tokenizer.model",
        snapshot / "spiece.model", snapshot / "vocab.json", snapshot / "vocab.txt",
    ]
    if not any(path.is_file() and path.stat().st_size for path in tokenizer):
        return False
    indexes = [snapshot / "model.safetensors.index.json", snapshot / "pytorch_model.bin.index.json"]
    for index in indexes:
        if index.is_file():
            try:
                shards = set(json.loads(index.read_text())["weight_map"].values())
            except (json.JSONDecodeError, KeyError, TypeError):
                return False
            return bool(shards) and all(
                (snapshot / shard).is_file() and (snapshot / shard).stat().st_size for shard in shards
            )
    weights = list(snapshot.glob("*.safetensors")) + list(snapshot.glob("*.bin"))
    return any(path.is_file() and path.stat().st_size for path in weights)


def detect_hf_cache(root: Path | None = None) -> list[Detected]:
    """Whatever is in the local Hugging Face cache.

    Listed WITHOUT deciding what it is. `config.json:architectures` cannot be
    trusted for this — both Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B
    declare `Qwen3ForCausalLM` because they sit on a causal backbone — so the
    role is settled by probe.py, behaviourally, not here.

    The name is used only to pick which probe to TRY FIRST, which is a
    performance choice and cannot produce a wrong verdict.
    """
    root = root or (Path.home() / ".cache" / "huggingface" / "hub")
    if not root.is_dir():
        return []
    out = []
    for d in sorted(root.glob("models--*")):
        repo = d.name.removeprefix("models--").replace("--", "/")
        snapshots = [
            config for config in sorted(d.glob("snapshots/*/config.json"))
            if _hf_snapshot_complete(config.parent)
        ]
        if not snapshots:
            continue  # metadata alone is a partial download, not a usable model
        ref = d / "refs" / "main"
        revision = ref.read_text().strip() if ref.is_file() else snapshots[-1].parent.name
        low = repo.lower()
        kind = "hf-reranker" if "rerank" in low else "hf-embedding"
        size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e9
        out.append(
            Detected(
                name=repo, kind=kind, model=repo, base_url="",
                source="detected", detail=f"hf cache, {size:.1f}GB", revision=revision,
            )
        )
    return out


def detect_all(include_configured: dict | None = None) -> list[Detected]:
    """Everything reachable now, plus anything declared in models.toml."""
    found = detect_ollama() + detect_openai_compat() + detect_hf_cache()
    by_name = {d.name: d for d in found}
    for name, prov in (include_configured or {}).items():
        # Configuration is explicit user intent, so it wins over a same-named
        # cache entry whose backend is only an initial probe-order hint.
        by_name[name] = Detected(
            name=name,
            kind=getattr(prov, "kind", type(prov).__name__.replace("Provider", "").lower()),
            model=getattr(prov, "model", name),
            base_url=getattr(prov, "base_url", ""),
            source="configured",
            detail="from models.toml",
            revision=getattr(prov, "revision", ""),
            spec=dict(getattr(prov, "spec", {})),
        )
    return list(by_name.values())
