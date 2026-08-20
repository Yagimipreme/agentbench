"""Find models that are actually running, without being told about them.

`models.toml` is the declared set; this is the observed one. A local server is
started and stopped constantly, so the useful question at TUI-open time is not
"what did you configure" but "what can you talk to right now".
"""

from __future__ import annotations

from dataclasses import dataclass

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

    def to_spec(self, placement: str = "auto") -> dict:
        spec = {"kind": self.kind, "model": self.model, "base_url": self.base_url}
        if self.kind == "openai":
            spec["api_key_env"] = "OPENAI_API_KEY"
        # Only Ollama exposes layer placement; other backends decide for
        # themselves and would reject the kwarg.
        if self.kind == "ollama" and placement != "auto":
            spec["placement"] = placement
        return spec

    def provider(self, placement: str = "auto") -> Provider:
        return build(self.name, self.to_spec(placement))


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


def detect_all(include_configured: dict | None = None) -> list[Detected]:
    """Everything reachable now, plus anything declared in models.toml."""
    found = detect_ollama() + detect_openai_compat()
    seen = {d.name for d in found}
    for name, prov in (include_configured or {}).items():
        if name not in seen:
            found.append(
                Detected(
                    name=name,
                    kind=type(prov).__name__.replace("Provider", "").lower(),
                    model=getattr(prov, "model", name),
                    base_url=getattr(prov, "base_url", ""),
                    source="configured",
                    detail="from models.toml",
                )
            )
    return found
