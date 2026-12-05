"""ONNX Runtime execution-provider selection.

The list comes from, in order: the ``providers=[...]`` argument, the
``LINGUONNX_ONNX_PROVIDERS`` variable (comma-separated, or ``auto``), then
:data:`PREFERRED_PROVIDERS` intersected with what the installed
``onnxruntime`` offers. A requested provider that the runtime lacks is dropped
with a warning, and ``CPUExecutionProvider`` is always appended.

GPU providers come from the ``onnxruntime`` build (``onnxruntime-gpu``,
``-rocm``, ``-directml``). Never install two of these builds together: they
share one import namespace.
"""
import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import onnxruntime

LOG = logging.getLogger(__name__)

#: A provider is either a name or a ``(name, options)`` pair.
ProviderSpec = Union[str, Tuple[str, Dict[str, Any]]]

CPU_PROVIDER = "CPUExecutionProvider"

#: Environment variable holding a comma-separated provider list, or ``auto``.
PROVIDERS_ENV_VAR = "LINGUONNX_ONNX_PROVIDERS"

#: Auto-detection order, best first.
PREFERRED_PROVIDERS: List[str] = [
    "CUDAExecutionProvider",  # NVIDIA
    "ROCMExecutionProvider",  # AMD
    "MIGraphXExecutionProvider",  # AMD
    "DmlExecutionProvider",  # DirectML (Windows)
    "CoreMLExecutionProvider",  # Apple
    "OpenVINOExecutionProvider",  # Intel
    CPU_PROVIDER,
]

#: Default options for a provider requested by bare name.
PROVIDER_OPTIONS: Dict[str, Dict[str, Any]] = {
    "CUDAExecutionProvider": {"cudnn_conv_algo_search": "HEURISTIC"},
}


def available_providers() -> List[str]:
    """Providers offered by the installed ONNX Runtime build."""
    return list(onnxruntime.get_available_providers())


def _name(provider: ProviderSpec) -> str:
    return provider[0] if isinstance(provider, tuple) else provider


def _with_options(provider: ProviderSpec) -> ProviderSpec:
    """Attach the default options of a provider given by bare name."""
    if isinstance(provider, tuple):
        return provider
    options = PROVIDER_OPTIONS.get(provider)
    return (provider, dict(options)) if options else provider


def _from_env() -> Optional[Sequence[str]]:
    raw = os.environ.get(PROVIDERS_ENV_VAR, "").strip()
    if not raw or raw.lower() == "auto":
        return None
    return [p.strip() for p in raw.split(",") if p.strip()]


def resolve_providers(
        providers: Optional[Sequence[ProviderSpec]] = None,
) -> List[ProviderSpec]:
    """Providers to run a session with: names or ``(name, options)`` pairs.

    Filtered to what the runtime offers, and always containing
    ``CPUExecutionProvider``.
    """
    if providers is None:
        providers = _from_env()

    available = available_providers()
    if providers is None:
        resolved = [_with_options(p) for p in PREFERRED_PROVIDERS if p in available]
    else:
        resolved = []
        for provider in providers:
            if _name(provider) in available:
                resolved.append(_with_options(provider))
            else:
                LOG.warning(
                    f"'{_name(provider)}' is not available in this onnxruntime "
                    f"build (available: {available}), skipping it. Install the "
                    f"matching onnxruntime package to enable it."
                )

    if not any(_name(p) == CPU_PROVIDER for p in resolved):
        resolved.append(CPU_PROVIDER)

    LOG.debug(f"onnxruntime execution providers: {[_name(p) for p in resolved]}")
    return resolved


def _warn_on_provider_fallback(
        requested: Sequence[ProviderSpec],
        session: "onnxruntime.InferenceSession",
) -> None:
    """Warn when the first requested provider fell back silently.

    onnxruntime does not raise when a provider fails to initialise (a CUDA
    build that lacks ``libcublasLt``); it uses the next provider.
    """
    actual = list(session.get_providers())
    requested_first = _name(requested[0])
    if requested_first not in actual:
        LOG.warning(
            f"requested onnxruntime provider '{requested_first}' is not "
            f"active for this session; falling back to "
            f"'{actual[0] if actual else 'unknown'}' (active providers: {actual})"
        )


def make_session(
        model_path: Any,
        providers: Optional[Sequence[ProviderSpec]] = None,
        sess_options: Optional["onnxruntime.SessionOptions"] = None,
) -> "onnxruntime.InferenceSession":
    """Create an ``InferenceSession`` on the resolved execution providers."""
    resolved = resolve_providers(providers)
    session = onnxruntime.InferenceSession(
        str(model_path),
        sess_options=sess_options or onnxruntime.SessionOptions(),
        providers=resolved,
    )
    _warn_on_provider_fallback(resolved, session)
    return session
