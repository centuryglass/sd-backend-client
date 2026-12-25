"""Probes one URL for a running backend, and gathers what the server says about whether it can generate.

`backend_detector.detect` chooses the URLs and links the servers found to installs.
"""
from pathlib import Path
from typing import Callable, Optional, Sequence, TypeAlias

from pydantic import ValidationError

from sd_backend_client.api.comfyui.comfyui_types import SystemStatResponse
from sd_backend_client.api.comfyui_webservice import ComfyModelType, ComfyUiWebservice
from sd_backend_client.api.shared_data.backend import Backend
from sd_backend_client.discovery.detected_backend import DetectedServer, Finding, FindingCode
from sd_backend_client.errors import AuthError, SDBackendError, UnexpectedResponseError

ConnectFunction: TypeAlias = Callable[[str], Backend]


def probe_server(url: str, connect: ConnectFunction) -> Optional[DetectedServer]:
    """Classify the server at `url` and gather findings about it, or return `None` if nothing answers there.

    Once `connect` has recognized the server, a request that fails only leaves out what it would have told. A ComfyUI
    server whose `/system_stats` can't be read isn't asked for its models, so an unresponsive one costs one timeout.
    """
    try:
        backend = connect(url)
    except UnexpectedResponseError:
        return DetectedServer(url=url, kind=None, findings=[Finding(FindingCode.API_DISABLED, {'url': url})])
    except AuthError:
        return DetectedServer(url=url, kind=None, findings=[Finding(FindingCode.AUTH_REQUIRED, {'url': url})])
    except SDBackendError:
        return None
    try:
        server = DetectedServer(url=url, kind=backend.kind)
        if isinstance(backend, ComfyUiWebservice):
            try:
                stats = backend.get_system_stats()
            except (SDBackendError, ValidationError, ValueError):
                return server
            _apply_system_stats(server, stats)
        if _lists_no_models(backend):
            server.findings.append(Finding(FindingCode.NO_MODELS, {'url': url}))
        return server
    finally:
        disconnect = getattr(backend, 'disconnect', None)
        if callable(disconnect):
            disconnect()


def _apply_system_stats(server: DetectedServer, stats: SystemStatResponse) -> None:
    """Fill in a ComfyUI server's versions, `argv` and install path, and add `CPU_ONLY_TORCH` if it applies."""
    system = stats.system
    server.version = system.comfyui_version
    server.pytorch_version = system.pytorch_version
    server.python_version = system.python_version
    server.argv = list(system.argv)
    main_py = argv_main_py(server.argv)
    if main_py is not None and main_py.is_absolute():
        server.install_path = main_py.parent
    # The devices decide, since DirectML runs on a GPU with a `+cpu` torch. `--cpu` hides the GPU from any build.
    on_cpu = bool(stats.devices) and all(device.type == 'cpu' for device in stats.devices)
    if on_cpu and ('+cpu' in system.pytorch_version or '--cpu' not in server.argv):
        server.findings.append(Finding(FindingCode.CPU_ONLY_TORCH, {'torch_version': system.pytorch_version,
                                                                    'url': server.url}))


def _lists_no_models(backend: Backend) -> bool:
    """Whether the server answered that it has no models to generate with. False if it couldn't be asked.

    ComfyUI's diffusion models count, as they do for an install, and are requested only when it lists no checkpoints.
    """
    try:
        if backend.list_checkpoints():
            return False
        return not (isinstance(backend, ComfyUiWebservice) and backend.get_models(ComfyModelType.DIFFUSION_MODEL))
    except (SDBackendError, ValidationError, ValueError, TypeError):
        return False


def argv_main_py(argv: Sequence[str]) -> Optional[Path]:
    """Return the `main.py` path in a ComfyUI server's command line, if it has one."""
    return next((Path(arg) for arg in argv if arg.endswith('main.py')), None)
