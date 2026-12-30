"""Read-only tests of what `discovery` learns from a live server, on both backends.

They run `probe_server`, which `detect` calls for each URL, and leave out the search for installs on disk.
"""
import pytest

from sd_backend_client import BackendKind, FindingCode, connect_to_backend
from sd_backend_client.api.comfyui_webservice import ComfyModelType
from sd_backend_client.discovery.detected_backend import DetectedServer
from sd_backend_client.discovery.server_probe import probe_server

pytestmark = pytest.mark.integration


def _probe(url: str) -> tuple[DetectedServer, set[FindingCode]]:
    """The server found at `url` with no credentials, and its finding codes."""
    server = probe_server(url, connect_to_backend)
    assert server is not None, f'nothing was detected at {url}'
    return server, {finding.code for finding in server.findings}


def test_probe_comfyui(comfy_service, comfy_url):
    """A ComfyUI server's versions are read, and it gets a finding only for a problem it has."""
    server, codes = _probe(comfy_url)
    system = comfy_service.get_system_stats()
    assert server.kind == BackendKind.COMFYUI
    assert server.version == system.system.comfyui_version
    assert server.pytorch_version == system.system.pytorch_version
    assert server.python_version == system.system.python_version
    has_models = bool(comfy_service.get_sd_checkpoints() or comfy_service.get_models(ComfyModelType.DIFFUSION_MODEL))
    assert (FindingCode.NO_MODELS in codes) == (not has_models)
    if any(device.type != 'cpu' for device in system.devices):
        assert FindingCode.CPU_ONLY_TORCH not in codes


def test_probe_webui(auth_enforced, api_url, service):
    """A WebUI server that needs no login is recognized, and `NO_MODELS` matches its checkpoint list."""
    if auth_enforced:
        pytest.skip('The server enforces --api-auth; test_probe_webui_requiring_a_login covers it.')
    server, codes = _probe(api_url)
    assert server.kind == BackendKind.WEBUI
    assert codes == (set() if service.get_models() else {FindingCode.NO_MODELS})


def test_probe_webui_requiring_a_login(auth_enforced, api_url):
    """A WebUI started with `--api-auth` is reported as needing a login, with no kind."""
    if not auth_enforced:
        pytest.skip('The server was not started with --api-auth.')
    server, codes = _probe(api_url)
    assert server.kind is None
    assert codes == {FindingCode.AUTH_REQUIRED}
