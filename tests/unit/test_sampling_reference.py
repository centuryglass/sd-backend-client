"""The public sampler and scheduler lookups resolve every name the recorded servers use.

`test_sampling_data.py` checks the data itself; this file checks the API a client calls with names from discovery.
"""
import subprocess
import sys
from typing import Any

import pytest

from sd_backend_client import A1111Webservice, Backend, BackendKind, ComfyUiWebservice, find_sampler, find_scheduler, \
    sampling_reference
from sd_backend_client.api.shared_data.sampler_names import SAMPLER_WEBUI_NAMES, SCHEDULER_WEBUI_NAMES
from sd_backend_client.reference.sampling_records import derived_tags
from sd_backend_client.reference.sampling_reference import data_dir, load_records

from .recorded_replay import recordings, replay

ALL_RECORDINGS = recordings('webui') + recordings('comfyui')


def _backend(recording: dict[str, Any]) -> Backend:
    service = (ComfyUiWebservice('http://127.0.0.1:8188', live_progress=False)
               if recording['meta']['backend'] == 'comfyui' else A1111Webservice('http://127.0.0.1:7860'))
    replay(service, recording)
    return service


@pytest.mark.parametrize('recording', ALL_RECORDINGS)
def test_recorded_options_resolve_and_have_descriptions(recording):
    """Every sampler and scheduler a recorded server lists finds its record, which gives it its description."""
    backend = _backend(recording)
    for options, find in ((backend.list_samplers(), find_sampler), (backend.list_schedulers(), find_scheduler)):
        assert options
        for option in options:
            record = find(option.name, backend.kind)
            assert record is not None, option.name
            assert option.description == record.summary != ''
            assert find(option.name) is record
            if option.display_name is not None:
                assert find(option.display_name, backend.kind) is record


@pytest.mark.parametrize('table, find', [(SAMPLER_WEBUI_NAMES, find_sampler), (SCHEDULER_WEBUI_NAMES, find_scheduler)])
def test_shared_and_webui_names_find_one_record_on_either_backend(table, find):
    """Both names of a sampler or scheduler that `sampler_names` translates work whichever backend is given."""
    for shared_name, webui_name in table.items():
        record = find(shared_name)
        assert record is not None, shared_name
        for name in (shared_name, webui_name):
            assert find(name, BackendKind.WEBUI) is record
            assert find(name, BackendKind.COMFYUI) is record


def test_backend_limits_the_lookup_to_what_it_has():
    """A sampler or scheduler only the other API has is not found, and neither is an unknown name."""
    assert find_sampler('dpmpp_2m_sde_gpu', BackendKind.COMFYUI) is find_sampler('dpmpp_2m_sde_gpu') is not None
    assert find_sampler('dpmpp_2m_sde_gpu', BackendKind.WEBUI) is None
    assert find_sampler('Restart', BackendKind.WEBUI) is find_sampler('Restart') is not None
    assert find_sampler('Restart', BackendKind.COMFYUI) is None
    assert find_scheduler('Automatic', BackendKind.COMFYUI) is None
    assert find_sampler('no_such_sampler') is None
    assert find_scheduler('no_such_scheduler') is None


@pytest.mark.parametrize('find, name', [(find_sampler, 'Restart'), (find_scheduler, 'Automatic')])
@pytest.mark.parametrize('backend', ['webui', 'comfyui', ''])
def test_lookups_reject_a_backend_string(find, name, backend):
    """A backend that isn't a `BackendKind` raises a `ValueError`, so a string can't quietly find nothing."""
    with pytest.raises(ValueError, match='must be a BackendKind'):
        find(name, backend)


def test_webui_lookup_searches_every_fork():
    """A name only one WebUI fork lists is found: reForge's and Forge Neo's names for one record differ."""
    record = find_sampler('Euler Ancestral CFG++', BackendKind.WEBUI)
    assert record is not None and record.id == 'euler_ancestral_cfg_pp'
    assert find_sampler('Euler a CFG++', BackendKind.WEBUI) is record


def test_records_carry_derived_tags():
    """A record's `tags` holds the tags its file lists, then the ones its own values give it."""
    reference, files = sampling_reference(), load_records()
    for records, unmerged in ((reference.samplers, files.samplers), (reference.schedulers, files.schedulers)):
        for record_id, record in records.items():
            assert record.tags == unmerged[record_id].tags + derived_tags(unmerged[record_id])
            assert set(record.tags) <= set(reference.tags)
    assert reference.samplers['euler_ancestral'].tags == ('stochastic',)
    # The override that makes it stochastic on WebUI doesn't count toward the record's own tags.
    assert reference.samplers['dpm_adaptive'].convergent
    assert 'stochastic' not in reference.samplers['dpm_adaptive'].tags


def test_bundled_data_is_package_data():
    """The records load through importlib.resources, from wherever the package is installed."""
    directory = data_dir()
    for kind in ('samplers', 'schedulers'):
        assert any(entry.name.endswith('.toml') for entry in directory.joinpath(kind).iterdir()), kind
    for name in ('sources', 'tags', 'families', 'variants', 'pairings', 'notes'):
        assert directory.joinpath(f'{name}.toml').is_file(), name


def test_import_loads_nothing():
    """Importing the package doesn't read the reference data; the first lookup does."""
    code = ('import sd_backend_client\n'
            'from sd_backend_client.reference.sampling_reference import sampling_reference\n'
            'assert sampling_reference.cache_info().currsize == 0\n'
            'sd_backend_client.find_sampler("euler")\n'
            'assert sampling_reference.cache_info().currsize == 1\n')
    subprocess.run([sys.executable, '-c', code], check=True)
