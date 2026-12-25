"""`resolve_sampler` applies a record's overrides, and reports a value only where every case that fits agrees."""
from itertools import product
from typing import get_args

import pytest

from sd_backend_client import BackendKind, resolve_sampler, sampling_reference
from sd_backend_client.reference.record_base import WEBUI_FORKS, ModelFamily, Scope, expand_backends

WEBUI, COMFYUI = BackendKind.WEBUI, BackendKind.COMFYUI


@pytest.mark.parametrize('scope, case, holds', [
    ({}, ('comfyui', 'sd15', ()), True),
    ({'backends': ['webui']}, ('reforge', 'sd15', ()), True),
    ({'backends': ['webui']}, ('comfyui', 'sd15', ()), False),
    ({'base_models': ['sdxl', 'flux']}, ('forge', 'flux', ()), True),
    ({'base_models': ['sdxl', 'flux']}, ('forge', 'sd15', ()), False),
    ({'model_kinds': ['distilled']}, ('forge', 'sd15', ('distilled', 'flow')), True),
    ({'model_kinds': ['distilled']}, ('forge', 'sd15', ()), False),
])
def test_scope_holds(scope, case, holds):
    """A scope holds in a case when each field it sets does."""
    assert Scope.model_validate(scope).holds(*case) is holds


def test_ignored_scheduler_follows_the_backend():
    """UniPC follows the scheduler on ComfyUI. On WebUI that depends on the fork, so it varies."""
    comfyui = resolve_sampler('uni_pc', COMFYUI)
    assert not comfyui.ignores and not comfyui.varies
    webui = resolve_sampler('uni_pc', WEBUI, 'sd15')
    assert not webui.ignores and webui.varies == {'ignores'}


def test_override_changes_convergence_and_tags():
    """DPM adaptive adds noise on every WebUI fork that has it and none on ComfyUI, and its tags follow."""
    webui, comfyui = resolve_sampler('dpm_adaptive', WEBUI), resolve_sampler('dpm_adaptive', COMFYUI)
    assert webui.convergent is False and 'stochastic' in webui.tags
    assert comfyui.convergent is True and 'stochastic' not in comfyui.tags
    assert 'ignores_steps' in webui.tags and 'ignores_steps' in comfyui.tags


def test_assigned_tags_are_kept():
    """Tags a record's file lists come first."""
    assert resolve_sampler('uni_pc', COMFYUI).tags == ('low_step_counts',)


def test_name_narrows_the_forks():
    """A name only Forge Neo lists settles what the shared name leaves varying between it and reForge."""
    reforge = resolve_sampler('Euler Ancestral CFG++', WEBUI)
    assert (reforge.cfg.min, reforge.cfg.max) == (None, 2.0) and 'cfg' not in reforge.varies
    neo = resolve_sampler('Euler a CFG++', WEBUI)
    assert 'cfg' not in neo.varies and (neo.cfg.min, neo.cfg.max) == (1.0, 2.0)
    assert 'cfg' in resolve_sampler('Euler CFG++', WEBUI).varies
    etas = [next(entry.binding.name for entry in resolved.settings if entry.setting.id == 'eta')
            for resolved in (reforge, neo)]
    assert etas == ['euler_ancestral_cfg_pp_eta', 'eta_ancestral']


def test_unknown_model_kind_varies_and_a_known_one_settles():
    """The Turbo samplers' step and CFG ranges hold only with a distilled model."""
    name = sampling_reference().samplers['dpmpp_2m_turbo'].names.reforge[0]
    unknown = resolve_sampler(name, WEBUI)
    assert unknown.varies >= {'steps', 'cfg'} and unknown.steps is None
    distilled = resolve_sampler(name, WEBUI, model_kinds=['distilled'])
    assert (distilled.steps.min, distilled.steps.max) == (1, 4) and not distilled.varies & {'steps', 'cfg'}
    neither = resolve_sampler(name, WEBUI, model_kinds=())
    assert neither.steps is None and not neither.varies & {'steps', 'cfg'}


@pytest.mark.parametrize('name, base_model, expected', [
    ('DPM++ 2M', None, 'karras'),
    ('Euler', 'sd15', 'uniform'),
    ('Euler', 'flux', None),
    ('Euler', None, None),
])
def test_automatic_scheduler(name, base_model, expected):
    """Automatic runs the sampler's own scheduler, else a fallback that differs on Forge Neo with newer models."""
    resolved = resolve_sampler(name, WEBUI, base_model)
    assert resolved.automatic_scheduler == expected
    assert ('automatic_scheduler' in resolved.varies) is (expected is None)


def test_comfyui_has_no_automatic_scheduler():
    """ComfyUI has no Automatic choice, so nothing varies."""
    resolved = resolve_sampler('dpmpp_2m', COMFYUI)
    assert resolved.automatic_scheduler is None and not resolved.varies


def test_settings_list_every_possible_binding():
    """A setting the forks expose differently has no single binding, and one the backend lacks is left out."""
    webui = {entry.setting.id: entry for entry in resolve_sampler('uni_pc', WEBUI).settings}
    assert webui['order'].binding is None
    assert [binding.name for binding in webui['order'].possible_bindings] == ['uni_pc_order']
    assert not resolve_sampler('uni_pc', COMFYUI).settings
    [eta] = [entry for entry in resolve_sampler('euler_ancestral', WEBUI).settings if entry.setting.id == 'eta']
    assert eta.binding is not None and eta.possible_bindings == (eta.binding,)


def test_notes_cover_the_cases_that_fit():
    """Notes scoped to another backend are left out, and shared notes are included."""
    reference = sampling_reference()
    assert resolve_sampler('euler_cfg_pp', COMFYUI).notes.count(reference.notes['cfg_pp_scale']) == 1
    for record in reference.samplers.values():
        for name in record.names.comfyui:
            assert all('comfyui' in expand_backends(note.backends) for note in resolve_sampler(name, COMFYUI).notes)


def test_settled_values_match_every_fork():
    """For every sampler and model, a settled value equals the value in each case it covers, whatever the fork."""
    overrides = [(record, override) for record in sampling_reference().samplers.values()
                 for override in record.overrides]
    for (record, override), fork, family, kinds in product(overrides, WEBUI_FORKS, get_args(ModelFamily),
                                                           ((), ('distilled',))):
        if not override.holds(fork, family, kinds):
            continue
        for name in record.names.on(fork):
            resolved = resolve_sampler(name, WEBUI, family, kinds)
            for field in set(override.set_fields()) - resolved.varies:
                assert getattr(resolved, field) == getattr(override, field), (name, field)


def test_unknown_sampler_resolves_to_none():
    """No record, or none on this backend, gives None."""
    assert resolve_sampler('no_such_sampler', WEBUI) is None
    assert resolve_sampler('dpmpp_2m_sde_gpu', WEBUI) is None


@pytest.mark.parametrize('model', [{'base_model': 'sd1.5'}, {'model_kinds': ['turbo']}, {'model_kinds': 'distilled'}])
def test_unknown_model_names_raise(model):
    """A misspelled family or kind raises, since it would match no scope."""
    with pytest.raises(ValueError, match='model'):
        resolve_sampler('euler', WEBUI, **model)
