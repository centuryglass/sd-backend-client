"""`group_samplers` and `group_schedulers` order a server's options for an advanced-mode list."""
from itertools import groupby

import pytest

from sd_backend_client import A1111Webservice, BackendOption, ComfyUiWebservice, find_sampler, find_scheduler, \
    group_samplers, group_schedulers, sampling_reference

from .recorded_replay import recordings, replay

TIERS = ['recommended', 'standard', 'experimental', 'legacy']


def _options(*names: str) -> list[BackendOption]:
    return [BackendOption(name=name) for name in names]


def _layout(groups) -> list[tuple[str, str, list[str]]]:
    return [(group.category, group.label, [option.name for option in group.options]) for group in groups]


def test_samplers_group_by_family_under_their_category():
    """Families sharing a category sit together, best tier first at every level, with unknown names last."""
    names = ('my_sampler', 'ddim', 'dpmpp_2m_sde', 'heun', 'euler_ancestral', 'dpmpp_2m', 'lms', 'lcm', 'euler')
    assert _layout(group_samplers(_options(*names))) == [
        ('first_order', 'Euler', ['euler', 'euler_ancestral']),
        ('first_order', 'LCM', ['lcm']),
        ('first_order', 'DDIM', ['ddim']),
        ('multistep', 'DPM++ 2M', ['dpmpp_2m', 'dpmpp_2m_sde']),
        ('multistep', 'LMS', ['lms']),
        ('single_step', 'Heun', ['heun']),
        ('other', 'Other', ['my_sampler']),
    ]


def test_schedulers_group_by_category():
    """Schedulers group by their own category, whose label is the header."""
    names = ('Mine', 'automatic', 'normal', 'cosine', 'exponential', 'karras', 'simple')
    assert _layout(group_schedulers(_options(*names))) == [
        ('noise_shaped', 'Noise-Shaped', ['karras', 'exponential', 'cosine']),
        ('basic', 'Basic', ['normal', 'simple']),
        ('automatic', 'Automatic', ['automatic']),
        ('other', 'Other', ['Mine']),
    ]


def test_nothing_to_group():
    """No options give no groups, not even `other`."""
    assert not group_samplers([]) and not group_schedulers([])


@pytest.mark.parametrize('recording', recordings('webui') + recordings('comfyui'))
def test_recorded_lists_are_grouped_whole_and_in_order(recording):
    """Each recorded server's options all land in one group, by tier, with each category's groups together."""
    service = (ComfyUiWebservice('http://127.0.0.1:8188', live_progress=False)
               if recording['meta']['backend'] == 'comfyui' else A1111Webservice('http://127.0.0.1:7860'))
    replay(service, recording)
    for options, group, find in ((service.list_samplers(), group_samplers, find_sampler),
                                 (service.list_schedulers(), group_schedulers, find_scheduler)):
        groups = group(options)
        assert sorted(option.name for entry in groups for option in entry.options) == \
            sorted(option.name for option in options)
        for entry in groups:
            ranks = [TIERS.index(find(option.name).tier) for option in entry.options]
            assert ranks == sorted(ranks), entry.label
        categories = [category for category, _ in groupby(groups, key=lambda entry: entry.category)]
        assert len(categories) == len(set(categories))
        assert set(categories) <= set(sampling_reference().categories) - {'other'}
        assert find(groups[0].options[0].name).tier == 'recommended'
