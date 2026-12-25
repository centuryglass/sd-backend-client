"""The bundled sampler and scheduler reference data loads, links up and covers every name the recorded servers use.

The schema is `sd_backend_client/reference/sampling_records.py` and the cross-record checks are in
`scripts/sampling_data.py`; this file runs them, and checks the data against `fixtures/recorded/` so a new recording
with an unknown sampler or scheduler fails here.
"""
import dataclasses
import json

import pytest
from pydantic import ValidationError

from sd_backend_client.api.shared_data.sampler_names import SAMPLER_WEBUI_NAMES, SCHEDULER_WEBUI_NAMES
from sd_backend_client.reference.sampling_records import DERIVED_TAG_RULES, SamplerEquivalent, SamplerOverride, \
    SamplerRecord, SamplingPairing, SamplingSetting, SamplingTag, SchedulerRecord, SettingBinding, derived_tags
from sd_backend_client.reference.record_base import SERVERS, ReferenceDataError, Scope, UsageNote, expand_backends
from sd_backend_client.reference.sampling_reference import SamplingReference, load_records

from .recorded_replay import RECORDED_DIR
from .script_import import load_script

DRAFTED_SAMPLER = {'id': 'x', 'label': 'X', 'summary': 'S.', 'description': 'D.', 'research_status': 'drafted',
                   'tier': 'standard', 'family': 'euler', 'convergent': True, 'model_calls_per_step': 1}
# The fork each recorded WebUI fixture comes from is its file's stem.
WEBUI_FIXTURES = ('a1111', 'forge', 'reforge', 'forge_neo')


sampling_data = load_script('sampling_data')


@pytest.fixture(scope='module', name='data')
def fixture_data():
    """Every record, loaded once."""
    return load_records()


def _recorded_names(kind: str) -> list[tuple[str, str]]:
    """(backend, name) for every name the recorded servers list. `kind` is 'samplers' or 'schedulers'."""
    names = []
    for path in sorted(RECORDED_DIR.glob('*.json')):
        responses = json.loads(path.read_text(encoding='utf-8'))['responses']
        if '/object_info' in responses:
            option = 'sampler_name' if kind == 'samplers' else 'scheduler'
            names.extend(('comfyui', name)
                         for name in responses['/object_info']['KSampler']['input']['required'][option][0])
        endpoint = f'/sdapi/v1/{kind}'
        if endpoint in responses:
            assert path.stem in WEBUI_FIXTURES, path.stem
            names.extend((path.stem, entry['name']) for entry in responses[endpoint])
    return names


def _with(data: SamplingReference, samplers=None, schedulers=None, pairings=None) -> SamplingReference:
    """`data` with some records or pairings replaced or added."""
    return dataclasses.replace(data, samplers={**data.samplers, **(samplers or {})},
                               schedulers={**data.schedulers, **(schedulers or {})},
                               pairings={**data.pairings, **(pairings or {})})


def test_every_file_loads(data):
    """Every file parses into its model, and the data covers each record kind."""
    assert data.samplers and data.schedulers and data.tags


@pytest.mark.parametrize('check', ['reference_errors', 'tag_errors', 'category_errors', 'backend_errors',
                                   'overlap_errors', 'variant_errors', 'tier_errors', 'status_errors', 'text_errors',
                                   'name_collision_errors'])
def test_cross_record_checks_pass(data, check):
    """Each cross-record check in `scripts/sampling_data.py` finds nothing."""
    assert getattr(sampling_data, check)(data) == []


@pytest.mark.parametrize('kind', ['samplers', 'schedulers'])
def test_recorded_names_have_records(data, kind):
    """Every sampler and scheduler name in the recorded fixtures belongs to a record, under the fork that lists it."""
    known = {(backend, name) for record in getattr(data, kind).values()
             for backend in SERVERS for name in record.names.on(backend)}
    assert sorted(set(_recorded_names(kind)) - known) == []


@pytest.mark.parametrize('kind, table', [('samplers', SAMPLER_WEBUI_NAMES), ('schedulers', SCHEDULER_WEBUI_NAMES)])
def test_shared_name_tables_agree_with_records(data, kind, table):
    """Each `sampler_names` pair is one record's ComfyUI name and a name A1111 or a Forge-family server lists."""
    for shared_name, webui_name in table.items():
        records = [record for record in getattr(data, kind).values() if shared_name in record.names.comfyui]
        assert len(records) == 1, shared_name
        webui_names = {name for fork in WEBUI_FIXTURES for name in records[0].names.on(fork)}
        assert webui_name in webui_names, shared_name


def test_unknown_references_are_reported(data):
    """Unknown families, traits, shared notes, equivalent settings and pairing samplers are reported."""
    base = data.samplers['euler_ancestral']
    sampler = base.model_copy(update={
        'family': 'nope', 'variant_traits': ('nope_trait',),
        'usage': base.usage.model_copy(update={'shared_notes': ('nope_note',)}),
        'equivalents': (SamplerEquivalent(sampler='euler', settings={'nope_setting': 1}),)})
    pairing = SamplingPairing.model_validate({'sampler': 'nope_sampler', 'scheduler': 'karras',
                                              'sources': ['ays_paper']})
    errors = '\n'.join(sampling_data.reference_errors(
        _with(data, samplers={'euler_ancestral': sampler}, pairings={'bad': pairing})))
    for unknown in ('"nope"', '"nope_trait"', '"nope_note"', '"nope_setting"', '"nope_sampler"'):
        assert unknown in errors


def test_scope_on_an_unlisted_backend_is_reported(data):
    """A note or setting binding naming a fork that doesn't list the record is reported; `webui` is always allowed."""
    record = data.samplers['euler_comfy']
    usage = record.usage.model_copy(update={
        'notes': (UsageNote(id='n', text='T.', backends=('forge_neo',)),
                  UsageNote(id='w', text='T.', backends=('webui',))),
        'settings': (SamplingSetting(id='s', label='S', type='float',
                                     backends={'comfyui': SettingBinding(name='s', node='SamplerX')}),)})
    changed = record.model_copy(update={'usage': usage})
    errors = sampling_data.backend_errors(_with(data, samplers={'euler_comfy': changed}))
    assert errors == ['samplers/euler_comfy: usage.notes names forge_neo, which does not list this record',
                      'samplers/euler_comfy: setting "s" names comfyui, which does not list this record',
                      'samplers/euler_comfy: setting "s" names node SamplerX, which is not in names.comfyui_nodes']


def test_overlapping_overrides_of_one_field_are_reported(data):
    """Two overrides that can hold in one case may not set the same field; disjoint scopes or fields may."""
    overrides = (SamplerOverride(backends=('webui',), convergent=False),
                 SamplerOverride(backends=('reforge',), convergent=True),
                 SamplerOverride(backends=('comfyui',), convergent=True),
                 SamplerOverride(backends=('reforge',), cfg={'max': 2.0}))
    sampler = data.samplers['euler'].model_copy(update={'overrides': overrides})
    assert sampling_data.overlap_errors(_with(data, samplers={'euler': sampler})) == [
        'samplers/euler: overrides 0 and 1 overlap and both set convergent']


def test_duplicate_variant_traits_are_reported(data):
    """Two samplers in one family with the same set of traits are reported."""
    copy = data.samplers['euler_ancestral_cfg_pp'].model_copy(update={'id': 'copy', 'variant_traits': ('cfg_pp',
                                                                                                         'ancestral')})
    errors = sampling_data.variant_errors(_with(data, samplers={'copy': copy}))
    assert errors == ['samplers/copy: same family and variant traits as samplers/euler_ancestral_cfg_pp']


@pytest.mark.parametrize('first, second, overlaps', [
    ({}, {'backends': ['comfyui']}, True),
    ({'backends': ['webui']}, {'backends': ['reforge']}, True),
    ({'backends': ['webui']}, {'backends': ['comfyui']}, False),
    ({'base_models': ['sdxl']}, {'base_models': ['sd15']}, False),
    ({'base_models': ['sdxl']}, {'model_kinds': ['distilled']}, True),
])
def test_scope_overlap(first, second, overlaps):
    """Scopes overlap unless some field rules out every shared case; an empty field covers everything."""
    assert Scope.model_validate(first).overlaps(Scope.model_validate(second)) is overlaps


def test_webui_scope_expands_to_every_fork():
    """`webui` stands for the four WebUI forks, and an empty scope for every backend."""
    assert expand_backends(('webui',)) == {'a1111', 'forge', 'reforge', 'forge_neo'}
    assert expand_backends(()) == set(SERVERS)


def test_setting_binding_prefers_the_fork():
    """A fork's own binding wins over `webui`, which covers only WebUI forks."""
    setting = SamplingSetting(id='eta', label='Eta', type='float',
                              backends={'webui': SettingBinding(name='eta_ancestral', shared=True),
                                        'reforge': SettingBinding(name='own_eta')})
    assert setting.binding('a1111') == SettingBinding(name='eta_ancestral', shared=True)
    assert setting.binding('reforge') == SettingBinding(name='own_eta')
    assert setting.binding('comfyui') is None
    with pytest.raises(ValidationError):
        SettingBinding(node='SamplerX')


def test_hand_listed_derived_tag_is_reported(data):
    """A record listing a derived tag by hand is reported."""
    sampler = data.samplers['euler'].model_copy(update={'tags': ('stochastic',)})
    errors = sampling_data.tag_errors(_with(data, samplers={'euler': sampler}))
    assert any('"stochastic" is derived' in error for error in errors)


def test_mismatched_categories_are_reported(data):
    """A category with no label for its kind is reported, and so is a label for an unknown category."""
    categories = {**data.categories, 'nope': data.categories['basic']}
    del categories['multistep']
    assert sampling_data.category_errors(dataclasses.replace(data, categories=categories)) == [
        'categories.toml: no sampler category "multistep"', 'categories.toml: "nope" is not a scheduler category']


def test_unsourced_tier_is_reported(data):
    """A tier other than `standard` without tier_sources is reported."""
    sampler = SamplerRecord.model_validate({**DRAFTED_SAMPLER, 'id': 'euler', 'tier': 'recommended'})
    errors = sampling_data.tier_errors(_with(data, samplers={'euler': sampler}))
    assert errors == ['samplers/euler: tier "recommended" needs tier_sources']


def test_derived_tags_have_rules(data):
    """`tags.toml`'s derived tags and `DERIVED_TAG_RULES` name the same tags."""
    assert {tag_id for tag_id, tag in data.tags.items() if tag.derived} == set(DERIVED_TAG_RULES)


def test_derived_tags_follow_traits():
    """A record's traits give it the matching derived tags, and an average cost replaces the typical one."""
    sampler = SamplerRecord.model_validate({**DRAFTED_SAMPLER, 'convergent': False, 'model_calls_per_step': 2,
                                            'usage': {'requires': 'distilled', 'ignores': ['steps']}})
    assert derived_tags(sampler) == ('stochastic', 'slower_steps', 'needs_distilled_model', 'ignores_steps')
    cheap = SamplerRecord.model_validate({**DRAFTED_SAMPLER, 'model_calls_per_step': 2,
                                          'average_model_calls_per_step': 1.0, 'usage': {'made_for': 'distilled'}})
    assert derived_tags(cheap) == ('for_distilled_models',)
    scheduler = SchedulerRecord.model_validate({'id': 'x', 'label': 'X', 'usage': {'requires': 'flow'}})
    assert derived_tags(scheduler) == ('needs_flow_model',)


def test_drafted_record_needs_classification_but_not_how_it_works():
    """Past `stub`, a sampler needs its traits and tier; `how_it_works` stays optional."""
    SamplerRecord.model_validate(DRAFTED_SAMPLER)
    for missing in ('tier', 'family', 'convergent', 'model_calls_per_step', 'description'):
        with pytest.raises(ValidationError, match=missing):
            SamplerRecord.model_validate({key: value for key, value in DRAFTED_SAMPLER.items() if key != missing})
    with pytest.raises(ValidationError, match='category'):
        SchedulerRecord.model_validate({'id': 'x', 'label': 'X', 'summary': 'S.', 'description': 'D.',
                                        'research_status': 'drafted', 'tier': 'standard'})


@pytest.mark.parametrize('record', [
    {'variant_traits': ['ancestral', 'ancestral']},
    {'overrides': [{'backends': ['comfyui']}]},
    {'overrides': [{'backends': ['vlad']}]},
])
def test_sampler_rejects_bad_structure(record):
    """Traits don't repeat, an override sets something, and scopes name known backends."""
    with pytest.raises(ValidationError):
        SamplerRecord.model_validate({'id': 'x', 'label': 'X', **record})


def test_only_automatic_has_fallbacks():
    """`fallbacks` belongs to the `automatic` category."""
    fallbacks = [{'scheduler': 'uniform'}]
    SchedulerRecord.model_validate({'id': 'x', 'label': 'X', 'category': 'automatic', 'fallbacks': fallbacks})
    with pytest.raises(ValidationError):
        SchedulerRecord.model_validate({'id': 'x', 'label': 'X', 'category': 'basic', 'fallbacks': fallbacks})


@pytest.mark.parametrize('usage', [{'steps': {}}, {'steps': {'min': 8, 'max': 4}}, {'cfg': {'min': 2.0, 'max': 1.0}},
                                   {'ignores': ['seed']}, {'requires': 'lora'}, {'made_for': 'lora'}])
def test_usage_rejects_bad_values(usage):
    """Ranges need an end and an order, and `ignores`, `requires` and `made_for` take fixed values."""
    with pytest.raises(ValidationError):
        SamplerRecord.model_validate({'id': 'x', 'label': 'X', 'usage': usage})


def test_usage_notes_are_single_lines_with_known_scopes():
    """A note is one line, and its scopes take fixed values."""
    UsageNote.model_validate({'id': 'n', 'text': 'Text.', 'base_models': ['sdxl'], 'backends': ['forge_neo'],
                              'model_kinds': ['distilled']})
    for bad in ({'text': 'two\nlines'}, {'text': 'T.', 'model_kinds': ['video']}, {'text': 'T.', 'base_models': ['x']},
                {'text': 'T.', 'backends': ['forge_classic']}):
        with pytest.raises(ValidationError):
            UsageNote.model_validate({'id': 'n', **bad})


def test_tags_need_a_target():
    """A tag applies to at least one record kind."""
    with pytest.raises(ValidationError):
        SamplingTag.model_validate({'label': 'T', 'summary': 'S.', 'applies_to': []})


def test_usage_accepts_structured_guidance():
    """A full sampler validates: ranges, ignored parameters, settings, scoped notes, overrides and equivalents."""
    sampler = SamplerRecord.model_validate({
        'id': 'x', 'label': 'X',
        'usage': {'made_for': 'distilled', 'ignores': ['scheduler'], 'steps': {'min': 4, 'max': 8},
                  'cfg': {'max': 2.0}, 'automatic_scheduler': 'karras', 'shared_notes': ['cfg_pp_scale'],
                  'settings': [{'id': 'eta', 'label': 'Eta', 'type': 'float', 'range': [0, 1],
                                'backends': {'webui': {'name': 'eta_ancestral', 'shared': True},
                                             'reforge': {'ignored_names': ['x_eta'], 'default': 0.5},
                                             'comfyui': {'name': 'eta', 'node': 'SamplerX'}}}],
                  'notes': [{'id': 'n', 'text': 'T.', 'backends': ['webui']}]},
        'overrides': [{'model_kinds': ['distilled'], 'steps': {'min': 1, 'max': 4}}],
        'equivalents': [{'sampler': 'y', 'settings': {'eta': 0.0}, 'scheduler': 'turbo', 'backends': ['reforge']}]})
    assert sampler.usage.steps is not None and sampler.usage.steps.max == 8
    assert sampler.overrides[0].set_fields() == ('steps',)


@pytest.mark.parametrize('update', [{'label': ' X'}, {'description': 'word ' * 151}])
def test_text_tiers_apply(update):
    """The shared text-tier limits hold for sampling records."""
    with pytest.raises(ValidationError):
        SchedulerRecord.model_validate({'id': 'x', 'label': 'X', **update})


def test_verified_and_text_problems_are_reported(data):
    """A verified record with open questions and no source, and an em dash, are reported."""
    sampler = SamplerRecord.model_validate({**DRAFTED_SAMPLER, 'id': 'euler', 'research_status': 'verified',
                                            'summary': 'Fast — and steady.', 'open_questions': ['Q?']})
    reference = _with(data, samplers={'euler': sampler})
    assert sampling_data.status_errors(reference) == ['samplers/euler: verified, but has open_questions',
                                                      'samplers/euler: verified, but has no non-tutorial source']
    assert sampling_data.text_errors(reference) == ["samplers/euler: contains '—'; use ASCII hyphens"]


def test_load_errors_list_every_failing_file(tmp_path):
    """A broken tag, an unreadable sources file and a misnamed record are all listed in one error."""
    for folder in ('samplers', 'schedulers'):
        (tmp_path / folder).mkdir()
    for name in ('families.toml', 'variants.toml', 'pairings.toml', 'notes.toml'):
        (tmp_path / name).write_text('', encoding='utf-8')
    (tmp_path / 'sources.toml').write_text('not toml [', encoding='utf-8')
    (tmp_path / 'tags.toml').write_text('[bad]\nlabel = "Bad"\n', encoding='utf-8')
    (tmp_path / 'samplers' / 'renamed.toml').write_text('id = "other"\nlabel = "Other"\n', encoding='utf-8')
    with pytest.raises(ReferenceDataError) as raised:
        load_records(tmp_path)
    for expected in ('sources.toml', 'tags.toml [bad]', 'samplers/renamed.toml'):
        assert expected in str(raised.value)
