"""The bundled sampler and scheduler reference data loads, links up and covers every name the recorded servers use.

The schema is `sd_backend_client/reference/sampling_records.py` and the cross-record checks are in
`scripts/sampling_data.py`; this file runs them, and checks the data against `fixtures/recorded/` so a new recording
with an unknown sampler or scheduler fails here.
"""
import json

import pytest
from pydantic import ValidationError

from sd_backend_client.api.shared_data.sampler_names import SAMPLER_WEBUI_NAMES, SCHEDULER_WEBUI_NAMES
from sd_backend_client.reference.sampling_records import DERIVED_TAG_RULES, SamplerRecord, SchedulerRecord, \
    TagRecord, UsageNote, derived_tags
from sd_backend_client.reference.record_base import ReferenceDataError
from sd_backend_client.reference.sampling_reference import SamplingReference, load_records

from .recorded_replay import RECORDED_DIR
from .script_import import load_script

DRAFTED_SAMPLER = {'id': 'x', 'label': 'X', 'summary': 'S.', 'description': 'D.', 'research_status': 'drafted',
                   'tier': 'standard', 'family': 'x', 'category': 'first_order', 'convergent': True,
                   'model_calls_per_step': 1}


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
            backend = 'webui' if path.stem == 'a1111' else 'forge'
            names.extend((backend, entry['name']) for entry in responses[endpoint])
    return names


def _with(data: SamplingReference, samplers=None, schedulers=None) -> SamplingReference:
    """`data` with some records replaced or added."""
    return SamplingReference({**data.samplers, **(samplers or {})}, {**data.schedulers, **(schedulers or {})},
                             data.tags, data.sources)


def test_every_file_loads(data):
    """Every file parses into its model, and the data covers each record kind."""
    assert data.samplers and data.schedulers and data.tags


@pytest.mark.parametrize('check', ['reference_errors', 'tag_errors', 'link_errors', 'family_errors', 'tier_errors',
                                   'status_errors', 'text_errors', 'name_collision_errors'])
def test_cross_record_checks_pass(data, check):
    """Each cross-record check in `scripts/sampling_data.py` finds nothing."""
    assert getattr(sampling_data, check)(data) == []


@pytest.mark.parametrize('kind', ['samplers', 'schedulers'])
def test_recorded_names_have_records(data, kind):
    """Every sampler and scheduler name in the recorded fixtures belongs to a record."""
    known = {(backend, name) for record in getattr(data, kind).values()
             for backend in ('webui', 'forge', 'comfyui') for name in getattr(record.names, backend)}
    assert sorted(set(_recorded_names(kind)) - known) == []


@pytest.mark.parametrize('kind, table', [('samplers', SAMPLER_WEBUI_NAMES), ('schedulers', SCHEDULER_WEBUI_NAMES)])
def test_shared_name_tables_agree_with_records(data, kind, table):
    """Each `sampler_names` pair is one record's ComfyUI name and a name A1111 or a Forge-family server lists."""
    for shared_name, webui_name in table.items():
        records = [record for record in getattr(data, kind).values() if shared_name in record.names.comfyui]
        assert len(records) == 1, shared_name
        assert webui_name in records[0].names.webui + records[0].names.forge, shared_name


def test_one_sided_pairing_is_reported(data):
    """A sampler suggesting a scheduler that doesn't suggest it back is reported."""
    sampler = SamplerRecord.model_validate({'id': 'euler', 'label': 'Euler',
                                            'usage': {'suggested_schedulers': [{'id': 'karras'}]}})
    errors = sampling_data.link_errors(_with(data, samplers={'euler': sampler}))
    assert any('samplers/euler' in error and '"karras"' in error for error in errors)


def test_variant_family_mismatch_is_reported(data):
    """A variant whose family differs from its base's is reported."""
    base = SamplerRecord.model_validate({**DRAFTED_SAMPLER, 'id': 'euler', 'family': 'euler'})
    variant = SamplerRecord.model_validate({**DRAFTED_SAMPLER, 'id': 'euler_ancestral', 'family': 'heun',
                                            'variant_of': 'euler', 'variant_kinds': ['ancestral']})
    errors = sampling_data.family_errors(_with(data, samplers={'euler': base, 'euler_ancestral': variant}))
    assert any('samplers/euler_ancestral' in error for error in errors)


def test_hand_listed_derived_tag_is_reported(data):
    """A record listing a derived tag by hand is reported."""
    sampler = data.samplers['euler'].model_copy(update={'tags': ('stochastic',)})
    errors = sampling_data.tag_errors(_with(data, samplers={'euler': sampler}))
    assert any('"stochastic" is derived' in error for error in errors)


def test_unsourced_tier_is_reported(data):
    """A tier other than `standard` without tier_sources is reported."""
    sampler = SamplerRecord.model_validate({**DRAFTED_SAMPLER, 'id': 'euler', 'tier': 'recommended'})
    errors = sampling_data.tier_errors(_with(data, samplers={'euler': sampler}))
    assert errors == ['samplers/euler: tier "recommended" needs tier_sources']


def test_derived_tags_have_rules(data):
    """`tags.toml`'s derived tags and `DERIVED_TAG_RULES` name the same tags."""
    assert {tag_id for tag_id, tag in data.tags.items() if tag.derived} == set(DERIVED_TAG_RULES)


def test_derived_tags_follow_traits():
    """A record's traits give it the matching derived tags."""
    sampler = SamplerRecord.model_validate({**DRAFTED_SAMPLER, 'convergent': False, 'model_calls_per_step': 2,
                                            'usage': {'requires': 'distilled', 'ignores': ['steps']}})
    assert derived_tags(sampler) == ('stochastic', 'slower_steps', 'needs_distilled_model', 'ignores_steps')
    scheduler = SchedulerRecord.model_validate({'id': 'x', 'label': 'X', 'usage': {'requires': 'flow'}})
    assert derived_tags(scheduler) == ('needs_flow_model',)


def test_drafted_record_needs_classification_but_not_how_it_works():
    """Past `stub`, a sampler needs its traits and tier; `how_it_works` stays optional."""
    SamplerRecord.model_validate(DRAFTED_SAMPLER)
    for missing in ('tier', 'family', 'category', 'convergent', 'model_calls_per_step', 'description'):
        with pytest.raises(ValidationError, match=missing):
            SamplerRecord.model_validate({key: value for key, value in DRAFTED_SAMPLER.items() if key != missing})
    with pytest.raises(ValidationError, match='category'):
        SchedulerRecord.model_validate({'id': 'x', 'label': 'X', 'summary': 'S.', 'description': 'D.',
                                        'research_status': 'drafted', 'tier': 'standard'})


@pytest.mark.parametrize('update', [{'variant_of': 'euler'}, {'variant_kinds': ['ancestral']}])
def test_variant_fields_are_set_together(update):
    """`variant_of` and `variant_kinds` are both set or both empty."""
    with pytest.raises(ValidationError):
        SamplerRecord.model_validate({'id': 'x', 'label': 'X', **update})


@pytest.mark.parametrize('usage', [{'steps': {}}, {'steps': {'min': 8, 'max': 4}}, {'cfg': {'min': 2.0, 'max': 1.0}},
                                   {'ignores': ['seed']}, {'requires': 'lora'}])
def test_usage_rejects_bad_values(usage):
    """Ranges need an end and an order, and `ignores` and `requires` take fixed values."""
    with pytest.raises(ValidationError):
        SamplerRecord.model_validate({'id': 'x', 'label': 'X', 'usage': usage})


def test_usage_notes_are_single_lines_with_known_scopes():
    """A note is one line, and its scopes take fixed values."""
    UsageNote.model_validate({'id': 'n', 'text': 'Text.', 'base_models': ['sdxl'], 'backends': ['comfyui'],
                              'contexts': ['img2img']})
    for bad in ({'text': 'two\nlines'}, {'text': 'T.', 'contexts': ['video']}, {'text': 'T.', 'base_models': ['x']}):
        with pytest.raises(ValidationError):
            UsageNote.model_validate({'id': 'n', **bad})


def test_tags_need_a_target():
    """A tag applies to at least one record kind."""
    with pytest.raises(ValidationError):
        TagRecord.model_validate({'label': 'T', 'summary': 'S.', 'applies_to': []})


def test_usage_accepts_structured_guidance():
    """A full `usage` table validates: ranges, ignored parameters, pairings, settings and scoped notes."""
    sampler = SamplerRecord.model_validate({'id': 'x', 'label': 'X', 'usage': {
        'requires': 'distilled', 'ignores': ['scheduler'], 'steps': {'min': 4, 'max': 8}, 'cfg': {'max': 2.0},
        'suggested_schedulers': [{'id': 'sgm_uniform', 'note': 'N.'}],
        'settings': [{'id': 'eta', 'label': 'Eta', 'names': {'comfyui': 'eta'}, 'type': 'float', 'range': [0, 1]}],
        'notes': [{'id': 'n', 'text': 'T.', 'contexts': ['inpaint']}]}})
    assert sampler.usage.steps is not None and sampler.usage.steps.max == 8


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
    (tmp_path / 'sources.toml').write_text('not toml [', encoding='utf-8')
    (tmp_path / 'tags.toml').write_text('[bad]\nlabel = "Bad"\n', encoding='utf-8')
    (tmp_path / 'samplers' / 'renamed.toml').write_text('id = "other"\nlabel = "Other"\n', encoding='utf-8')
    with pytest.raises(ReferenceDataError) as raised:
        load_records(tmp_path)
    for expected in ('sources.toml', 'tags.toml [bad]', 'samplers/renamed.toml'):
        assert expected in str(raised.value)
