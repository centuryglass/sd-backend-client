"""`scripts/issues.py` sorts open issues into index.md sections by their state and kind labels.

The allowed combinations are AGENTS.md, "Tracking open work"; an issue outside them goes under "Uncategorized".
"""
import pytest

from .script_import import load_script

issues = load_script('issues')


def issue(number: int, *labels: str) -> dict:
    """An open issue in `gh`'s JSON shape, with the given label names."""
    return {'number': number, 'title': f'Issue {number}', 'state': 'OPEN',
            'labels': [{'name': label} for label in labels]}


@pytest.mark.parametrize('labels, section', [
    (('ready',), 'ready'),
    (('needs planning', 'documentation'), 'needs planning'),
    (('someday',), 'someday'),
    (('bug',), 'bug'),
    (('bug', 'ready'), 'ready'),
    (('bug', 'needs planning'), 'needs planning'),
    (('project',), 'project'),
    (('project', 'needs planning'), 'needs planning'),
])
def test_allowed_combinations_get_a_section(labels, section):
    """Each allowed state and kind combination lands in its state's section, or its kind's when it has no state."""
    assert issues.section_of(issue(1, *labels)) == section


@pytest.mark.parametrize('labels', [
    (),
    ('documentation',),
    ('ready', 'someday'),
    ('bug', 'project', 'needs planning'),
    ('bug', 'someday'),
    ('project', 'ready'),
    ('project', 'someday'),
])
def test_disallowed_combinations_are_uncategorized(labels):
    """A missing state, two states or kinds, or a state the kind doesn't allow has no section."""
    assert issues.section_of(issue(1, *labels)) is None


def test_index_lists_uncategorized_issues_first():
    """index.md puts mislabeled issues before every section, and marks empty sections."""
    index = issues.index_markdown([issue(2, 'ready'), issue(3, 'enhancement')], closed_count=0)
    headings = [line for line in index.splitlines() if line.startswith('## ')]
    assert headings == ['## Uncategorized', *(f'## {heading}' for _, heading in issues.SECTIONS)]
    uncategorized = index.split('## Uncategorized')[1].split('## ready')[0]
    assert '#3' in uncategorized and '#2' not in uncategorized
    assert '#2' in index.split('## ready')[1].split('## bug')[0]
    assert '_none_' in index.split('## someday')[1]


def test_index_omits_uncategorized_when_every_issue_is_labeled():
    """With no mislabeled issue, index.md has no "Uncategorized" section."""
    assert '## Uncategorized' not in issues.index_markdown([issue(2, 'someday')], closed_count=0)
