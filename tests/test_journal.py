import json
from io import StringIO

import pytest

from samvo.records import Journal
from samvo.records.capture import Capture


def test_ring_evicts_without_losing_stream_or_leaking_private_records():
    stream = StringIO()
    journal = Journal(capacity=2, max_chars=4, stream=stream)
    journal.emit(0, "setup", "module", "INFO", "a", public=True)
    cursor = journal.cursor
    journal.emit(1, "systems", "meter", "DEBUG", "скрыто")
    journal.emit(1, "systems", "meter", "INFO", "длинная", truncated=2, public=True)
    journal.emit(1, "systems", "meter", "ERROR", "b", public=True)
    lines = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert [r["text"] for r in lines] == ["a", "скры", "длин", "b"]
    assert [r["local_seq"] for r in lines] == [0, 0, 1, 2]
    assert lines[2]["truncated"] == 5
    assert journal.dropped == 2 and journal.truncated == 7
    assert journal.public_since(cursor) == lines[2:]
    assert journal.public_since(journal.cursor) == []
    cursor = journal.cursor
    journal.emit(2, "systems", "meter", "INFO", "c")
    assert journal.public_since(cursor) == []
    assert journal.records()[-1].local_seq == 0


def test_filters_and_local_numbers_are_independent_across_assignments():
    journal = Journal(min_level="DEBUG")
    journal.emit(0, "setup", "module", "TRACE", "ignored")
    for key in (0, 1, 0):
        journal.emit(
            1,
            "compute",
            "program",
            "WARNING",
            str(key),
            participant="red",
            worker=key,
            assignment_id=key,
            group="fleet",
            public=key == 0,
        )
    journal.emit(2, "systems", "meter", "CRITICAL", "later", uid=8)
    assert [r.local_seq for r in journal.records(through=1)] == [0, 0, 1]
    assert [r.text for r in journal.records(public_only=True)] == ["0", "0"]
    (record,) = journal.records(source="program", participant="red", group="fleet", worker=1)
    assert record.assignment_id == 1
    assert journal.records(worker=0, group="other") == ()
    assert journal.records(min_level="ERROR") == journal.records(uid=8)


def test_unterminated_stderr_and_fragmented_stdout_are_bounded():
    output = Capture()
    output.stdout.write("x" * 2047)
    output.stdout.write("abc\nnext\n")
    output.stderr.write("error")
    assert output.finish() == [
        ("stdout", "INFO", "x" * 2047 + "a", 2),
        ("stdout", "INFO", "next", 0),
        ("stderr", "ERROR", "error", 0),
    ]


@pytest.mark.parametrize("options", [{"capacity": 0}, {"max_chars": True}, {"min_level": "BAD"}])
def test_invalid_limits_and_levels(options):
    with pytest.raises(ValueError):
        Journal(**options)


def test_no_implicit_permission_for_truthy_strings():
    journal = Journal()
    with pytest.raises(ValueError, match="public"):
        journal.emit(0, "setup", "module", "INFO", "secret", public="false")
    assert journal.public_since(0) == []
