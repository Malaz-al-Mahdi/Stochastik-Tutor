import pytest

from stochastik_tutor.pipeline import build_tutor
from stochastik_tutor.schemas import Chunk, TutorRequest
from stochastik_tutor.topics import BLOCKS, filter_chunks, get_block


def test_filter_keeps_only_block_lectures_and_own_notes():
    chunks = [Chunk("v3-f8", "Bayes", "a", 3, 8), Chunk("v20-f14", "Regression", "b", 20, 14),
              Chunk("notiz", "eigene Notiz", "c")]
    assert [c.id for c in filter_chunks(chunks, "bedingt")] == ["v3-f8", "notiz"]
    assert len(filter_chunks(chunks, "")) == 3


def test_unknown_block_is_an_error():
    with pytest.raises(ValueError):
        get_block("kombinatorik-xyz")


def test_blocks_have_unique_keys():
    assert len({b.key for b in BLOCKS}) == len(BLOCKS)


def test_tutor_with_topic_only_cites_that_block():
    tutor = build_tutor(topic="bedingt")
    response = tutor.respond(TutorRequest("Was ist ein Erwartungswert?"))
    assert all(s.chunk.lecture in get_block("bedingt").lectures for s in response.sources)
