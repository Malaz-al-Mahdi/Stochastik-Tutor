from stochastik_tutor.config import get_settings
from stochastik_tutor.retrieval.ingest import load_corpus
from stochastik_tutor.retrieval.retriever import BM25Retriever


def test_sample_corpus_has_slide_numbers():
    chunks = load_corpus(get_settings().data_dir)
    assert len(chunks) == 7
    assert chunks[0].citation == "Vorlesung 2, Folie 3"


def test_bayes_question_finds_bayes_slide():
    retriever = BM25Retriever(load_corpus(get_settings().data_dir))
    top = retriever.retrieve("Wie wende ich den Satz von Bayes an?", k=1)
    assert top[0].chunk.id == "v2-f9"


def test_unrelated_question_finds_nothing():
    retriever = BM25Retriever(load_corpus(get_settings().data_dir))
    assert retriever.retrieve("Mensa Speiseplan Dienstag", k=3) == []


def test_stemming_joins_word_forms():
    from stochastik_tutor.retrieval.retriever import stem

    assert stem("binomialverteilten") == stem("binomialverteilung")
    assert stem("dichte") == stem("dichten")
