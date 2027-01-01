from researchagent.training.build_pairs import paper_pairs


def test_paper_pairs():
    paper = {
        "full_text": {"paragraphs": [["BERT is used as encoder.", "The BERT encoder is frozen."], ["We thank all."]]},
        "qas": {
            "question": ["Which encoder is used?", "Unanswerable?"],
            "answers": [
                {"answer": [{"evidence": ["BERT is used as encoder.", "FLOAT SELECTED: Table 1"]}]},
                {"answer": [{"evidence": []}]},
            ],
        },
    }
    assert paper_pairs(paper, n_negatives=1) == [
        {"query": "Which encoder is used?", "pos": ["BERT is used as encoder."], "neg": ["The BERT encoder is frozen."]}
    ]
