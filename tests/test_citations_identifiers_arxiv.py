"""arXiv's DataCite DOIs resolve through the arXiv API, not Crossref (epoch 20261210T160147Z-76b707)."""

from research.citations.identifiers import find_identifiers, identifier_for


def test_arxiv_dois_become_arxiv_identifiers():
    assert identifier_for({"doi": "10.48550/arXiv.1803.07616"}) == "arxiv:1803.07616"
    assert identifier_for({"doi": "https://doi.org/10.48550/arxiv.2506.09849v2".split("doi.org/")[1]}) == \
        "arxiv:2506.09849"
    assert identifier_for({"doi": "10.1109/tpwrs.2026.3685506"}) == "doi:10.1109/tpwrs.2026.3685506"
    assert find_identifiers("see doi:10.48550/arXiv.2404.08471 and doi:10.1038/x1") == [
        "arxiv:2404.08471", "doi:10.1038/x1"]
