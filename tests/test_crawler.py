from website_rag.crawler import normalize_url


def test_normalize_url_removes_fragments_and_trailing_slash():
    assert normalize_url("HTTPS://Docs.Python.org/3/tutorial/#loops") == "https://docs.python.org/3/tutorial"


def test_normalize_url_keeps_query_parameters():
    assert normalize_url("https://example.com/path/?q=1") == "https://example.com/path?q=1"
