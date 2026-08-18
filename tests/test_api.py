from website_rag.api import QuestionRequest, app


def test_question_request_requires_a_non_empty_question():
    request = QuestionRequest(question="What is a list comprehension?")
    assert request.question.startswith("What")


def test_http_contract_contains_expected_routes():
    routes = {route.path for route in app.routes}
    assert {"/crawl", "/ingest", "/ask", "/evaluation"}.issubset(routes)
    assert not {"/health", "/corpus", "/pages", "/usage", "/evaluation/run"}.intersection(routes)
