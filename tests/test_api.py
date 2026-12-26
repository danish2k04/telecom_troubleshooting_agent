import json

import pytest
from fastapi.testclient import TestClient

from helpers import CHUNKS, FakeModel, FakeOllama
from specrag import cli
from specrag.api import MAX_QUESTION_CHARS, create_app
from specrag.chunk import search_text
from specrag.embed import embed_passages
from specrag.search import Searcher


@pytest.fixture
def searcher():
    model = FakeModel()
    return Searcher(CHUNKS, embed_passages(model, [search_text(c) for c in CHUNKS]), model)


@pytest.fixture
def ollama():
    fake = FakeOllama()
    yield fake
    fake.stop()


@pytest.fixture
def client(searcher, ollama):
    return TestClient(create_app(searcher, model="m:1", ollama_url=ollama.url))


def reply(ollama, text):
    ollama.body = json.dumps({"message": {"role": "assistant", "content": text}})


def test_health_says_which_spec_is_loaded(client):
    assert client.get("/health").json() == {
        "status": "ok",
        "spec": "38.300",
        "version": "j50",
        "chunks": 3,
    }


def test_search_returns_the_best_sections_with_their_text(client):
    body = client.post("/search", json={"question": "paging", "k": 2}).json()
    assert body["question"] == "paging"
    assert body["results"][0]["section"] == "2" and len(body["results"]) == 2
    first = body["results"][0]
    assert first["title"] == "Paging" and "RRC_INACTIVE" in first["text"]
    assert first["cited"] is None  # only /ask knows what was cited


@pytest.mark.parametrize("method", ["hybrid", "bm25", "vector"])
def test_search_passes_the_requested_method_to_the_searcher(searcher, ollama, method):
    seen = []
    original = searcher.search
    searcher.search = lambda *a, **kw: (seen.append(kw["method"]), original(*a, **kw))[1]
    client = TestClient(create_app(searcher, ollama_url=ollama.url))
    assert client.post("/search", json={"question": "paging", "method": method}).status_code == 200
    assert seen == [method]


def test_search_method_is_checked(client):
    assert client.post("/search", json={"question": "x", "method": "magic"}).status_code == 422
    bm25 = client.post("/search", json={"question": "paging", "method": "bm25"})
    assert bm25.status_code == 200


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "x" * (MAX_QUESTION_CHARS + 1)},
        {"question": "paging", "k": 0},
        {"question": "paging", "k": 21},
        {"question": 5},
        {},
    ],
)
def test_search_rejects_bad_requests(client, payload):
    assert client.post("/search", json=payload).status_code == 422


def test_a_question_without_words_is_a_client_error_not_a_crash(client):
    response = client.post("/search", json={"question": "?!?"})
    assert response.status_code == 422 and "searchable words" in response.json()["detail"]


def test_ask_returns_answer_citations_and_marks_cited_sources(client, ollama):
    reply(ollama, "The network pages the UE [§2].")
    body = client.post("/ask", json={"question": "paging", "k": 2}).json()
    assert body["answer"] == "The network pages the UE [§2]."
    assert body["cited"] == ["2"] and body["refused"] is False and body["warnings"] == []
    assert body["model"] == "m:1"
    assert {s["section"]: s["cited"] for s in body["sources"]}["2"] is True
    assert [s["cited"] for s in body["sources"]].count(False) == 1


def test_ask_reports_a_refusal(client, ollama):
    reply(ollama, "NOT FOUND IN THE PROVIDED SECTIONS")
    body = client.post("/ask", json={"question": "paging", "k": 2}).json()
    assert body["refused"] is True and body["cited"] == [] and body["warnings"] == []


def test_ask_warns_about_a_citation_to_a_section_it_was_not_given(client, ollama):
    reply(ollama, "Something [§99].")
    body = client.post("/ask", json={"question": "paging", "k": 2}).json()
    assert any("99" in w for w in body["warnings"])


def test_ask_sends_the_question_to_the_model_server(client, ollama):
    reply(ollama, "x [§2]")
    client.post("/ask", json={"question": "paging", "k": 2})
    _, payload = ollama.requests[0]
    assert payload["model"] == "m:1"
    assert payload["messages"][1]["content"].endswith("Question: paging")


def test_ask_limits_k_to_what_fits_in_the_model_window(client):
    assert client.post("/ask", json={"question": "paging", "k": 11}).status_code == 422


def test_ask_says_bad_gateway_when_the_model_server_fails(client, ollama):
    ollama.status = 500
    ollama.body = json.dumps({"error": "boom"})
    response = client.post("/ask", json={"question": "paging", "k": 2})
    assert response.status_code == 502 and response.json()["detail"]


def test_ask_says_bad_gateway_when_nothing_is_listening(searcher):
    app = create_app(searcher, ollama_url="http://127.0.0.1:9")  # nothing listens on port 9
    response = TestClient(app).post("/ask", json={"question": "paging", "k": 2})
    assert response.status_code == 502


JSON = {"content-type": "application/json"}


@pytest.mark.parametrize("path", ["/search", "/ask"])
def test_a_lone_surrogate_in_the_question_is_a_422_not_a_crash(client, path):
    body = b'{"question": "RRC \\ud800 paging", "k": 3}'  # \ud800 is not text that UTF-8 can hold
    response = client.post(path, content=body, headers=JSON)
    assert response.status_code == 422  # it used to be a 500: the error reply echoed the input
    assert response.json()["detail"][0]["loc"] == ["body", "question"]


@pytest.mark.parametrize("path", ["/search", "/ask"])
def test_nan_as_k_is_a_422_not_a_crash(client, path):
    response = client.post(path, content=b'{"question": "paging", "k": NaN}', headers=JSON)
    assert response.status_code == 422


def test_a_422_says_what_is_wrong_without_echoing_the_input_back(client):
    response = client.post("/search", json={"question": "x" * 100_000})
    assert response.status_code == 422
    assert len(response.content) < 1000  # not 100 KB
    assert "xxxx" not in response.text
    detail = response.json()["detail"][0]
    assert detail["loc"] == ["body", "question"] and detail["type"] == "string_too_long"


def test_every_response_carries_basic_security_headers(client):
    for response in (client.get("/health"), client.get("/nope"), client.get("/")):
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "DENY"
        assert response.headers["referrer-policy"] == "no-referrer"


def test_the_page_has_its_content_security_policy_as_a_real_header_too(client):
    policy = client.get("/").headers["content-security-policy"]
    assert "default-src 'none'" in policy and "frame-ancestors 'none'" in policy
    assert "content-security-policy" not in client.get("/health").headers


def test_health_and_the_page_do_not_wait_for_the_worker_threads(client):
    import inspect

    from specrag import api

    routes = {r.path: r.endpoint for r in client.app.routes}
    # A long /ask keeps worker threads busy; these two run on the event loop instead.
    assert inspect.iscoroutinefunction(routes["/health"])
    assert inspect.iscoroutinefunction(routes["/"])
    assert not inspect.iscoroutinefunction(routes["/ask"])  # blocking work stays in threads
    assert api.PAGE_CSP.endswith("frame-ancestors 'none'")


def test_a_refusal_that_still_cites_is_flagged_by_the_api(client, ollama):
    reply(ollama, "NOT FOUND IN THE PROVIDED SECTIONS\n\nThe network pages the UE [§2].")
    body = client.post("/ask", json={"question": "paging"}).json()
    assert body["refused"] and body["cited"] == ["2"]
    assert any("also says the answer is not in the sources" in w for w in body["warnings"])
    assert "data.cited.length" in client.get("/").text  # and the page then shows the text


def test_unknown_routes_are_404_and_wrong_methods_405(client):
    assert client.get("/nope").status_code == 404
    assert client.get("/ask").status_code == 405


def test_serve_command_is_registered_and_listens_on_this_machine_only():
    args = cli.build_parser().parse_args(["serve", "38.300", "--version", "j50"])
    assert args.func is cli.serve
    assert (args.host, args.port) == ("127.0.0.1", 8000)


@pytest.mark.parametrize("port", ["0", "70000", "-1", "abc"])
def test_serve_rejects_a_port_that_cannot_exist(port, capsys):
    with pytest.raises(SystemExit) as info:
        cli.main(["serve", "38.300", "--version", "j50", "--port", port])
    assert info.value.code == 2
    assert "--port" in capsys.readouterr().err


def test_serve_starts_uvicorn_with_the_loaded_app(tmp_path, monkeypatch):
    import uvicorn

    from helpers import write_data

    write_data(tmp_path)
    started = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, host, port: started.update(host=host, port=port))
    argv = ["serve", "38.300", "--version", "j50", "--data-dir", str(tmp_path), "--port", "9001"]
    assert cli.main(argv) == 0
    assert started == {"host": "127.0.0.1", "port": 9001}


def test_serve_explains_a_missing_index_instead_of_a_traceback(tmp_path, capsys):
    argv = ["serve", "38.300", "--version", "j50", "--data-dir", str(tmp_path)]
    assert cli.main(argv) == 1
    assert "specrag ingest" in capsys.readouterr().err


# ---------- the web page ----------


def test_the_home_page_is_the_question_form(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert '<form id="form">' in response.text and 'id="question"' in response.text


def test_the_page_loads_nothing_from_outside_and_never_builds_html_from_text(client):
    page = client.get("/").text
    assert "http://" not in page and "https://" not in page  # no fonts, scripts or trackers
    assert "default-src 'none'" in page  # the browser enforces it as well
    for unsafe in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert unsafe not in page  # answers and spec text are shown with textContent only


def page_fonts(client):
    import re

    return re.findall(r'url\("/fonts/([^"]+)"\)', client.get("/").text)


def test_every_font_the_page_asks_for_is_served_by_this_server(client):
    names = page_fonts(client)
    assert len(names) == 8  # Inter x3, IBM Plex Sans x3, IBM Plex Mono x2
    for name in names:
        response = client.get(f"/fonts/{name}")
        assert response.status_code == 200, name
        assert response.headers["content-type"] == "font/woff2"
        assert response.content[:4] == b"wOF2"  # a real woff2 file
        assert "immutable" in response.headers["cache-control"]


@pytest.mark.parametrize(
    "path",
    ["/fonts/nope.woff2", "/fonts/..%2Findex.html", "/fonts/%2e%2e/api.py", "/fonts/../index.html",
     "/fonts/", "/fonts/inter-400.woff2/x", "/fonts/index.html"],
)
def test_only_the_listed_fonts_can_be_fetched(client, path):
    assert client.get(path).status_code in (404, 405)


def test_fonts_are_allowed_from_this_server_only(client):
    assert "font-src 'self'" in client.get("/").headers["content-security-policy"]
    assert "font-src 'self'" in client.get("/").text  # the page says the same in its <meta> tag
    assert "font-src *" not in client.get("/").text and "data:" not in client.get("/").text


def test_the_fonts_and_their_licence_ship_with_the_package():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    assert "static/fonts/*" in (root / "pyproject.toml").read_text(encoding="utf-8")
    licences = (root / "src/specrag/static/fonts/LICENSES.txt").read_text(encoding="utf-8")
    assert licences.count("SIL OPEN FONT LICENSE Version 1.1") == 3  # Inter, Plex Sans, Plex Mono


def test_the_page_keeps_the_controls_the_old_page_had(client):
    page = client.get("/").text
    for element in ('id="question"', 'id="ask"', 'id="search"', 'id="k"', 'id="result"', 'id="status"'):
        assert element in page
    assert "<option>3</option><option selected>5</option><option>8</option>" in page  # sections


def test_the_page_calls_the_endpoints_the_api_really_has(client):
    page = client.get("/").text
    for path in ('"/ask"', '"/search"'):
        assert path in page
    assert client.post("/ask", json={"question": "paging"}).status_code != 404
    assert client.post("/search", json={"question": "paging"}).status_code == 200
