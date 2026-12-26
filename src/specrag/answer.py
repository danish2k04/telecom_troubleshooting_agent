"""Turn retrieved sections into a prompt that makes an LLM answer only from them, with citations.

The model must cite sections as [§9.2.5]. The "§" matters: the spec itself contains reference
brackets such as "TS 38.331 [12]", and "[12]" would also look like section 12.
"""

import http.client
import json
import re
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass

from specrag.search import Hit, Searcher

NOT_FOUND = "NOT FOUND IN THE PROVIDED SECTIONS"

SYSTEM_PROMPT = f"""You answer questions about a 3GPP specification using ONLY the sources \
given in the user's message.

Rules:
1. Use only facts that are stated in the sources. Do not add background knowledge.
2. After every claim, cite the section it comes from in the form [§9.2.5]. Cite only sections \
that appear in the sources.
3. If the sources do not contain the answer, reply with exactly: {NOT_FOUND}
4. Be concise: at most about 120 words, no introduction."""


def format_sources(hits: Sequence[Hit]) -> str:
    """The retrieved sections, each headed by its citation label: [§9.2.5] Paging (part 1/2)."""
    blocks = []
    for hit in hits:
        c = hit.chunk
        part = f" (part {c.part}/{c.n_parts})" if c.n_parts > 1 else ""
        blocks.append(f"[§{c.section}] {c.title}{part}\n{c.text}")
    return "\n\n".join(blocks)


def build_messages(question: str, hits: Sequence[Hit]) -> list[dict[str, str]]:
    """The chat messages to send to the model: a system message and one user message."""
    if not question.strip():
        raise ValueError("The question is empty")
    if not hits:
        raise ValueError("There are no sources to answer from")
    user = f"Sources:\n\n{format_sources(hits)}\n\nQuestion: {question.strip()}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


# ---------- checking the citations in an answer ----------

SECTION_RE = re.compile(r"(?:[0-9]+|[A-Z])(?:\.[0-9]+[a-zA-Z]?)*")  # 4.3.1.1, 16.3.3a, A.1, A
CITATION_RE = re.compile(r"\[§([^\[\]]*)\]")  # [§9.2.5] or [§9.2.5, §6.5]
CITATION_SEPARATORS = re.compile(r"[;,/]|\band\b|\bor\b")  # [§9.2.5 or §6.5], [§9.2.5/§6.5]


@dataclass(frozen=True)
class CitationReport:
    cited: tuple[str, ...]  # every section the answer cites, in order, without repeats
    unknown: tuple[str, ...]  # cited sections that were NOT among the sources: fabricated
    refused: bool  # the model said the sources do not contain the answer
    contradictory: bool = False  # it answered AND also wrote the refusal phrase somewhere
    unparsed: tuple[str, ...] = ()  # citation items that are not a section number: not checked

    @property
    def problems(self) -> list[str]:
        """What is wrong with the answer, in words. Empty means: nothing to complain about."""
        found = []
        if self.unknown:
            found.append(f"cites sections it was not given: {', '.join(self.unknown)}")
        if self.unparsed:
            found.append(f"has citations that could not be read: {', '.join(self.unparsed)}")
        if self.contradictory:
            found.append("gives an answer but also says the answer is not in the sources")
        if not self.refused and not self.cited:
            found.append("makes claims but cites no section")
        return found

    @property
    def ok(self) -> bool:
        return not self.problems


def is_refusal(answer: str) -> bool:
    """Did the model say it cannot answer? Tolerates case, a trailing full stop and quotes."""
    return answer.strip().strip("\"'*").upper().startswith(NOT_FOUND)


def parse_citations(answer: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(sections cited as [§...], citation items that are not a section number).

    Both are in order of first appearance. An item such as "see also 6.5" is reported as
    unparsed instead of being dropped, so a made-up section cannot hide inside it.
    """
    found: dict[str, None] = {}  # a dict keeps order and drops repeats
    unparsed: dict[str, None] = {}
    for inner in CITATION_RE.findall(answer):
        for item in CITATION_SEPARATORS.split(inner):
            section = item.strip().lstrip("§").strip().rstrip(".").strip()
            if not section:
                continue
            if SECTION_RE.fullmatch(section):
                found[section] = None
            else:
                unparsed[section] = None
    return tuple(found), tuple(unparsed)


def cited_sections(answer: str) -> tuple[str, ...]:
    """The sections cited as [§...] in the answer, in order of first appearance."""
    return parse_citations(answer)[0]


def check_citations(answer: str, hits: Sequence[Hit]) -> CitationReport:
    """Compare the sections the answer cites with the sections it was given."""
    given = {hit.chunk.section for hit in hits}
    cited, unparsed = parse_citations(answer)
    refused = is_refusal(answer)
    return CitationReport(
        cited=cited,
        unknown=tuple(s for s in cited if s not in given),
        refused=refused,
        # It both says "not found" and gives an answer: the phrase in a normal answer, or a
        # refusal that still cites sections.
        contradictory=(not refused and NOT_FOUND in answer.upper()) or (refused and bool(cited)),
        unparsed=unparsed,
    )


# ---------- talking to the model (Ollama, running on this computer) ----------

OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.1:8b"
CONTEXT_TOKENS = 8192  # Ollama silently cuts off prompts longer than its context window
TIMEOUT_SECONDS = 300  # a local model on a laptop can take a while on the first request


class LLMError(ValueError):
    """The model could not be reached or gave no usable answer. The message says what to do."""


def chat(
    messages: Sequence[dict[str, str]],
    model: str = DEFAULT_MODEL,
    base_url: str = OLLAMA_URL,
    timeout: float = TIMEOUT_SECONDS,
) -> str:
    """Send the messages to Ollama and return the model's reply text."""
    if not base_url.startswith(("http://", "https://")):
        raise ValueError(f"The Ollama address must start with http:// or https://: {base_url!r}")
    payload = {
        "model": model,
        "messages": list(messages),
        "stream": False,  # one complete reply instead of a stream of pieces
        "options": {"temperature": 0, "num_ctx": CONTEXT_TOKENS},  # temperature 0: repeatable
    }
    request = urllib.request.Request(
        base_url.rstrip("/") + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.load(response)
    except urllib.error.HTTPError as err:
        if err.code == 404:
            raise LLMError(
                f"Ollama does not have the model {model!r}. Download it once with: "
                f"ollama pull {model}"
            ) from err
        raise LLMError(f"Ollama answered HTTP {err.code}: {_error_detail(err)}") from err
    except urllib.error.URLError as err:
        raise LLMError(
            f"Could not reach Ollama at {base_url}. Is it installed and running? "
            f"Install it from https://ollama.com/download, then check with: ollama list"
        ) from err
    except (TimeoutError, OSError, http.client.HTTPException) as err:
        raise LLMError(f"The request to Ollama failed or timed out ({err!r})") from err
    except json.JSONDecodeError as err:
        raise LLMError("Ollama sent a reply that is not valid JSON") from err
    message = body.get("message") if isinstance(body, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise LLMError("Ollama returned an empty answer")
    return content.strip()


def _error_detail(err: urllib.error.HTTPError) -> str:
    """Ollama explains errors as {"error": "..."}; fall back to the raw text."""
    raw = err.read().decode("utf-8", errors="replace")
    try:
        return str(json.loads(raw).get("error", raw))
    except (json.JSONDecodeError, AttributeError):
        return raw.strip() or err.reason


# ---------- the whole chain: search, prompt, model, citation check ----------


@dataclass(frozen=True)
class Answer:
    question: str
    text: str  # what the model wrote
    hits: tuple[Hit, ...]  # the sections it was given, best first
    report: CitationReport
    model: str


def answer_question(
    searcher: Searcher,
    question: str,
    k: int = 5,
    model: str = DEFAULT_MODEL,
    base_url: str = OLLAMA_URL,
    method: str = "hybrid",
    whole_sections: bool = False,
) -> Answer:
    """Retrieve k sections, ask the model, and check its citations.

    By default each section is given as its best part; see Searcher.sources for whole_sections.
    """
    hits = tuple(searcher.sources(question, k=k, method=method, whole_sections=whole_sections))
    text = chat(build_messages(question, hits), model=model, base_url=base_url)
    return Answer(question, text, hits, check_citations(text, hits), model)


def format_answer(answer: Answer) -> str:
    """The answer, then the sections that were retrieved (* marks the ones it cited)."""
    cited = set(answer.report.cited)
    lines = [answer.text, "", "Sections retrieved (* = cited in the answer):"]
    for hit in answer.hits:
        mark = "*" if hit.chunk.section in cited else " "
        lines.append(f"  {mark} §{hit.chunk.section} {hit.chunk.title}")
    return "\n".join(lines)
