"""Retrieval engine for the Oil & Gas Safety Document Assistant (v2).

Passages are always quoted from the loaded documents with citations.
An optional AI summary can be generated ONLY from the retrieved passages.
"""
import io
import ipaddress
import re
import socket
import time
from collections import Counter
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SAMPLE_NAME = "SAMPLE SOP-V101 (illustrative, fictional)"

SAMPLE_TEXT = """ILLUSTRATIVE SAMPLE ONLY - fictional procedure for demonstration, not a real plant document. SOP-V101: Operation of Three-Phase Separator V-101. This procedure covers normal operation, sampling and emergency response for separator V-101.

Normal operating limits. Normal operating pressure is 18 to 22 bar gauge. The high pressure alarm PAH-101 is set at 24 bar gauge. The high-high pressure trip PAHH-101 at 26 bar gauge closes the inlet shutdown valve XV-101. Operating temperature is 45 to 60 degrees Celsius. The liquid level in the oil compartment is normally 40 to 60 percent.

Sampling requirements. Before sampling, obtain a permit to work from the shift supervisor. Required PPE: flame-resistant coveralls, safety glasses with side shields, chemical-resistant gloves, safety boots, and a personal H2S monitor. Sample only from the designated sample point SP-3 using the closed-loop sampling kit. Never open the sample valve more than a quarter turn.

Response to high pressure alarm. If PAH-101 alarms, confirm the reading on the local gauge, check that the outlet valve is open, reduce inlet flow by partially closing the inlet control valve, and inform the control room. If pressure continues to rise toward 26 bar gauge, do not bypass the trip. The inlet shutdown valve will close automatically. After a trip, a root-cause check must be completed before restart, and the shift supervisor must approve the restart in writing.

Response to H2S alarm. If the H2S alarm sounds at 10 ppm, put on escape breathing apparatus, move upwind to the muster point, and report to the control room. Do not return to the area until the HSE officer has declared it clear.
"""

# Small oil-and-gas safety glossary used to expand questions (lexical, not embeddings).
GLOSSARY = {
    "ppe": "protective equipment gloves glasses coveralls boots helmet",
    "wear": "ppe protective equipment",
    "trip": "shutdown",
    "shutdown": "trip",
    "restart": "startup start-up",
    "startup": "restart",
    "permit": "ptw work",
    "ptw": "permit work",
    "hazop": "hazard operability study",
    "sds": "safety data sheet",
    "msds": "safety data sheet",
    "evacuate": "muster assembly",
    "evacuation": "muster assembly",
    "emergency": "alarm evacuation muster",
    "leak": "release spill",
    "spill": "leak release",
    "fire": "flame ignition extinguisher",
    "toxic": "h2s poisonous",
    "limit": "threshold maximum minimum setpoint",
    "approve": "approval supervisor",
    "supervisor": "approve approval",
}


@dataclass
class Chunk:
    source: str
    loc: str  # e.g. "page 3" or "section 2"
    text: str


# ---------------------------------------------------------------- text utils
def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    return w


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def _tokens(text: str) -> List[str]:
    return [_stem(w) for w in _words(text) if w not in ENGLISH_STOP_WORDS and len(w) > 1]


def _groups(query: str) -> Dict[str, set]:
    """Map each key query stem to the set of stems that count as a match (itself + glossary terms)."""
    groups: Dict[str, set] = {}
    for w in _words(query):
        if w in ENGLISH_STOP_WORDS or len(w) < 2:
            continue
        s = _stem(w)
        g = groups.setdefault(s, {s})
        for key in (w, s):
            if key in GLOSSARY:
                g.update(_stem(x) for x in _words(GLOSSARY[key]) if x not in ENGLISH_STOP_WORDS)
    return groups


def _split_words(text: str, size: int = 80, overlap: int = 20) -> List[str]:
    words = text.split()
    if not words:
        return []
    out, step = [], size - overlap
    for i in range(0, len(words), step):
        out.append(" ".join(words[i : i + size]))
        if i + size >= len(words):
            break
    return out


# ------------------------------------------------------------- document input
def read_pdf(file, name: str) -> List[Chunk]:
    from pypdf import PdfReader

    reader = PdfReader(file)
    chunks: List[Chunk] = []
    for n, page in enumerate(reader.pages, start=1):
        text = re.sub(r"\s+", " ", page.extract_text() or "").strip()
        for part in _split_words(text):
            chunks.append(Chunk(name, f"page {n}", part))
    return chunks


def read_text(raw: str, name: str, min_words: int = 0) -> List[Chunk]:
    """Split text into sections at blank lines; merge short paragraphs up to min_words."""
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", raw)]
    sections, buf = [], []
    for p in paras:
        if not p:
            continue
        buf.append(p)
        if sum(len(x.split()) for x in buf) >= min_words:
            sections.append(" ".join(buf))
            buf = []
    if buf:
        sections.append(" ".join(buf))
    chunks: List[Chunk] = []
    for i, sec in enumerate(sections, start=1):
        for part in _split_words(sec):
            chunks.append(Chunk(name, f"section {i}", part))
    return chunks


class _TextExtractor(HTMLParser):
    BLOCKS = {"p", "div", "h1", "h2", "h3", "h4", "li", "tr", "br", "section", "article"}

    def __init__(self):
        super().__init__()
        self.parts: List[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self.skip += 1
        elif tag in self.BLOCKS:
            self.parts.append("\n\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def html_to_text(raw: str) -> str:
    p = _TextExtractor()
    p.feed(raw)
    return "".join(p.parts)


def parse_bytes(name: str, data: bytes) -> List[Chunk]:
    """Detect PDF / HTML / plain text and return passages."""
    if data[:5] == b"%PDF-":
        return read_pdf(io.BytesIO(data), name)
    text = data.decode("utf-8", errors="ignore")
    looks_html = name.lower().endswith((".html", ".htm")) or "<html" in text[:2000].lower()
    if looks_html:
        return read_text(html_to_text(text), name, min_words=120)
    return read_text(text, name)


# ------------------------------------------------------------ load from link
MAX_BYTES = 15 * 1024 * 1024


def _is_public_host(host: str) -> bool:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    return all(ipaddress.ip_address(i[4][0]).is_global for i in infos)


def fetch_url(url: str, timeout: int = 15) -> Tuple[str, bytes]:
    """Download a public document (max 15 MB). Rejects private/local addresses."""
    import requests

    cur = url.strip()
    for _ in range(4):
        p = urlparse(cur)
        if p.scheme not in ("http", "https") or not p.hostname:
            raise ValueError("Enter a full http(s) link.")
        if not _is_public_host(p.hostname):
            raise ValueError("That address is not a public website.")
        r = requests.get(
            cur, timeout=timeout, stream=True, allow_redirects=False,
            headers={"User-Agent": "SafetyDocAssistant/2.0"},
        )
        if r.status_code in (301, 302, 303, 307, 308):
            cur = urljoin(cur, r.headers.get("Location", ""))
            r.close()
            continue
        r.raise_for_status()
        data = b""
        for part in r.iter_content(65536):
            data += part
            if len(data) > MAX_BYTES:
                r.close()
                raise ValueError("File is larger than 15 MB.")
        name = p.path.rsplit("/", 1)[-1] or p.hostname
        return name, data
    raise ValueError("Too many redirects.")


# ------------------------------------------------------------------ retrieval
class Index:
    """Hybrid lexical retrieval: BM25 + TF-IDF cosine (with bigrams), glossary
    expansion and a query-term coverage check. Not an embedding model."""

    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        self.N = len(chunks)
        self.docs = [_tokens(c.text) for c in chunks]
        self.token_sets = [set(d) for d in self.docs]
        self.tfs = [Counter(d) for d in self.docs]
        self.avgdl = (sum(len(d) for d in self.docs) / self.N) if self.N else 1.0
        self.df: Counter = Counter()
        for s in self.token_sets:
            self.df.update(s)
        self.vec = TfidfVectorizer(
            tokenizer=_tokens, token_pattern=None, lowercase=False,
            ngram_range=(1, 2), sublinear_tf=True,
        )
        self.matrix = self.vec.fit_transform([c.text for c in chunks])

    def _bm25(self, terms, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        scores = np.zeros(self.N)
        for t in set(terms):
            n = self.df.get(t, 0)
            if not n:
                continue
            idf = np.log(1 + (self.N - n + 0.5) / (n + 0.5))
            for i, tf in enumerate(self.tfs):
                f = tf.get(t, 0)
                if f:
                    dl = len(self.docs[i])
                    scores[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self.avgdl))
        return scores

    def search(self, query: str, k: int = 3, min_coverage: float = 0.3) -> List[Tuple[Chunk, float]]:
        groups = _groups(query)
        if not groups or not self.N:
            return []
        core = set(groups)
        extra = set().union(*groups.values()) - core
        bm = self._bm25(core)
        if extra:
            bm = bm + 0.4 * self._bm25(extra)
        if bm.max() <= 0:
            return []
        cos = cosine_similarity(self.vec.transform([query.lower()]), self.matrix).ravel()
        bmn = bm / bm.max()
        cosn = cos / cos.max() if cos.max() > 0 else cos
        cov = np.array([sum(1 for g in groups.values() if g & ts) / len(groups) for ts in self.token_sets])
        score = (0.6 * bmn + 0.4 * cosn) * (0.5 + 0.5 * cov)
        out: List[Tuple[Chunk, float]] = []
        best: Optional[float] = None
        for i in score.argsort()[::-1]:
            if cov[i] < min_coverage:
                continue
            if best is None:
                best = float(score[i])
            if score[i] < 0.3 * best:
                break
            out.append((self.chunks[i], float(score[i])))
            if len(out) == k:
                break
        return out


def highlight(text: str, query: str) -> str:
    """Bold the words in a passage that match the query (after simple stemming)."""
    stems = set(_groups(query))
    if not stems:
        return text

    def repl(m):
        w = m.group(0)
        return f"**{w}**" if _stem(w.lower()) in stems else w

    return re.sub(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", repl, text)


# ------------------------------------------------- optional grounded AI summary
def llm_answer(question: str, results, api_key: str, base_url: str, model: str, timeout: int = 30) -> str:
    """Ask an OpenAI-compatible chat endpoint to answer ONLY from the retrieved passages."""
    import requests

    context = "\n\n".join(f"[{i}] ({c.source}, {c.loc}) {c.text}" for i, (c, _) in enumerate(results, 1))
    system = (
        "You are a careful assistant for oil and gas safety documents. Answer ONLY using the numbered passages. "
        "Cite passage numbers like [1]. If the passages do not contain the answer, reply exactly: NOT FOUND IN DOCUMENTS. "
        "Do not add outside knowledge, numbers, limits or advice. Keep the answer under 120 words."
    )
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {question}"},
        ],
    }
    r = requests.post(
        base_url.rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json=payload,
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def unsupported_numbers(answer: str, passages_text: str) -> List[str]:
    """Numbers in the AI answer that do not appear in the retrieved passages."""
    ans = re.sub(r"\[\d+\]", " ", answer)
    nums = set(re.findall(r"\d+(?:\.\d+)?", ans))
    ctx = set(re.findall(r"\d+(?:\.\d+)?", passages_text))
    return sorted(nums - ctx)


# ----------------------------------------------------------------- evaluation
def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def run_eval(index: Index, rows: List[dict], k: int = 3) -> List[dict]:
    """rows: question, expected (phrase that must be in the right passage; blank = out-of-scope
    question that should return 'not found'), optional manual_s and tool_s stopwatch seconds."""
    out = []
    for r in rows:
        q = (r.get("question") or "").strip()
        if not q:
            continue
        exp = _norm(r.get("expected") or "")
        t0 = time.perf_counter()
        res = index.search(q, k=k)
        ms = (time.perf_counter() - t0) * 1000
        rank = None
        if exp:
            for i, (c, _) in enumerate(res, 1):
                if exp in _norm(c.text):
                    rank = i
                    break
            ok = rank is not None
        else:
            ok = not res
        out.append({
            "question": q,
            "type": "in-scope" if exp else "out-of-scope",
            "rank_of_correct": rank,
            "correct": ok,
            "search_ms": round(ms, 1),
            "manual_s": r.get("manual_s"),
            "tool_s": r.get("tool_s"),
        })
    return out


def summarize_eval(rows: List[dict]) -> dict:
    ins = [r for r in rows if r["type"] == "in-scope"]
    outs = [r for r in rows if r["type"] == "out-of-scope"]
    pairs = [
        (r["manual_s"], r["tool_s"]) for r in rows
        if isinstance(r.get("manual_s"), (int, float)) and isinstance(r.get("tool_s"), (int, float))
        and r["manual_s"] == r["manual_s"] and r["tool_s"] == r["tool_s"] and r["manual_s"] > 0 and r["tool_s"] > 0
    ]
    s = {
        "n_in": len(ins),
        "hit1": sum(1 for r in ins if r["rank_of_correct"] == 1),
        "hit3": sum(1 for r in ins if r["rank_of_correct"] is not None),
        "n_out": len(outs),
        "rejected": sum(1 for r in outs if r["correct"]),
        "mean_ms": round(float(np.mean([r["search_ms"] for r in rows])), 1) if rows else 0.0,
        "n_timed": len(pairs),
        "mean_saved_s": None,
        "mean_saved_pct": None,
    }
    if pairs:
        man = float(np.mean([p[0] for p in pairs]))
        tool = float(np.mean([p[1] for p in pairs]))
        s["mean_saved_s"] = round(man - tool, 1)
        s["mean_saved_pct"] = round(100 * (man - tool) / man, 1)
    return s
