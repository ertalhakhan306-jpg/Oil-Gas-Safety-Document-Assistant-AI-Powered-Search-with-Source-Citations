import os

import pandas as pd
import streamlit as st

from engine import (
    SAMPLE_NAME,
    SAMPLE_TEXT,
    Index,
    fetch_url,
    highlight,
    llm_answer,
    parse_bytes,
    read_text,
    run_eval,
    summarize_eval,
    unsupported_numbers,
)

st.set_page_config(page_title="O&G Safety Document Assistant", page_icon="🛢️", layout="wide")

st.title("🛢️ Oil & Gas Safety Document Assistant")
st.caption("Pak Angels GenAI & Agentic AI Training, Cohort 12 | Mid-Program Hackathon prototype")
st.warning(
    "Decision-support only. This tool finds passages in the documents you load. "
    "It does not replace a HAZOP review, a permit-to-work, or the judgement of a qualified engineer or HSE officer. "
    "Always confirm against the original approved document."
)

ss = st.session_state
for key in ("asked", "found", "notfound", "helpful"):
    ss.setdefault(key, 0)
ss.setdefault("last", None)
ss.setdefault("voted", False)
ss.setdefault("url_docs", {})


def secret(name, default=None):
    try:
        v = st.secrets[name]
        if v:
            return str(v)
    except Exception:
        pass
    return os.environ.get(name, default)


LLM_KEY = secret("LLM_API_KEY")
LLM_MODEL = secret("LLM_MODEL")
LLM_BASE = secret("LLM_BASE_URL", "https://api.openai.com/v1")
llm_ready = bool(LLM_KEY and LLM_MODEL)


@st.cache_data(show_spinner=False)
def parse_doc(name: str, data: bytes):
    return parse_bytes(name, data)


with st.sidebar:
    st.header("1. Load documents")
    files = st.file_uploader("Upload PDF, TXT or HTML files", type=["pdf", "txt", "html", "htm"], accept_multiple_files=True)
    use_sample = st.checkbox("Include the illustrative sample SOP", value=True)
    link = st.text_input("...or add a public document by link", key="link", placeholder="https://.../safety-data-sheet.pdf")
    if st.button("Add link"):
        try:
            name, data = fetch_url(link)
            ss.url_docs[name] = data
            st.success(f"Loaded {name}")
        except Exception as e:
            st.error(f"Could not load the link: {e}")
    if ss.url_docs:
        st.caption("Loaded from links: " + ", ".join(ss.url_docs))
        if st.button("Clear links"):
            ss.url_docs = {}
            st.rerun()

    st.header("2. Settings")
    top_k = st.slider("Passages to show", 1, 5, 3)
    use_ai = st.checkbox("Add an AI summary of the passages", value=llm_ready, disabled=not llm_ready)
    if not llm_ready:
        st.caption("AI summary is off (no API key configured). The app still returns cited passages.")

    st.header("3. Impact assumptions")
    st.caption("Used only for the quick estimate on the Ask tab. Use the Evaluate tab for measured results.")
    manual_min = st.number_input("Minutes to find an answer manually", 1, 120, 10)
    tool_min = st.number_input("Minutes to find it with this tool", 1, 30, 1)

chunks = []
if use_sample:
    chunks += read_text(SAMPLE_TEXT, SAMPLE_NAME)
for f in files or []:
    chunks += parse_doc(f.name, f.getvalue())
for n, d in ss.url_docs.items():
    chunks += parse_doc(n, d)

if not chunks:
    st.info("Load at least one document in the sidebar to start. Scanned PDFs without selectable text cannot be read.")
    st.stop()

index = Index(chunks)
sources = sorted({c.source for c in chunks})
st.success(f"{len(chunks)} passages indexed from {len(sources)} document(s): " + "; ".join(sources))

ask_tab, eval_tab = st.tabs(["Ask", "Evaluate (measured results)"])

# ------------------------------------------------------------------ ASK TAB
with ask_tab:
    with st.form("ask"):
        q = st.text_input(
            "Ask a question about your documents",
            key="q",
            placeholder="e.g. What PPE is required for sampling?   |   What happens if the high pressure alarm sounds?",
        )
        submitted = st.form_submit_button("Search")

    if submitted and q.strip():
        results = index.search(q, k=top_k)
        ss.asked += 1
        answer, note = None, None
        if results:
            ss.found += 1
            if use_ai and llm_ready:
                try:
                    answer = llm_answer(q, results, LLM_KEY, LLM_BASE, LLM_MODEL)
                    bad = unsupported_numbers(answer, " ".join(c.text for c, _ in results))
                    if bad:
                        note = "The summary contains numbers not found in the passages (" + ", ".join(bad) + "). Verify before use."
                except Exception:
                    note = "AI summary unavailable right now. Showing the source passages only."
        else:
            ss.notfound += 1
        ss.last = (q, results, answer, note)
        ss.voted = False

    if ss.last:
        query, results, answer, note = ss.last
        st.subheader(f"Results for: {query}")
        if not results:
            st.error(
                "Not found in the loaded documents. Do not guess: check the original procedure "
                "or ask your supervisor / HSE officer."
            )
        else:
            if answer:
                if "NOT FOUND IN DOCUMENTS" in answer.upper():
                    st.warning("The AI found no clear answer in the passages below. Read them directly.")
                else:
                    st.success("**AI summary (generated only from the passages below, verify against the sources):**\n\n" + answer)
            if note:
                st.warning(note)
            for chunk, score in results:
                st.markdown(f"**{chunk.source} | {chunk.loc}** | relevance {score:.2f}")
                st.info(highlight(chunk.text, query).replace("$", "\\$"))
            if not ss.voted:
                c1, c2, _ = st.columns([1, 1, 6])
                if c1.button("👍 Helpful"):
                    ss.helpful += 1
                    ss.voted = True
                    st.rerun()
                if c2.button("👎 Not helpful"):
                    ss.voted = True
                    st.rerun()
            else:
                st.caption("Thanks, your feedback was recorded for this session.")

    st.divider()
    st.subheader("Session dashboard")
    saved = ss.found * max(manual_min - tool_min, 0)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Questions asked", ss.asked)
    m2.metric("Answers found", ss.found)
    m3.metric("Not found", ss.notfound)
    m4.metric("Marked helpful", ss.helpful)
    m5.metric("Est. minutes saved", saved)
    st.caption(
        "Estimated minutes saved = answers found x (manual minutes - tool minutes), using the sidebar assumptions. "
        "This is an estimate. See the Evaluate tab for measured results."
    )

# ------------------------------------------------------------- EVALUATE TAB
with eval_tab:
    st.subheader("Measure how well the tool works on YOUR documents")
    st.markdown(
        "1. Replace the example rows with 10 or more real questions about the documents you loaded.\n"
        "2. **expected**: a short, distinctive phrase that must appear in the correct passage. "
        "Leave it **blank** for an out-of-scope question that the tool should answer with *not found*.\n"
        "3. Optional timing: use a stopwatch for **manual_s** (seconds to find the answer by searching the document yourself) "
        "and **tool_s** (seconds to type the question and read the result here). These are measured by you.\n"
        "4. Click **Run evaluation**."
    )
    default = pd.DataFrame(
        [
            {"question": "What PPE is required for sampling?", "expected": "personal h2s monitor", "manual_s": None, "tool_s": None},
            {"question": "Which alarm trips the inlet valve and at what pressure?", "expected": "pahh-101", "manual_s": None, "tool_s": None},
            {"question": "Who must approve a restart after a trip?", "expected": "approve the restart in writing", "manual_s": None, "tool_s": None},
            {"question": "What should I do when the H2S alarm sounds?", "expected": "escape breathing apparatus", "manual_s": None, "tool_s": None},
            {"question": "Where am I allowed to take samples from?", "expected": "sample point sp-3", "manual_s": None, "tool_s": None},
            {"question": "What is the capital of France?", "expected": "", "manual_s": None, "tool_s": None},
        ]
    )
    edited = st.data_editor(default, num_rows="dynamic", key="eval_table")
    if st.button("Run evaluation"):
        rows = []
        for r in edited.to_dict("records"):
            r = {k: (None if pd.isna(v) else v) for k, v in r.items()}
            rows.append(r)
        res = run_eval(index, rows, k=3)
        if not res:
            st.info("Add at least one question.")
        else:
            s = summarize_eval(res)
            a, b, c, d = st.columns(4)
            a.metric("Correct passage ranked #1", f"{s['hit1']} / {s['n_in']}")
            b.metric("Correct passage in top 3", f"{s['hit3']} / {s['n_in']}")
            c.metric("Out-of-scope rejected", f"{s['rejected']} / {s['n_out']}")
            d.metric("Avg search time", f"{s['mean_ms']} ms")
            if s["mean_saved_s"] is not None:
                st.success(
                    f"Measured with your stopwatch on {s['n_timed']} question(s): about {s['mean_saved_s']} seconds saved per question "
                    f"({s['mean_saved_pct']}% faster)."
                )
            else:
                st.caption("Enter manual_s and tool_s for some rows to get a measured time saving.")
            st.dataframe(pd.DataFrame(res))
            st.caption("Small test sets give rough results. Report the number of questions together with the score.")

st.caption("Built with ChatGPT, GitHub and Streamlit. Retrieval: hybrid BM25 + TF-IDF with a safety glossary (lexical, not embeddings). Passages are quoted from your documents with citations.")
