"""Streamlit frontend for document upload and RAG querying."""

import json
import os
from collections.abc import Iterator

import requests
import streamlit as st
from dotenv import load_dotenv


# Load API_BASE_URL from the local .env file.
load_dotenv()

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://localhost:8000",
).rstrip("/")


# This must be the first Streamlit visual command.
st.set_page_config(
    page_title="Nepa Work",
    page_icon="🧭",
    layout="wide",
)


# Self-contained styling keeps the interface clean
# without relying on an external stylesheet.
st.markdown(
    """
    <style>
    .stApp {
        background:
            linear-gradient(
                145deg,
                #f7f9fc 0%,
                #edf3f8 100%
            );
    }

    .hero {
        padding: 1.5rem 1.8rem;
        border-radius: 18px;
        color: white;
        background:
            linear-gradient(
                120deg,
                #102a43,
                #176b87
            );
        margin-bottom: 1rem;
    }

    .hero h1 {
        margin: 0;
        font-size: 2.15rem;
    }

    .hero p {
        opacity: 0.88;
        margin: 0.45rem 0 0;
    }

    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #d9e2ec;
        padding: 12px;
        border-radius: 12px;
    }
    </style>

    <div class="hero">
        <h1>KnowledgePilot</h1>
        <p>
            PDF ingestion • Qdrant retrieval •
            LangChain generation • source citations
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


def get_health() -> dict:
    """Retrieve API and Qdrant collection health."""

    try:
        response = requests.get(
            f"{API_BASE_URL}/api/v1/health",
            timeout=10,
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as exc:
        return {
            "status": "offline",
            "error": str(exc),
            "indexed_chunks": 0,
        }


def upload_documents(
    uploaded_files,
) -> dict:
    """Upload selected files to the FastAPI ingestion endpoint."""

    # FastAPI expects repeated multipart fields named "files".
    multipart = [
        (
            "files",
            (
                uploaded_file.name,
                uploaded_file.getvalue(),
                uploaded_file.type
                or "application/octet-stream",
            ),
        )
        for uploaded_file in uploaded_files
    ]

    response = requests.post(
        (
            f"{API_BASE_URL}"
            "/api/v1/documents/ingest"
        ),
        files=multipart,
        timeout=300,
    )

    if not response.ok:
        try:
            detail = response.json().get(
                "detail",
                response.text,
            )
        except ValueError:
            detail = response.text

        raise RuntimeError(
            str(detail)
        )

    return response.json()


def stream_events(
    question: str,
) -> Iterator[tuple[str, dict]]:
    """Parse Server-Sent Events from the query endpoint."""

    with requests.post(
        f"{API_BASE_URL}/api/v1/query",
        json={
            "question": question,
            "stream": True,
        },
        stream=True,
        timeout=(10, 300),
    ) as response:
        if not response.ok:
            try:
                detail = response.json().get(
                    "detail",
                    response.text,
                )
            except ValueError:
                detail = response.text

            raise RuntimeError(
                str(detail)
            )

        event_name = "message"

        for raw_line in response.iter_lines(
            decode_unicode=True
        ):
            line = raw_line or ""

            if line.startswith("event:"):
                event_name = line[6:].strip()

            elif line.startswith("data:"):
                data = json.loads(
                    line[5:].strip()
                )

                yield event_name, data


# Read backend health before rendering the sidebar.
health = get_health()

# This message survives the rerun after document ingestion.
upload_notice = st.session_state.pop(
    "upload_notice",
    None,
)


with st.sidebar:
    st.header("System status")

    if health.get("status") == "offline":
        st.error("API offline")

        st.caption(
            health.get("error", "")
        )

    else:
        status = health.get(
            "status",
            "unknown",
        )

        if status == "ok":
            st.success(
                f"API: {status}"
            )
        else:
            st.warning(
                f"API: {status}"
            )

        st.metric(
            "Indexed chunks",
            health.get(
                "indexed_chunks",
                0,
            ),
        )

        st.caption(
            "Provider: "
            f"**{health.get('llm_provider', 'unknown')}**"
        )

        st.caption(
            "Collection: "
            f"`{health.get('collection', 'unknown')}`"
        )

    # Document upload section.
    st.divider()
    st.subheader("Upload knowledge")

    st.caption(
        "Accepted: text-based PDF, Markdown, "
        "and UTF-8 TXT files."
    )

    if upload_notice:
        st.success(
            upload_notice
        )

    uploaded_files = st.file_uploader(
        "Select documents",
        type=[
            "pdf",
            "md",
            "txt",
        ],
        accept_multiple_files=True,
    )

    upload_button = st.button(
        "Ingest into Qdrant",
        use_container_width=True,
        disabled=not uploaded_files,
    )

    if upload_button:
        try:
            with st.spinner(
                "Parsing, chunking, embedding, "
                "and indexing..."
            ):
                ingestion_result = (
                    upload_documents(
                        uploaded_files
                    )
                )

            st.session_state[
                "upload_notice"
            ] = (
                f"Indexed "
                f"{ingestion_result['chunks_indexed']} "
                f"chunks from "
                f"{ingestion_result['documents_processed']} "
                "document(s)."
            )

            # Refresh indexed chunk count.
            st.rerun()

        except Exception as exc:
            st.error(
                f"Upload failed: {exc}"
            )

    # Example questions.
    st.divider()
    st.markdown(
        "**Try these questions**"
    )

    examples = [
        "How does the fallback guardrail work?",
        "What SSE events does the API emit?",
        "How are latency and token usage tracked?",
    ]

    for example in examples:
        if st.button(
            example,
            use_container_width=True,
        ):
            st.session_state[
                "pending_question"
            ] = example


# Streamlit reruns the script after every interaction.
# Session state keeps previous chat messages.
if "messages" not in st.session_state:
    st.session_state.messages = []


# Render existing chat history.
for message in st.session_state.messages:
    with st.chat_message(
        message["role"]
    ):
        st.markdown(
            message["content"]
        )

        citations = message.get(
            "citations",
            [],
        )

        if citations:
            with st.expander(
                f"Sources ({len(citations)})"
            ):
                for index, citation in enumerate(
                    citations,
                    start=1,
                ):
                    st.markdown(
                        f"**[{index}] "
                        f"{citation['title']} — "
                        f"{citation['section']}**  \n"
                        f"`{citation['source']}` · "
                        f"score "
                        f"`{citation['score']:.3f}`  \n"
                        f"> {citation['excerpt']}"
                    )


# A sidebar example and manual chat input
# use the same query flow.
pending_question = st.session_state.pop(
    "pending_question",
    None,
)

question = st.chat_input(
    "Ask a question about the "
    "indexed documentation..."
)

question = (
    question
    or pending_question
)


if question:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        answer_box = st.empty()

        answer = ""
        final_event = {}

        try:
            for event, data in stream_events(
                question
            ):
                if event == "token":
                    answer += data.get(
                        "text",
                        "",
                    )

                    # The cursor indicates that generation
                    # is still in progress.
                    answer_box.markdown(
                        answer + "▌"
                    )

                elif event == "done":
                    final_event = data

                elif event == "error":
                    raise RuntimeError(
                        data.get(
                            "detail",
                            "Streaming error",
                        )
                    )

            # Remove the streaming cursor.
            answer_box.markdown(answer)

            if final_event:
                confidence_column, retrieval_column, total_column = (
                    st.columns(3)
                )

                confidence_column.metric(
                    "Confidence",
                    (
                        f"{final_event.get('confidence', 0):.2f}"
                    ),
                )

                retrieval_column.metric(
                    "Retrieval",
                    (
                        f"{final_event.get('timings', {}).get('retrieval_ms', 0):.0f} ms"
                    ),
                )

                total_column.metric(
                    "Total",
                    (
                        f"{final_event.get('timings', {}).get('total_ms', 0):.0f} ms"
                    ),
                )

                citations = final_event.get(
                    "citations",
                    [],
                )

                if citations:
                    with st.expander(
                        f"Sources ({len(citations)})",
                        expanded=True,
                    ):
                        for index, citation in enumerate(
                            citations,
                            start=1,
                        ):
                            st.markdown(
                                f"**[{index}] "
                                f"{citation['title']} — "
                                f"{citation['section']}**  \n"
                                f"`{citation['source']}` · "
                                f"score "
                                f"`{citation['score']:.3f}`  \n"
                                f"> {citation['excerpt']}"
                            )

            # Save completed assistant output
            # for the next Streamlit rerun.
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "citations": final_event.get(
                        "citations",
                        [],
                    ),
                }
            )

        except Exception as exc:
            st.error(
                f"Request failed: {exc}"
            )