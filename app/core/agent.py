"""Tool-calling agent that plans, retrieves, reasons, and answers using available tools."""

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from app.config import get_settings
from app.core.schemas import AskResponse, SourceChunk
from app.core.vectorstore import list_documents, similarity_search

_AGENT_SYSTEM_PROMPT = """You are an enterprise document assistant with access to tools for \
searching ingested documents. Always ground your answers strictly in tool results. If the tools \
don't return relevant information, say you don't have enough information rather than guessing. \
Cite the source filenames you relied on."""


def _make_tools(sources_sink: list[SourceChunk]):
    @tool
    def search_documents(query: str, doc_id: str | None = None) -> str:
        """Search the ingested enterprise documents for chunks relevant to the query.
        Optionally restrict the search to a single doc_id. Returns the top matching excerpts
        with their source filename, chunk index, and relevance score."""
        settings = get_settings()
        results = similarity_search(query, top_k=settings.retrieval_top_k, doc_id=doc_id)

        for r in results:
            sources_sink.append(
                SourceChunk(filename=r.filename, chunk_index=r.chunk_index, snippet=r.text[:300], score=round(r.score, 4))
            )

        if not results:
            return "No relevant document chunks were found."

        lines = [
            f"[{r.filename} #{r.chunk_index}, score={round(r.score, 3)}]: {r.text}"
            for r in results
        ]
        return "\n\n".join(lines)

    @tool
    def list_ingested_documents() -> str:
        """List the documents currently ingested into the knowledge store, with filenames
        and chunk counts. Useful to check what's available before searching."""
        docs = list_documents()
        if not docs:
            return "No documents have been ingested yet."
        return "\n".join(f"- {d['filename']} (doc_id={d['doc_id']}, chunks={d['chunk_count']})" for d in docs)

    return [search_documents, list_ingested_documents]


def _build_executor(tools: list) -> AgentExecutor:
    settings = get_settings()
    llm = ChatOpenAI(model=settings.chat_model, api_key=settings.openai_api_key, temperature=0)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", _AGENT_SYSTEM_PROMPT),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ]
    )

    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, max_iterations=6, handle_parsing_errors=True)


def agent_answer_question(question: str) -> AskResponse:
    sources_sink: list[SourceChunk] = []
    tools = _make_tools(sources_sink)
    executor = _build_executor(tools)
    result = executor.invoke({"input": question})

    grounded = bool(sources_sink) and any(
        s.score >= get_settings().similarity_score_threshold for s in sources_sink
    )

    return AskResponse(answer=result["output"], sources=sources_sink, grounded=grounded)
