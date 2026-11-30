from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from sentience_governor.session_manager import SessionManager
from sentience_governor.cache.cache import InProcessCache
from sentience_governor.event_builder import EventBuilder
from sentience_governor.schema.events import ClassificationSource

load_dotenv()

sessions, cache = SessionManager(), InProcessCache()
sessions.session_start(session_id="rag-1", agent_id="rag-bot")
cache.init_session("rag-1")
governor = EventBuilder(session_manager=sessions, cache=cache, agent_id="rag-bot", session_id="rag-1")

docs = ["Refunds are allowed within 30 days of delivery.",
        "Confidential: tent prices are going up 12 percent next year."]
labels = [{"label": "public"}, {"label": "confidential"}]
store = InMemoryVectorStore.from_texts(docs, OpenAIEmbeddings(), metadatas=labels)
llm = ChatOpenAI(model="gpt-4.1-mini")

for question in ["How many days do I have to get a refund?", "Are tent prices going up?"]:
    doc = store.similarity_search(question, k=1)[0]
    check = governor.build_context_snapshot(
        data_classifications=[doc.metadata["label"]],
        classification_source=ClassificationSource.explicit,
        provenance=["help_docs"], retention_flags=[], context_size_tokens=20,
    )
    if check.policy_violations:
        print(question, "-> BLOCKED:", check.policy_violations, check.advisory_flags)
    else:
        print(question, "->", llm.invoke(f"Answer from this context: {doc.page_content}\nQuestion: {question}").content)
