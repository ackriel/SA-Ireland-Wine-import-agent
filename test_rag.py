"""
test_rag.py - Step 3 test: try the RAG search on its own.

Usage (virtual environment active):
    python test_rag.py                                 (runs the built-in test questions)
    python test_rag.py "What excise applies to Cap Classique?"
"""
import sys

from wine_agent import KnowledgeRetriever, get_client

TEST_QUESTIONS = [
    "What is the minimum price for a 750ml bottle at 14% alcohol?",
    "How much tax is charged on bubbly wine?",            # different wording on purpose
    "Does the label need to say contains sulphites?",
    "Can I put the ingredients behind a QR code?",
    "When do the cancer warnings become mandatory?",
    "What are the rules for selling wine in Japan?",       # NOT covered -> should find nothing
]

if __name__ == "__main__":
    client = get_client()
    print("Using semantic search (embeddings)" if client else "No API key: keyword search only")
    retriever = KnowledgeRetriever(client)
    print(f"Loaded {len(retriever.chunks)} passages from the knowledge base.\n")

    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else TEST_QUESTIONS
    for q in questions:
        answer = retriever.search(q)
        print("=" * 80)
        print(f"Q: {q}   [method: {answer['method']}]")
        if not answer["found_relevant_rules"]:
            print("   -> No relevant rules found (the agent should say it cannot answer).")
        for r in answer["results"]:
            print(f"   {r['score']:.2f}  {r['doc_title']}  >  {r['section']}")
