"""Test script for RAG system - retrieval only (no LLM yet)."""
import os
from model import RAGModel
from config import DATA_DIR, INDEX_DIR

def test_ingestion():
    """Test PDF ingestion and indexing."""
    print("=" * 50)
    print("TESTING PDF INGESTION")
    print("=" * 50)
    
    # Initialize RAG
    rag = RAGModel()
    
    # Path to your PDF (change this to your actual PDF name)
    pdf_path = os.path.join(DATA_DIR, "ml_notes.pdf")
    
    # Check if PDF exists
    if not os.path.exists(pdf_path):
        print(f"\n❌ PDF not found at: {pdf_path}")
        print("Please put your ML notes PDF in the 'data/' folder")
        return None
    
    print(f"\n📄 Processing PDF: {pdf_path}")
    
    # Ingest PDF
    index_path = os.path.join(INDEX_DIR, "faiss.index")
    metadata_path = os.path.join(INDEX_DIR, "metadata.json")
    
    num_chunks = rag.ingest_pdf(pdf_path, index_path, metadata_path)
    
    print(f"\n✅ Successfully processed {num_chunks} chunks")
    print(f"📁 Index saved to: {index_path}")
    
    return rag


def test_retrieval(rag=None):
    """Test querying the RAG system."""
    print("\n" + "=" * 50)
    print("TESTING RETRIEVAL")
    print("=" * 50)
    
    # Load existing index if rag not provided
    if rag is None:
        print("\n📂 Loading existing index...")
        rag = RAGModel()
        rag.load_index()
        print("✅ Index loaded")
    
    # Test queries
    test_questions = [
        "What is backpropagation?",
        "Explain gradient descent",
        "What are neural networks?"
    ]
    
    for question in test_questions:
        print(f"\n{'─' * 50}")
        print(f"❓ Question: {question}")
        print(f"{'─' * 50}")
        
        # Get top 3 results
        results = rag.query(question, top_k=3)
        
        for i, result in enumerate(results, 1):
            print(f"\n📌 Result {i} (Page {result['page']}, Distance: {result['distance']:.4f})")
            print(f"Text preview: {result['text'][:200]}...")
    
    # Test get_context method
    print("\n" + "=" * 50)
    print("TESTING GET_CONTEXT")
    print("=" * 50)
    
    question = "What is a neural network?"
    print(f"\n❓ Question: {question}")
    
    context = rag.get_context(question, top_k=2)
    print("\n📄 Formatted Context:")
    print(context)


def main():
    """Run all tests."""
    print("\n🚀 Starting RAG System Tests\n")
    
    # Check if index already exists
    index_path = os.path.join(INDEX_DIR, "faiss.index")
    
    if os.path.exists(index_path):
        print("ℹ️  Index already exists. Skipping ingestion.")
        print("   (Delete index/ folder to re-ingest)\n")
        rag = None
    else:
        # Test ingestion
        rag = test_ingestion()
        if rag is None:
            return
    
    # Test retrieval
    test_retrieval(rag)
    
    print("\n" + "=" * 50)
    print("✅ ALL TESTS COMPLETED")
    print("=" * 50)


if __name__ == "__main__":
    main()