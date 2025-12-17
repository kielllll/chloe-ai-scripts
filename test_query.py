"""
Test Query Script for Vector Database

Usage:
    python test_query.py --api-key YOUR_KEY --index-name books "What is habit stacking?"
    
    # With custom top-k
    python test_query.py --api-key YOUR_KEY --index-name books --top-k 5 "habit stacking tips"
    
    # Filter by specific book
    python test_query.py --api-key YOUR_KEY --index-name books --book "Atomic_Habits" "habits"
"""

import argparse
from typing import Optional
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer


class QueryTester:
    def __init__(self, api_key: str, index_name: str):
        """
        Initialize query tester
        
        Args:
            api_key: Pinecone API key
            index_name: Pinecone index name
        """
        print("🤖 Loading embedding model...")
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        
        print("🔌 Connecting to Pinecone...")
        self.pc = Pinecone(api_key=api_key)
        self.index = self.pc.Index(index_name)
        print("✓ Ready!\n")
    
    def query(
        self, 
        question: str, 
        top_k: int = 5, 
        book_filter: Optional[str] = None
    ):
        """
        Query the vector database
        
        Args:
            question: Question to ask
            top_k: Number of results to return
            book_filter: Optional book name to filter results
        """
        print(f"❓ Question: {question}\n")
        
        # Generate query embedding
        print("🔍 Searching...")
        query_embedding = self.embedder.encode(question).tolist()
        
        # Build filter if book specified
        filter_dict = None
        if book_filter:
            filter_dict = {"book_name": {"$eq": book_filter}}
            print(f"📚 Filtering by book: {book_filter}\n")
        
        # Query Pinecone
        results = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True,
            filter=filter_dict
        )
        
        # Display results
        if not results['matches']:
            print("❌ No results found")
            return
        
        print(f"📊 Found {len(results['matches'])} results:\n")
        print("=" * 80)
        
        for i, match in enumerate(results['matches'], 1):
            score = match['score']
            metadata = match['metadata']
            
            print(f"\n🔹 Result #{i}")
            print(f"   Similarity Score: {score:.4f} ({score*100:.1f}%)")
            print(f"   Book: {metadata['book_name']}")
            print(f"   Chunk: {metadata['chunk_index']}")
            print(f"   Length: {metadata['char_count']} characters")
            print(f"\n   📝 Content:")
            print(f"   {'-' * 76}")
            
            # Print text with word wrap
            text = metadata['text']
            words = text.split()
            line = "   "
            for word in words:
                if len(line) + len(word) + 1 > 80:
                    print(line)
                    line = "   " + word
                else:
                    line += " " + word
            print(line)
            print(f"   {'-' * 76}")
        
        print("\n" + "=" * 80)
        
        # Summary
        avg_score = sum(m['score'] for m in results['matches']) / len(results['matches'])
        print(f"\n📈 Average similarity: {avg_score:.4f} ({avg_score*100:.1f}%)")
        
        # Quality indicator
        if avg_score >= 0.7:
            print("✅ High quality matches - these results are very relevant!")
        elif avg_score >= 0.5:
            print("⚠️  Moderate matches - results are somewhat relevant")
        else:
            print("❌ Low quality matches - consider rephrasing your query")
    
    def show_index_stats(self):
        """Display index statistics"""
        stats = self.index.describe_index_stats()
        print("\n📊 Index Statistics:")
        print(f"   Total vectors: {stats['total_vector_count']}")
        print(f"   Dimension: {stats['dimension']}")
        print(f"   Index fullness: {stats.get('index_fullness', 'N/A')}")


def main():
    parser = argparse.ArgumentParser(
        description='Test queries against your vector database',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python test_query.py --api-key abc123 --index-name books "What is habit stacking?"
  python test_query.py --api-key abc123 --index-name books --top-k 3 "morning routine"
  python test_query.py --api-key abc123 --index-name books --book "Atomic_Habits" "habits"
        """
    )
    
    parser.add_argument(
        'question',
        type=str,
        help='Question to ask the knowledge base'
    )
    parser.add_argument(
        '--api-key',
        type=str,
        required=True,
        help='Pinecone API key'
    )
    parser.add_argument(
        '--index-name',
        type=str,
        required=True,
        help='Pinecone index name'
    )
    parser.add_argument(
        '--top-k',
        type=int,
        default=5,
        help='Number of results to return (default: 5)'
    )
    parser.add_argument(
        '--book',
        type=str,
        help='Filter results by book name (e.g., "Atomic_Habits")'
    )
    parser.add_argument(
        '--stats',
        action='store_true',
        help='Show index statistics'
    )
    
    args = parser.parse_args()
    
    # Initialize tester
    tester = QueryTester(
        api_key=args.api_key,
        index_name=args.index_name
    )
    
    # Show stats if requested
    if args.stats:
        tester.show_index_stats()
        print()
    
    # Run query
    tester.query(
        question=args.question,
        top_k=args.top_k,
        book_filter=args.book
    )


if __name__ == "__main__":
    main()