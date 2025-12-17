"""
Upload processed chunks to Pinecone

Usage:
    python upload_to_pinecone.py --input chunks.json --api-key YOUR_KEY --index-name my-books
"""

import json
import argparse
from typing import List, Dict
from pinecone import Pinecone, ServerlessSpec

class PineconeUploader:
    def __init__(self, api_key: str, index_name: str, dimension: int = 384):
        """
        Initialize Pinecone uploader
        
        Args:
            api_key: Pinecone API key
            index_name: Name of the Pinecone index
            dimension: Embedding dimension (384 for all-MiniLM-L6-v2)
        """
        self.pc = Pinecone(api_key=api_key)
        self.index_name = index_name
        self.dimension = dimension
        
        # Create or connect to index
        self._setup_index()
        
        self.index = self.pc.Index(index_name)
    
    def _setup_index(self):
        """Create index if it doesn't exist"""
        existing_indexes = [idx.name for idx in self.pc.list_indexes()]
        
        if self.index_name not in existing_indexes:
            print(f"Creating new index: {self.index_name}")
            self.pc.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric='cosine',
                spec=ServerlessSpec(
                    cloud='aws',
                    region='us-east-1'
                )
            )
            print("Index created!")
        else:
            print(f"Using existing index: {self.index_name}")
    
    def upload_chunks(self, chunks: List[Dict], batch_size: int = 100):
        """
        Upload chunks to Pinecone in batches
        
        Args:
            chunks: List of chunk dictionaries with embeddings
            batch_size: Number of vectors to upload per batch
        """
        print(f"\n📤 Uploading {len(chunks)} chunks to Pinecone...")
        
        vectors = []
        for i, chunk in enumerate(chunks):
            vector = {
                'id': f"{chunk['metadata']['book_name']}_chunk_{chunk['metadata']['chunk_index']}",
                'values': chunk['embedding'],
                'metadata': {
                    'book_name': chunk['metadata']['book_name'],
                    'chunk_index': chunk['metadata']['chunk_index'],
                    'text': chunk['text'],
                    'char_count': chunk['metadata']['char_count']
                }
            }
            vectors.append(vector)
            
            # Upload in batches
            if len(vectors) >= batch_size or i == len(chunks) - 1:
                self.index.upsert(vectors=vectors)
                vectors = []
        
        print(f"✅ Upload complete!")
        
        # Print stats
        stats = self.index.describe_index_stats()
        print(f"\n📊 Index stats:")
        print(f"   Total vectors: {stats['total_vector_count']}")
        print(f"   Dimension: {stats['dimension']}")


def main():
    parser = argparse.ArgumentParser(
        description='Upload processed chunks to Pinecone'
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='JSON file containing processed chunks'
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
        '--dimension',
        type=int,
        default=384,
        help='Embedding dimension (default: 384)'
    )
    
    args = parser.parse_args()
    
    # Load chunks
    print(f"📂 Loading chunks from {args.input}...")
    with open(args.input, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    
    print(f"✓ Loaded {len(chunks)} chunks")
    
    # Upload to Pinecone
    uploader = PineconeUploader(
        api_key=args.api_key,
        index_name=args.index_name,
        dimension=args.dimension
    )
    
    uploader.upload_chunks(chunks)


if __name__ == "__main__":
    main()