"""
PDF Ingestion Script for Vector Database
Optimized for self-help books with proper chunking and metadata

Usage:
    python ingest_pdfs.py --input ./books --output ./chunks.json
"""

import os
import json
import argparse
from pathlib import Path
from typing import List, Dict
import re

# Free libraries
import PyPDF2  # pip install PyPDF2
from sentence_transformers import SentenceTransformer  # pip install sentence-transformers

class PDFIngester:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize the PDF ingester
        
        Args:
            chunk_size: Target size for each chunk (characters)
            chunk_overlap: Overlap between chunks to preserve context
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Load free embedding model (384 dimensions)
        print("Loading embedding model...")
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        print("Model loaded!")
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF file"""
        try:
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                
                return text
        except Exception as e:
            print(f"Error extracting {pdf_path}: {e}")
            return ""
    
    def clean_text(self, text: str) -> str:
        """Clean extracted text"""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove page numbers (standalone numbers)
        text = re.sub(r'\n\d+\n', '\n', text)
        
        # Remove common PDF artifacts
        text = re.sub(r'\x00', '', text)  # Null bytes
        text = re.sub(r'[\x0c\x0b]', '\n', text)  # Form feeds
        
        # Normalize quotes
        text = text.replace('"', '"').replace('"', '"')
        text = text.replace(''', "'").replace(''', "'")
        
        # Remove multiple newlines but preserve paragraph breaks
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        return text.strip()
    
    def chunk_text(self, text: str, book_name: str) -> List[Dict]:
        """
        Chunk text with overlap using sentence-aware splitting
        """
        # Split into sentences first (better than arbitrary splits)
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = ""
        current_size = 0
        chunk_index = 0
        
        for sentence in sentences:
            sentence_size = len(sentence)
            
            # If adding this sentence exceeds chunk size, save current chunk
            if current_size + sentence_size > self.chunk_size and current_chunk:
                chunks.append({
                    'text': current_chunk.strip(),
                    'metadata': {
                        'book_name': book_name,
                        'chunk_index': chunk_index,
                        'char_count': len(current_chunk)
                    }
                })
                
                # Start new chunk with overlap
                # Keep last few sentences for context
                overlap_text = ' '.join(current_chunk.split()[-self.chunk_overlap:])
                current_chunk = overlap_text + ' ' + sentence
                current_size = len(current_chunk)
                chunk_index += 1
            else:
                current_chunk += ' ' + sentence
                current_size += sentence_size
        
        # Add final chunk
        if current_chunk.strip():
            chunks.append({
                'text': current_chunk.strip(),
                'metadata': {
                    'book_name': book_name,
                    'chunk_index': chunk_index,
                    'char_count': len(current_chunk)
                }
            })
        
        return chunks
    
    def embed_chunks(self, chunks: List[Dict]) -> List[Dict]:
        """Generate embeddings for all chunks"""
        texts = [chunk['text'] for chunk in chunks]
        
        print(f"Generating embeddings for {len(texts)} chunks...")
        embeddings = self.embedder.encode(texts, show_progress_bar=True)
        
        # Add embeddings to chunks
        for i, chunk in enumerate(chunks):
            chunk['embedding'] = embeddings[i].tolist()
        
        return chunks
    
    def process_pdf(self, pdf_path: str) -> List[Dict]:
        """Process a single PDF file"""
        book_name = Path(pdf_path).stem
        print(f"\n📖 Processing: {book_name}")
        
        # Extract text
        print("  → Extracting text...")
        raw_text = self.extract_text_from_pdf(pdf_path)
        
        if not raw_text:
            print(f"  ⚠️  No text extracted from {book_name}")
            return []
        
        # Clean text
        print("  → Cleaning text...")
        cleaned_text = self.clean_text(raw_text)
        
        # Chunk text
        print("  → Chunking text...")
        chunks = self.chunk_text(cleaned_text, book_name)
        print(f"  → Created {len(chunks)} chunks")
        
        # Generate embeddings
        print("  → Generating embeddings...")
        embedded_chunks = self.embed_chunks(chunks)
        
        print(f"  ✓ Completed {book_name}")
        return embedded_chunks
    
    def process_directory(self, input_dir: str, output_file: str):
        """Process all PDFs in a directory"""
        input_path = Path(input_dir)
        
        # Find all PDFs
        pdf_files = list(input_path.glob("*.pdf"))
        
        if not pdf_files:
            print(f"No PDF files found in {input_dir}")
            return
        
        print(f"\n🚀 Found {len(pdf_files)} PDF files")
        print(f"📂 Input directory: {input_dir}")
        print(f"💾 Output file: {output_file}\n")
        
        all_chunks = []
        
        # Process each PDF
        for pdf_file in pdf_files:
            chunks = self.process_pdf(str(pdf_file))
            all_chunks.extend(chunks)
        
        # Save to JSON
        print(f"\n💾 Saving {len(all_chunks)} chunks to {output_file}...")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(all_chunks, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ Complete! Processed {len(pdf_files)} books")
        print(f"   Total chunks: {len(all_chunks)}")
        print(f"   Average chunks per book: {len(all_chunks) / len(pdf_files):.1f}")
        
        # Print sample
        if all_chunks:
            print("\n📝 Sample chunk:")
            sample = all_chunks[0]
            print(f"   Book: {sample['metadata']['book_name']}")
            print(f"   Text: {sample['text'][:200]}...")
            print(f"   Embedding dims: {len(sample['embedding'])}")


def main():
    parser = argparse.ArgumentParser(
        description='Ingest PDFs into vector database format'
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Directory containing PDF files'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='chunks.json',
        help='Output JSON file for chunks (default: chunks.json)'
    )
    parser.add_argument(
        '--chunk-size',
        type=int,
        default=1000,
        help='Chunk size in characters (default: 1000)'
    )
    parser.add_argument(
        '--chunk-overlap',
        type=int,
        default=200,
        help='Overlap between chunks (default: 200)'
    )
    
    args = parser.parse_args()
    
    # Create ingester
    ingester = PDFIngester(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap
    )
    
    # Process directory
    ingester.process_directory(args.input, args.output)


if __name__ == "__main__":
    main()