# Chloe AI Scripts

A repository of utility scripts for [Chloe AI](https://github.com/kielllll/chloe-ai) on chunking self help books and uploading those chunks to Pinecone

## Getting Started

This contains 3 flows:

1. Transforming the self-help books into chunks
2. Uploading the chunks to Pinecone
3. Validation. Testing the vector database

### Prerequisites

- python 3.11.7
- a folder containing the books. Can be named as `./books`
- Pinecone API key
- Pinecone index name

### Setting Up

You must set an `.env` file by copying `.env.example` and setting the required values

To install required dependencies, just run

```bash
pip install -r requirements.txt
```

### Scripts (In order)

To ingest the books, run

```bash
python ingest_pdfs.py --input ./books --output ./chunks.json
```

To upload them on Pinecone, run

```bash
python upload_to_pinecone.py --input chunks.json --api-key YOUR_KEY --index-name my-books
```

For testing the vector database, run:

```bash
chmod +x ./test.sh # to make it executable
./test.sh "Your query here"
```
