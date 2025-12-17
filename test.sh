#!/bin/bash
# test.sh 

# load env
source .env

python test_query.py \
  --api-key $PINECONE_API_KEY \
  --index-name $PINECONE_INDEX_NAME \
  "$@"