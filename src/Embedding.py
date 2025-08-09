# -*- coding: utf-8 -*-
"""Schemes_Embeddings.py

Local version of the embedding generation script
"""

import json
import re
import numpy as np
import string
from sentence_transformers import SentenceTransformer
import os
from pathlib import Path
import logging
from tqdm import tqdm
import chromadb
from chromadb.config import Settings

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def batch_generator(data, batch_size=32):
    for i in range(0, len(data), batch_size):
        yield data[i:i + batch_size]

# Function to convert MongoDB ObjectId to string
def convert_mongodb_ids(data):
    """Convert MongoDB ObjectId fields to strings and handle arrays like tags"""
    if isinstance(data, dict):
        result = {}
        for key, value in data.items():
            if key == '_id' and isinstance(value, dict) and '$oid' in value:
                result[key] = value['$oid']
            elif key == 'tags' and isinstance(value, list):
                # Convert tags array to a comma-separated string
                result[key] = ','.join(value)
            elif isinstance(value, (dict, list)):
                result[key] = convert_mongodb_ids(value)
            else:
                result[key] = value
        return result
    elif isinstance(data, list):
        return [convert_mongodb_ids(item) for item in data]
    else:
        return data

try:
    # Load scraped data from JSON file
    base_dir = Path("C:/Users/91939/Desktop/MPS")
    data_file = base_dir / "data" / "metadata1.json"
    output_dir = base_dir / "data" / "vector_store"
    docs_dir = base_dir / "data" / "Docs"
    
    # Create directories if they don't exist
    output_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    # Check if embeddings already exist
    embeddings_path = docs_dir / "embeddings.npy"
    metadata_path = docs_dir / "metadata1.json"
    
    if embeddings_path.exists() and metadata_path.exists():
        logger.info("Embeddings and metadata files already exist. Checking if regeneration is needed...")
        
        # Load existing metadata to check if it matches the source data
        with open(metadata_path, 'r', encoding='utf-8') as file:
            existing_metadata = json.load(file)
        
        with open(data_file, 'r', encoding='utf-8') as file:
            source_data = json.load(file)
        
        # Simple check if the number of documents matches
        if len(existing_metadata) == len(source_data):
            logger.info(f"Existing embeddings and metadata files contain {len(existing_metadata)} documents, matching source data.")
            logger.info("No regeneration needed. Use the existing embeddings.")
            exit(0)
        else:
            logger.info(f"Existing metadata has {len(existing_metadata)} documents, but source data has {len(source_data)} documents.")
            logger.info("Regenerating embeddings to match source data.")
    
    # If we get here, we need to generate embeddings
    logger.info(f"Loading data from {data_file}")
    with open(data_file, 'r', encoding='utf-8') as file:
        scraped_data = json.load(file)
    logger.info(f"Loaded {len(scraped_data)} schemes")

    # Convert MongoDB ObjectId fields to strings
    logger.info("Converting MongoDB ObjectId fields to strings")
    scraped_data = convert_mongodb_ids(scraped_data)

    # Preprocessing function
    def preprocess_text(text):
        text = re.sub(r'\n', ' ', text)
        text = re.sub(r'\u2019', "'", text)
        # Remove extra whitespace
        text = ' '.join(text.split())
        return text
    
    # Initialize Sentence Transformer model
    logger.info("Initializing Sentence Transformer model")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Log the embedding dimension for verification
    sample_text = "This is a sample text to check embedding dimensions."
    sample_embedding = model.encode(sample_text)
    embedding_dim = len(sample_embedding)
    logger.info(f"Embedding dimension: {embedding_dim}")

    # Initialize ChromaDB client
    logger.info("Initializing ChromaDB client")
    client = chromadb.PersistentClient(
        path=str(output_dir),
        settings=Settings(
            anonymized_telemetry=False,
            allow_reset=True
        )
    )

    # Create or get the collection
    try:
        if "gov_schemes" in [col.name for col in client.list_collections()]:
            logger.info("Collection [gov_schemes] already exists")
            collection = client.get_collection("gov_schemes")
        else:
            logger.info("Creating new collection [gov_schemes]")
            collection = client.create_collection(
                name="gov_schemes",
                metadata={"hnsw:space": "cosine"}
            )
    except Exception as e:
        logger.error(f"Error with collection: {str(e)}")
        raise

    # Process and store embeddings
    logger.info("Generating and storing embeddings...")
    
    # Generate embeddings first
    documents = [
        f"{doc.get('scheme_name', '')} {doc.get('details', '')} {doc.get('benefits', '')} {doc.get('eligibility', '')} {doc.get('application_process', '')} {doc.get('documents_required', '')}"
        for doc in scraped_data
    ]
    
    # Process in batches to avoid memory issues
    all_embeddings = []
    for batch in tqdm(batch_generator(documents, batch_size=32), desc="Generating embeddings"):
        batch_embeddings = model.encode(batch)
        all_embeddings.append(batch_embeddings)
    
    embeddings = np.vstack(all_embeddings)
    logger.info(f"Generated embeddings with dimension {embeddings.shape[1]}")
    
    # Add embeddings and documents to the collection
    collection.add(
        embeddings=embeddings.tolist(),
        documents=documents,
        metadatas=[
            {k: v for k, v in doc.items() if k != 'embedding'} for doc in scraped_data
        ],
        ids=[str(i) for i in range(len(scraped_data))]
    )
    
    # Verify the collection has documents
    try:
        num_docs = len(collection.get())
        logger.info(f"Verified collection has {num_docs} documents")
    except Exception as e:
        logger.error(f"Error verifying collection: {str(e)}")
        raise

    # Save embeddings and metadata to files
    metadata = [
        {
            **doc,
            "content": f"{doc.get('scheme_name', '')} {doc.get('details', '')} {doc.get('benefits', '')} {doc.get('eligibility', '')} {doc.get('application_process', '')} {doc.get('documents_required', '')}"
        }
        for doc in scraped_data
    ]

    np.save(embeddings_path, embeddings)
    with open(metadata_path, 'w', encoding='utf-8') as file:
        json.dump(metadata, file, ensure_ascii=False, indent=4)

    logger.info(f"Successfully processed and stored {len(scraped_data)} schemes")
    logger.info(f"Embeddings stored in ChromaDB and saved to {docs_dir}")

except Exception as e:
    logger.error(f"An error occurred: {str(e)}")
    raise

