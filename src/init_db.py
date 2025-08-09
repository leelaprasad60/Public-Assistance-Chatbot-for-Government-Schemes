
import os
import chromadb
from chromadb.config import Settings
from pathlib import Path
import logging
import shutil

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('init_db.log'),
        logging.StreamHandler()
    ]
)

def initialize_database():
    try:
        # Get the current directory
        current_dir = Path.cwd()
        persist_directory = str(current_dir / "vector_store")
        
        # Remove existing database if it exists
        if os.path.exists(persist_directory):
            logging.info("Removing existing database...")
            shutil.rmtree(persist_directory)
        
        # Create the directory
        os.makedirs(persist_directory, exist_ok=True)
        
        # Initialize Chroma client
        client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Create the collection
        collection = client.create_collection(
            name="gov_schemes",
            metadata={"hnsw:space": "cosine"}
        )
        
        logging.info("Database initialized successfully")
        return True
    except Exception as e:
        logging.error(f"Failed to initialize database: {str(e)}")
        return False

if __name__ == "__main__":
    initialize_database() 













    