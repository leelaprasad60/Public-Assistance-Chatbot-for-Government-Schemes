import os
import shutil
import json
from pathlib import Path
import logging
import re

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def convert_mongodb_types(obj):
    """Convert MongoDB-specific types to JSON-serializable types"""
    if isinstance(obj, dict):
        return {k: convert_mongodb_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_mongodb_types(item) for item in obj]
    elif isinstance(obj, str) and re.match(r'^\d{24}$', obj):  # Potential ObjectId
        return obj  # Keep as string
    elif isinstance(obj, (int, float, bool, str, type(None))):
        return obj
    else:
        # Convert any other type to string
        return str(obj)

def copy_metadata_file():
    """Copy metadata1.json to the correct location and ensure it's properly formatted"""
    try:
        # Define paths
        base_dir = Path("C:/Users/91939/Desktop/MPS")
        source_file = base_dir / "data" / "metadata1.json"
        target_dir = base_dir / "data" / "Docs"
        target_file = target_dir / "metadata1.json"
        
        # Create target directory if it doesn't exist
        os.makedirs(target_dir, exist_ok=True)
        
        # Check if source file exists
        if not source_file.exists():
            logger.error(f"Source file not found: {source_file}")
            return False
        
        # Read the source file to check its format
        with open(source_file, 'r', encoding='utf-8') as file:
            data = json.load(file)
        
        # Process the data to ensure it's compatible with ChromaDB
        processed_data = []
        for item in data:
            # Convert MongoDB types to JSON-serializable types
            processed_item = convert_mongodb_types(item)
            
            # Ensure content field exists
            if 'content' not in processed_item:
                processed_item['content'] = f"{processed_item.get('scheme_name', '')} {processed_item.get('details', '')} {processed_item.get('benefits', '')} {processed_item.get('eligibility', '')} {processed_item.get('application_process', '')} {processed_item.get('documents_required', '')}"
            
            # Handle tags if they exist
            if 'tags' in processed_item:
                if isinstance(processed_item['tags'], list):
                    processed_item['tags'] = ','.join(processed_item['tags'])
                elif isinstance(processed_item['tags'], dict):
                    # Handle case where tags might be a dict with $oid
                    processed_item['tags'] = str(processed_item['tags'])
            
            # Remove any fields that might cause issues with ChromaDB
            if '_id' in processed_item:
                processed_item['_id'] = str(processed_item['_id'])
            
            processed_data.append(processed_item)
        
        # Write the processed data to the target file
        with open(target_file, 'w', encoding='utf-8') as file:
            json.dump(processed_data, file, ensure_ascii=False, indent=4)
        
        logger.info(f"Successfully copied and processed metadata file to {target_file}")
        logger.info(f"Processed {len(processed_data)} items")
        return True
    
    except Exception as e:
        logger.error(f"Error copying metadata file: {str(e)}")
        return False

if __name__ == "__main__":
    try:
        # Call the copy_metadata_file function directly
        copy_metadata_file()
    except Exception as e:
        logging.error(f"Fatal error: {str(e)}")
        print(f"An unexpected error occurred: {str(e)}") 