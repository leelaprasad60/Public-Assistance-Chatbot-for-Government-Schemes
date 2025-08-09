import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Any
import pymongo
from pymongo import MongoClient
import google.generativeai as genai
from dotenv import load_dotenv
import time

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('update_mongodb_domains.log'),
        logging.StreamHandler()
    ]
)

# Load environment variables
load_dotenv()

# Configure Google Generative AI
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    logging.error("GOOGLE_API_KEY not found in environment variables")
    raise ValueError("GOOGLE_API_KEY environment variable is required")

try:
    genai.configure(api_key=GOOGLE_API_KEY)
    model = genai.GenerativeModel('gemini-2.0-flash')
except Exception as e:
    logging.error(f"Failed to configure Gemini API: {str(e)}")
    raise

# MongoDB connection
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = os.environ.get("DB_NAME", "mydb")
COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "scheme_data")

# Define available domains - consolidated into main categories
AVAILABLE_DOMAINS = [
    "education",
    "welfare",
    "employment",
    "healthcare",
    "agriculture",
    "skill_development",
    "environment"
]

# Define domain mappings for consolidation
DOMAIN_MAPPINGS = {
    # Main domains remain the same
    "education": "education",
    "welfare": "welfare",
    "employment": "employment",
    "healthcare": "healthcare",
    "agriculture": "agriculture",
    "skill_development": "skill_development",
    "environment": "environment",
    
    # Consolidated domains
    "housing": "welfare",  # Housing schemes are welfare-related
    "infrastructure": "welfare",  # Infrastructure is part of welfare
    "financial_inclusion": "welfare",  # Financial inclusion is welfare
    "women_empowerment": "welfare",  # Women empowerment is welfare
    "youth_development": "education",  # Youth development is education
    "senior_citizens": "welfare",  # Senior citizens schemes are welfare
    "disability_support": "welfare",  # Disability support is welfare
    "disaster_relief": "welfare"  # Disaster relief is welfare
}

def connect_to_mongodb():
    """Connect to MongoDB and return the collection"""
    try:
        client = MongoClient(MONGO_URI)
        db = client[DB_NAME]
        collection = db[COLLECTION_NAME]
        logging.info(f"Connected to MongoDB: {MONGO_URI}")
        return collection
    except Exception as e:
        logging.error(f"Failed to connect to MongoDB: {str(e)}")
        raise

def determine_domain_with_ai(content: str, scheme_name: str) -> str:
    """Determine the primary domain for a scheme using Google Generative AI"""
    try:
        prompt = f"""
        Determine the PRIMARY domain for the following government scheme. 
        Return ONLY the domain name as a string, with no additional text.
        
        Available domains:
        {', '.join(AVAILABLE_DOMAINS)}
        
        Each scheme should be assigned to EXACTLY ONE domain, even if it could potentially fit into multiple domains.
        Choose the domain that best represents the PRIMARY purpose of the scheme.
        
        Scheme name: {scheme_name}
        Content:
        {content}
        """
        
        response = model.generate_content(prompt)
        domain = response.text.strip().lower()
        
        # Clean up the response
        if domain.startswith("```"):
            domain = domain.split("\n")[0].replace("```", "").strip()
        if domain.endswith("```"):
            domain = domain.replace("```", "").strip()
        
        # Map to consolidated domain if needed
        if domain in DOMAIN_MAPPINGS:
            domain = DOMAIN_MAPPINGS[domain]
        
        # Validate domain
        if domain not in AVAILABLE_DOMAINS:
            logging.warning(f"AI returned invalid domain: {domain}. Using rule-based fallback.")
            return determine_domain_rule_based(content, scheme_name)
        
        return domain
    except Exception as e:
        logging.error(f"Error determining domain with AI: {str(e)}")
        # Fallback to rule-based determination
        return determine_domain_rule_based(content, scheme_name)

def determine_domain_rule_based(content: str, scheme_name: str) -> str:
    """Determine the primary domain using rule-based approach as fallback"""
    content = content.lower()
    scheme_name = scheme_name.lower()
    
    # Define keywords for each domain - consolidated
    domain_keywords = {
        "education": [
            "education", "school", "college", "university", "student", "scholarship", 
            "academic", "learning", "training", "degree", "diploma", "course", "youth", 
            "young", "adolescent", "teen", "career", "guidance", "mentorship", "leadership"
        ],
        "welfare": [
            "welfare", "relief", "assistance", "support", "pension", "disability", 
            "senior", "elderly", "orphan", "widow", "family", "child", "women", 
            "vulnerable", "housing", "house", "home", "residence", "apartment", 
            "flat", "construction", "renovation", "repair", "shelter", "accommodation",
            "infrastructure", "road", "bridge", "transport", "communication", 
            "electricity", "water", "sanitation", "urban", "development", 
            "bank", "account", "loan", "credit", "finance", "financial", "insurance", 
            "pension", "savings", "microfinance", "aadhar", "digital", "female", 
            "girl", "mother", "gender", "empowerment", "equality", "feminine", 
            "maternity", "pregnancy", "childcare", "old", "aged", "retirement", 
            "vayoshreshtha", "old-age", "geriatric", "retired", "disabled", 
            "handicap", "accessibility", "inclusive", "assistive", "wheelchair", 
            "hearing", "visual", "physical", "disaster", "calamity", "emergency", 
            "flood", "earthquake", "cyclone", "drought", "rehabilitation", "resettlement"
        ],
        "employment": [
            "employment", "job", "work", "career", "salary", "wage", "employment", 
            "unemployed", "self-employed", "entrepreneur", "business", "startup"
        ],
        "healthcare": [
            "health", "medical", "hospital", "clinic", "treatment", "medicine", 
            "doctor", "nurse", "healthcare", "insurance", "disease", "disability"
        ],
        "agriculture": [
            "agriculture", "farm", "farmer", "crop", "irrigation", "soil", "harvest", 
            "agricultural", "rural", "land", "cultivation", "fishery", "fishermen"
        ],
        "skill_development": [
            "skill", "training", "vocational", "technical", "craft", "handicraft", 
            "artisan", "workshop", "certification", "apprenticeship"
        ],
        "environment": [
            "environment", "climate", "pollution", "conservation", "forest", 
            "wildlife", "biodiversity", "renewable", "energy", "solar", "wind", "waste"
        ]
    }
    
    # Count keyword matches for each domain
    domain_scores = {domain: 0 for domain in AVAILABLE_DOMAINS}
    
    # Check scheme name first (higher weight)
    for domain, keywords in domain_keywords.items():
        for keyword in keywords:
            if keyword in scheme_name:
                domain_scores[domain] += 3  # Higher weight for matches in scheme name
    
    # Then check content
    for domain, keywords in domain_keywords.items():
        for keyword in keywords:
            if keyword in content:
                domain_scores[domain] += 1
    
    # Find the domain with the highest score
    if max(domain_scores.values()) == 0:
        # If no matches found, default to welfare
        return "welfare"
    
    return max(domain_scores.items(), key=lambda x: x[1])[0]

def update_mongodb_domains():
    """Update domains in MongoDB documents"""
    try:
        # Connect to MongoDB
        collection = connect_to_mongodb()
        
        # Get all documents without domain
        documents = collection.find({"domain": {"$exists": False}})
        total_docs = collection.count_documents({"domain": {"$exists": False}})
        
        logging.info(f"Found {total_docs} documents without domain")
        
        # Process documents in batches
        batch_size = 10
        processed = 0
        updated = 0
        
        for doc in documents:
            try:
                processed += 1
                
                # Extract content
                content = doc.get("content", "")
                scheme_name = doc.get("scheme_name", "")
                
                if not content:
                    # Try to get content from other fields
                    content = ""
                    for field in ["details", "eligibility", "benefits", "application_process", "documents_required"]:
                        if field in doc and doc[field]:
                            content += doc[field] + "\n\n"
                    
                    if not content:
                        logging.warning(f"Document {doc.get('_id')} has no content, skipping")
                        continue
                
                # Determine domain using AI
                domain = determine_domain_with_ai(content, scheme_name)
                
                # Update document with domain
                collection.update_one(
                    {"_id": doc["_id"]},
                    {"$set": {"domain": domain}}
                )
                
                updated += 1
                logging.info(f"Updated document {doc.get('_id')} with domain: {domain}")
                
                # Add a small delay to avoid rate limiting
                time.sleep(0.5)
                
                # Log progress
                if processed % batch_size == 0:
                    logging.info(f"Processed {processed}/{total_docs} documents, updated {updated}")
                
            except Exception as e:
                logging.error(f"Error processing document {doc.get('_id')}: {str(e)}")
                continue
        
        logging.info(f"Completed processing {processed} documents, updated {updated}")
        
    except Exception as e:
        logging.error(f"Error updating MongoDB domains: {str(e)}")

if __name__ == "__main__":
    update_mongodb_domains() 