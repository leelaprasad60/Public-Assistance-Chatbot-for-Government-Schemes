import os
import requests
from bs4 import BeautifulSoup
from langchain_community.vectorstores import Chroma
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from pathlib import Path
from dotenv import load_dotenv
import re
import json
import logging
from logging.handlers import RotatingFileHandler
from typing import List, Dict, Any, Optional
import streamlit as st
import chromadb
from chromadb.config import Settings
import numpy as np
from langchain_core.documents import Document

# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        RotatingFileHandler('model.log', maxBytes=5*1024*1024, backupCount=3),
        RotatingFileHandler('chatbot.log', maxBytes=5*1024*1024, backupCount=3),
        logging.StreamHandler()
    ]
)

# Load environment variables from .env file
load_dotenv()

# Configure Gemini API
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    logging.error("GOOGLE_API_KEY not found in environment variables")
    raise ValueError("GOOGLE_API_KEY environment variable is required")

try:
    genai.configure(api_key=GOOGLE_API_KEY)
    # Configure the model with specific parameters for better output
    generation_config = {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 40,
        "max_output_tokens": 2048,
    }
    safety_settings = [
        {
            "category": "HARM_CATEGORY_HARASSMENT",
            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
        },
        {
            "category": "HARM_CATEGORY_HATE_SPEECH",
            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
        },
        {
            "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
        },
        {
            "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
        },
    ]
    
    model = genai.GenerativeModel(
        model_name='gemini-pro',
        generation_config=generation_config,
        safety_settings=safety_settings
    )
except Exception as e:
    logging.error(f"Failed to configure Gemini API: {str(e)}")
    raise

# Load the SentenceTransformer model
try:
    sentence_transformer = SentenceTransformer('all-MiniLM-L6-v2')
except Exception as e:
    logging.error(f"Failed to load SentenceTransformer model: {str(e)}")
    raise

# Define the embedding function
class EmbeddingFunction:
    def __init__(self, model):
        self.model = model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        try:
            return [self.model.encode(text).tolist() for text in texts]
        except Exception as e:
            logging.error(f"Error embedding documents: {str(e)}")
            raise

    def embed_query(self, text: str) -> List[float]:
        try:
            return self.model.encode(text).tolist()
        except Exception as e:
            logging.error(f"Error embedding query: {str(e)}")
            raise

embedding_function = EmbeddingFunction(sentence_transformer)

# Initialize Chroma vector store with the embedding function
try:
    base_dir = Path("C:/Users/91939/Desktop/MPS")
    persist_directory = str(base_dir / "data" / "vector_store")
    docs_directory = base_dir / "data" / "Docs"

    # Check directory permissions
    if not os.access(persist_directory, os.W_OK):
        raise PermissionError(f"Persist directory {persist_directory} is not writable.")

    os.makedirs(persist_directory, exist_ok=True)
    os.makedirs(docs_directory, exist_ok=True)

    # Get a sample embedding to check dimensions
    sample_text = "This is a sample text to check embedding dimensions."
    sample_embedding = sentence_transformer.encode(sample_text)
    embedding_dim = len(sample_embedding)
    logging.info(f"Current embedding dimension: {embedding_dim}")

    # Initialize ChromaDB client
    client = chromadb.PersistentClient(
        path=persist_directory,
        settings=Settings(
            anonymized_telemetry=False,
            allow_reset=True
        )
    )

    # Create or get the collection
    try:
        if "gov_schemes" in [col.name for col in client.list_collections()]:
            logging.info("Collection [gov_schemes] already exists")
            collection = client.get_collection("gov_schemes")
        else:
            logging.info("Creating new collection [gov_schemes]")
            collection = client.create_collection(
                name="gov_schemes",
                metadata={"hnsw:space": "cosine"}
            )
    except Exception as e:
        logging.error(f"Error with collection: {str(e)}")
        raise

    vector_store = Chroma(
        client=client,
        collection_name="gov_schemes",
        embedding_function=embedding_function,
        persist_directory=persist_directory
    )

    logging.info("Chroma vector store initialized successfully")

except Exception as e:
    logging.error(f"Failed to initialize Chroma vector store: {str(e)}")
    raise

def web_retrieve(query: str) -> List[str]:
    """Retrieve information from web search"""
    try:
        url = "https://www.google.com/search?q=" + query
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, 'html.parser')
        snippets = []

        for g in soup.find_all(class_='BVG0Nb'):
            snippet = g.text
            snippets.append(snippet)

        if not snippets:
            logging.warning("No snippets found during web retrieval.")
            return ["No relevant information found from the web search."]

        return snippets
    except Exception as e:
        logging.error(f"Error in web retrieval: {str(e)}")
        return ["I encountered an error while retrieving information from the web."]

def generate_fallback_response(query: str, context: str, source_info: str) -> str:
    """Generate a fallback response when Gemini API fails"""
    try:
        if not context or context.strip() == "No relevant information found.":
            return "• No information found about this government scheme. Please try rephrasing your question or ask about a different scheme."

        # Extract key information from context
        lines = context.split('\n')
        bullet_points = []

        for line in lines:
            line = line.strip()
            if line and not line.startswith("Source:"):
                # Convert line to bullet point
                bullet_points.append(f"• {line}")

        if bullet_points:
            return "\n".join(bullet_points)
        else:
            return "• No specific information available about this government scheme."
    except Exception as e:
        logging.error(f"Error in fallback response generation: {str(e)}")
        return "• Error processing your request. Please try again."

def generate_response(query: str, retrieved_docs: List[Any]) -> str:
    """Generate response using Gemini API"""
    try:
        context = "No relevant information found."
        source_info = "No source information available."

        if retrieved_docs:
            context = "\n\n".join([f"Source: {doc.metadata.get('scheme_name', 'Unknown')}\n{doc.page_content}" for doc in retrieved_docs if doc.page_content.strip()])
            source_info = "The information is retrieved from the local vector store containing scraped government scheme data."
        else:
            web_results = web_retrieve(query)
            if not web_results:
                context = "I couldn't find relevant information in the provided documents or on the web."
                source_info = "No relevant information was found in the local data or on the web."
            else:
                context = "\n\n".join(web_results)
                source_info = "The information is retrieved from web search results."

        prompt = f"""
        Query: {query}

        Context: {context}

        You are an AI assistant for answering questions only about government schemes of India. 
        Use the provided context to answer the question. 
        
        IMPORTANT FORMATTING INSTRUCTIONS:
        1. Format your response as bullet points only
        2. Each main point should start with a bullet point (•)
        3. Sub-points should be indented and also use bullet points
        4. Keep each point concise and to the point
        5. Do not include any introductory or concluding text
        6. Do not include any explanations outside of bullet points
        7. Do not include any source citations in the bullet points
        8. If the information is about a specific scheme, start with the scheme name as the first bullet point
        
        Do not generate information that is not in the context. 
        For any other question, say that the query was not about any government scheme.
        """

        # Generate response using Gemini
        response = model.generate_content(prompt)
        
        # Format the response
        if response.text:
            # Ensure proper bullet point formatting
            formatted_lines = []
            for line in response.text.split('\n'):
                line = line.strip()
                if line:
                    if not line.startswith('•'):
                        line = f"• {line}"
                    formatted_lines.append(line)
            return '\n'.join(formatted_lines)
        else:
            return "• No relevant information found for your query."
            
    except Exception as e:
        logging.error(f"Error in response generation: {str(e)}")
        return generate_fallback_response(query, context, source_info)

def process_user_query(query: str) -> str:
    """Process user query and generate response"""
    global vector_store
    try:
        query = query.lower().strip()  # Normalize query
        logging.info(f"Normalized user query: {query}")
        
        # Retrieve documents from the vector store
        try:
            # First try to get documents
            retrieved_docs = vector_store.similarity_search(query, k=5)
            logging.info(f"Retrieved {len(retrieved_docs)} documents")
            
            if not retrieved_docs:
                # If no documents found, try to reinitialize the vector store
                logging.info("No documents found, attempting to reinitialize vector store...")
                vector_store = initialize_vector_store()
                retrieved_docs = vector_store.similarity_search(query, k=5)
                logging.info(f"Retrieved {len(retrieved_docs)} documents after reinitialization")
                
                if not retrieved_docs:
                    return "I couldn't find any relevant schemes for your query. Please try asking about a specific scheme or provide more details."

        except Exception as e:
            logging.error(f"Error retrieving documents from vector store: {str(e)}")
            # If the collection doesn't exist, try to reinitialize it
            if "Collection" in str(e) and "does not exists" in str(e):
                logging.info("Attempting to reinitialize vector store...")
                vector_store = initialize_vector_store()
                retrieved_docs = vector_store.similarity_search(query, k=5)
                logging.info(f"Retrieved {len(retrieved_docs)} documents after reinitialization")
            else:
                raise

        # Check if the query is about eligibility
        if "eligibility" in query or "eligible" in query:
            if not st.session_state.get("user_profile"):
                return "User profile not found. Please create a profile to check eligibility."
            response = check_eligibility(query, retrieved_docs, st.session_state.user_profile)
        # Check if the query is about applying for a scheme
        elif "apply for" in query or "how to apply" in query or "application process" in query:
            response = get_application_details(query, retrieved_docs)
        else:
            # Handle general queries
            response = generate_response(query, retrieved_docs)

        logging.info(f"Response generated successfully")
        return response
    except Exception as e:
        logging.error(f"Error processing query: {str(e)}")
        return "I encountered an error while processing your request. Please try again later."

def initialize_vector_store():
    """Initialize the vector store and return it"""
    try:
        base_dir = Path("C:/Users/91939/Desktop/MPS")
        persist_directory = str(base_dir / "data" / "vector_store")
        docs_directory = base_dir / "data" / "Docs"

        # Check directory permissions
        if not os.access(persist_directory, os.W_OK):
            raise PermissionError(f"Persist directory {persist_directory} is not writable.")

        os.makedirs(persist_directory, exist_ok=True)
        os.makedirs(docs_directory, exist_ok=True)

        # Get a sample embedding to check dimensions
        sample_text = "This is a sample text to check embedding dimensions."
        sample_embedding = sentence_transformer.encode(sample_text)
        embedding_dim = len(sample_embedding)
        logging.info(f"Current embedding dimension: {embedding_dim}")

        # Initialize ChromaDB client
        client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )

        # Create or get the collection
        try:
            if "gov_schemes" in [col.name for col in client.list_collections()]:
                logging.info("Collection [gov_schemes] already exists")
                collection = client.get_collection("gov_schemes")
            else:
                logging.info("Creating new collection [gov_schemes]")
                collection = client.create_collection(
                    name="gov_schemes",
                    metadata={"hnsw:space": "cosine"}
                )
        except Exception as e:
            logging.error(f"Error with collection: {str(e)}")
            raise

        vector_store = Chroma(
            client=client,
            collection_name="gov_schemes",
            embedding_function=embedding_function,
            persist_directory=persist_directory
        )

        logging.info("Chroma vector store initialized successfully")
        return vector_store

    except Exception as e:
        logging.error(f"Failed to initialize Chroma vector store: {str(e)}")
        raise

def load_user_profile(name: str) -> Dict[str, Any]:
    """Load user profile from file"""
    try:
        base_dir = Path("C:/Users/91939/Desktop/MPS")
        profile_file = base_dir / "data" / "profiles" / f"{name.lower().replace(' ', '_')}_profile.json"
        logging.info(f"Looking for user profile at: {profile_file}")
        if profile_file.exists():
            with open(profile_file, 'r') as f:
                logging.info(f"User profile loaded successfully: {profile_file}")
                return json.load(f)
        logging.warning(f"User profile not found: {profile_file}")
        return None
    except Exception as e:
        logging.error(f"Error loading user profile: {str(e)}")
        return None

def get_application_details(query: str, retrieved_docs: List[Document]) -> str:
    """Retrieve application details for a scheme including application link, process, and required documents"""
    try:
        logging.info(f"Retrieving application details for query: {query}")
        
        # Extract scheme name from query if possible
        scheme_name = None
        if "apply for" in query.lower():
            scheme_match = re.search(r'apply for (.*?)(?:scheme|program|benefit|$)', query, re.IGNORECASE)
            if scheme_match:
                scheme_name = scheme_match.group(1).strip()
                logging.info(f"Extracted scheme name from query: {scheme_name}")
        
        # If no scheme name found, use the first document's scheme name
        if not scheme_name and retrieved_docs:
            scheme_name = retrieved_docs[0].metadata.get('scheme_name', 'Unknown Scheme')
        
        # Initialize response sections
        application_links = set()  # Use set to avoid duplicates
        application_process = []
        required_documents = []
        
        # Extract information from retrieved documents
        for doc in retrieved_docs:
            content = doc.page_content.lower()
            
            # Look for application links with more patterns
            link_patterns = [
                r'apply online at[:\s]+([^\s\n]+)',
                r'website[:\s]+([^\s\n]+)',
                r'portal[:\s]+([^\s\n]+)',
                r'apply at[:\s]+([^\s\n]+)',
                r'application[:\s]+([^\s\n]+)',
                r'visit[:\s]+([^\s\n]+)',
                r'access[:\s]+([^\s\n]+)',
                r'log in to[:\s]+([^\s\n]+)',
                r'register at[:\s]+([^\s\n]+)'
            ]
            
            for pattern in link_patterns:
                link_matches = re.finditer(pattern, content)
                for match in link_matches:
                    link = match.group(1)
                    if not link.startswith(('http://', 'https://')):
                        link = 'https://' + link
                    application_links.add(link)
            
            # Extract application process with more section identifiers
            process_sections = [
                ('how to apply', r'how to apply[:\s]+(.*?)(?=\n\n|$)'),
                ('application process', r'application process[:\s]+(.*?)(?=\n\n|$)'),
                ('steps', r'steps[:\s]+(.*?)(?=\n\n|$)'),
                ('procedure', r'procedure[:\s]+(.*?)(?=\n\n|$)'),
                ('process', r'process[:\s]+(.*?)(?=\n\n|$)'),
                ('instructions', r'instructions[:\s]+(.*?)(?=\n\n|$)')
            ]
            
            for section_name, pattern in process_sections:
                process_match = re.search(pattern, content, re.DOTALL | re.IGNORECASE)
                if process_match:
                    steps = process_match.group(1).strip()
                    # Split by both newlines and common separators
                    step_list = re.split(r'\n|\d+\.|\*|\-|\•', steps)
                    application_process.extend([step.strip() for step in step_list if step.strip()])
            
            # Extract required documents with more section identifiers
            docs_sections = [
                ('required documents', r'required documents[:\s]+(.*?)(?=\n\n|$)'),
                ('documents needed', r'documents needed[:\s]+(.*?)(?=\n\n|$)'),
                ('documents required', r'documents required[:\s]+(.*?)(?=\n\n|$)'),
                ('documents to submit', r'documents to submit[:\s]+(.*?)(?=\n\n|$)'),
                ('documents for application', r'documents for application[:\s]+(.*?)(?=\n\n|$)'),
                ('documents to be submitted', r'documents to be submitted[:\s]+(.*?)(?=\n\n|$)')
            ]
            
            for section_name, pattern in docs_sections:
                docs_match = re.search(pattern, content, re.DOTALL | re.IGNORECASE)
                if docs_match:
                    docs = docs_match.group(1).strip()
                    # Split by both newlines and common separators
                    doc_list = re.split(r'\n|\d+\.|\*|\-|\•', docs)
                    required_documents.extend([doc.strip() for doc in doc_list if doc.strip()])
        
        # Format the response
        response = [f"• **{scheme_name}**"]
        
        # Add application links
        response.append(f"• **Application Links:**")
        if application_links:
            for link in application_links:
                response.append(f"  • {link}")
        else:
            response.append("  • Application links not found in the provided information.")
        
        # Add application process
        response.append(f"• **Application Process:**")
        if application_process:
            # Remove duplicates while preserving order
            seen = set()
            unique_process = []
            for step in application_process:
                if step not in seen:
                    seen.add(step)
                    unique_process.append(step)
            
            for i, step in enumerate(unique_process, 1):
                response.append(f"  • Step {i}: {step}")
        else:
            response.append("  • Application process details not found in the provided information.")
        
        # Add required documents
        response.append(f"• **Required Documents:**")
        if required_documents:
            # Remove duplicates while preserving order
            seen = set()
            unique_docs = []
            for doc in required_documents:
                if doc not in seen:
                    seen.add(doc)
                    unique_docs.append(doc)
            
            for doc in unique_docs:
                response.append(f"  • {doc}")
        else:
            response.append("  • Document requirements not found in the provided information.")
        
        return "\n".join(response)
    except Exception as e:
        logging.error(f"Error retrieving application details: {str(e)}")
        return "• Error retrieving application details. Please try again later."

def check_eligibility(query: str, retrieved_docs: List[Document], user_profile: Dict[str, Any]) -> Dict[str, Any]:
    """Check eligibility for government schemes based on user profile"""
    try:
        logging.info(f"Checking eligibility for user profile: {user_profile}")
        
        # Get all documents from the vector store instead of just the retrieved ones
        try:
            # Use a very large k value to get all documents
            all_docs = vector_store.similarity_search("", k=3000)  # This should cover all 2066 schemes
            total_schemes_checked = len(all_docs)
            logging.info(f"Checking eligibility for all {total_schemes_checked} schemes in the database")
        except Exception as e:
            logging.error(f"Error retrieving all documents: {str(e)}")
            # Fall back to retrieved docs if getting all docs fails
            all_docs = retrieved_docs
            total_schemes_checked = len(retrieved_docs)
            logging.info(f"Falling back to {total_schemes_checked} retrieved schemes")
        
        if not all_docs:
            return {
                "error": "No schemes found for eligibility check. Please try again later.",
                "total_schemes_checked": 0
            }
        
        eligible_schemes = []
        ineligible_schemes = []
        low_relevance_schemes = []  # Schemes with fewer than 3 matching tags
        
        for doc in all_docs:
            scheme_name = doc.metadata.get('scheme_name', 'Unknown Scheme')
            scheme_content = doc.page_content.lower()
            
            # Default to eligible unless explicitly found ineligible
            is_eligible = True
            ineligibility_reason = ""
            matching_tags = 0
            matched_tag_details = []
            
            # Check if the document has tags and use them for eligibility matching
            if 'tags' in doc.metadata and doc.metadata['tags']:
                # Tags are stored as a comma-separated string
                scheme_tags = doc.metadata['tags'].split(',')
                logging.info(f"Scheme tags: {scheme_tags}")
                
                # Check for contrasting tags first
                # Disability check
                if user_profile.get('disability') is not None:
                    has_disability_tag = any('disability' in tag.lower() for tag in scheme_tags)
                    if has_disability_tag and not user_profile['disability']:
                        is_eligible = False
                        ineligibility_reason = "Scheme requires disability but user has none"
                
                # Category check
                if user_profile.get('category'):
                    categories = [cat.lower() for cat in user_profile['category']]
                    # Check for SC/ST/OBC/EWS tags if user is not in those categories
                    if "sc" in scheme_tags and "sc" not in categories:
                        is_eligible = False
                        ineligibility_reason = "Scheme for SC category but user is not SC"
                    if "st" in scheme_tags and "st" not in categories:
                        is_eligible = False
                        ineligibility_reason = "Scheme for ST category but user is not ST"
                    if "obc" in scheme_tags and "obc" not in categories:
                        is_eligible = False
                        ineligibility_reason = "Scheme for OBC category but user is not OBC"
                    if "ews" in scheme_tags and "ews" not in categories:
                        is_eligible = False
                        ineligibility_reason = "Scheme for EWS category but user is not EWS"
                
                # State check
                if user_profile.get('state'):
                    state = user_profile['state'].lower()
                    state_specific_tags = [tag for tag in scheme_tags if any(s in tag.lower() for s in ['state_', 'only_'])]
                    if state_specific_tags and not any(state in tag.lower() for tag in state_specific_tags):
                        is_eligible = False
                        ineligibility_reason = f"Scheme for different state than {state}"
                
                # Occupation check
                if user_profile.get('occupation'):
                    occupation = user_profile['occupation'].lower()
                    occupation_specific_tags = [tag for tag in scheme_tags if 'occupation_' in tag.lower()]
                    if occupation_specific_tags and not any(occupation in tag.lower() for tag in occupation_specific_tags):
                        is_eligible = False
                        ineligibility_reason = f"Scheme for different occupation than {occupation}"
                
                # Education check
                if user_profile.get('education'):
                    education = user_profile['education'].lower()
                    education_specific_tags = [tag for tag in scheme_tags if 'education_' in tag.lower()]
                    if education_specific_tags and not any(education in tag.lower() for tag in education_specific_tags):
                        is_eligible = False
                        ineligibility_reason = f"Scheme for different education level than {education}"
                
                # Check if any tag matches user profile criteria
                if user_profile.get('category'):
                    categories = [cat.lower() for cat in user_profile['category']]
                    category_tags = [tag for tag in scheme_tags if any(cat in tag for cat in categories)]
                    if category_tags:
                        matching_tags += len(category_tags)
                        matched_tag_details.extend(category_tags)
                        logging.info(f"Category match found: {category_tags}")
                
                if user_profile.get('occupation'):
                    occupation = user_profile['occupation'].lower()
                    occupation_tags = [tag for tag in scheme_tags if occupation in tag]
                    if occupation_tags:
                        matching_tags += len(occupation_tags)
                        matched_tag_details.extend(occupation_tags)
                        logging.info(f"Occupation match found: {occupation_tags}")
                
                if user_profile.get('state'):
                    state = user_profile['state'].lower()
                    state_tags = [tag for tag in scheme_tags if state in tag]
                    if state_tags:
                        matching_tags += len(state_tags)
                        matched_tag_details.extend(state_tags)
                        logging.info(f"State match found: {state_tags}")
                
                # Check for other tag matches
                if user_profile.get('education'):
                    education = user_profile['education'].lower()
                    education_tags = [tag for tag in scheme_tags if education in tag]
                    if education_tags:
                        matching_tags += len(education_tags)
                        matched_tag_details.extend(education_tags)
                
                if user_profile.get('employment_status'):
                    employment = user_profile['employment_status'].lower()
                    employment_tags = [tag for tag in scheme_tags if employment in tag]
                    if employment_tags:
                        matching_tags += len(employment_tags)
                        matched_tag_details.extend(employment_tags)
                
                if user_profile.get('disability') is not None:
                    disability_tags = [tag for tag in scheme_tags if 'disability' in tag]
                    if disability_tags:
                        matching_tags += len(disability_tags)
                        matched_tag_details.extend(disability_tags)
                
                if user_profile.get('bank_account') is not None:
                    bank_tags = [tag for tag in scheme_tags if 'bank' in tag]
                    if bank_tags:
                        matching_tags += len(bank_tags)
                        matched_tag_details.extend(bank_tags)
            
            # 1. First Priority: Check occupation, category, and state
            # Check occupation eligibility - only if occupation is provided
            if "occupation" in scheme_content and user_profile.get('occupation'):
                occupation = user_profile['occupation'].lower()
                if "only for" in scheme_content and "occupation" in scheme_content:
                    if occupation not in scheme_content:
                        is_eligible = False
                        ineligibility_reason = f"Occupation requirement not met: {occupation}"
            
            # Check category eligibility - only if category is provided
            if is_eligible and "category" in scheme_content and user_profile.get('category'):
                categories = [cat.lower() for cat in user_profile['category']]
                if "only for" in scheme_content:
                    if "sc" in scheme_content and "sc" not in categories:
                        is_eligible = False
                        ineligibility_reason = "Scheme only for SC category"
                    elif "st" in scheme_content and "st" not in categories:
                        is_eligible = False
                        ineligibility_reason = "Scheme only for ST category"
                    elif "obc" in scheme_content and "obc" not in categories:
                        is_eligible = False
                        ineligibility_reason = "Scheme only for OBC category"
                    elif "ews" in scheme_content and "ews" not in categories:
                        is_eligible = False
                        ineligibility_reason = "Scheme only for EWS category"
                    elif "minority" in scheme_content and "minority" not in categories:
                        is_eligible = False
                        ineligibility_reason = "Scheme only for minority communities"
            
            # Check state eligibility - only if state is provided
            if is_eligible and "state" in scheme_content and user_profile.get('state'):
                state = user_profile['state'].lower()
                if "only for" in scheme_content and "state" in scheme_content:
                    if state not in scheme_content:
                        is_eligible = False
                        ineligibility_reason = "State-specific scheme"
            
            # 2. Second Priority: Check income and family size
            # Check income eligibility - only if income is provided
            if is_eligible and "income" in scheme_content:
                # Check personal income
                if user_profile.get('annual_income') is not None:
                    if "below" in scheme_content and "rs" in scheme_content:
                        income_match = re.search(r'below\s+rs\.?\s*(\d+(?:,\d+)*)', scheme_content)
                        if income_match:
                            income_str = income_match.group(1).replace(',', '')
                            income_limit = int(income_str)
                            if user_profile['annual_income'] > income_limit:
                                is_eligible = False
                                ineligibility_reason = f"Personal income limit: below Rs. {income_limit}"
                
                # Check family income if personal income check passed
                if is_eligible and user_profile.get('family_income') is not None:
                    if "family income" in scheme_content and "below" in scheme_content:
                        income_match = re.search(r'family\s+income\s+below\s+rs\.?\s*(\d+(?:,\d+)*)', scheme_content)
                        if income_match:
                            income_str = income_match.group(1).replace(',', '')
                            income_limit = int(income_str)
                            if user_profile['family_income'] > income_limit:
                                is_eligible = False
                                ineligibility_reason = f"Family income limit: below Rs. {income_limit}"
            
            # Check family size eligibility - only if family size is provided
            if is_eligible and "family size" in scheme_content and user_profile.get('family_size') is not None:
                family_size = user_profile['family_size']
                if "maximum" in scheme_content and "family size" in scheme_content:
                    size_match = re.search(r'maximum\s+family\s+size\s+(\d+)', scheme_content)
                    if size_match:
                        max_size = int(size_match.group(1))
                        if family_size > max_size:
                            is_eligible = False
                            ineligibility_reason = f"Maximum family size: {max_size}"
            
            # 3. Third Priority: Check other criteria
            # Check age eligibility - only if age is provided
            if is_eligible and "age" in scheme_content and user_profile.get('age') is not None:
                age = user_profile['age']
                if "above" in scheme_content and "years" in scheme_content:
                    age_match = re.search(r'above\s+(\d+)\s+years', scheme_content)
                    if age_match:
                        required_age = int(age_match.group(1))
                        if age < required_age:
                            is_eligible = False
                            ineligibility_reason = f"Age requirement: above {required_age} years"
                elif "below" in scheme_content and "years" in scheme_content:
                    age_match = re.search(r'below\s+(\d+)\s+years', scheme_content)
                    if age_match:
                        required_age = int(age_match.group(1))
                        if age > required_age:
                            is_eligible = False
                            ineligibility_reason = f"Age requirement: below {required_age} years"
            
            # Check education eligibility - only if education is provided
            if is_eligible and "education" in scheme_content and user_profile.get('education') is not None:
                education = user_profile['education'].lower()
                if "minimum" in scheme_content and "education" in scheme_content:
                    if "10th" in scheme_content and education == "below 10th":
                        is_eligible = False
                        ineligibility_reason = "Minimum education requirement: 10th pass"
                    elif "12th" in scheme_content and education in ["below 10th", "10th pass"]:
                        is_eligible = False
                        ineligibility_reason = "Minimum education requirement: 12th pass"
                    elif "graduate" in scheme_content and education not in ["graduate", "post graduate", "phd"]:
                        is_eligible = False
                        ineligibility_reason = "Minimum education requirement: Graduate"
            
            # Check employment status eligibility - only if employment status is provided
            if is_eligible and "employment" in scheme_content and user_profile.get('employment_status') is not None:
                employment = user_profile['employment_status'].lower()
                if "unemployed" in scheme_content and employment != "unemployed":
                    is_eligible = False
                    ineligibility_reason = "Scheme only for unemployed individuals"
                elif "self-employed" in scheme_content and employment != "self-employed":
                    is_eligible = False
                    ineligibility_reason = "Scheme only for self-employed individuals"
            
            # Check land ownership eligibility - only if land ownership is provided
            if is_eligible and "land" in scheme_content and user_profile.get('land_ownership') is not None:
                if "landless" in scheme_content and user_profile['land_ownership']:
                    is_eligible = False
                    ineligibility_reason = "Scheme only for landless individuals"
                elif "agricultural land" in scheme_content and user_profile.get('agricultural_land', 0) == 0:
                    is_eligible = False
                    ineligibility_reason = "Scheme requires agricultural land ownership"
            
            # Check disability eligibility - only if disability status is provided
            if is_eligible and "disability" in scheme_content and user_profile.get('disability') is not None:
                if "disabled" in scheme_content and not user_profile['disability']:
                    is_eligible = False
                    ineligibility_reason = "Scheme only for persons with disability"
            
            # Check bank account and Aadhar linkage eligibility - only if bank account status is provided
            if is_eligible and "bank account" in scheme_content and user_profile.get('bank_account') is not None:
                if not user_profile['bank_account']:
                    is_eligible = False
                    ineligibility_reason = "Bank account required"
                elif "aadhar" in scheme_content and not user_profile.get('aadhar_linked'):
                    is_eligible = False
                    ineligibility_reason = "Aadhar-linked bank account required"
            
            # Extract application link from the scheme content
            application_link = None
            link_patterns = [
                r'apply online at[:\s]+([^\s\n]+)',
                r'website[:\s]+([^\s\n]+)',
                r'portal[:\s]+([^\s\n]+)',
                r'apply at[:\s]+([^\s\n]+)',
                r'application[:\s]+([^\s\n]+)',
                r'visit[:\s]+([^\s\n]+)',
                r'access[:\s]+([^\s\n]+)',
                r'log in to[:\s]+([^\s\n]+)',
                r'register at[:\s]+([^\s\n]+)'
            ]
            
            for pattern in link_patterns:
                link_match = re.search(pattern, scheme_content)
                if link_match:
                    application_link = link_match.group(1)
                    if not application_link.startswith(('http://', 'https://')):
                        application_link = 'https://' + application_link
                    break
            
            if is_eligible:
                # Only add to eligible schemes if it has at least 3 matching tags
                if matching_tags >= 3:
                    eligible_schemes.append({
                        'name': scheme_name,
                        'application_link': application_link,
                        'matching_tags': matching_tags
                    })
                else:
                    low_relevance_schemes.append({
                        'name': scheme_name,
                        'matching_tags': matching_tags
                    })
            else:
                ineligible_schemes.append({
                    'name': scheme_name,
                    'reason': ineligibility_reason
                })
        
        # Sort eligible schemes by number of matching tags (highest first)
        eligible_schemes.sort(key=lambda x: x['matching_tags'], reverse=True)
        
        # Return structured data
        return {
            "total_schemes_checked": total_schemes_checked,
            "eligible_schemes": eligible_schemes,
            "ineligible_schemes": ineligible_schemes,
            "low_relevance_schemes": low_relevance_schemes
        }
        
    except Exception as e:
        logging.error(f"Error checking eligibility: {str(e)}")
        return {
            "error": "Error checking eligibility. Please try again later.",
            "total_schemes_checked": 0
        } 