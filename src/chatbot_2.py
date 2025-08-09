import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from model import vector_store, generate_response, check_eligibility, web_retrieve, get_application_details
import logging
from typing import Dict, Any, List
import json
from pathlib import Path
import time
import requests
from logging.handlers import RotatingFileHandler
import os
import re

# Workaround for PyTorch and Streamlit compatibility issue
os.environ['STREAMLIT_SERVER_RUN_ON_SAVE'] = 'false'

def setup_logging():
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    # Configure logging with UTF-8 encoding to handle Unicode characters
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            RotatingFileHandler(log_dir / 'app.log', maxBytes=5*1024*1024, backupCount=3, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )

# Configure Streamlit page
st.set_page_config(
    page_title="Government Schemes Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
    <style>
    .stApp {
        max-width: 1200px;
        margin: 0 auto;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        flex-direction: column;
        text-align: left; /* Left-align text */
        width: 100%; /* Span full width */
        box-sizing: border-box; /* Ensure padding doesn't affect width */
    }
    .chat-message.user {
        background-color: #e6f3ff;
    }
    .chat-message.bot {
        background-color: #f0f0f0;
    }
    .stButton>button {
        width: 100%;
    }
    .stChatMessage {
        width: 100%; /* Ensure chat message container spans full width */
        max-width: 1200px; /* Match stApp max-width */
        margin: 0 auto; /* Center align */
    }
    </style>
""", unsafe_allow_html=True)

def save_user_profile(profile: Dict[str, Any]) -> None:
    """Save user profile to a file"""
    try:
        profile_dir = Path("data/profiles")
        profile_dir.mkdir(parents=True, exist_ok=True)
        profile_file = profile_dir / f"{profile['name'].lower().replace(' ', '_')}_profile.json"
        with open(profile_file, 'w') as f:
            json.dump(profile, f, indent=2)
    except Exception as e:
        logging.error(f"Error saving user profile: {str(e)}")

def load_user_profile(name: str) -> Dict[str, Any]:
    """Load user profile from file"""
    try:
        profile_file = Path("data/profiles") / f"{name.lower().replace(' ', '_')}_profile.json"
        if profile_file.exists():
            with open(profile_file, 'r') as f:
                return json.load(f)
        return None
    except Exception as e:
        logging.error(f"Error loading user profile: {str(e)}")
        return None

def get_scheme_list():
    """Get a list of all available schemes"""
    try:
        # Get all documents from the vector store
        all_docs = vector_store.similarity_search("", k=100)
        
        # Extract unique scheme names
        schemes = []
        for doc in all_docs:
            scheme_name = doc.metadata.get('scheme_name', 'Unknown Scheme')
            if scheme_name not in schemes:
                schemes.append(scheme_name)
        
        return schemes
    except Exception as e:
        logging.error(f"Error getting scheme list: {str(e)}")
        return []

def get_scheme_details(scheme_name: str) -> str:
    """Get detailed information about a specific scheme"""
    try:
        # Search for the specific scheme
        docs = vector_store.similarity_search(scheme_name, k=1)
        
        if not docs:
            return f"• No information found for the scheme: {scheme_name}"
        
        # Extract scheme details
        scheme_content = docs[0].page_content
        scheme_metadata = docs[0].metadata
        
        # Initialize response sections
        response = [f"• **{scheme_metadata.get('scheme_name', 'Unknown Scheme')}**"]
        
        # Add scheme description
        if "description" in scheme_content.lower():
            desc_match = re.search(r'description[:\s]+(.*?)(?=\.|eligibility|benefits|documents|$)', scheme_content, re.DOTALL | re.IGNORECASE)
            if desc_match:
                response.append(f"\n• **Description:**")
                description = desc_match.group(1).strip()
                # Split description into bullet points if it contains multiple sentences
                sentences = re.split(r'(?<=[.!?])\s+', description)
                for sentence in sentences:
                    if sentence.strip():
                        response.append(f"  • {sentence.strip()}")
        
        # Add eligibility criteria
        if "eligibility" in scheme_content.lower():
            elig_match = re.search(r'eligibility[:\s]+(.*?)(?=\.|benefits|documents|$)', scheme_content, re.DOTALL | re.IGNORECASE)
            if elig_match:
                response.append(f"\n• **Eligibility Criteria:**")
                criteria = elig_match.group(1).strip()
                # Split criteria into bullet points
                criteria_points = re.split(r'(?<=[.!?])\s+|\n', criteria)
                for criterion in criteria_points:
                    if criterion.strip():
                        response.append(f"  • {criterion.strip()}")
        
        # Add benefits
        if "benefit" in scheme_content.lower() or "benefits" in scheme_content.lower():
            benefit_match = re.search(r'benefit[s]?[:\s]+(.*?)(?=\.|eligibility|documents|$)', scheme_content, re.DOTALL | re.IGNORECASE)
            if benefit_match:
                response.append(f"\n• **Benefits:**")
                benefits = benefit_match.group(1).strip()
                # Split benefits into bullet points
                benefit_points = re.split(r'(?<=[.!?])\s+|\n', benefits)
                for benefit in benefit_points:
                    if benefit.strip():
                        response.append(f"  • {benefit.strip()}")
        
        # Add application process
        if "apply" in scheme_content.lower() or "application" in scheme_content.lower():
            apply_match = re.search(r'(?:apply|application)[:\s]+(.*?)(?=\.|eligibility|benefits|documents|$)', scheme_content, re.DOTALL | re.IGNORECASE)
            if apply_match:
                response.append(f"\n• **Application Process:**")
                steps = apply_match.group(1).strip()
                # Split steps into bullet points
                step_points = re.split(r'(?<=[.!?])\s+|\n', steps)
                for i, step in enumerate(step_points, 1):
                    if step.strip():
                        response.append(f"  • Step {i}: {step.strip()}")
        
        # Add required documents
        if "document" in scheme_content.lower() or "documents" in scheme_content.lower():
            doc_match = re.search(r'document[s]?[:\s]+(.*?)(?=\.|eligibility|benefits|apply|$)', scheme_content, re.DOTALL | re.IGNORECASE)
            if doc_match:
                response.append(f"\n• **Required Documents:**")
                documents = doc_match.group(1).strip()
                # Split documents into bullet points
                doc_points = re.split(r'(?<=[.!?])\s+|\n', documents)
                for doc in doc_points:
                    if doc.strip():
                        response.append(f"  • {doc.strip()}")
        
        # Add tags if available
        if 'tags' in scheme_metadata and scheme_metadata['tags']:
            response.append(f"\n• **Tags:**")
            tags = scheme_metadata['tags'].split(',')
            for tag in tags:
                if tag.strip():
                    response.append(f"  • {tag.strip()}")
        
        return "\n".join(response)
    except Exception as e:
        logging.error(f"Error getting scheme details: {str(e)}")
        return f"• Error retrieving details for {scheme_name}. Please try again later."

def process_user_query(query: str, user_profile: Dict[str, Any]) -> str:
    """Process user query and generate response"""
    try:
        logging.info(f"User query: {query}")
        retrieved_docs = vector_store.similarity_search(query, k=5)
        logging.info(f"Retrieved {len(retrieved_docs)} documents")

        if not retrieved_docs:
            return "I couldn't find any relevant schemes for your query. Please try asking about a specific scheme or provide more details."

        if "eligibility" in query.lower() or "eligible" in query.lower():
            response = check_eligibility(query, retrieved_docs, user_profile)
        else:
            response = generate_response(query, retrieved_docs)

        logging.info(f"Response generated successfully")
        return response
    except Exception as e:
        logging.error(f"Error processing query: {str(e)}")
        return "I encountered an error while processing your request. Please try again later."

def get_eligible_schemes(user_profile: Dict[str, Any]) -> List[str]:
    """Get a list of schemes that the user is eligible for based on their profile"""
    try:
        # Get all documents from the vector store
        all_docs = vector_store.similarity_search("", k=3000)  # Get all schemes
        
        eligible_schemes = []
        
        for doc in all_docs:
            scheme_name = doc.metadata.get('scheme_name', 'Unknown Scheme')
            scheme_content = doc.page_content.lower()
            
            # Default to eligible unless explicitly found ineligible
            is_eligible = True
            matching_tags = 0
            
            # Check if the document has tags and use them for eligibility matching
            if 'tags' in doc.metadata and doc.metadata['tags']:
                # Tags are stored as a comma-separated string
                scheme_tags = doc.metadata['tags'].split(',')
                
                # Check for contrasting tags first
                # Disability check
                if user_profile.get('disability') is not None:
                    has_disability_tag = any('disability' in tag.lower() for tag in scheme_tags)
                    if has_disability_tag and not user_profile['disability']:
                        is_eligible = False
                
                # Category check
                if user_profile.get('category'):
                    categories = [cat.lower() for cat in user_profile['category']]
                    # Check for SC/ST/OBC/EWS tags if user is not in those categories
                    if "sc" in scheme_tags and "sc" not in categories:
                        is_eligible = False
                    if "st" in scheme_tags and "st" not in categories:
                        is_eligible = False
                    if "obc" in scheme_tags and "obc" not in categories:
                        is_eligible = False
                    if "ews" in scheme_tags and "ews" not in categories:
                        is_eligible = False
                
                # State check
                if user_profile.get('state'):
                    state = user_profile['state'].lower()
                    state_specific_tags = [tag for tag in scheme_tags if any(s in tag.lower() for s in ['state_', 'only_'])]
                    if state_specific_tags and not any(state in tag.lower() for tag in state_specific_tags):
                        is_eligible = False
                
                # Occupation check
                if user_profile.get('occupation'):
                    occupation = user_profile['occupation'].lower()
                    occupation_specific_tags = [tag for tag in scheme_tags if 'occupation_' in tag.lower()]
                    if occupation_specific_tags and not any(occupation in tag.lower() for tag in occupation_specific_tags):
                        is_eligible = False
                
                # Education check
                if user_profile.get('education'):
                    education = user_profile['education'].lower()
                    education_specific_tags = [tag for tag in scheme_tags if 'education_' in tag.lower()]
                    if education_specific_tags and not any(education in tag.lower() for tag in education_specific_tags):
                        is_eligible = False
                
                # If there are contrasting tags, skip the rest of the tag matching
                if not is_eligible:
                    continue
                
                # Check if any tag matches user profile criteria
                if user_profile.get('category'):
                    categories = [cat.lower() for cat in user_profile['category']]
                    category_tags = [tag for tag in scheme_tags if any(cat in tag for cat in categories)]
                    if category_tags:
                        matching_tags += len(category_tags)
                
                if user_profile.get('occupation'):
                    occupation = user_profile['occupation'].lower()
                    occupation_tags = [tag for tag in scheme_tags if occupation in tag]
                    if occupation_tags:
                        matching_tags += len(occupation_tags)
                
                if user_profile.get('state'):
                    state = user_profile['state'].lower()
                    state_tags = [tag for tag in scheme_tags if state in tag]
                    if state_tags:
                        matching_tags += len(state_tags)
                
                # Check for other tag matches
                if user_profile.get('education'):
                    education = user_profile['education'].lower()
                    education_tags = [tag for tag in scheme_tags if education in tag]
                    if education_tags:
                        matching_tags += len(education_tags)
                
                if user_profile.get('employment_status'):
                    employment = user_profile['employment_status'].lower()
                    employment_tags = [tag for tag in scheme_tags if employment in tag]
                    if employment_tags:
                        matching_tags += len(employment_tags)
                
                if user_profile.get('disability') is not None:
                    disability_tags = [tag for tag in scheme_tags if 'disability' in tag]
                    if disability_tags:
                        matching_tags += len(disability_tags)
                
                if user_profile.get('bank_account') is not None:
                    bank_tags = [tag for tag in scheme_tags if 'bank' in tag]
                    if bank_tags:
                        matching_tags += len(bank_tags)
            
            # Only add to eligible schemes if it has at least 3 matching tags
            if is_eligible and matching_tags >= 3:
                eligible_schemes.append(scheme_name)
        
        return eligible_schemes
    except Exception as e:
        logging.error(f"Error getting eligible schemes: {str(e)}")
        return []

def main():
    try:
        # Ensure user profile is initialized with default values
        if "user_profile" not in st.session_state:
            st.session_state.user_profile = {
                "name": "",
                "age": None,  # Changed from 0 to None to indicate not set
                "gender": None,  # Changed from "Male" to None
                "marital_status": None,  # Changed from "Single" to None
                "education": None,  # Changed from "Below 10th" to None
                "occupation": "",
                "employment_status": None,  # Changed from "Employed" to None
                "state": "",
                "area_type": None,  # Changed from "Urban" to None
                "category": [],  # Changed from ["General"] to empty list
                "family_size": None,  # Changed from 1 to None
                "annual_income": None,  # Changed from 0 to None
                "family_income": None,  # Changed from 0 to None
                "land_ownership": None,  # Changed from False to None
                "agricultural_land": None,  # Changed from 0.0 to None
                "disability": None,  # Changed from False to None
                "bank_account": None,  # Changed from False to None
                "aadhar_linked": None,  # Changed from False to None
                "mobile_linked": None,  # Changed from False to None
                "pension_scheme": None,  # Changed from False to None
                "insurance_scheme": None  # Changed from False to None
            }
        
        # Initialize selected scheme in session state
        if "selected_scheme" not in st.session_state:
            st.session_state.selected_scheme = None
        
        # Initialize selected schemes for eligibility check
        if "selected_schemes" not in st.session_state:
            st.session_state.selected_schemes = []

        # Get list of available schemes
        available_schemes = get_scheme_list()
        
        # Display user profile form
        st.sidebar.header("User Profile")
        
        # Add a progress indicator
        total_fields = len(st.session_state.user_profile)
        filled_fields = sum(1 for v in st.session_state.user_profile.values() if v is not None and v != "" and v != [])
        progress = filled_fields / total_fields
        st.sidebar.progress(progress)
        st.sidebar.write(f"Profile Completion: {int(progress * 100)}%")
        
        # Basic Information
        st.sidebar.subheader("Basic Information")
        name = st.sidebar.text_input("Full Name", value=st.session_state.user_profile["name"])
        if name.strip():  # Only update if name is not empty
            st.session_state.user_profile["name"] = name.strip()
        
        age = st.sidebar.number_input("Age", min_value=0, max_value=120, value=st.session_state.user_profile["age"] or 0)
        if age > 0:  # Only update if age is valid
            st.session_state.user_profile["age"] = age
        
        gender_options = ["Male", "Female", "Other", "Prefer not to say", "Skip"]
        gender_index = gender_options.index(st.session_state.user_profile["gender"]) if st.session_state.user_profile["gender"] in gender_options else -1
        selected_gender = st.sidebar.selectbox("Gender", gender_options, index=gender_index if gender_index >= 0 else 0)
        if selected_gender != "Skip":
            st.session_state.user_profile["gender"] = selected_gender
        
        marital_options = ["Unmarried", "Married", "Widowed", "Divorced", "Prefer not to say", "Skip"]
        marital_index = marital_options.index(st.session_state.user_profile["marital_status"]) if st.session_state.user_profile["marital_status"] in marital_options else -1
        selected_marital = st.sidebar.selectbox("Marital Status", marital_options, index=marital_index if marital_index >= 0 else 0)
        if selected_marital != "Skip":
            st.session_state.user_profile["marital_status"] = selected_marital
        
        # Education and Employment
        st.sidebar.subheader("Education & Employment")
        education_options = ["Below 10th", "10th Pass", "12th Pass", "Graduate", "Post Graduate", "PhD", "Other", "Skip"]
        education_index = education_options.index(st.session_state.user_profile["education"]) if st.session_state.user_profile["education"] in education_options else -1
        selected_education = st.sidebar.selectbox("Highest Education", education_options, index=education_index if education_index >= 0 else 0)
        if selected_education != "Skip":
            st.session_state.user_profile["education"] = selected_education
        
        occupation = st.sidebar.text_input("Occupation", value=st.session_state.user_profile["occupation"])
        if occupation.strip():  # Only update if occupation is not empty
            st.session_state.user_profile["occupation"] = occupation.strip()
        
        employment_options = ["Employed", "Self-Employed", "Unemployed", "Student", "Retired", "Other", "Skip"]
        employment_index = employment_options.index(st.session_state.user_profile["employment_status"]) if st.session_state.user_profile["employment_status"] in employment_options else -1
        selected_employment = st.sidebar.selectbox("Employment Status", employment_options, index=employment_index if employment_index >= 0 else 0)
        if selected_employment != "Skip":
            st.session_state.user_profile["employment_status"] = selected_employment
        
        # Location and Category
        st.sidebar.subheader("Location & Category")
        state = st.sidebar.text_input("State", value=st.session_state.user_profile["state"])
        if state.strip():  # Only update if state is not empty
            st.session_state.user_profile["state"] = state.strip()
        
        area_options = ["Urban", "Rural", "Semi-Urban", "Skip"]
        area_index = area_options.index(st.session_state.user_profile["area_type"]) if st.session_state.user_profile["area_type"] in area_options else -1
        selected_area = st.sidebar.selectbox("Area Type", area_options, index=area_index if area_index >= 0 else 0)
        if selected_area != "Skip":
            st.session_state.user_profile["area_type"] = selected_area
        
        category_options = ["General", "SC", "ST", "OBC", "EWS", "Minority", "Other", "Skip"]
        # Ensure current categories are valid
        valid_categories = [cat for cat in st.session_state.user_profile["category"] if cat in category_options]
        selected_categories = st.sidebar.multiselect("Category", category_options, default=valid_categories)
        if "Skip" not in selected_categories:
            st.session_state.user_profile["category"] = selected_categories
        
        # Family Information
        st.sidebar.subheader("Family Information")
        family_size = st.sidebar.number_input("Family Size", min_value=1, max_value=20, value=st.session_state.user_profile["family_size"] or 1)
        if family_size > 0:  # Only update if family size is valid
            st.session_state.user_profile["family_size"] = family_size
        
        annual_income = st.sidebar.number_input("Your Annual Income (₹)", min_value=0, value=st.session_state.user_profile["annual_income"] or 0)
        if annual_income > 0:  # Only update if income is valid
            st.session_state.user_profile["annual_income"] = annual_income
        
        family_income = st.sidebar.number_input("Total Family Annual Income (₹)", min_value=0, value=st.session_state.user_profile["family_income"] or 0)
        if family_income > 0:  # Only update if family income is valid
            st.session_state.user_profile["family_income"] = family_income
        
        # Land and Property
        st.sidebar.subheader("Land & Property")
        land_options = ["Yes", "No", "Skip"]
        land_index = 0 if st.session_state.user_profile["land_ownership"] is True else (1 if st.session_state.user_profile["land_ownership"] is False else 2)
        selected_land = st.sidebar.selectbox("Do you own any land?", land_options, index=land_index)
        if selected_land != "Skip":
            st.session_state.user_profile["land_ownership"] = (selected_land == "Yes")
        
        if selected_land == "Yes":
            agricultural_land = st.sidebar.number_input("Agricultural Land (in acres)", min_value=0.0, value=st.session_state.user_profile["agricultural_land"] or 0.0)
            if agricultural_land > 0:  # Only update if agricultural land is valid
                st.session_state.user_profile["agricultural_land"] = agricultural_land
        
        # Special Status
        st.sidebar.subheader("Special Status")
        disability_options = ["Yes", "No", "Skip"]
        disability_index = 0 if st.session_state.user_profile["disability"] is True else (1 if st.session_state.user_profile["disability"] is False else 2)
        selected_disability = st.sidebar.selectbox("Do you have any disability?", disability_options, index=disability_index)
        if selected_disability != "Skip":
            st.session_state.user_profile["disability"] = (selected_disability == "Yes")
        
        # Government Schemes Status
        st.sidebar.subheader("Government Schemes Status")
        bank_options = ["Yes", "No", "Skip"]
        bank_index = 0 if st.session_state.user_profile["bank_account"] is True else (1 if st.session_state.user_profile["bank_account"] is False else 2)
        selected_bank = st.sidebar.selectbox("Do you have a bank account?", bank_options, index=bank_index)
        if selected_bank != "Skip":
            st.session_state.user_profile["bank_account"] = (selected_bank == "Yes")
        
        if selected_bank == "Yes":
            aadhar_options = ["Yes", "No", "Skip"]
            aadhar_index = 0 if st.session_state.user_profile["aadhar_linked"] is True else (1 if st.session_state.user_profile["aadhar_linked"] is False else 2)
            selected_aadhar = st.sidebar.selectbox("Is your Aadhar linked to bank account?", aadhar_options, index=aadhar_index)
            if selected_aadhar != "Skip":
                st.session_state.user_profile["aadhar_linked"] = (selected_aadhar == "Yes")
            
            mobile_options = ["Yes", "No", "Skip"]
            mobile_index = 0 if st.session_state.user_profile["mobile_linked"] is True else (1 if st.session_state.user_profile["mobile_linked"] is False else 2)
            selected_mobile = st.sidebar.selectbox("Is your mobile number linked to bank account?", mobile_options, index=mobile_index)
            if selected_mobile != "Skip":
                st.session_state.user_profile["mobile_linked"] = (selected_mobile == "Yes")
        
        pension_options = ["Yes", "No", "Skip"]
        pension_index = 0 if st.session_state.user_profile["pension_scheme"] is True else (1 if st.session_state.user_profile["pension_scheme"] is False else 2)
        selected_pension = st.sidebar.selectbox("Are you enrolled in any pension scheme?", pension_options, index=pension_index)
        if selected_pension != "Skip":
            st.session_state.user_profile["pension_scheme"] = (selected_pension == "Yes")
        
        insurance_options = ["Yes", "No", "Skip"]
        insurance_index = 0 if st.session_state.user_profile["insurance_scheme"] is True else (1 if st.session_state.user_profile["insurance_scheme"] is False else 2)
        selected_insurance = st.sidebar.selectbox("Do you have any insurance scheme?", insurance_options, index=insurance_index)
        if selected_insurance != "Skip":
            st.session_state.user_profile["insurance_scheme"] = (selected_insurance == "Yes")

        # Add a Submit button to finalize the user profile
        if st.sidebar.button("Submit Profile"):
            # Validate only essential fields
            required_fields = {
                "name": "Full Name",
                "age": "Age",
                "state": "State"
            }
            
            missing_fields = []
            for field, label in required_fields.items():
                if not st.session_state.user_profile[field]:
                    missing_fields.append(label)
            
            if missing_fields:
                st.sidebar.error(f"Please fill in the following required fields: {', '.join(missing_fields)}")
            else:
                save_user_profile(st.session_state.user_profile)
                st.sidebar.success("Profile saved successfully!")
        

        # Display chat interface
        st.title("Government Schemes Chatbot")
        st.markdown("""
        Welcome to the Government Schemes Chatbot! I can help you with:
        - Checking your eligibility for various government schemes
        - Applying for schemes
        - Answering general queries about government schemes
        
        Please complete your profile in the sidebar for the best experience.
        """)
        
        # Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []
        
        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # Display options for user
        st.markdown("### Quick Actions")
        
        # Quick actions in a row
        st.markdown('<div style="display: flex; gap: 10px;">', unsafe_allow_html=True)
        
        if st.button("🔍 Check Eligibility", key="check_eligibility_main_btn"):
            with st.spinner("Checking your eligibility..."):
                st.session_state.messages.append({"role": "user", "content": "Check my eligibility for government schemes"})
                with st.chat_message("user"):
                    st.markdown("Check my eligibility for government schemes")
                
                # Get eligibility information
                retrieved_docs = vector_store.similarity_search("government schemes eligibility", k=10)
                eligibility_data = check_eligibility("Check my eligibility for government schemes", retrieved_docs, st.session_state.user_profile)
                
                # Display eligibility results
                st.markdown(f"### Eligibility Check Results")
                st.markdown(f"Total schemes checked: {eligibility_data['total_schemes_checked']}")
                
                # Display eligible schemes (up to 25, sorted by relevance)
                if eligibility_data['eligible_schemes']:
                    st.markdown("#### Eligible Schemes")
                    
                    # Sort schemes by matching tags (relevance) and take top 25
                    sorted_schemes = sorted(eligibility_data['eligible_schemes'], key=lambda x: x['matching_tags'], reverse=True)[:25]
                    
                    # Display pagination info
                    st.markdown(f"*Showing top {len(sorted_schemes)} of {len(eligibility_data['eligible_schemes'])} eligible schemes*")
                    
                    # Display schemes
                    for scheme in sorted_schemes:
                        st.markdown(f"**{scheme['name']}**")
                        if scheme.get('application_link'):
                            st.markdown(f"[More Details]({scheme['application_link']})")
                else:
                    st.info("No eligible schemes found based on your profile. Please update your profile or try a different query.")
                
                # Quick options in a row
                st.markdown("### Quick Options")
                st.markdown('<div style="display: flex; gap: 10px;">', unsafe_allow_html=True)
                
                if st.button("🔄 Recheck Eligibility", key="recheck_eligibility_btn"):
                    st.rerun()
                
                if st.button("📝 Apply for Scheme", key="apply_scheme_btn"):
                    st.session_state.selected_scheme = None
                    st.rerun()
                
                if st.button("📝 View All Schemes", key="view_all_schemes_btn"):
                    st.session_state.selected_scheme = None
                    st.rerun()
                
                if st.button("👤 Update Profile", key="update_profile_btn"):
                    st.sidebar.expander("User Profile", expanded=True)
                
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Add scheme selection for more details
                st.markdown("### Select schemes for more details:")
                selected_schemes = st.multiselect("Choose schemes to view details", available_schemes, key="scheme_details_select")
                
                if selected_schemes:
                    st.session_state.selected_schemes = selected_schemes
                    for scheme in selected_schemes:
                        scheme_details = get_scheme_details(scheme)
                        st.markdown(scheme_details)
        
        if st.button("📝 Apply for Scheme", key="apply_scheme_main_btn"):
            with st.spinner("Finding application information..."):
                # Check if user profile is complete enough
                if not st.session_state.user_profile.get("name") or not st.session_state.user_profile.get("state"):
                    st.warning("Please complete your profile with at least your name and state to see eligible schemes.")
                    st.markdown("### Complete your profile in the sidebar to see eligible schemes.")
                else:
                    # Get eligible schemes based on user profile
                    retrieved_docs = vector_store.similarity_search("government schemes eligibility", k=10)
                    eligibility_data = check_eligibility("Check my eligibility for government schemes", retrieved_docs, st.session_state.user_profile)
                    
                    if not eligibility_data['eligible_schemes']:
                        st.info("No eligible schemes found based on your profile. Please update your profile or check eligibility for more information.")
                    else:
                        # Sort schemes by matching tags (relevance) and take top 25
                        sorted_schemes = sorted(eligibility_data['eligible_schemes'], key=lambda x: x['matching_tags'], reverse=True)[:25]
                        
                        # Create a list of scheme names for the dropdown
                        eligible_scheme_names = [scheme['name'] for scheme in sorted_schemes]
                        
                        # Display scheme selection with only eligible schemes
                        st.markdown("### Select an eligible scheme to view application details:")
                        selected_scheme = st.selectbox("Choose a scheme", ["Select a scheme"] + eligible_scheme_names, key="apply_scheme_select")
                        
                        if selected_scheme and selected_scheme != "Select a scheme":
                            # Get scheme details first
                            scheme_details = get_scheme_details(selected_scheme)
                            st.markdown(scheme_details)
                            
                            # Get application details
                            retrieved_docs = vector_store.similarity_search(selected_scheme, k=50)
                            if retrieved_docs:
                                application_details = get_application_details(f"Apply for {selected_scheme}", retrieved_docs)
                                st.markdown("### Application Process")
                                st.markdown(application_details)
                            else:
                                st.error(f"Could not find application details for scheme: {selected_scheme}")
                        else:
                            st.info("Please select a scheme to view application details.")
        
        if st.button("ℹ️ General Queries", key="general_queries_btn"):
            with st.spinner("Searching for information..."):
                # Display scheme selection
                st.markdown("### Select a scheme to view details:")
                selected_scheme = st.selectbox("Choose a scheme", ["Select a scheme"] + available_schemes, key="general_query_select")
                
                if selected_scheme and selected_scheme != "Select a scheme":
                    # Get scheme details
                    scheme_details = get_scheme_details(selected_scheme)
                    st.markdown(scheme_details)
                    
                    # Add option to view application details
                    if st.button("View Application Process", key="view_application_btn"):
                        retrieved_docs = vector_store.similarity_search(selected_scheme, k=50)
                        if retrieved_docs:
                            application_details = get_application_details(f"Apply for {selected_scheme}", retrieved_docs)
                            st.markdown("### Application Process")
                            st.markdown(application_details)
                        else:
                            st.error(f"Could not find application details for scheme: {selected_scheme}")
                else:
                    st.info("Please select a scheme to view details.")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Add text input for custom queries
        st.markdown("### Ask a Question")
        if query := st.chat_input("Type your message here..."):
            with st.spinner("Processing your query..."):
                # Add user message to chat history
                st.session_state.messages.append({"role": "user", "content": query})
                
                # Display user message
                with st.chat_message("user"):
                    st.markdown(query)
                
                # Check if the query is about a specific scheme
                scheme_mentioned = None
                for scheme in available_schemes:
                    if scheme.lower() in query.lower():
                        scheme_mentioned = scheme
                        break
                
                if scheme_mentioned:
                    # If a specific scheme is mentioned, show its details
                    scheme_details = get_scheme_details(scheme_mentioned)
                    # Add assistant response to chat history
                    st.session_state.messages.append({"role": "assistant", "content": scheme_details})
                    # Display assistant response
                    with st.chat_message("assistant"):
                        st.markdown(scheme_details)
                else:
                    # Otherwise, process the query normally
                    response = process_user_query(query, st.session_state.user_profile)
                    # Add assistant response to chat history
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    # Display assistant response
                    with st.chat_message("assistant"):
                        st.markdown(response)
                
                # Rerun to update the chat history
                st.rerun()
        
    except Exception as e:
        logging.error(f"Error in main function: {str(e)}")
        st.error(f"An error occurred: {str(e)}")

if __name__ == "__main__":
    try:
        setup_logging()
        # Remove the bootstrap.run() call and just call main() directly
        main()
    except Exception as e:
        logging.error(f"Fatal error in main: {str(e)}")
        print(f"An unexpected error occurred: {str(e)}")