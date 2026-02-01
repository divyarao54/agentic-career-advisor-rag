"""
Streamlit web app for Career Recommendation System
"""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add the src directory to Python path
sys.path.append(str(Path(__file__).parent))

import streamlit as st
import pandas as pd
import tempfile
import json
import plotly.express as px
import plotly.graph_objects as go
import requests

# Import our modules
from data_processor import get_data_processor
from vector_store_manager import get_vector_store_manager, get_vector_store
from recommendation_engine import get_recommendation_engine
from qa_engine import get_qa_engine
from audio_utils import get_audio_processor
from agents.career_agent import CareerPlanningAgent
from job_search import display_job_listings, job_search_sidebar

# Page configuration
st.set_page_config(
    page_title="AI Career Advisor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .stButton button {
        background-color: #4CAF50;
        color: white;
        border-radius: 5px;
        padding: 10px 24px;
        font-weight: bold;
    }
    .stButton button:hover {
        background-color: #45a049;
    }
    .career-card {
        padding: 20px;
        border-radius: 10px;
        background-color: #f9f9f9;
        margin: 10px 0;
        border-left: 5px solid #4CAF50;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .skill-badge {
        display: inline-block;
        padding: 5px 12px;
        margin: 3px;
        background-color: #e3f2fd;
        border-radius: 15px;
        font-size: 0.9em;
        color: #1565c0;
        border: 1px solid #bbdefb;
    }
    .match-score {
        font-size: 1.8em;
        font-weight: bold;
        color: #4CAF50;
        text-align: center;
    }
    .section-header {
        color: #2c3e50;
        border-bottom: 2px solid #3498db;
        padding-bottom: 10px;
        margin-top: 20px;
    }
    .info-box {
        background-color: #e8f4f8;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #3498db;
        margin: 10px 0;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #ffc107;
        margin: 10px 0;
    }
    .metric-card {
        background-color: white;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    .tab-content {
        padding-top: 20px;
    }
    .chat-message {
        padding: 12px 16px;
        border-radius: 10px;
        margin: 8px 0;
        max-width: 80%;
    }
    .user-message {
        background-color: #e3f2fd;
        margin-left: auto;
        border: 1px solid #bbdefb;
    }
    .agent-message {
        background-color: #f1f8e9;
        margin-right: auto;
        border: 1px solid #dcedc8;
    }
</style>
""", unsafe_allow_html=True)

if "user_profile" not in st.session_state:
    st.session_state.user_profile = {
        "skills": [],
        "interests": [],
        "education": "",
        "experience": 0
    }

if "recommendations" not in st.session_state:
    st.session_state.recommendations = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "selected_career" not in st.session_state:
    st.session_state.selected_career = None

if "interview_career" not in st.session_state:
    st.session_state.interview_career = None

if "voice_transcribed_text" not in st.session_state:
    st.session_state.voice_transcribed_text = ""

if "processing_voice" not in st.session_state:
    st.session_state.processing_voice = False

# Helper functions
def check_system_requirements():
    """Check if all required files and systems are available"""
    issues = []
    
    # Check data files
    required_files = [
        ("data/AI-based-Career-Recommendation-System.csv", "❌"),
        ("data/Career_QA_Dataset.csv", "❌"),
        ("data/Career_Dataset_CS.xlsx", "❌"),
        ("data/occupations_en.csv", "⚠️"),
    ]
    
    for file_path, icon in required_files:
        if not os.path.exists(file_path):
            issues.append(f"{icon} Missing: {file_path}")
    
    # Check vector store
    if not os.path.exists("vector_store/career_vector_store.index"):
        issues.append("⚠️ Vector store not built. Will create on first run.")
    
    # Check Ollama
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=2)
        if response.status_code != 200:
            issues.append("⚠️ Ollama API not responding. AI features limited.")
    except:
        issues.append("⚠️ Ollama not running. Install and run 'ollama serve' for full AI features.")
    
    return issues

def save_user_profile():
    """Save user profile to file"""
    try:
        with open("user_profile.json", "w") as f:
            json.dump(st.session_state.user_profile, f, indent=2)
        return True
    except Exception as e:
        st.error(f"Error saving profile: {e}")
        return False

def load_user_profile():
    """Load user profile from file"""
    try:
        if os.path.exists("user_profile.json"):
            with open("user_profile.json", "r") as f:
                st.session_state.user_profile = json.load(f)
            return True
    except:
        pass
    return False

def get_all_career_names():
    """Get all career names from the combined dataset"""
    try:
        # Try to load from processed data
        if os.path.exists("processed_data/careers_combined.json"):
            with open("processed_data/careers_combined.json", "r", encoding="utf-8") as f:
                careers_data = json.load(f)
                career_names = sorted([career.get("career_name", "") for career in careers_data if career.get("career_name")])
                return career_names
        
        # If not available, get from data processor
        processor = get_data_processor()
        careers = processor.load_all_datasets()
        career_names = sorted([career.get("career_name", "") for career in careers if career.get("career_name")])
        return list(set(career_names))  # Remove duplicates
        
    except Exception as e:
        print(f"Error loading career names: {e}")
        # Return default popular careers
        return [
            "Data Scientist", "Software Engineer", "Project Manager",
            "Business Analyst", "UX Designer", "Marketing Manager",
            "Financial Analyst", "HR Manager", "Product Manager",
            "Data Analyst", "Machine Learning Engineer", "Web Developer",
            "DevOps Engineer", "Cloud Architect", "Graphic Designer",
            "Content Writer", "Digital Marketing Specialist", "Cybersecurity Analyst"
        ]

# Initialize systems
@st.cache_resource
def initialize_systems():
    """Initialize all systems (cached)"""
    print("🚀 Initializing career recommendation systems...")
    
    # Check if vector store exists
    vector_store_path = Path("vector_store/career_vector_store.index")
    
    if not vector_store_path.exists():
        st.warning("⚠️ Building vector store for the first time. This may take a few minutes...")
        try:
            # Process data and build vector store
            processor = get_data_processor()
            careers = processor.load_all_datasets()
            
            vector_manager = get_vector_store_manager()
            vector_manager.build_from_datasets(force_rebuild=True)
            
            st.success(f"✅ Built vector store with {len(careers)} career entries")
        except Exception as e:
            st.error(f"❌ Error building vector store: {e}")
            return None, None, None, None
    
    try:
        # Initialize all engines
        vector_manager = get_vector_store_manager()
        vector_store = vector_manager.get_vector_store()
        rec_engine = get_recommendation_engine()
        qa_engine = get_qa_engine()
        audio_processor = get_audio_processor()
        
        print("✅ All systems initialized successfully")
        return vector_store, rec_engine, qa_engine, audio_processor
        
    except Exception as e:
        st.error(f"❌ Error initializing systems: {str(e)}")
        
        # Return dummy objects to prevent crash
        class DummyVectorStore:
            def __init__(self):
                self.index = type('obj', (object,), {'ntotal': 0})()
            def search(self, *args, **kwargs):
                return []
        
        return DummyVectorStore(), None, None, None

# Initialize systems
try:
    vector_store, rec_engine, qa_engine, audio_processor = initialize_systems()
except Exception as e:
    st.error(f"Failed to initialize systems: {e}")
    vector_store = None
    rec_engine = None
    qa_engine = None
    audio_processor = None

# Sidebar
with st.sidebar:
    st.markdown("<div class='main-header'>👤 Career Profile</div>", unsafe_allow_html=True)
    
    # Load saved profile
    if st.button("📂 Load Saved Profile"):
        if load_user_profile():
            st.success("Profile loaded!")
            st.rerun()
    
    # Skills input
    st.subheader("🛠️ Your Skills")
    default_skills = ", ".join(st.session_state.user_profile["skills"]) if st.session_state.user_profile["skills"] else ""
    skills_input = st.text_area(
        "Enter skills (comma-separated):",
        value=default_skills,
        placeholder="Python, Project Management, Communication, Data Analysis...",
        height=100,
        key="skills_input"
    )
    
    # Interests input
    st.subheader("🎯 Your Interests")
    default_interests = ", ".join(st.session_state.user_profile["interests"]) if st.session_state.user_profile["interests"] else ""
    interests_input = st.text_area(
        "Enter interests (comma-separated):",
        value=default_interests,
        placeholder="Technology, Business, Healthcare, Creative Arts...",
        height=80,
        key="interests_input"
    )
    
    # Education
    st.subheader("📚 Education Level")
    education_options = [
        "High School",
        "Associate Degree",
        "Bachelor's Degree",
        "Master's Degree",
        "PhD/Doctorate"
    ]
    education = st.selectbox(
        "Highest Education Level:",
        education_options,
        index=education_options.index(st.session_state.user_profile["education"]) 
        if st.session_state.user_profile["education"] in education_options else 2
    )
    
    # Experience
    st.subheader("💼 Work Experience")
    experience = st.slider(
        "Years of Experience:",
        0, 30, 
        st.session_state.user_profile["experience"]
    )
    
    # Update profile button
    col1, col2 = st.columns(2)
    with col1:
        if st.button("💾 Save Profile", width='stretch'):
            # Parse skills and interests
            skills = [s.strip() for s in skills_input.split(',') if s.strip()]
            interests = [i.strip() for i in interests_input.split(',') if i.strip()]
            
            st.session_state.user_profile = {
                "skills": skills,
                "interests": interests,
                "education": education,
                "experience": experience
            }
            
            if save_user_profile():
                st.success("Profile saved!")
    
    with col2:
        if st.button("🔄 Clear Profile", width='stretch'):
            st.session_state.user_profile = {
                "skills": [],
                "interests": [],
                "education": "Bachelor's Degree",
                "experience": 0
            }
            st.success("Profile cleared!")
            st.rerun()
    
    # System status
    st.divider()
    st.subheader("🔧 System Status")
    
    if vector_store and hasattr(vector_store.index, 'ntotal'):
        st.success(f"✅ Career Database: {vector_store.index.ntotal:,} entries")
    else:
        st.warning("⚠️ Career Database: Not loaded")
    
    st.success("✅ Recommendation Engine: Ready" if rec_engine else "⚠️ Recommendation Engine: Not ready")
    st.success("✅ Q&A Engine: Ready" if qa_engine else "⚠️ Q&A Engine: Not ready")
    st.success("✅ Audio Processing: Ready" if audio_processor else "⚠️ Audio Processing: Not ready")
    
    # System check
    with st.expander("🔍 System Check Details"):
        issues = check_system_requirements()
        if issues:
            for issue in issues:
                st.write(issue)
        else:
            st.success("✅ All systems ready!")
    
    # Quick actions
    st.divider()
    st.subheader("⚡ Quick Actions")
    
    if st.button("🧪 Test Profile"):
        st.session_state.user_profile = {
            "skills": ["Python", "Data Analysis", "Communication"],
            "interests": ["Technology", "Business"],
            "education": "Bachelor's Degree",
            "experience": 3
        }
        st.success("Test profile loaded!")
        st.rerun()
    
    if st.button("🆘 Help & Guide"):
        st.info("""
        **How to use:**
        1. Enter your skills and interests
        2. Click 'Save Profile'
        3. Go to Career Assistant tab
        4. Select a career to explore
        5. Chat with the AI agent
        6. Get interview preparation
        """)

@st.cache_resource
def initialize_agent():
    """Initialize the career planning agent"""
    if qa_engine:
        return CareerPlanningAgent(qa_engine, user_id="streamlit_user")
    return None

career_agent = initialize_agent()

# Main content
st.markdown("<div class='main-header'>🎓 AI Career Advisor</div>", unsafe_allow_html=True)

st.markdown("""
Your intelligent career companion powered by AI. Get personalized career recommendations, 
interview preparation, educational path suggestions, and company recommendations based on your unique profile.
""")

# Display current profile summary
if st.session_state.user_profile["skills"]:
    with st.expander("📋 Your Current Profile Summary", expanded=False):
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
            st.metric("Skills", len(st.session_state.user_profile["skills"]))
            st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
            st.metric("Interests", len(st.session_state.user_profile["interests"]))
            st.markdown("</div>", unsafe_allow_html=True)
        with col3:
            st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
            st.metric("Education", st.session_state.user_profile["education"])
            st.markdown("</div>", unsafe_allow_html=True)
        with col4:
            st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
            st.metric("Experience", f"{st.session_state.user_profile['experience']} yrs")
            st.markdown("</div>", unsafe_allow_html=True)

# Tabs
tab1, tab2 = st.tabs([ 
    "💬 Career Assistant", 
    "📊 Career Explorer"
])

# Tab 1: Career Assistant
with tab1:
    st.markdown("<div class='section-header'>💬 AI Career Assistant</div>", unsafe_allow_html=True)
    
    # Create two main columns
    main_col1, main_col2 = st.columns([2, 1])
    
    with main_col1:
        # Combined Chat Interface
        st.markdown("### 💬 Chat with AI Career Agent")
        
        # Career selection at the top
        st.markdown("#### 🎯 Select a Career to Explore")
        
        # Get all career options
        career_options = get_all_career_names()
        
        # Use selected career or get from session
        if st.session_state.selected_career:
            default_index = career_options.index(st.session_state.selected_career) if st.session_state.selected_career in career_options else 0
        else:
            default_index = 0
        
        selected_career = st.selectbox(
            "Choose a career:",
            career_options,
            index=default_index,
            key="career_select",
            label_visibility="collapsed"
        )
        
        st.caption(f"Selected: **{selected_career}**")
        
        # Display chat history for selected career
        st.markdown("---")
        st.markdown("#### 📝 Conversation")
        
        # Filter chat history for selected career
        career_chat_history = [chat for chat in st.session_state.chat_history if chat.get("career") == selected_career]
        
        if career_chat_history:
            # Display chat messages
            for chat in career_chat_history[-10:]:  # Show last 10 messages
                # User message
                st.markdown(f"""
                <div class="chat-message user-message">
                    <strong>You:</strong> {chat['question']}
                </div>
                """, unsafe_allow_html=True)
                
                # Agent message
                st.markdown(f"""
                <div class="chat-message agent-message">
                    <strong>🤖 Career Agent:</strong> {chat['answer']}...
                </div>
                """, unsafe_allow_html=True)
                st.markdown("---")
        else:
            st.info(f"💡 Start a conversation about {selected_career} using the input below.")
        
        # Combined input area
        st.markdown("---")
        st.markdown("#### 💭 Ask a Question")
        
        # Create tabs for text and voice input
        input_tab1, input_tab2 = st.tabs(["📝 Type Question", "🎤 Voice Input"])
        
        with input_tab1:
            # Text input
            user_question = st.text_area(
                "Type your question:",
                placeholder=f"Ask anything about {selected_career}, e.g., 'What skills are required?' or 'What is the career path?'",
                height=100,
                key="text_input"
            )
            
            col_btn1, col_btn2 = st.columns(2)
            with col_btn1:
                if st.button("💬 Ask Agent", type="primary", use_container_width=True, disabled=not user_question):
                    if career_agent and user_question:
                        with st.spinner("🤖 Agent is thinking..."):
                            try:
                                # Prepare user profile context
                                user_profile_context = {
                                    "skills": st.session_state.user_profile["skills"],
                                    "interests": st.session_state.user_profile["interests"],
                                    "education": st.session_state.user_profile["education"],
                                    "experience": st.session_state.user_profile["experience"],
                                    "career": selected_career
                                }
                                
                                # Process query with agent
                                result = career_agent.process_query(user_question, user_profile_context)
                                
                                # Add to chat history
                                st.session_state.chat_history.append({
                                    "question": user_question,
                                    "answer": result["response"],
                                    "career": selected_career,
                                    "timestamp": pd.Timestamp.now().isoformat()
                                })
                                
                                st.rerun()
                                
                            except Exception as e:
                                st.error(f"Error getting response: {str(e)}")
            
            with col_btn2:
                if st.button("🗑️ Clear Chat", use_container_width=True):
                    # Clear chat history for selected career
                    st.session_state.chat_history = [
                        chat for chat in st.session_state.chat_history 
                        if chat.get("career") != selected_career
                    ]
                    st.rerun()
        
        with input_tab2:
            # Voice input
            if not audio_processor:
                st.warning("Audio processing not available. Install: `pip install pydub speechrecognition gtts`")
            else:
                col_voice1, col_voice2 = st.columns([3, 1])
                
                with col_voice1:
                    voice_method = st.radio(
                        "Choose voice input method:",
                        ["🎤 Record with Microphone", "📁 Upload Audio File"],
                        horizontal=True,
                        key="voice_method"
                    )
                
                with col_voice2:
                    if st.button("🎤 Start Recording", key="start_voice", use_container_width=True):
                        st.session_state.processing_voice = True
                
                # Process voice input when button is clicked
                if st.session_state.get('processing_voice', False):
                    with st.spinner("🎤 Listening..."):
                        try:
                            if voice_method == "🎤 Record with Microphone":
                                text = audio_processor.speech_to_text()
                            else:
                                # File upload
                                audio_file = st.file_uploader(
                                    "Choose audio file (WAV/MP3):",
                                    type=["wav", "mp3"],
                                    key="audio_upload"
                                )
                                if audio_file:
                                    # Save uploaded file temporarily
                                    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                                        tmp.write(audio_file.read())
                                        tmp_path = tmp.name
                                    
                                    text = audio_processor.speech_to_text(audio_file=tmp_path)
                                    
                                    # Clean up
                                    import os
                                    os.unlink(tmp_path)
                                else:
                                    text = "Please upload an audio file first."
                            
                            if text and not text.startswith("Could not understand") and not text.startswith("Error"):
                                # Store the transcribed text
                                st.session_state.voice_transcribed_text = text
                                st.session_state.processing_voice = False
                                st.rerun()
                            else:
                                st.error(f"Voice recognition failed: {text}")
                                st.session_state.processing_voice = False
                                
                        except Exception as e:
                            st.error(f"Error processing voice: {str(e)}")
                            st.session_state.processing_voice = False
                
                # Show transcribed text and allow editing
                if st.session_state.get('voice_transcribed_text'):
                    st.markdown("**Transcribed Text:**")
                    transcribed_text = st.text_area(
                        "Edit if needed:",
                        value=st.session_state.voice_transcribed_text,
                        height=100,
                        key="edit_transcribed"
                    )
                    
                    col_btn3, col_btn4 = st.columns(2)
                    with col_btn3:
                        if st.button("💬 Ask Transcribed Question", type="primary", use_container_width=True):
                            if career_agent and transcribed_text:
                                with st.spinner("🤖 Agent is thinking..."):
                                    try:
                                        # Prepare user profile context
                                        user_profile_context = {
                                            "skills": st.session_state.user_profile["skills"],
                                            "interests": st.session_state.user_profile["interests"],
                                            "education": st.session_state.user_profile["education"],
                                            "experience": st.session_state.user_profile["experience"],
                                            "career": selected_career
                                        }
                                        
                                        # Process query with agent
                                        result = career_agent.process_query(transcribed_text, user_profile_context)
                                        
                                        # Add to chat history
                                        st.session_state.chat_history.append({
                                            "question": transcribed_text,
                                            "answer": result["response"],
                                            "career": selected_career,
                                            "timestamp": pd.Timestamp.now().isoformat()
                                        })
                                        
                                        # Clear voice transcription
                                        st.session_state.voice_transcribed_text = ""
                                        
                                        st.rerun()
                                        
                                    except Exception as e:
                                        st.error(f"Error getting response: {str(e)}")
                    
                    with col_btn4:
                        if st.button("🗑️ Clear Transcription", use_container_width=True):
                            st.session_state.voice_transcribed_text = ""
                            st.rerun()
    
    with main_col2:
        # AI Agent Actions Sidebar
        st.markdown("### 🤖 Quick Actions")
        
        if not career_agent:
            st.info("Career agent is initializing...")
        else:
            # Quick Agent Actions
            st.markdown("#### ⚡ Agent Tools")
            
            if st.button("🔍 Find Career Matches", key="find_matches", use_container_width=True):
                with st.spinner("Finding career matches..."):
                    user_profile_context = {
                        "skills": st.session_state.user_profile["skills"],
                        "interests": st.session_state.user_profile["interests"]
                    }
                    
                    result = career_agent.process_query(
                        f"What careers match my skills: {', '.join(st.session_state.user_profile['skills'])}?",
                        user_profile_context
                    )
                    
                    with st.expander("🎯 Career Matches", expanded=True):
                        st.markdown(result["response"])
                        
                        # Add job listings for the top career match
                        if result.get("data", {}).get("search_careers_by_skills"):
                            top_career = result["data"]["search_careers_by_skills"][0]
                            career_name = top_career.get("name")
                            
                            if career_name:
                                st.markdown("---")
                                st.markdown(f"#### 💼 Current Job Listings for {career_name}")
                                display_job_listings(
                                    career_name=career_name,
                                    user_skills=st.session_state.user_profile["skills"],
                                    location=st.session_state.get("location", "")
                                )
            
            if st.button("📊 Skill Gap Analysis", key="skill_gap", use_container_width=True):
                with st.spinner("Analyzing skill gaps..."):
                    user_profile_context = {
                        "skills": st.session_state.user_profile["skills"],
                        "career": selected_career
                    }
                    
                    result = career_agent.process_query(
                        f"What specific skills am I missing to become a {selected_career}?",
                        user_profile_context
                    )
                    
                    with st.expander("🔍 Skill Gaps", expanded=True):
                        st.markdown(result["response"])
            
            # Interview Preparation
            st.markdown("---")
            st.markdown("#### 🎤 Interview Preparation")
            
            difficulty = st.selectbox(
                "Difficulty level:",
                ["Beginner", "Intermediate", "Advanced"],
                key="interview_difficulty"
            )
            
            if st.button("🛠️ Generate Interview Questions", use_container_width=True):
                if not qa_engine:
                    st.error("Q&A engine not available")
                else:
                    with st.spinner(f"Generating {difficulty.lower()} interview questions..."):
                        try:
                            # Get interview questions
                            questions = qa_engine.get_interview_questions(
                                career=selected_career,
                                difficulty=difficulty.lower()
                            )
                            
                            if questions:
                                with st.expander(f"📋 {difficulty} Interview Questions", expanded=True):
                                    for i, q in enumerate(questions[:5], 1):
                                        with st.expander(f"Q{i}: {q['question']}", expanded=False):
                                            st.write(f"**Type:** {q.get('type', 'General').title()}")
                                            st.write(f"**Focus:** {q.get('focus', 'Skills assessment')}")
                                            st.write(f"**Difficulty:** {q.get('difficulty', difficulty)}")
                                            st.write("**Suggested Answer:**")
                                            st.info(q.get('answer', 'Prepare a specific example from your experience.'))
                                            st.write(f"**Tips:** {q.get('tips', '')}")
                            
                        except Exception as e:
                            st.error(f"Error generating questions: {str(e)}")
            
            # Agent Status
            st.markdown("---")
            with st.expander("🔧 Agent Status", expanded=False):
                if career_agent:
                    agent_summary = career_agent.get_agent_summary()
                    st.write(f"**Interactions:** {agent_summary['memory_stats']['interaction_count']}")
                    st.write(f"**Tools Available:** {agent_summary['tools_available']}")
                    st.write(f"**Memory Items:** {agent_summary['memory_stats']['short_term_memory']}")
                
                if st.button("🔄 Reset Agent Memory", key="reset_agent_mem", use_container_width=True):
                    if career_agent:
                        career_agent.memory.short_term_memory = []
                        st.success("Agent short-term memory cleared!")

# Tab 2: Career Explorer
with tab2:
    st.markdown("<div class='section-header'>📊 Explore All Careers</div>", unsafe_allow_html=True)
    
    # Search careers
    search_query = st.text_input(
        "🔍 Search careers by keyword:",
        placeholder="Enter career name, skills, or keywords...",
        key="career_search"
    )
    
    if search_query and vector_store:
        with st.spinner(f"Searching for '{search_query}'..."):
            results = vector_store.search(search_query, k=10)
            
            if results:
                st.success(f"Found {len(results)} results")
                
                for i, result in enumerate(results):
                    meta = result["metadata"]
                    
                    # Determine career name
                    career_name = meta.get("career", "Unknown Career")
                    
                    with st.expander(f"{i+1}. {career_name} ({result['similarity']:.1%} match)"):
                        # Basic info
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write(f"**Type:** {meta.get('type', 'Unknown')}")
                            st.write(f"**Source:** {meta.get('source', 'Unknown')}")
                        
                        with col2:
                            st.write(f"**Relevance:** {result['similarity']:.1%}")
                            if meta.get("education"):
                                st.write(f"**Education:** {meta['education']}")
                        
                        # Description
                        if meta.get("description"):
                            st.write("**Description:**")
                            st.info(meta["description"][:300] + ("..." if len(meta["description"]) > 300 else ""))
                        
                        # Skills
                        if meta.get("skills"):
                            st.write("**Skills:**")
                            skill_cols = st.columns(4)
                            for idx, skill in enumerate(meta["skills"][:8]):
                                with skill_cols[idx % 4]:
                                    st.markdown(f"<span class='skill-badge'>{skill}</span>", unsafe_allow_html=True)
                        
                        # Actions
                        if st.button(f"Use as Profile for {career_name}", key=f"use_profile_{i}"):
                            if meta.get("skills"):
                                st.session_state.user_profile["skills"] = meta["skills"][:5]
                                st.success(f"Added {len(meta['skills'][:5])} skills from {career_name} to your profile!")
                                st.rerun()
            else:
                st.info("No careers found matching your search.")
    
    # Career statistics and visualization
    st.markdown("### 📈 Career Insights")
    
    if rec_engine and hasattr(rec_engine, 'career_names') and rec_engine.career_names:
        career_count = len(rec_engine.career_names)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
            st.metric("Total Careers", career_count)
            st.markdown("</div>", unsafe_allow_html=True)
        
        with col2:
            st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
            st.metric("Data Sources", 4)
            st.markdown("</div>", unsafe_allow_html=True)
        
        with col3:
            st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
            st.metric("Skill Database", "1,000+")
            st.markdown("</div>", unsafe_allow_html=True)
        
        with col4:
            st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
            st.metric("Q&A Pairs", "1,620")
            st.markdown("</div>", unsafe_allow_html=True)
        
        # Simple category distribution (for demo)
        st.markdown("#### Career Categories")
        
        # Mock category data - in real app, you'd categorize careers
        categories = {
            "Technology": 35,
            "Business": 25,
            "Healthcare": 15,
            "Creative": 12,
            "Science": 8,
            "Other": 5
        }
        
        # Create pie chart
        fig = px.pie(
            values=list(categories.values()),
            names=list(categories.keys()),
            title="Career Category Distribution",
            hole=0.3,
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        
        st.plotly_chart(fig, width='stretch')
        
        # Top skills across careers
        st.markdown("#### 🔥 Most In-Demand Skills")
        
        # Mock top skills
        top_skills = {
            "Communication": 85,
            "Project Management": 78,
            "Python": 72,
            "Data Analysis": 68,
            "Leadership": 65,
            "Problem Solving": 62,
            "Teamwork": 60,
            "JavaScript": 55,
            "SQL": 52,
            "Cloud Computing": 48
        }
        
        # Create bar chart
        fig2 = px.bar(
            x=list(top_skills.values()),
            y=list(top_skills.keys()),
            orientation='h',
            title="Top Skills Across All Careers",
            labels={'x': 'Frequency (%)', 'y': 'Skill'},
            color=list(top_skills.values()),
            color_continuous_scale='Viridis'
        )
        
        st.plotly_chart(fig2, width='stretch')
    
    else:
        st.info("Career statistics will be available after system initialization.")

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; color: #666; padding: 20px;'>
    <p>
        <strong>🎓 AI Career Advisor</strong> | 
        Powered by RAG & Local AI | 
        Version 1.0 | 
        <a href="#" style='color: #4CAF50;'>GitHub</a> | 
        <a href="#" style='color: #4CAF50;'>Report Issue</a>
    </p>
    <p style='font-size: 0.9em;'>
        <em>Note: This system processes data locally on your machine for privacy. 
        Some AI features require Ollama to be running locally.</em>
    </p>
</div>
""", unsafe_allow_html=True)

# Handle career selection from other tabs
if st.session_state.selected_career:
    st.sidebar.info(f"📌 Selected: {st.session_state.selected_career}")
    if st.sidebar.button("Clear Selection"):
        st.session_state.selected_career = None
        st.rerun()

if st.session_state.interview_career:
    st.sidebar.info(f"🎤 Interview Prep: {st.session_state.interview_career}")
    if st.sidebar.button("Clear Interview"):
        st.session_state.interview_career = None
        st.rerun()