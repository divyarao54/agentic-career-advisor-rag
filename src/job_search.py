"""
Job Search Module for Streamlit App
"""
from html import escape
from typing import Dict, List
import streamlit as st
from job_scraper import get_job_scraper_manager


def display_job_listings(career_name: str, user_skills: List[str] = None, 
                        location: str = None):
    """
    Display job listings in Streamlit
    
    Args:
        career_name: Career to search jobs for
        user_skills: User's skills for better matching
        location: Preferred location
    """
    # Get the scraper manager instance - NOT calling a method on it
    scraper_manager = get_job_scraper_manager()
    
    with st.spinner(f"🔍 Searching job listings for {career_name}..."):
        # Call the method on the manager instance
        jobs = scraper_manager.get_jobs_for_career(  # FIXED: Call method on instance
            career_name=career_name,
            user_skills=user_skills or [],
            user_location=location,
            max_results=10
        )
    
    if not jobs:
        st.info("No job listings found. Try broadening your search criteria.")
        return
    
    st.success(f"Found {len(jobs)} job listings!")
    
    # Create HTML content with proper link targets
    html_content = """
    <style>
    .job-listing {
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
        background-color: #f9f9f9;
    }
    .job-link {
        color: #4CAF50;
        text-decoration: none;
        font-weight: bold;
        padding: 8px 16px;
        background-color: white;
        border: 2px solid #4CAF50;
        border-radius: 4px;
        display: inline-block;
        margin-top: 10px;
    }
    .job-link:hover {
        background-color: #4CAF50;
        color: white;
    }
    </style>
    """
    
    for i, job in enumerate(jobs[:5], 1):
        match_score = calculate_job_match_score(job, user_skills or []) if user_skills else 0
        
        html_content += f"""
        <div class="job-listing">
            <h4>{i}. {escape(job['title'])}</h4>
            <p><strong>Company:</strong> {escape(job.get('company', 'N/A'))}</p>
            <p><strong>Location:</strong> {escape(job['location'])}</p>
            <p><strong>Stipend/Salary:</strong> {escape(job['stipend'])}</p>
            <p><strong>Duration:</strong> {escape(job.get('duration', 'N/A'))}</p>
            <p><strong>Start Date:</strong> {escape(job['start_date'])}</p>
            <p><strong>Apply By:</strong> {escape(job['apply_by'])}</p>
        """
        
        if user_skills:
            html_content += f"<p><strong>Skill Match:</strong> {match_score}%</p>"
        
        if job['link']:
            html_content += f"""
            <a class="job-link" href="{job['link']}" target="_blank" rel="noopener noreferrer">
                🔗 Apply Now
            </a>
            """
        
        html_content += "</div><br>"
    
    # Display the HTML
    st.markdown(html_content, unsafe_allow_html=True)


def calculate_job_match_score(job: Dict, user_skills: List[str]) -> int:
    """
    Calculate how well job matches user skills
    
    Args:
        job: Job listing dictionary
        user_skills: User's skills
    
    Returns:
        int: Match percentage (0-100)
    """
    # Extract keywords from job title and description
    job_title = job['title'].lower()
    company = job.get('company', '').lower()
    
    # Simple matching logic
    matched_skills = 0
    for skill in user_skills:
        skill_lower = skill.lower()
        if (skill_lower in job_title or 
            skill_lower in company or 
            any(skill_lower in word for word in job_title.split())):
            matched_skills += 1
    
    if not user_skills:
        return 0
    
    return int((matched_skills / len(user_skills)) * 100)


def job_search_sidebar():
    """Add job search options to sidebar"""
    with st.sidebar.expander("🔍 Job Search Settings", expanded=False):
        location = st.text_input("Preferred Location", 
                               placeholder="e.g., Mumbai, Remote, Bangalore",
                               help="Enter locations separated by commas")
        
        work_from_home = st.checkbox("Work From Home Only", value=False)
        
        max_duration = st.slider("Maximum Duration (months)", 1, 12, 6)
        
        st.caption("Job listings update every hour")
        
        if st.button("🔄 Refresh Job Listings", use_container_width=True):
            # Clear the cache
            scraper_manager = get_job_scraper_manager()
            scraper_manager.cache.clear()
            scraper_manager.last_cache_time.clear()
            st.success("Job cache cleared! New searches will fetch fresh data.")