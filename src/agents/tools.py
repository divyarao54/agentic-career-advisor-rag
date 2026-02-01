# src/agents/tools.py
"""
Agent Tools - Specialized functions the agent can use
"""
import requests
import json
from typing import Dict, List, Any, Optional
from vector_store_manager import get_vector_store
from data_processor import get_data_processor
from job_scraper import get_job_scraper_manager


class AgentTools:
    def __init__(self):
        self.vector_store = get_vector_store()
        self.data_processor = get_data_processor()
        
        # Register all available tools
        self.tool_registry = {
            "search_careers_by_skills": {
                "function": self.search_careers_by_skills,
                "description": "Search for careers matching specific skills",
                "parameters": ["skills", "top_n"]
            },
            "get_career_details": {
                "function": self.get_career_details,
                "description": "Get detailed information about a specific career",
                "parameters": ["career_name"]
            },
            "analyze_skill_gaps": {
                "function": self.analyze_skill_gaps,
                "description": "Analyze gaps between user skills and career requirements",
                "parameters": ["user_skills", "career_skills"]
            },
            "find_related_careers": {
                "function": self.find_related_careers,
                "description": "Find careers related to a given career",
                "parameters": ["career_name", "top_n"]
            },
            "get_market_trends": {
                "function": self.get_market_trends,
                "description": "Get market trends for a career (simulated)",
                "parameters": ["career_name"]
            },
            "generate_learning_path": {
                "function": self.generate_learning_path,
                "description": "Generate learning path to acquire skills",
                "parameters": ["current_skills", "target_skills", "timeline_months"]
            },
            "estimate_salary_range": {
                "function": self.estimate_salary_range,
                "description": "Estimate salary range for a career (simulated)",
                "parameters": ["career_name", "experience_years", "location"]
            }
        }
    
    def search_careers_by_skills(self, skills: List[str], top_n: int = 10) -> List[Dict]:
        """Tool: Search careers matching skills"""
        print(f"🔧 Tool: Searching careers for skills: {skills}")
        
        # Use vector store for semantic search
        query = "Skills needed: " + ", ".join(skills)
        results = self.vector_store.search(query, k=top_n * 2)
        
        # Process and deduplicate
        careers = {}
        for result in results:
            career_name = result["metadata"].get("career", "")
            if not career_name or career_name in careers:
                continue
            
            careers[career_name] = {
                "name": career_name,
                "similarity": result["similarity"],
                "skills": result["metadata"].get("skills", []),
                "description": result["metadata"].get("description", "")[:200]
            }
        
        return list(careers.values())[:top_n]
    
    def get_career_details(self, career_name: str) -> Dict:
        """Tool: Get detailed career information"""
        print(f"🔧 Tool: Getting details for career: {career_name}")
        
        results = self.vector_store.search(career_name, k=5)
        
        if not results:
            return {"error": f"Career '{career_name}' not found"}
        
        # Combine information from multiple sources
        details = {
            "name": career_name,
            "aliases": set(),
            "skills": set(),
            "descriptions": [],
            "sources": set(),
            "education_levels": set()
        }
        
        for result in results:
            meta = result["metadata"]
            if meta.get("career", "").lower() == career_name.lower():
                details["aliases"].add(meta.get("career", ""))
                details["skills"].update(meta.get("skills", []))
                details["descriptions"].append(meta.get("description", ""))
                details["sources"].add(meta.get("source", "unknown"))
                details["education_levels"].add(meta.get("education", ""))
        
        # Convert sets to lists
        details["aliases"] = list(details["aliases"])
        details["skills"] = list(details["skills"])[:20]
        details["descriptions"] = [d for d in details["descriptions"] if d][:3]
        details["sources"] = list(details["sources"])
        details["education_levels"] = [e for e in details["education_levels"] if e]
        
        return details
    
    def analyze_skill_gaps(self, user_skills: List[str], career_skills: List[str]) -> Dict:
        """Tool: Analyze gaps between user skills and career requirements"""
        print(f"🔧 Tool: Analyzing skill gaps")
        
        user_skills_lower = [s.lower() for s in user_skills]
        career_skills_lower = [s.lower() for s in career_skills]
        
        # Find matching skills
        matching_skills = []
        for user_skill in user_skills_lower:
            for career_skill in career_skills_lower:
                # Simple matching (could be enhanced)
                if (user_skill in career_skill or career_skill in user_skill or
                    user_skill.split()[0] in career_skill or career_skill.split()[0] in user_skill):
                    matching_skills.append(career_skill)
                    break
        
        # Find missing skills
        missing_skills = []
        for career_skill in career_skills_lower:
            if career_skill not in matching_skills:
                missing_skills.append(career_skill)
        
        # Calculate metrics
        match_percentage = (len(matching_skills) / len(career_skills_lower) * 100) if career_skills_lower else 0
        
        return {
            "matching_skills": matching_skills[:10],
            "missing_skills": missing_skills[:10],
            "match_percentage": round(match_percentage, 1),
            "total_career_skills": len(career_skills_lower),
            "matching_count": len(matching_skills)
        }
    
    def find_related_careers(self, career_name: str, top_n: int = 5) -> List[Dict]:
        """Tool: Find careers related to a given career"""
        print(f"🔧 Tool: Finding careers related to: {career_name}")
        
        # Search for similar careers
        results = self.vector_store.search(career_name, k=top_n * 3)
        
        related = []
        for result in results:
            name = result["metadata"].get("career", "")
            if name and name.lower() != career_name.lower() and name not in [r["name"] for r in related]:
                related.append({
                    "name": name,
                    "similarity": result["similarity"],
                    "skills": result["metadata"].get("skills", [])[:5]
                })
        
        return related[:top_n]
    
    def get_market_trends(self, career_name: str) -> Dict:
        """Tool: Get simulated market trends"""
        print(f"🔧 Tool: Getting market trends for: {career_name}")
        
        # Simulated trends based on career type
        career_lower = career_name.lower()
        
        # Determine trend based on keywords
        if any(word in career_lower for word in ['data', 'ai', 'machine learning', 'cloud', 'cyber']):
            trend = "High Growth"
            growth_rate = "15-25% annually"
            demand = "Very High"
        elif any(word in career_lower for word in ['software', 'developer', 'engineer', 'devops']):
            trend = "Steady Growth"
            growth_rate = "10-15% annually"
            demand = "High"
        elif any(word in career_lower for word in ['manager', 'analyst', 'consultant']):
            trend = "Moderate Growth"
            growth_rate = "5-10% annually"
            demand = "Medium"
        else:
            trend = "Stable"
            growth_rate = "0-5% annually"
            demand = "Variable"
        
        return {
            "career": career_name,
            "market_trend": trend,
            "growth_rate": growth_rate,
            "demand_level": demand,
            "remote_work_availability": "High" if any(word in career_lower for word in ['software', 'data', 'developer', 'analyst']) else "Moderate",
            "entry_level_competition": "High" if trend == "High Growth" else "Medium",
            "note": "These are simulated trends. Real data would come from job market APIs."
        }
    
    def generate_learning_path(self, current_skills: List[str], 
                              target_skills: List[str], 
                              timeline_months: int = 6) -> Dict:
        """Tool: Generate learning path to acquire skills"""
        print(f"🔧 Tool: Generating learning path")
        
        # Identify skills to learn
        current_lower = [s.lower() for s in current_skills]
        target_lower = [s.lower() for s in target_skills]
        
        skills_to_learn = []
        for skill in target_lower:
            if skill not in current_lower:
                # Check for similar skills
                if not any(skill in cs or cs in skill for cs in current_lower):
                    skills_to_learn.append(skill)
        
        # Create timeline
        months_per_skill = timeline_months / max(len(skills_to_learn), 1)
        
        path = []
        for i, skill in enumerate(skills_to_learn[:10]):  # Limit to 10 skills
            start_month = round(i * months_per_skill, 1)
            end_month = round((i + 1) * months_per_skill, 1)
            
            # Determine resource type based on skill
            if any(word in skill for word in ['python', 'java', 'javascript', 'sql', 'programming']):
                resource_type = "Interactive coding platform (Codecademy, freeCodeCamp)"
            elif any(word in skill for word in ['machine learning', 'data science', 'ai']):
                resource_type = "MOOC (Coursera, edX, Fast.ai)"
            elif any(word in skill for word in ['aws', 'azure', 'cloud', 'docker']):
                resource_type = "Certification preparation (AWS/Azure certs)"
            elif any(word in skill for word in ['project management', 'agile', 'scrum']):
                resource_type = "Professional certification (PMP, Scrum Master)"
            else:
                resource_type = "Online courses and practical projects"
            
            path.append({
                "skill": skill,
                "timeline": f"Months {start_month:.1f}-{end_month:.1f}",
                "resources": resource_type,
                "estimated_hours": round(months_per_skill * 40),  # 40 hours/month
                "projects": f"Build a {skill} project to demonstrate proficiency"
            })
        
        return {
            "skills_to_learn": skills_to_learn,
            "timeline_months": timeline_months,
            "learning_path": path,
            "total_estimated_hours": sum([p["estimated_hours"] for p in path]),
            "recommendation": f"Focus on {len(path)} key skills over {timeline_months} months"
        }
    
    def estimate_salary_range(self, career_name: str, 
                             experience_years: int = 3,
                             location: str = "United States") -> Dict:
        """Tool: Estimate salary range (simulated)"""
        print(f"🔧 Tool: Estimating salary for: {career_name}")
        
        # Base salaries by career type (simulated data)
        base_salaries = {
            "data scientist": 95000,
            "software engineer": 90000,
            "machine learning engineer": 110000,
            "devops engineer": 105000,
            "cloud architect": 120000,
            "project manager": 85000,
            "product manager": 110000,
            "ux designer": 80000,
            "data analyst": 75000,
            "business analyst": 70000,
            "cybersecurity analyst": 95000,
            "full stack developer": 85000,
            "frontend developer": 80000,
            "backend developer": 85000,
        }
        
        # Find closest match
        career_lower = career_name.lower()
        base_salary = 60000  # Default
        
        for career, salary in base_salaries.items():
            if career in career_lower:
                base_salary = salary
                break
        
        # Adjust for experience
        experience_multiplier = 1.0 + (experience_years * 0.05)
        adjusted_salary = base_salary * experience_multiplier
        
        # Add variation for range
        salary_range = {
            "low": int(adjusted_salary * 0.8),
            "mid": int(adjusted_salary),
            "high": int(adjusted_salary * 1.2)
        }
        
        # Adjust for location (simplified)
        location_multipliers = {
            "united states": 1.0,
            "canada": 0.85,
            "united kingdom": 0.8,
            "germany": 0.75,
            "india": 0.3,
            "australia": 0.9
        }
        
        location_key = location.lower()
        multiplier = location_multipliers.get(location_key, 0.7)
        
        return {
            "career": career_name,
            "experience_years": experience_years,
            "location": location,
            "salary_range": {
                "low": int(salary_range["low"] * multiplier),
                "mid": int(salary_range["mid"] * multiplier),
                "high": int(salary_range["high"] * multiplier)
            },
            "currency": "USD",
            "note": "Simulated estimates. Real salaries vary by company, location, and negotiation."
        }
    
    def execute_tool(self, tool_name: str, **kwargs) -> Any:
        """Execute a tool by name"""
        if tool_name not in self.tool_registry:
            return {"error": f"Tool '{tool_name}' not found"}
        
        tool_info = self.tool_registry[tool_name]
        try:
            return tool_info["function"](**kwargs)
        except Exception as e:
            return {"error": f"Tool execution failed: {str(e)}"}
    
    def get_tool_descriptions(self) -> str:
        """Get descriptions of all available tools for LLM prompting"""
        descriptions = []
        for name, info in self.tool_registry.items():
            desc = f"- {name}: {info['description']} (parameters: {', '.join(info['parameters'])})"
            descriptions.append(desc)
        
        return "\n".join(descriptions)
    
    def search_job_listings(self, career_name: str, user_skills: List[str] = None,
                       location: str = None, max_results: int = 10) -> Dict:
        """Tool: Search real job listings for a career"""
        print(f"🔧 Tool: Searching job listings for: {career_name}")
        
        try:
            scraper_manager = get_job_scraper_manager()  # Get manager instance
            jobs = scraper_manager.get_jobs_for_career(  # Call method on instance
                career_name=career_name,
                user_skills=user_skills or [],
                user_location=location,
                max_results=max_results
            )
            
            if not jobs:
                return {
                    "career": career_name,
                    "job_count": 0,
                    "message": "No job listings found. Try broadening your search criteria.",
                    "jobs": []
                }
            
            return {
                "career": career_name,
                "job_count": len(jobs),
                "jobs": jobs[:5],  # Return top 5
                "formatted_output": scraper_manager.format_jobs_for_display(jobs)
            }
            
        except Exception as e:
            print(f"❌ Error searching job listings: {e}")
            return {"error": f"Job search failed: {str(e)}"}