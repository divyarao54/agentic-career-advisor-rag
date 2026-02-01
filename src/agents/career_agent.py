# src/agents/career_agent.py
"""
Career Planning Agent - Main agentic AI component
"""
import json
import re
from typing import Dict, List, Any, Optional
from .memory import AgentMemory
from .tools import AgentTools
from .planner import PlanningEngine

class CareerPlanningAgent:
    def __init__(self, qa_engine, user_id: str = "default"):
        self.qa_engine = qa_engine
        self.memory = AgentMemory(user_id)
        self.tools = AgentTools()
        self.planner = PlanningEngine(qa_engine)
        
        # Agent configuration
        self.agent_personality = """
        You are CareerAI, an intelligent career planning agent. You are:
        - Proactive and insightful
        - Data-driven but empathetic
        - Practical and actionable
        - Adaptive to user's learning style
        - Focused on long-term career growth
        """
    
    def process_query(self, user_query: str, context: Dict = None) -> Dict:
        """
        Main agent entry point - processes user queries with agentic reasoning
        """
        print(f"🤖 Agent processing query: {user_query[:100]}...")
        
        # Step 1: Store interaction
        self.memory.add_interaction(user_query, "", context)
        
        # Step 2: Analyze query and plan response
        reasoning = self._reason_about_query(user_query, context)
        
        # Step 3: Execute plan using tools
        response_data = self._execute_plan(reasoning, user_query, context)
        
        # Step 4: Generate final response
        final_response = self._generate_response(response_data, user_query, context)
        
        # Step 5: Update memory with response
        self.memory.add_interaction(user_query, final_response, context)
        
        return {
            "response": final_response,
            "reasoning": reasoning,
            "data": response_data,
            "user_profile": self.memory.get_user_profile_summary()
        }
    
    def _reason_about_query(self, query: str, context: Dict) -> Dict:
        """Agent reasoning step - decides how to respond"""
        
        # Get context from memory
        memory_context = self.memory.get_context_summary()
        user_profile = self.memory.get_user_profile_summary()
        
        prompt = f"""{self.agent_personality}

REASONING TASK: Analyze this user query and plan how to respond.

USER QUERY: {query}

CONTEXT:
- Recent conversation: {memory_context}
- User profile: {json.dumps(user_profile, indent=2)}
- Additional context: {json.dumps(context or {}, indent=2)}

AVAILABLE TOOLS:
{self.tools.get_tool_descriptions()}

THINK STEP BY STEP:
1. What is the user really asking? (Underlying needs)
2. What type of response is needed? (Information, plan, analysis, etc.)
3. What tools should I use to gather information?
4. What information do I need from the user?
5. How should I structure the response?

Provide your reasoning in this format:
{{
  "query_type": "career_recommendation|skill_analysis|interview_prep|career_planning|general",
  "user_needs": ["list", "of", "underlying", "needs"],
  "required_tools": ["tool1", "tool2"],
  "missing_information": ["what I need to ask user"],
  "response_structure": "How to structure the response",
  "reasoning_notes": "Additional thoughts"
}}"""
        
        response = self.qa_engine._call_ollama_api(prompt)
        
        try:
            # Try to parse JSON
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(0))
        except:
            pass
        
        # Fallback reasoning
        return {
            "query_type": "general",
            "user_needs": ["information"],
            "required_tools": [],
            "missing_information": [],
            "response_structure": "Direct answer",
            "reasoning_notes": "Could not parse detailed reasoning"
        }
    
    def _execute_plan(self, reasoning: Dict, query: str, context: Dict) -> Dict:
        """Execute the planned response using tools"""
        
        print(f"🤖 Executing plan with tools: {reasoning.get('required_tools', [])}")
        
        results = {}
        
        # Execute required tools
        for tool_name in reasoning.get("required_tools", []):
            if tool_name in self.tools.tool_registry:
                # Extract parameters from query/context
                params = self._extract_tool_parameters(tool_name, query, context)
                
                # Execute tool
                tool_result = self.tools.execute_tool(tool_name, **params)
                results[tool_name] = tool_result
        
        # If no tools were specified but query suggests career search
        if not results and any(word in query.lower() for word in ['career', 'job', 'role', 'position']):
            # Default to career search
            skills = context.get("skills", []) if context else []
            if not skills:
                # Try to extract skills from query
                skills = self._extract_skills_from_query(query)
            
            if skills:
                results["search_careers_by_skills"] = self.tools.search_careers_by_skills(
                    skills, top_n=5
                )
        
        return results
    
    def _extract_tool_parameters(self, tool_name: str, query: str, context: Dict) -> Dict:
        """Extract tool parameters from query and context"""
        params = {}
        
        # Extract skills from query
        if "skills" in tool_name:
            skills = []
            if context and "skills" in context:
                skills.extend(context["skills"])
            
            # Also extract from query text
            query_skills = self._extract_skills_from_query(query)
            skills.extend(query_skills)
            
            if skills:
                params["skills"] = list(set(skills))[:10]  # Deduplicate and limit
        
        # Extract career name
        if "career" in tool_name:
            career = None
            if context and "career" in context:
                career = context["career"]
            else:
                # Try to extract career from query
                career = self._extract_career_from_query(query)
            
            if career:
                params["career_name"] = career
        
        # Default parameters
        if "top_n" in self.tools.tool_registry.get(tool_name, {}).get("parameters", []):
            params["top_n"] = 5
        
        if "experience_years" in self.tools.tool_registry.get(tool_name, {}).get("parameters", []):
            params["experience_years"] = context.get("experience", 3) if context else 3
        
        return params
    
    def _extract_skills_from_query(self, query: str) -> List[str]:
        """Extract skills mentioned in query"""
        skill_keywords = [
            'python', 'java', 'javascript', 'sql', 'html', 'css',
            'machine learning', 'data analysis', 'aws', 'azure',
            'react', 'angular', 'vue', 'docker', 'kubernetes',
            'project management', 'communication', 'leadership'
        ]
        
        found_skills = []
        query_lower = query.lower()
        
        for skill in skill_keywords:
            if skill in query_lower:
                found_skills.append(skill)
        
        return found_skills
    
    def _extract_career_from_query(self, query: str) -> Optional[str]:
        """Extract career mentioned in query"""
        career_keywords = [
            'data scientist', 'software engineer', 'project manager',
            'business analyst', 'ux designer', 'web developer',
            'devops engineer', 'cloud architect', 'product manager',
            'data analyst', 'machine learning engineer'
        ]
        
        query_lower = query.lower()
        
        for career in career_keywords:
            if career in query_lower:
                return career
        
        return None
    
    def _generate_response(self, data: Dict, query: str, context: Dict) -> str:
        """Generate final response from tool results"""
        
        # If we have career search results, create detailed response
        if "search_careers_by_skills" in data:
            careers = data["search_careers_by_skills"]
            if careers and not isinstance(careers, dict) or "error" not in careers:
                return self._format_career_recommendations(careers, query, context)
        
        # If we have career details
        if "get_career_details" in data:
            details = data["get_career_details"]
            if details and not isinstance(details, dict) or "error" not in details:
                return self._format_career_details(details, query)
        
        # If we have skill gap analysis
        if "analyze_skill_gaps" in data:
            gaps = data["analyze_skill_gaps"]
            if gaps and not isinstance(gaps, dict) or "error" not in gaps:
                return self._format_skill_gaps(gaps, query)
        
        # Default: Use LLM to generate response based on data
        prompt = f"""{self.agent_personality}

Generate a helpful response to the user query based on the gathered data.

USER QUERY: {query}

GATHERED DATA:
{json.dumps(data, indent=2)}

CONTEXT: {json.dumps(context or {}, indent=2)}

Generate a comprehensive, actionable response. Be specific and practical.
Focus on next steps the user can take."""
        
        return self.qa_engine._call_ollama_api(prompt)
    
    def _format_career_recommendations(self, careers: List[Dict], query: str, context: Dict) -> str:
        """Format career recommendations with job listings"""
        
        if not careers:
            return "I couldn't find specific career matches for your skills. Could you provide more details about your skills or interests?"
        
        # Create markdown formatted response
        response = "## 🎯 Career Recommendations\n\n"
        response += f"Based on your query about **{query}**, here are some career options:\n\n"
        
        for i, career in enumerate(careers[:3], 1):  # Show top 3 with job listings
            response += f"### {i}. **{career.get('name', 'Unknown Career')}**\n"
            response += f"**Match Score:** {career.get('similarity', 0)*100:.1f}%\n\n"
            
            if career.get('skills'):
                response += f"**Key Skills:** {', '.join(career['skills'][:5])}\n\n"
            
            if career.get('description'):
                response += f"**Description:** {career['description']}\n\n"
            
            # Get job listings for this career
            try:
                job_tool = self.tools.search_job_listings(
                    career_name=career.get('name'),
                    user_skills=context.get("skills", []) if context else [],
                    location=context.get("location", "") if context else None,
                    max_results=3
                )
                
                if job_tool and "error" not in job_tool and job_tool.get("job_count", 0) > 0:
                    response += "#### 💼 Current Job Openings:\n"
                    for job in job_tool.get("jobs", [])[:2]:  # Show top 2 jobs
                        response += f"- **{job.get('title', 'N/A')}** at {job.get('company', 'N/A')}\n"
                        response += f"  📍 {job.get('location', 'N/A')} | 💰 {job.get('stipend', 'N/A')}\n"
                        response += f"  [Apply Here]({job.get('link', '')})\n\n"
                else:
                    response += "*No current job listings found*\n\n"
                    
            except Exception as e:
                response += "*Job listings temporarily unavailable*\n\n"
            
            response += "---\n\n"
        
        # Add general job search advice
        response += "\n### 💡 Job Search Tips\n"
        response += "1. **Optimize Your Resume**: Tailor it to each career path\n"
        response += "2. **Build a Portfolio**: Create projects showcasing relevant skills\n"
        response += "3. **Network**: Connect with professionals on LinkedIn\n"
        response += "4. **Prepare for Interviews**: Practice common questions\n"
        response += "5. **Consider Internships**: Gain experience through internships\n"
        
        return response
    
    def _format_career_details(self, details: Dict, query: str) -> str:
        """Format career details"""
        
        response = f"## 📊 Career Details: **{details.get('name', 'Unknown')}**\n\n"
        
        if details.get('aliases'):
            response += f"**Also known as:** {', '.join(details['aliases'])}\n\n"
        
        if details.get('descriptions'):
            response += f"**Description:** {details['descriptions'][0]}\n\n"
        
        if details.get('skills'):
            response += f"**Required Skills:**\n"
            for skill in details['skills'][:15]:
                response += f"- {skill}\n"
            response += "\n"
        
        if details.get('education_levels'):
            response += f"**Typical Education:** {', '.join(details['education_levels'])}\n\n"
        
        # Add market insights
        market_trends = self.tools.get_market_trends(details.get('name', ''))
        if market_trends and not isinstance(market_trends, dict) or "error" not in market_trends:
            response += "### 📈 Market Insights\n"
            for key, value in market_trends.items():
                if key != "career":
                    response += f"**{key.replace('_', ' ').title()}:** {value}\n"
            response += "\n"
        
        return response
    
    def _format_skill_gaps(self, gaps: Dict, query: str) -> str:
        """Format skill gap analysis"""
        
        response = "## 🔍 Skill Gap Analysis\n\n"
        
        if gaps.get('match_percentage'):
            response += f"**Overall Match:** {gaps['match_percentage']}%\n\n"
        
        if gaps.get('matching_skills'):
            response += "### ✅ Skills You Already Have:\n"
            for skill in gaps['matching_skills']:
                response += f"- {skill}\n"
            response += "\n"
        
        if gaps.get('missing_skills'):
            response += "### 📚 Skills to Develop:\n"
            for skill in gaps['missing_skills']:
                response += f"- {skill}\n"
            response += "\n"
        
        # Generate learning path for missing skills
        if gaps.get('missing_skills'):
            learning_path = self.tools.generate_learning_path(
                current_skills=[],
                target_skills=gaps['missing_skills'][:5],
                timeline_months=6
            )
            
            if learning_path and not isinstance(learning_path, dict) or "error" not in learning_path:
                response += "### 🗺️ Recommended Learning Path (6 months):\n"
                for step in learning_path.get('learning_path', [])[:5]:
                    response += f"**{step.get('skill', 'Skill')}**\n"
                    response += f"- Timeline: {step.get('timeline', 'N/A')}\n"
                    response += f"- Resources: {step.get('resources', 'N/A')}\n"
                    response += f"- Project: {step.get('projects', 'N/A')}\n\n"
        
        return response
    
    def create_career_plan(self, goal: str, user_profile: Dict) -> Dict:
        """Create a comprehensive career plan using the planning engine"""
        return self.planner.create_career_plan(goal, user_profile)
    
    def get_agent_summary(self) -> Dict:
        """Get agent status and summary"""
        return {
            "agent_type": "CareerPlanningAgent",
            "memory_stats": {
                "interaction_count": len(self.memory.interaction_history),
                "short_term_memory": len(self.memory.short_term_memory),
                "learned_preferences": len(self.memory.preferences)
            },
            "tools_available": len(self.tools.tool_registry),
            "user_profile": self.memory.get_user_profile_summary()
        }