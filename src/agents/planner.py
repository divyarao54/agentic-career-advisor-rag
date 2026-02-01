# src/agents/planner.py
"""
Planning Engine - Breaks down complex goals into actionable steps
"""
import json
from typing import Dict, List, Any

class PlanningEngine:
    def __init__(self, qa_engine):
        self.qa_engine = qa_engine
    
    def create_career_plan(self, goal: str, user_profile: Dict, 
                          constraints: Dict = None) -> Dict:
        """Create a comprehensive career plan"""
        
        print(f"🎯 Planning career goal: {goal}")
        
        # Step 1: Analyze and break down goal
        analysis = self._analyze_goal(goal, user_profile, constraints)
        
        # Step 2: Generate step-by-step plan
        plan_steps = self._generate_plan_steps(analysis)
        
        # Step 3: Add timeline and resources
        detailed_plan = self._add_timeline_and_resources(plan_steps, user_profile)
        
        # Step 4: Identify risks and mitigation
        risk_analysis = self._analyze_risks(detailed_plan)
        
        return {
            "goal": goal,
            "analysis": analysis,
            "plan": detailed_plan,
            "risks": risk_analysis,
            "success_metrics": self._define_success_metrics(goal),
            "estimated_timeline": self._estimate_timeline(detailed_plan)
        }
    
    def _analyze_goal(self, goal: str, user_profile: Dict, constraints: Dict) -> Dict:
        """Analyze career goal and break it down"""
        
        prompt = f"""Analyze this career goal and break it down:

GOAL: {goal}
USER PROFILE: {json.dumps(user_profile, indent=2)}
CONSTRAINTS: {json.dumps(constraints or {}, indent=2)}

Analyze:
1. What does this goal actually mean? Break it into components.
2. What skills are required vs what the user has?
3. What is the typical career path to achieve this?
4. What are realistic timelines?
5. What are potential obstacles?

Provide analysis in structured format:"""
        
        response = self.qa_engine._call_ollama_api(prompt)
        
        # Parse response (could be JSON or text)
        try:
            return json.loads(response)
        except:
            # Return as text analysis
            return {"text_analysis": response}
    
    def _generate_plan_steps(self, analysis: Dict) -> List[Dict]:
        """Generate actionable steps from analysis"""
        
        prompt = f"""Based on this career analysis, create actionable steps:

ANALYSIS: {json.dumps(analysis, indent=2)}

Create 5-10 actionable steps. For each step include:
1. Specific action to take
2. Expected outcome
3. Required resources
4. Success criteria
5. Estimated time

Format as JSON array of steps:"""
        
        response = self.qa_engine._call_ollama_api(prompt)
        
        try:
            steps = json.loads(response)
            if isinstance(steps, list):
                return steps
        except:
            pass
        
        # Fallback: Create generic steps
        return self._create_generic_steps(analysis)
    
    def _add_timeline_and_resources(self, plan_steps: List[Dict], 
                                   user_profile: Dict) -> List[Dict]:
        """Add timeline and resources to plan steps"""
        
        enhanced_steps = []
        total_months = 0
        
        for i, step in enumerate(plan_steps):
            # Estimate time based on step complexity
            step_months = self._estimate_step_duration(step, user_profile)
            start_month = total_months
            end_month = total_months + step_months
            
            enhanced_step = {
                **step,
                "step_number": i + 1,
                "timeline_months": step_months,
                "start_month": start_month,
                "end_month": end_month,
                "resources": self._suggest_resources(step, user_profile),
                "milestones": self._define_milestones(step, step_months)
            }
            
            enhanced_steps.append(enhanced_step)
            total_months += step_months
        
        return enhanced_steps
    
    def _estimate_step_duration(self, step: Dict, user_profile: Dict) -> float:
        """Estimate duration for a step in months"""
        # Simple estimation logic
        step_text = str(step).lower()
        
        if any(word in step_text for word in ['learn', 'study', 'course', 'certification']):
            return 1.5  # 1.5 months for learning
        elif any(word in step_text for word in ['project', 'build', 'develop', 'create']):
            return 2.0  # 2 months for projects
        elif any(word in step_text for word in ['apply', 'interview', 'network']):
            return 1.0  # 1 month for job search activities
        elif any(word in step_text for word in ['advanced', 'expert', 'master']):
            return 3.0  # 3 months for advanced topics
        else:
            return 1.0  # Default 1 month
    
    def _suggest_resources(self, step: Dict, user_profile: Dict) -> List[str]:
        """Suggest resources for a step"""
        step_text = str(step).lower()
        resources = []
        
        # Learning resources
        if any(word in step_text for word in ['python', 'programming', 'code']):
            resources.extend(["Codecademy", "freeCodeCamp", "LeetCode", "HackerRank"])
        
        if any(word in step_text for word in ['data science', 'machine learning', 'ai']):
            resources.extend(["Coursera ML by Andrew Ng", "Kaggle", "Fast.ai", "Towards Data Science"])
        
        if any(word in step_text for word in ['web development', 'frontend', 'backend']):
            resources.extend(["MDN Web Docs", "Frontend Mentor", "Full Stack Open"])
        
        if any(word in step_text for word in ['cloud', 'aws', 'azure']):
            resources.extend(["AWS Free Tier", "Azure Free Account", "Cloud Guru"])
        
        # Job search resources
        if any(word in step_text for word in ['resume', 'interview', 'job']):
            resources.extend(["LinkedIn Learning", "Glassdoor", "Indeed", "Resume Worded"])
        
        return resources[:5]  # Limit to 5 resources
    
    def _define_milestones(self, step: Dict, duration_months: float) -> List[Dict]:
        """Define milestones within a step"""
        milestones = []
        
        if duration_months >= 2:
            # Add intermediate milestones for longer steps
            quarter = duration_months / 4
            milestones = [
                {"name": "Research & Planning", "timing": f"First {quarter:.1f} months"},
                {"name": "Active Learning/Building", "timing": f"Next {quarter*2:.1f} months"},
                {"name": "Practice & Refinement", "timing": f"Last {quarter:.1f} months"}
            ]
        else:
            milestones = [
                {"name": "Completion", "timing": f"End of {duration_months:.1f} months"}
            ]
        
        return milestones
    
    def _analyze_risks(self, plan: List[Dict]) -> Dict:
        """Analyze risks in the career plan"""
        
        prompt = f"""Analyze risks for this career plan:

PLAN: {json.dumps(plan, indent=2)}

Identify:
1. Potential obstacles or challenges
2. Dependencies that could cause delays
3. Skill gaps that might be underestimated
4. Market risks (job availability, competition)
5. Personal risks (burnout, motivation)

For each risk, suggest mitigation strategies:"""
        
        response = self.qa_engine._call_ollama_api(prompt)
        
        try:
            return json.loads(response)
        except:
            return {"risk_analysis": response}
    
    def _define_success_metrics(self, goal: str) -> List[Dict]:
        """Define metrics to measure success"""
        
        metrics = [
            {"metric": "Skill acquisition", "measure": "Number of skills learned", "target": "Varies"},
            {"metric": "Project completion", "measure": "Number of portfolio projects", "target": "2-3 projects"},
            {"metric": "Certifications", "measure": "Relevant certifications earned", "target": "1-2 certifications"},
            {"metric": "Networking", "measure": "Professional connections made", "target": "50+ LinkedIn connections"},
            {"metric": "Job applications", "measure": "Applications submitted", "target": "50+ applications"},
            {"metric": "Interviews", "measure": "Interview invitations", "target": "5-10 interviews"}
        ]
        
        return metrics
    
    def _estimate_timeline(self, plan: List[Dict]) -> Dict:
        """Estimate overall timeline"""
        total_months = sum(step.get("timeline_months", 1) for step in plan)
        
        return {
            "total_months": total_months,
            "breakdown_by_phase": {
                "skill_development": sum(s.get("timeline_months", 0) for s in plan if "learn" in str(s).lower()),
                "project_work": sum(s.get("timeline_months", 0) for s in plan if "project" in str(s).lower()),
                "job_search": sum(s.get("timeline_months", 0) for s in plan if "apply" in str(s).lower() or "interview" in str(s).lower())
            },
            "estimated_completion": f"{total_months} months ({total_months/12:.1f} years)"
        }
    
    def _create_generic_steps(self, analysis: Dict) -> List[Dict]:
        """Create generic plan steps as fallback"""
        return [
            {
                "action": "Research and understand the career field",
                "outcome": "Clear understanding of requirements and opportunities",
                "resources": ["Industry reports", "Job descriptions", "Professional networks"],
                "time": "1 month"
            },
            {
                "action": "Identify and address skill gaps",
                "outcome": "Acquire necessary technical and soft skills",
                "resources": ["Online courses", "Tutorials", "Practice projects"],
                "time": "3-6 months"
            },
            {
                "action": "Build portfolio projects",
                "outcome": "Demonstrable experience and proof of skills",
                "resources": ["GitHub", "Personal website", "Case studies"],
                "time": "2-3 months"
            },
            {
                "action": "Network and connect with professionals",
                "outcome": "Industry connections and mentorship opportunities",
                "resources": ["LinkedIn", "Industry events", "Meetups"],
                "time": "1-2 months"
            },
            {
                "action": "Apply for positions and prepare for interviews",
                "outcome": "Job offers and career advancement",
                "resources": ["Resume optimization", "Mock interviews", "Job platforms"],
                "time": "1-3 months"
            }
        ]