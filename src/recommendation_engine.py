"""
Recommendation Engine - Enhanced with multiple datasets
"""
import numpy as np
from typing import List, Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

from vector_store_manager import get_vector_store

class RecommendationEngine:
    def __init__(self):
        self.vector_store = get_vector_store()
        self.tfidf_vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self._build_tfidf_index()
    
    # In recommendation_engine.py, update the _build_tfidf_index method:
    def _build_tfidf_index(self):
        """Build TF-IDF index for skill matching"""
        # Extract all career documents for TF-IDF
        all_docs = []
        self.career_names = []
        self.career_skills = {}
        
        # Get all career data from vector store metadata
        for i, meta in enumerate(self.vector_store.metadata):
            career_name = meta.get("career", "")
            if not career_name:
                continue
                
            self.career_names.append(career_name)
            
            # Get skills from metadata
            skills = meta.get("skills", [])
            if isinstance(skills, list):
                skills_text = ', '.join(skills)
            else:
                skills_text = str(skills)
                
            all_docs.append(skills_text.lower())
            self.career_skills[career_name] = skills
        
        # Build TF-IDF matrix
        if all_docs:
            self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(all_docs)
            self.feature_names = self.tfidf_vectorizer.get_feature_names_out()
            print(f"✅ Built TF-IDF index for {len(self.career_names)} careers")
        else:
            print("⚠️ No career data found for TF-IDF")
            self.tfidf_matrix = None
    
    def recommend_careers(self, 
                         user_skills: List[str],
                         user_interests: List[str],
                         education: str = "",
                         experience_years: int = 0,
                         top_n: int = 10) -> List[Dict]:
        """
        Recommend careers based on user profile
        """
        print(f"🎯 Generating recommendations...")
        print(f"   Skills: {user_skills}")
        print(f"   Interests: {user_interests}")
        print(f"   Education: {education}")
        print(f"   Experience: {experience_years} years")
        
        # Clean and normalize inputs
        user_skills_clean = [skill.lower().strip() for skill in user_skills]
        user_interests_clean = [interest.lower().strip() for interest in user_interests]
        
        # Get all unique careers
        all_careers = list(set(self.career_names))
        
        # Score each career
        scored_careers = []
        for career in all_careers:
            score, details = self._calculate_career_score(
                career, user_skills_clean, user_interests_clean, education, experience_years
            )
            
            if score > 0.1:  # Threshold to filter very poor matches
                scored_careers.append({
                    "career": career,
                    "match_score": round(score * 100, 1),
                    "skill_match": details["skill_match_percentage"],
                    "interest_match": details["interest_match_percentage"],
                    "required_skills": details["career_skills"][:10],  # Top 10 skills
                    "missing_skills": details["missing_skills"][:5],   # Top 5 missing
                    "education_match": details["education_match"],
                    "description": details["description"]
                })
        
        # Sort by score and get top N
        scored_careers.sort(key=lambda x: x["match_score"], reverse=True)
        recommendations = scored_careers[:top_n]
        
        # Add detailed analysis for top recommendations
        for rec in recommendations[:3]:  # Detailed analysis for top 3
            rec["detailed_analysis"] = self._generate_detailed_analysis(
                rec["career"], user_skills_clean, user_interests_clean
            )
        
        return recommendations
    
    def _calculate_career_score(self, career_name: str, 
                               user_skills: List[str],
                               user_interests: List[str],
                               education: str,
                               experience_years: int) -> tuple:
        """
        Calculate comprehensive score for a career
        Returns: (score, details_dict)
        """
        # Get career information from vector store
        search_results = self.vector_store.search_by_career(career_name, k=3)
        
        if not search_results:
            return 0.0, {}
        
        # Extract career information
        career_info = self._extract_career_info(search_results)
        career_skills = self.career_skills.get(career_name, [])
        
        # Calculate skill match (40% weight)
        skill_score, skill_details = self._calculate_skill_match_score(
            career_skills, user_skills
        )
        
        # Calculate interest match (30% weight)
        interest_score, interest_details = self._calculate_interest_match_score(
            career_info.get("interests", []), user_interests
        )
        
        # Calculate education match (20% weight)
        education_score = self._calculate_education_match_score(
            career_info.get("education", ""), education
        )
        
        # Experience bonus (10% weight)
        experience_score = min(experience_years / 10, 1.0)
        
        # Combined score with weights
        total_score = (
            skill_score * 0.4 +
            interest_score * 0.3 +
            education_score * 0.2 +
            experience_score * 0.1
        )
        
        # Prepare detailed information
        details = {
            "career_skills": career_skills,
            "skill_match_percentage": skill_details["match_percentage"],
            "matching_skills": skill_details["matching_skills"],
            "missing_skills": skill_details["missing_skills"],
            "interest_match_percentage": interest_details["match_percentage"],
            "matching_interests": interest_details["matching_interests"],
            "education_match": f"{education_score * 100:.1f}%",
            "description": career_info.get("description", f"Career in {career_name}"),
            "sources": career_info.get("sources", [])
        }
        
        return total_score, details
    
    def _extract_career_info(self, search_results: List[Dict]) -> Dict:
        """Extract consolidated career information from search results"""
        info = {
            "skills": set(),
            "interests": set(),
            "education": "",
            "description": "",
            "sources": set()
        }
        
        for result in search_results:
            meta = result["metadata"]
            
            # Skills
            if "skills" in meta:
                info["skills"].update(meta["skills"])
            
            # Interests
            if "interests" in meta:
                info["interests"].update(meta["interests"])
            
            # Education (take the most specific one)
            if "education" in meta and meta["education"]:
                if not info["education"] or len(meta["education"]) > len(info["education"]):
                    info["education"] = meta["education"]
            
            # Description (take the longest one)
            if "description" in meta and len(meta["description"]) > len(info["description"]):
                info["description"] = meta["description"]
            
            # Sources
            if "source" in meta:
                info["sources"].add(meta["source"])
        
        # Convert sets to lists
        info["skills"] = list(info["skills"])
        info["interests"] = list(info["interests"])
        info["sources"] = list(info["sources"])
        
        return info
    
    def _calculate_skill_match_score(self, career_skills: List[str], 
                                    user_skills: List[str]) -> tuple:
        """Calculate skill matching score with intelligent matching"""
        if not career_skills or not user_skills:
            return 0.0, {"match_percentage": 0, "matching_skills": [], "missing_skills": []}
        
        # Normalize and clean skills
        def clean_skill(skill):
            skill = str(skill).lower().strip()
            # Remove common prefixes/suffixes
            skill = skill.replace('skill:', '').replace('skill', '').strip()
            # Remove special characters but keep spaces
            import re
            skill = re.sub(r'[^\w\s-]', '', skill)
            return skill
        
        career_skills_clean = [clean_skill(s) for s in career_skills]
        user_skills_clean = [clean_skill(s) for s in user_skills]
        
        # DEBUG: Print what we're comparing
        #print(f"DEBUG: User skills: {user_skills_clean}")
        #print(f"DEBUG: Career skills: {career_skills_clean[:10]}...")
        
        # Find REAL matches (not partial/substring matches that make no sense)
        matching_skills = []
        missing_skills = []
        
        # First, check for exact or close matches
        for user_skill in user_skills_clean:
            user_skill_words = set(user_skill.split())
            matched = False
            
            for career_skill in career_skills_clean:
                career_skill_words = set(career_skill.split())
                
                # Skip very short skills that cause false matches
                if len(career_skill) < 2:
                    continue
                    
                # Check for exact match
                if user_skill == career_skill:
                    matching_skills.append(career_skill)
                    matched = True
                    break
                
                # Check if one contains the other (for multi-word skills)
                elif (user_skill in career_skill and len(user_skill) > 3) or \
                    (career_skill in user_skill and len(career_skill) > 3):
                    matching_skills.append(career_skill)
                    matched = True
                    break
                
                # Check for word overlap (for skills like "data analysis" vs "data analytics")
                elif user_skill_words.intersection(career_skill_words):
                    common_words = user_skill_words.intersection(career_skill_words)
                    # Only count if we have meaningful word matches
                    if len(common_words) > 0 and any(len(word) > 3 for word in common_words):
                        matching_skills.append(career_skill)
                        matched = True
                        break
            
            if not matched:
                # Only add to missing if it's a significant skill
                if len(user_skill) > 3:
                    missing_skills.append(user_skill)
        
        # Calculate match based on USER skills matched, not career skills
        if not user_skills_clean:
            match_percentage = 0
        else:
            match_percentage = len(matching_skills) / len(user_skills_clean)
        
        #print(f"DEBUG: Found {len(matching_skills)} matches: {matching_skills}")
        #print(f"DEBUG: Match percentage: {match_percentage:.1%}")
        
        # Score adjustment
        if match_percentage >= 0.8:
            score = 1.0
        elif match_percentage >= 0.6:
            score = 0.8
        elif match_percentage >= 0.4:
            score = 0.6
        elif match_percentage >= 0.2:
            score = 0.4
        else:
            score = 0.2
        
        details = {
            "match_percentage": round(match_percentage * 100, 1),
            "matching_skills": matching_skills[:5],
            "missing_skills": missing_skills[:5]
        }
        
        return score, details

    def _calculate_skill_similarity(self, skill1: str, skill2: str) -> float:
        """Calculate similarity between two skills using multiple strategies"""
        from difflib import SequenceMatcher
        
        # Strategy 1: Exact word match
        if skill1 == skill2:
            return 1.0
        
        # Strategy 2: One contains the other
        if skill1 in skill2 or skill2 in skill1:
            return 0.9
        
        # Strategy 3: Word overlap (common words)
        words1 = set(skill1.split())
        words2 = set(skill2.split())
        common_words = words1.intersection(words2)
        
        if common_words:
            overlap_score = len(common_words) / max(len(words1), len(words2))
            return max(0.7, overlap_score)  # Minimum 0.7 if words overlap
        
        # Strategy 4: Sequence similarity (fuzzy matching)
        sequence_similarity = SequenceMatcher(None, skill1, skill2).ratio()
        
        # Strategy 5: Check for synonyms or related terms
        skill_synonyms = {
            "python": ["python programming", "python development"],
            "data analysis": ["data analytics", "analytical skills", "data analysis"],
            "machine learning": ["ml", "ai", "artificial intelligence"],
            "javascript": ["js", "node.js", "react"],
            "sql": ["database", "mysql", "postgresql"],
            "communication": ["communications", "verbal communication", "written communication"],
            "leadership": ["management", "team leadership", "lead"],
        }
        
        # Check if skills are synonyms
        for key, synonyms in skill_synonyms.items():
            if (skill1 in synonyms and skill2 == key) or (skill2 in synonyms and skill1 == key):
                return 0.8
        
        # Return the best of fuzzy matching
        return sequence_similarity
    
    def _calculate_interest_match_score(self, career_interests: List[str], 
                                       user_interests: List[str]) -> tuple:
        """Calculate interest matching score"""
        if not career_interests or not user_interests:
            return 0.5, {"match_percentage": 0, "matching_interests": []}
        
        # Normalize interests
        career_interests_lower = [i.lower().strip() for i in career_interests]
        user_interests_lower = [i.lower().strip() for i in user_interests]
        
        # Find matching interests
        matching_interests = []
        for interest in career_interests_lower:
            for user_interest in user_interests_lower:
                if user_interest in interest or interest in user_interest:
                    matching_interests.append(interest)
                    break
        
        # Calculate match percentage
        match_percentage = len(matching_interests) / len(career_interests_lower)
        
        # Score adjustment
        score = match_percentage * 0.8 + 0.2  # Base score with minimum
        
        details = {
            "match_percentage": round(match_percentage * 100, 1),
            "matching_interests": matching_interests[:3]
        }
        
        return score, details
    
    def _calculate_education_match_score(self, career_education: str, 
                                        user_education: str) -> float:
        """Calculate education matching score"""
        if not career_education or not user_education:
            return 0.5
        
        # Education hierarchy
        education_levels = {
            "high school": 1,
            "diploma": 2,
            "associate": 3,
            "bachelor": 4,
            "master": 5,
            "phd": 6,
            "doctorate": 6
        }
        
        # Find user education level
        user_level = 0
        user_edu_lower = user_education.lower()
        for level_name, level_value in education_levels.items():
            if level_name in user_edu_lower:
                user_level = level_value
                break
        
        # Find required education level
        required_level = 0
        career_edu_lower = career_education.lower()
        for level_name, level_value in education_levels.items():
            if level_name in career_edu_lower:
                required_level = level_value
                break
        
        if required_level == 0:  # No specific requirement
            return 0.8
        
        # Calculate match
        if user_level >= required_level:
            return 1.0
        elif user_level >= required_level - 1:
            return 0.8
        elif user_level >= required_level - 2:
            return 0.6
        else:
            return 0.4
    
    def _generate_detailed_analysis(self, career_name: str,
                                   user_skills: List[str],
                                   user_interests: List[str]) -> Dict:
        """Generate detailed analysis for a career match"""
        analysis = {
            "strengths": [],
            "areas_for_development": [],
            "recommended_actions": [],
            "career_path": "",
            "salary_range": "Varies by experience and location",
            "growth_outlook": "Positive"
        }
        
        # Get career skills
        career_skills = self.career_skills.get(career_name, [])
        
        # Identify strengths (matching skills)
        for skill in career_skills[:5]:  # Check top 5 career skills
            skill_lower = skill.lower()
            for user_skill in user_skills:
                if user_skill in skill_lower or skill_lower in user_skill:
                    analysis["strengths"].append(f"You have {skill}")
                    break
        
        # Identify areas for development
        missing_count = 0
        for skill in career_skills[:10]:  # Check top 10 career skills
            skill_lower = skill.lower()
            has_skill = any(user_skill in skill_lower or skill_lower in user_skill 
                          for user_skill in user_skills)
            
            if not has_skill and missing_count < 3:
                analysis["areas_for_development"].append(f"Develop {skill}")
                missing_count += 1
        
        # Recommend actions
        if analysis["areas_for_development"]:
            analysis["recommended_actions"].append(
                "Take online courses to develop missing skills"
            )
            analysis["recommended_actions"].append(
                "Work on projects that use these skills"
            )
        
        analysis["recommended_actions"].append(
            "Network with professionals in this field"
        )
        analysis["recommended_actions"].append(
            "Update your resume to highlight relevant skills"
        )
        
        # Career path suggestion
        analysis["career_path"] = f"Start as a Junior {career_name.split()[0]} and progress to Senior roles"
        
        return analysis
    
    def get_career_details(self, career_name: str) -> Dict:
        """Get comprehensive details about a specific career"""
        # Search for career information
        search_results = self.vector_store.search_by_career(career_name, k=5)
        
        if not search_results:
            return {"error": "Career not found"}
        
        # Extract and combine information
        details = self._extract_career_info(search_results)
        
        # Add additional information
        details["name"] = career_name
        details["typical_roles"] = [career_name]
        
        # Get similar careers
        similar_query = f"similar careers to {career_name}"
        similar_results = self.vector_store.search(similar_query, k=5)
        details["related_careers"] = [
            r["metadata"].get("career", "Unknown") 
            for r in similar_results[:3]
        ]
        
        return details

# Singleton instance
_recommendation_engine = None

def get_recommendation_engine():
    global _recommendation_engine
    if _recommendation_engine is None:
        _recommendation_engine = RecommendationEngine()
    return _recommendation_engine