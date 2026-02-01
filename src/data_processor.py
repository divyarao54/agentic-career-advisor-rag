"""
Data Processor - Includes ALL careers from all datasets
"""
import pandas as pd
import numpy as np
import json
import re
import ast
from typing import List, Dict, Any
import os

class DataProcessor:
    def __init__(self):
        self.career_data = []
        
        # Skills normalization dictionary (for ALL types of careers)
        self.skill_normalization = {
            # Programming Languages
            "python": ["python", "python programming", "python development"],
            "java": ["java", "java programming", "java development"],
            "javascript": ["javascript", "js", "ecmascript", "node.js", "nodejs"],
            "sql": ["sql", "mysql", "postgresql", "database", "oracle"],
            "html": ["html", "html5"],
            "css": ["css", "css3"],
            
            # Data/AI/ML
            "machine learning": ["machine learning", "ml", "ai", "artificial intelligence"],
            "data analysis": ["data analysis", "data analytics", "analytics", "statistical analysis"],
            "data science": ["data science"],
            
            # Business/Management
            "project management": ["project management", "pm", "agile", "scrum", "kanban"],
            "communication": ["communication", "communications", "verbal communication", "written communication"],
            "leadership": ["leadership", "management", "team leadership"],
            "teamwork": ["teamwork", "collaboration"],
            "problem solving": ["problem solving", "problem-solving", "analytical thinking"],
            
            # Creative/Design
            "ui/ux": ["ui/ux", "user interface", "user experience", "ux design", "ui design"],
            "graphic design": ["graphic design", "design"],
            "photoshop": ["photoshop", "adobe photoshop"],
            "illustrator": ["illustrator", "adobe illustrator"],
            
            # Healthcare
            "patient care": ["patient care", "healthcare", "medical care"],
            "medical terminology": ["medical terminology"],
            "cpr": ["cpr", "cardiopulmonary resuscitation"],
            
            # Education
            "teaching": ["teaching", "instruction", "education"],
            "curriculum development": ["curriculum development", "lesson planning"],
            
            # Sales/Marketing
            "sales": ["sales", "selling"],
            "marketing": ["marketing", "digital marketing"],
            "customer service": ["customer service", "client service"],
            
            # Technical/Trades
            "electrical": ["electrical", "electrical systems"],
            "plumbing": ["plumbing"],
            "carpentry": ["carpentry", "woodworking"],
            "mechanic": ["mechanic", "mechanical"],
            "welding": ["welding"],
            
            # General/Soft Skills
            "time management": ["time management"],
            "organization": ["organization", "organizational skills"],
            "critical thinking": ["critical thinking", "analytical skills"],
            "adaptability": ["adaptability", "flexibility"],
            "creativity": ["creativity", "creative thinking"],
        }
    
    def load_all_datasets(self):
        """Load and combine ALL career datasets without filtering"""
        print("📊 Loading and processing ALL career datasets...")
        
        all_careers = []
        
        # 1. Load the original CSV dataset
        print("📊 Loading AI-based-Career-Recommendation-System.csv...")
        csv_careers = self._load_csv_dataset()
        all_careers.extend(csv_careers)
        print(f"   → Loaded {len(csv_careers)} careers from CSV")
        
        # 2. Load the Excel dataset
        print("📊 Loading Career_Dataset_CS.xlsx...")
        excel_careers = self._load_excel_dataset()
        all_careers.extend(excel_careers)
        print(f"   → Loaded {len(excel_careers)} careers from Excel")
        
        # 3. Load the QA dataset
        print("📊 Loading Career_QA_Dataset.csv...")
        qa_careers = self._load_qa_dataset()
        all_careers.extend(qa_careers)
        print(f"   → Loaded {len(qa_careers)} careers from QA dataset")
        
        # 4. Load the Karierewege dataset (INCLUDE ALL careers)
        print("📊 Loading karierewege_train.csv (ALL careers)...")
        karierewege_careers = self._load_karierewege_dataset_all()
        all_careers.extend(karierewege_careers)
        print(f"   → Loaded {len(karierewege_careers)} careers from Karierewege dataset")
        
        # Combine and deduplicate ALL careers
        self.career_data = self._deduplicate_careers(all_careers)
        
        print(f"✅ Final dataset: {len(self.career_data)} career entries (ALL types)")
        return self.career_data
    
    def _load_csv_dataset(self) -> List[Dict]:
        """Load the original CSV dataset"""
        try:
            df = pd.read_csv("data/AI-based-Career-Recommendation-System.csv")
            careers = []
            
            for _, row in df.iterrows():
                career_name = str(row.get("Recommended_Career", "")).strip()
                if not career_name:
                    continue
                
                skills = self._normalize_skills(self._parse_skills(row.get("Skills", "")))
                interests = self._parse_interests(row.get("Interests", ""))
                
                career = {
                    "career_name": career_name,
                    "skills": skills,
                    "interests": interests,
                    "education": str(row.get("Education", "")).strip(),
                    "age": row.get("Age", None),
                    "score": row.get("Recommendation_Score", None),
                    "source": "AI-based-Career-Recommendation-System",
                    "type": "career_profile"
                }
                
                careers.append(career)
            
            return careers
        except Exception as e:
            print(f"❌ Error loading CSV: {e}")
            return []
    
    def _load_excel_dataset(self) -> List[Dict]:
        """Load the Excel dataset with career skills"""
        try:
            df = pd.read_excel("data/Career_Dataset_CS.xlsx")
            careers = []
            
            for _, row in df.iterrows():
                career_name = str(row.get("Career", "")).strip()
                if not career_name:
                    continue
                
                career_name = self._normalize_career_name(career_name)
                
                skills_text = str(row.get("Skill", ""))
                skills = self._normalize_skills(self._parse_skills(skills_text))
                
                career = {
                    "career_name": career_name,
                    "skills": skills,
                    "interests": [],
                    "education": "",
                    "source": "Career_Dataset_CS",
                    "type": "career_skills",
                    "description": f"Career in {career_name} requiring skills in {', '.join(skills[:3]) if skills else 'various areas'}"
                }
                
                careers.append(career)
            
            return careers
        except Exception as e:
            print(f"❌ Error loading Excel: {e}")
            return []
    
    def _load_qa_dataset(self) -> List[Dict]:
        """Load the QA dataset and convert to career information"""
        try:
            df = pd.read_csv("data/Career_QA_Dataset.csv")
            careers_by_role = {}
            
            for _, row in df.iterrows():
                role = str(row.get("role", "")).strip()
                if not role:
                    continue
                
                role = self._normalize_career_name(role)
                
                if role not in careers_by_role:
                    careers_by_role[role] = {
                        "career_name": role,
                        "skills": set(),
                        "descriptions": [],
                        "qa_count": 0
                    }
                
                question = str(row.get("question", ""))
                answer = str(row.get("answer", ""))
                
                careers_by_role[role]["qa_count"] += 1
                
                # Extract skills from answer
                extracted_skills = self._extract_skills_from_text(answer)
                careers_by_role[role]["skills"].update(extracted_skills)
                
                # Use first answer as description
                if not careers_by_role[role]["descriptions"] and len(answer) > 50:
                    careers_by_role[role]["descriptions"].append(answer[:300] + "...")
            
            # Convert to career entries
            careers = []
            for role, data in careers_by_role.items():
                if data["qa_count"] < 1:  # Include even with single Q&A
                    continue
                
                skills = list(data["skills"])
                normalized_skills = self._normalize_skills(skills)
                
                career = {
                    "career_name": role,
                    "skills": normalized_skills,
                    "description": data["descriptions"][0] if data["descriptions"] else "",
                    "qa_count": data["qa_count"],
                    "source": "Career_QA",
                    "type": "career_qa",
                    "education": self._infer_education_from_career(role),
                    "interests": self._infer_interests_from_career(role)
                }
                
                careers.append(career)
            
            return careers
        except Exception as e:
            print(f"❌ Error loading QA dataset: {e}")
            return []
    
    def _load_karierewege_dataset_all(self) -> List[Dict]:
        """Load ALL careers from Karierewege dataset (no filtering)"""
        try:
            df = pd.read_csv("data/karierewege_train.csv", encoding='utf-8')
            careers = []
            
            # Track unique careers (dataset has multiple experience levels)
            seen_careers = set()
            
            for _, row in df.iterrows():
                career_name = str(row.get("preferredLabel_en", "")).strip()
                if not career_name:
                    continue
                
                # Skip duplicates (dataset has multiple experience levels for same career)
                if career_name in seen_careers:
                    continue
                
                seen_careers.add(career_name)
                
                # Get description
                description = str(row.get("description_en", "")).strip()
                
                # Parse skills from the skills column
                skills_str = str(row.get("skills", "[]"))
                try:
                    # Clean the string and parse as Python list
                    skills_str = skills_str.replace("'", '"')  # Replace single quotes with double quotes
                    skills_list = json.loads(skills_str)
                except:
                    try:
                        skills_list = ast.literal_eval(skills_str)
                    except:
                        # Fallback: extract skills from description
                        skills_list = self._extract_skills_from_text(description)
                
                # Normalize skills
                normalized_skills = self._normalize_skills(skills_list)
                
                # Include ALL careers, regardless of skills
                career = {
                    "career_name": career_name,
                    "skills": normalized_skills,
                    "description": description,
                    "source": "Karierewege",
                    "type": "career_path",
                    "education": self._infer_education_from_career(career_name),
                    "interests": self._infer_interests_from_career(career_name)
                }
                
                careers.append(career)
            
            print(f"   → Loaded {len(careers)} unique careers from Karierewege")
            return careers
            
        except Exception as e:
            print(f"❌ Error loading Karierewege dataset: {e}")
            return []
    
    def _normalize_career_name(self, career_name: str) -> str:
        """Normalize career names"""
        # Capitalize properly
        words = career_name.split()
        normalized_words = []
        for word in words:
            if word.lower() in ['and', 'or', 'the', 'of', 'for', 'in', 'with', 'to']:
                normalized_words.append(word.lower())
            else:
                # Handle acronyms
                if word.isupper() and len(word) <= 4:
                    normalized_words.append(word)
                else:
                    normalized_words.append(word.capitalize())
        
        return ' '.join(normalized_words)
    
    def _normalize_skills(self, skills: List[str]) -> List[str]:
        """Normalize and deduplicate skills"""
        if not skills:
            return []
        
        normalized = []
        seen = set()
        
        for skill in skills:
            skill = str(skill).strip().lower()
            
            # Skip empty or very short skills
            if not skill or len(skill) < 2:
                continue
            
            # Skip skills that are too generic
            generic_skills = ['skill', 'skills', 'ability', 'abilities', 'knowledge', 
                            'experience', 'working', 'work', 'use', 'using']
            if skill in generic_skills:
                continue
            
            # Normalize using skill dictionary
            normalized_skill = skill
            for standard_skill, variants in self.skill_normalization.items():
                if skill in variants:
                    normalized_skill = standard_skill
                    break
            
            # Add if not already seen
            if normalized_skill not in seen and len(normalized_skill) > 1:
                seen.add(normalized_skill)
                normalized.append(normalized_skill)
        
        return sorted(normalized)
    
    def _parse_skills(self, skills_text: str) -> List[str]:
        """Parse skills from text"""
        if pd.isna(skills_text):
            return []
        
        # Handle different separators
        skills = re.split(r'[;,\n]', str(skills_text))
        skills = [skill.strip() for skill in skills if skill.strip()]
        return skills
    
    def _parse_interests(self, interests_text: str) -> List[str]:
        """Parse interests from text"""
        return self._parse_skills(interests_text)
    
    def _extract_skills_from_text(self, text: str) -> List[str]:
        """Extract skills from free text"""
        if not text:
            return []
        
        text_lower = text.lower()
        found_skills = set()
        
        # Check for each normalized skill
        for standard_skill, variants in self.skill_normalization.items():
            for variant in variants:
                # Use word boundaries to avoid partial matches
                pattern = r'\b' + re.escape(variant) + r'\b'
                if re.search(pattern, text_lower):
                    found_skills.add(standard_skill)
                    break
        
        return list(found_skills)
    
    def _infer_education_from_career(self, career_name: str) -> str:
        """Infer education level from career name"""
        career_lower = career_name.lower()
        
        # Professional careers
        if any(word in career_lower for word in ['engineer', 'scientist', 'architect', 'director', 'manager', 'doctor', 'lawyer']):
            return "Bachelor's or higher"
        # Technical careers
        elif any(word in career_lower for word in ['analyst', 'developer', 'designer', 'specialist', 'consultant', 'technician']):
            return "Associate or Bachelor's"
        # Skilled trades
        elif any(word in career_lower for word in ['electrician', 'plumber', 'carpenter', 'mechanic', 'welder']):
            return "Vocational training or certification"
        # General/entry-level
        else:
            return "High School or varies"
    
    def _infer_interests_from_career(self, career_name: str) -> List[str]:
        """Infer interests from career name"""
        career_lower = career_name.lower()
        interests = []
        
        interest_mapping = {
            "technology": ['engineer', 'developer', 'programmer', 'software', 'data', 'ai', 
                          'machine learning', 'system', 'network', 'cloud', 'cybersecurity',
                          'technician', 'analyst'],
            "business": ['manager', 'analyst', 'consultant', 'business', 'finance', 
                        'marketing', 'sales', 'hr', 'product', 'project', 'accountant',
                        'administrator'],
            "creative": ['designer', 'creative', 'artist', 'writer', 'content', 'ux', 'ui',
                        'graphic', 'photographer', 'musician', 'actor'],
            "science": ['scientist', 'research', 'analysis', 'data', 'laboratory', 
                       'statistics', 'biologist', 'chemist', 'physicist'],
            "helping": ['nurse', 'doctor', 'therapist', 'counselor', 'social worker',
                       'teacher', 'educator', 'caregiver', 'support', 'service'],
            "technical": ['technician', 'electrician', 'plumber', 'carpenter', 'mechanic',
                         'welder', 'operator', 'installer'],
            "outdoor": ['gardener', 'farmer', 'forestry', 'agriculture', 'landscaper',
                       'environmental'],
        }
        
        for interest, keywords in interest_mapping.items():
            if any(keyword in career_lower for keyword in keywords):
                interests.append(interest)
        
        return list(set(interests))
    
    def _deduplicate_careers(self, careers: List[Dict]) -> List[Dict]:
        """Deduplicate careers without filtering"""
        career_dict = {}
        
        for career in careers:
            name = career["career_name"].lower()
            
            if name not in career_dict:
                career_dict[name] = career
            else:
                # Merge with existing career
                existing = career_dict[name]
                
                # Merge skills
                existing_skills = set(existing.get("skills", []))
                new_skills = set(career.get("skills", []))
                existing["skills"] = self._normalize_skills(list(existing_skills.union(new_skills)))
                
                # Keep better description if available
                if career.get("description") and len(career["description"]) > len(existing.get("description", "")):
                    existing["description"] = career["description"]
                
                # Merge sources
                if "sources" not in existing:
                    existing["sources"] = [existing.get("source")]
                existing["sources"].append(career.get("source"))
                existing["sources"] = list(set(existing["sources"]))
                
                # Update type
                existing["type"] = "combined"
        
        # Convert to list
        return list(career_dict.values())
    
    def get_all_careers(self) -> List[Dict]:
        """Get all processed career data"""
        return self.career_data
    
    def save_processed_data(self, output_path: str = "processed_data/careers_combined.json"):
        """Save processed data to JSON file"""
        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.career_data, f, ensure_ascii=False, indent=2)
        
        print(f"\n✅ Saved {len(self.career_data)} careers to {output_path}")
        
        # Print summary of career types
        print("\n📊 Career Type Distribution:")
        print("="*40)
        
        # Categorize careers
        categories = {
            "Technology": 0,
            "Business": 0,
            "Healthcare": 0,
            "Creative": 0,
            "Education": 0,
            "Trades/Technical": 0,
            "Other": 0
        }
        
        for career in self.career_data:
            name = career["career_name"].lower()
            
            if any(word in name for word in ['engineer', 'developer', 'programmer', 'software', 'data', 'ai']):
                categories["Technology"] += 1
            elif any(word in name for word in ['manager', 'analyst', 'consultant', 'business', 'finance', 'marketing']):
                categories["Business"] += 1
            elif any(word in name for word in ['nurse', 'doctor', 'therapist', 'medical', 'health']):
                categories["Healthcare"] += 1
            elif any(word in name for word in ['designer', 'artist', 'writer', 'creative', 'musician']):
                categories["Creative"] += 1
            elif any(word in name for word in ['teacher', 'educator', 'professor', 'instructor']):
                categories["Education"] += 1
            elif any(word in name for word in ['electrician', 'plumber', 'carpenter', 'mechanic', 'technician']):
                categories["Trades/Technical"] += 1
            else:
                categories["Other"] += 1
        
        for category, count in categories.items():
            print(f"  {category}: {count} careers")
        
        print(f"\n  Total careers: {len(self.career_data)}")
        print(f"  Total skills in database: {sum(len(c.get('skills', [])) for c in self.career_data)}")

# Singleton instance
_data_processor = None

def get_data_processor():
    global _data_processor
    if _data_processor is None:
        _data_processor = DataProcessor()
        _data_processor.load_all_datasets()
    return _data_processor