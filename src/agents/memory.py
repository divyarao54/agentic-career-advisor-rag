# src/agents/memory.py
"""
Agent Memory System - Maintains short/long-term memory and learns from interactions
"""
import json
import pickle
import os
from typing import Dict, List, Any
from datetime import datetime

class AgentMemory:
    def __init__(self, user_id: str = "default"):
        self.user_id = user_id
        self.short_term_memory = []  # Current session context
        self.long_term_memory = {}   # Persistent user knowledge
        self.preferences = {}        # Learned preferences
        self.interaction_history = []
        
        # Load existing memory if available
        self.load_memory()
    
    def add_interaction(self, user_input: str, agent_response: str, 
                       context: Dict = None, feedback: Dict = None):
        """Store an interaction with metadata"""
        interaction = {
            "timestamp": datetime.now().isoformat(),
            "user_input": user_input,
            "agent_response": agent_response,
            "context": context or {},
            "feedback": feedback or {},
            "metadata": {
                "input_length": len(user_input),
                "response_length": len(agent_response),
                "topics": self._extract_topics(user_input + " " + agent_response)
            }
        }
        
        self.short_term_memory.append(interaction)
        self.interaction_history.append(interaction)
        
        # Keep short-term memory manageable
        if len(self.short_term_memory) > 20:
            self.short_term_memory = self.short_term_memory[-20:]
        
        # Learn from interaction
        self._learn_from_interaction(interaction, feedback)
        
        # Auto-save
        self.save_memory()
    
    def _extract_topics(self, text: str) -> List[str]:
        """Extract main topics from text"""
        topics = set()
        
        # Simple keyword extraction (could be enhanced with NLP)
        career_keywords = ['career', 'job', 'interview', 'skills', 'education', 
                          'salary', 'promotion', 'resume', 'application']
        
        for keyword in career_keywords:
            if keyword in text.lower():
                topics.add(keyword)
        
        return list(topics)
    
    def _learn_from_interaction(self, interaction: Dict, feedback: Dict):
        """Learn and update preferences from interactions"""
        
        # Extract user interests from queries
        user_input = interaction["user_input"].lower()
        
        # Update career preferences
        career_terms = ['data scientist', 'software engineer', 'project manager',
                       'analyst', 'developer', 'designer', 'manager']
        
        for career in career_terms:
            if career in user_input:
                if 'career_interests' not in self.preferences:
                    self.preferences['career_interests'] = {}
                self.preferences['career_interests'][career] = \
                    self.preferences['career_interests'].get(career, 0) + 1
        
        # Update skill interests
        skill_terms = ['python', 'java', 'javascript', 'sql', 'machine learning',
                      'data analysis', 'cloud', 'aws', 'react', 'angular']
        
        for skill in skill_terms:
            if skill in user_input:
                if 'skill_interests' not in self.preferences:
                    self.preferences['skill_interests'] = {}
                self.preferences['skill_interests'][skill] = \
                    self.preferences['skill_interests'].get(skill, 0) + 1
        
        # Learn from feedback
        if feedback:
            if 'rating' in feedback:
                rating = feedback['rating']
                if 'feedback_history' not in self.preferences:
                    self.preferences['feedback_history'] = []
                self.preferences['feedback_history'].append({
                    'rating': rating,
                    'timestamp': interaction['timestamp'],
                    'context': interaction['context']
                })
    
    def get_context_summary(self, max_interactions: int = 5) -> str:
        """Get summary of recent interactions for context"""
        if not self.short_term_memory:
            return "No recent interactions."
        
        recent = self.short_term_memory[-max_interactions:]
        summary = "Recent conversation:\n"
        
        for i, interaction in enumerate(recent, 1):
            summary += f"{i}. User: {interaction['user_input'][:100]}...\n"
            summary += f"   Agent: {interaction['agent_response'][:100]}...\n"
        
        return summary
    
    def get_user_profile_summary(self) -> Dict:
        """Get learned user profile summary"""
        profile = {
            "preferred_careers": self._get_top_items(self.preferences.get('career_interests', {}), 5),
            "preferred_skills": self._get_top_items(self.preferences.get('skill_interests', {}), 10),
            "interaction_count": len(self.interaction_history),
            "recent_topics": self._get_recent_topics(),
        }
        
        # Add feedback summary if available
        if 'feedback_history' in self.preferences:
            ratings = [f['rating'] for f in self.preferences['feedback_history'] if isinstance(f.get('rating'), (int, float))]
            if ratings:
                profile['average_rating'] = sum(ratings) / len(ratings)
        
        return profile
    
    def _get_top_items(self, items: Dict, n: int) -> List[str]:
        """Get top N items by frequency"""
        sorted_items = sorted(items.items(), key=lambda x: x[1], reverse=True)
        return [item[0] for item in sorted_items[:n]]
    
    def _get_recent_topics(self, n: int = 10) -> List[str]:
        """Get most frequent recent topics"""
        all_topics = []
        for interaction in self.interaction_history[-20:]:
            all_topics.extend(interaction.get('metadata', {}).get('topics', []))
        
        from collections import Counter
        return [topic for topic, _ in Counter(all_topics).most_common(n)]
    
    def save_memory(self):
        """Save memory to disk"""
        memory_dir = "agent_memory"
        os.makedirs(memory_dir, exist_ok=True)
        
        memory_data = {
            "long_term_memory": self.long_term_memory,
            "preferences": self.preferences,
            "interaction_history": self.interaction_history[-100:],  # Keep last 100
            "user_id": self.user_id,
            "last_updated": datetime.now().isoformat()
        }
        
        filepath = os.path.join(memory_dir, f"{self.user_id}_memory.json")
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(memory_data, f, ensure_ascii=False, indent=2)
    
    def load_memory(self):
        """Load memory from disk"""
        filepath = f"agent_memory/{self.user_id}_memory.json"
        
        if os.path.exists(filepath):
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    memory_data = json.load(f)
                
                self.long_term_memory = memory_data.get("long_term_memory", {})
                self.preferences = memory_data.get("preferences", {})
                self.interaction_history = memory_data.get("interaction_history", [])
                
                # Initialize short-term from recent history
                self.short_term_memory = self.interaction_history[-10:]
                
                print(f"✅ Loaded memory for user {self.user_id}")
            except Exception as e:
                print(f"❌ Error loading memory: {e}")