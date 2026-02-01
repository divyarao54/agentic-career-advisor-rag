"""
Q&A Engine - Optimized for Performance with Smaller Models
"""
import os
import re
import requests
import json
import time
from dotenv import load_dotenv
from typing import List, Dict
import logging

# Load environment variables
load_dotenv()

from vector_store_manager import get_vector_store

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class QAEngine:
    def __init__(self):
        self.vector_store = get_vector_store()
        
        # Ollama configuration - USE SMALLER MODELS
        self.base_url = "http://localhost:11434"
        
        # Try these smaller models in order of preference
        self.preferred_models = [
            "tinyllama:latest",     # 1.1B - fastest
            "phi:latest",           # 2.7B - good for CPU
            "gemma:2b",             # 2B - good quality
            "llama2:7b",            # 7B - good balance if you have RAM
            "mistral:7b"            # Original, but slower
        ]
        
        # Default to smallest model
        self.model = "mistral:7b"
        
        # Configuration for different models
        self.model_configs = {
            "tinyllama:latest": {"max_tokens": 1000, "timeout": 30},
            "phi:latest": {"max_tokens": 400, "timeout": 40},
            "gemma:2b": {"max_tokens": 400, "timeout": 40},
            "llama2:7b": {"max_tokens": 300, "timeout": 60},
            "mistral:7b": {"max_tokens": 200, "timeout": 60}
        }
        
        # Check if Ollama is running
        self.is_running = self._check_ollama_running()
        
        if self.is_running:
            logger.info(f"✅ Ollama is running at {self.base_url}")
            # Get available models and auto-select best one
            self._auto_select_model()
        else:
            logger.error("❌ Ollama is not running. Please start it with 'ollama serve'")
    
    def _check_ollama_running(self) -> bool:
        """Check if Ollama API is accessible"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def _auto_select_model(self):
        """Automatically select the best available model"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=10)
            if response.status_code == 200:
                data = response.json()
                available_models = [model["name"] for model in data.get("models", [])]
                
                if available_models:
                    logger.info(f"📚 Available models: {', '.join(available_models)}")
                    
                    # Try to use preferred models in order
                    for preferred in self.preferred_models:
                        if preferred in available_models:
                            self.model = preferred
                            logger.info(f"✅ Selected model: {self.model}")
                            return
                    
                    # If no preferred model found, use first available
                    self.model = available_models[0]
                    logger.info(f"⚠️  Using available model: {self.model}")
                else:
                    logger.warning("⚠️  No models found. Please pull a model with: ollama pull tinyllama")
        except Exception as e:
            logger.error(f"Error getting models: {e}")
    
    def _call_ollama_api(self, prompt: str) -> str:
        """
        Generate response using Ollama HTTP API with timeout handling
        """
        if not self.is_running:
            return "ERROR: Ollama is not running. Please start it with 'ollama serve'"
        
        # Get model-specific configuration
        config = self.model_configs.get(self.model, {"max_tokens": 500, "timeout": 30})
        max_tokens = config["max_tokens"]
        timeout = config["timeout"]
        
        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "num_predict": max_tokens,  # Limit tokens
                    "repeat_penalty": 1.1,
                    "top_k": 40
                }
            }
            
            logger.info(f"📤 Calling {self.model} (max {max_tokens} tokens, timeout: {timeout}s)")
            logger.debug(f"Prompt: {prompt[:100]}...")
            
            start_time = time.time()
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=timeout  # Model-specific timeout
            )
            elapsed_time = time.time() - start_time
            
            logger.info(f"📥 Response received in {elapsed_time:.1f}s")
            
            if response.status_code == 200:
                data = response.json()
                answer = data.get("response", "").strip()
                
                # Clean up response
                answer = self._clean_response(answer)
                
                logger.debug(f"Generated {len(answer)} characters")
                return answer
                
            elif response.status_code == 404:
                logger.error(f"Model '{self.model}' not found")
                # Try to fallback to a simpler model
                return self._try_fallback_model(prompt)
            else:
                error_msg = f"API Error {response.status_code}: {response.text[:100]}"
                logger.error(error_msg)
                return f"ERROR: {error_msg}"
                
        except requests.exceptions.Timeout:
            logger.error(f"Request timed out after {timeout} seconds")
            # Reduce tokens and try again
            return self._retry_with_reduced_tokens(prompt, max_tokens // 2)
        except requests.exceptions.ConnectionError:
            logger.error("Cannot connect to Ollama")
            return "ERROR: Cannot connect to Ollama. Make sure it's running."
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            return f"ERROR: {str(e)}"
    
    def _try_fallback_model(self, prompt: str) -> str:
        """Try a fallback model if primary fails"""
        logger.info("🔄 Trying fallback model...")
        
        # Try simpler models
        fallback_models = ["tinyllama:latest", "phi:latest"]
        
        for model in fallback_models:
            if model != self.model:
                try:
                    # Simple test to see if model exists
                    test_response = requests.post(
                        f"{self.base_url}/api/generate",
                        json={"model": model, "prompt": "test", "stream": False},
                        timeout=5
                    )
                    
                    if test_response.status_code != 404:
                        self.model = model
                        logger.info(f"🔄 Switched to model: {model}")
                        return self._call_ollama_api(prompt)  # Retry with new model
                except:
                    continue
        
        return "ERROR: No working models available. Please install a model with 'ollama pull tinyllama'"
    
    def _retry_with_reduced_tokens(self, prompt: str, max_tokens: int) -> str:
        """Retry with reduced token count"""
        logger.info(f"🔄 Retrying with {max_tokens} tokens")
        
        try:
            payload = {
                "model": self.model,
                "prompt": prompt[:500],  # Also truncate prompt
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "num_predict": max_tokens
                }
            }
            
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                data = response.json()
                return data.get("response", "").strip()
            else:
                return f"ERROR: Retry failed with status {response.status_code}"
        except:
            return "ERROR: Request keeps timing out. Please try a smaller model or simpler question."
    
    def _clean_response(self, text: str) -> str:
        """Clean up the LLM response"""
        if not text:
            return text
        
        # Remove common unwanted prefixes
        unwanted_prefixes = [
            "Answer:", "Response:", "Here's", "Based on", 
            "[/INST]", "[/INST] ", "model:", "assistant:",
            "Certainly!", "Of course!", "I'd be happy to"
        ]
        
        for prefix in unwanted_prefixes:
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
        
        # Ensure it ends with proper punctuation
        if text and text[-1] not in ['.', '!', '?']:
            text = text + '.'
        
        return text.strip()
    
    def answer_question(self, question: str, career_context: str = "") -> Dict:
        """Main function to answer questions - NO FILTER FOR DEBUGGING"""
        logger.info(f"🎯 Question: {question}")
        logger.info(f"   Career Context: {career_context}")
        
        # REMOVED: Career keyword filter for debugging
        # ALWAYS process the question
        
        logger.info(f"🤖 Processing question...")
        
        # 1. Get relevant context from vector store
        search_results = self.vector_store.search(question, k=3)  # Increased to 3
        logger.info(f"✅ Found {len(search_results)} relevant documents")
        
        # 2. Build the prompt
        if search_results:
            context = self._build_context_from_results(search_results)
            prompt = self._build_optimized_prompt(context, question, career_context)
        else:
            logger.warning("⚠️  No relevant documents found")
            prompt = self._build_simple_prompt(question, career_context)
        
        # Limit prompt length for smaller models
        prompt = prompt[:1000]  # Increased to 1000 characters
        logger.info(f"📝 Prompt length: {len(prompt)} chars")
        
        # 3. Call Ollama
        logger.info(f"🤖 Generating response with {self.model}...")
        start_time = time.time()
        llm_answer = self._call_ollama_api(prompt)
        elapsed = time.time() - start_time
        
        logger.info(f"⏱️  Response time: {elapsed:.1f}s")
        logger.info(f"📄 Response length: {len(llm_answer)} chars")
        
        # 4. Handle response
        if llm_answer.startswith("ERROR"):
            logger.error(f"❌ Failed to get response: {llm_answer[:100]}")
            return self._get_fallback_answer(question, search_results)
        
        logger.info(f"✅ Response generated successfully")
        
        # 5. Return formatted response
        return {
            "answer": llm_answer,
            "sources": self._format_sources(search_results),
            "has_llm_answer": True,
            "metadata": {
                "model": self.model,
                "response_time": f"{elapsed:.1f}s",
                "context_used": len(search_results) > 0
            }
        }
    
    def _build_context_from_results(self, search_results):
        """Build concise context for small models"""
        context_parts = []
        
        for i, result in enumerate(search_results[:2]):  # Max 2
            meta = result["metadata"]
            
            if meta.get("type") == "career_qa":
                q = meta.get("question", "")[:50]
                a = meta.get("answer", "")[:100]
                if q and a:
                    context_parts.append(f"Q: {q}...\nA: {a}...")
            elif meta.get("type") == "career_profile":
                career = meta.get("recommended_career", "")
                skills = ', '.join(meta.get("skills", [])[:3])
                if career:
                    context_parts.append(f"Career: {career}\nSkills: {skills}")
        
        return "\n\n".join(context_parts)
    
    def _build_optimized_prompt(self, context, question, career_context):
        """Build optimized prompt for small models"""
        prompt = f"""You are a career advisor.

Information:
{context}

Question: {question}"""

        if career_context:
            prompt += f"\nContext: {career_context}"

        prompt += "\n\nGive a short, helpful answer about careers. Be specific and practical."

        return prompt
    
    def _build_simple_prompt(self, question, career_context):
        """Simple prompt for small models"""
        prompt = f"Career question: {question}"
        if career_context:
            prompt += f"\nContext: {career_context}"
        prompt += "\nGive career advice:"
        return prompt
    
    def _format_sources(self, search_results):
        """Format sources for display"""
        sources = []
        for result in search_results[:2]:
            sources.append({
                "content": result["document"][:80] + "...",
                "type": result["metadata"].get("type", "info")
            })
        return sources
    
    def _get_fallback_answer(self, question, search_results):
        """Get fallback answer when Ollama fails"""
        if search_results:
            best = search_results[0]
            answer = best["document"][:300] + "..."
            return {
                "answer": f"Based on our database:\n\n{answer}",
                "sources": self._format_sources(search_results[:1]),
                "has_llm_answer": False,
                "metadata": {"fallback": "database"}
            }
        
        # Career-specific fallback
        return {
            "answer": f"For your question about careers: '{question}', I recommend:\n\n1. Research job descriptions for specific roles\n2. Identify required skills on LinkedIn\n3. Take relevant online courses\n4. Network with professionals in the field\n\nFor more detailed career advice, please ask specific questions about job roles, skills, or career paths.",
            "sources": [],
            "has_llm_answer": False,
            "metadata": {"fallback": "template"}
        }
    
    def get_interview_questions(self, career: str, difficulty: str = "intermediate", num_questions: int = 5) -> List[Dict]:
        """
        Generate interview questions for a specific career using Ollama
        """
        if not self.is_running:
            print(f"❌ Ollama is not running, cannot generate interview questions")
            return []
        
        print(f"🎯 Generating {difficulty} interview questions for {career}")
        
        # Build the prompt with context
        prompt = f"""You are a career advisor and interview coach. Generate {num_questions} interview questions for the position of {career}.

    Career: {career}
    Difficulty Level: {difficulty}
    Number of Questions: {num_questions}

    Instructions:
    1. Generate a mix of behavioral, technical, and situational questions
    2. Tailor questions to the {difficulty} difficulty level
    3. Include questions about skills, experience, and problem-solving
    4. Make the questions specific to the {career} role
    5. For each question, provide a brief explanation of what the interviewer is looking for
    6. Include question-specific tips

    Format your response as a JSON array with each question having:
    - "question": The interview question text
    - "type": The question type (behavioral, technical, situational, etc.)
    - "focus": What aspect of the candidate this question assesses
    - "difficulty": {difficulty}
    - "tips": Brief tips for answering

    Generate {num_questions} questions:"""
        
        try:
            # Call Ollama API
            response = self._call_ollama_api(prompt)
            
            if response.startswith("ERROR"):
                print(f"❌ Failed to generate questions: {response}")
                return self._get_fallback_interview_questions(career, difficulty, num_questions)
            
            # Try to parse JSON response
            try:
                # Look for JSON in the response (LLMs sometimes add text before/after JSON)
                json_match = re.search(r'\[.*\]', response, re.DOTALL)
                if json_match:
                    json_str = json_match.group(0)
                    questions = json.loads(json_str)
                    
                    # Validate and clean the questions
                    cleaned_questions = []
                    for q in questions:
                        if isinstance(q, dict) and "question" in q:
                            cleaned_q = {
                                "question": q.get("question", "").strip(),
                                "type": q.get("type", "general").lower(),
                                "focus": q.get("focus", "skills and experience"),
                                "difficulty": q.get("difficulty", difficulty),
                                "tips": q.get("tips", "Prepare a specific example from your experience."),
                            }
                            cleaned_questions.append(cleaned_q)
                    
                    if cleaned_questions:
                        print(f"✅ Generated {len(cleaned_questions)} interview questions")
                        return cleaned_questions[:num_questions]
            
            except json.JSONDecodeError:
                print(f"⚠️  Could not parse JSON from response, extracting questions manually")
            
            # Fallback: Extract questions from plain text response
            questions = self._extract_questions_from_text(response, career, difficulty)
            
            if questions:
                print(f"✅ Extracted {len(questions)} interview questions from text")
                return questions[:num_questions]
            else:
                return self._get_fallback_interview_questions(career, difficulty, num_questions)
                
        except Exception as e:
            print(f"❌ Error generating interview questions: {e}")
            return self._get_fallback_interview_questions(career, difficulty, num_questions)

    def _extract_questions_from_text(self, text: str, career: str, difficulty: str) -> List[Dict]:
        """Extract interview questions from plain text response"""
        questions = []
        
        # Split by common question indicators
        lines = text.split('\n')
        current_question = None
        
        for line in lines:
            line = line.strip()
            
            # Look for question patterns
            if re.match(r'^\d+[\.\)]', line) or re.match(r'^[•\-*]', line) or '?' in line:
                # Clean the question text
                question_text = re.sub(r'^\d+[\.\)]\s*', '', line)
                question_text = re.sub(r'^[•\-*]\s*', '', question_text)
                
                if question_text and len(question_text) > 10 and '?' in question_text:
                    # Determine question type based on content
                    question_lower = question_text.lower()
                    if any(word in question_lower for word in ['tell me about', 'describe a time', 'behavior', 'experience']):
                        q_type = "behavioral"
                    elif any(word in question_lower for word in ['how would you', 'what would you', 'technical', 'skill', 'code', 'program']):
                        q_type = "technical"
                    elif any(word in question_lower for word in ['situation', 'scenario', 'if you', 'when you']):
                        q_type = "situational"
                    else:
                        q_type = "general"
                    
                    questions.append({
                        "question": question_text,
                        "type": q_type,
                        "focus": self._determine_question_focus(question_text),
                        "difficulty": difficulty,
                        "tips": self._get_question_tips(q_type, career),
                        "answer": ""  # Will be filled by the user
                    })
        
        return questions

    def _determine_question_focus(self, question_text: str) -> str:
        """Determine what a question is focusing on"""
        question_lower = question_text.lower()
        
        if any(word in question_lower for word in ['skill', 'technical', 'code', 'program', 'tool']):
            return "technical skills"
        elif any(word in question_lower for word in ['experience', 'background', 'previous', 'past']):
            return "experience"
        elif any(word in question_lower for word in ['problem', 'solve', 'challenge', 'difficult']):
            return "problem-solving"
        elif any(word in question_lower for word in ['team', 'collaborat', 'work with', 'group']):
            return "teamwork"
        elif any(word in question_lower for word in ['goal', 'achieve', 'success', 'accomplish']):
            return "achievements"
        elif any(word in question_lower for word in ['learn', 'develop', 'grow', 'improve']):
            return "growth mindset"
        else:
            return "general assessment"

    def _get_question_tips(self, question_type: str, career: str) -> str:
        """Get tips for answering based on question type"""
        tips = {
            "behavioral": "Use the STAR method (Situation, Task, Action, Result) to structure your answer.",
            "technical": "Be specific about technologies and methodologies. Mention relevant tools or frameworks used in this role.",
            "situational": "Explain your thought process and how you would approach the situation systematically.",
            "general": "Be concise and focus on how your skills align with the requirements of a " + career + "."
        }
        return tips.get(question_type, "Prepare a specific, relevant example from your experience.")

    def _get_fallback_interview_questions(self, career: str, difficulty: str, num_questions: int) -> List[Dict]:
        """Provide fallback interview questions if Ollama fails"""
        print(f"⚠️  Using fallback interview questions for {career}")
        
        # Generic interview questions by category
        generic_questions = [
            {
                "question": f"Tell me about your experience with the skills required for a {career} role.",
                "type": "behavioral",
                "focus": "experience and skills",
                "difficulty": difficulty,
                "tips": "Highlight specific projects or achievements that demonstrate your relevant skills."
            },
            {
                "question": f"What attracted you to the field of {career.split()[0]}?",
                "type": "behavioral",
                "focus": "motivation and interest",
                "difficulty": "beginner",
                "tips": "Share your genuine interest and what excites you about this career path."
            },
            {
                "question": f"Describe a challenging project you worked on and how you overcame obstacles.",
                "type": "behavioral",
                "focus": "problem-solving",
                "difficulty": difficulty,
                "tips": "Use the STAR method and focus on your problem-solving approach."
            },
            {
                "question": f"How do you stay updated with the latest developments in the {career} field?",
                "type": "behavioral",
                "focus": "continuous learning",
                "difficulty": "intermediate",
                "tips": "Mention specific resources, courses, or communities you engage with."
            },
            {
                "question": f"What would you do in your first 90 days as a {career}?",
                "type": "situational",
                "focus": "initiative and planning",
                "difficulty": "advanced",
                "tips": "Show your understanding of the role and how you would add value quickly."
            }
        ]
        
        # Add technical questions for technical roles
        technical_keywords = ['engineer', 'developer', 'scientist', 'analyst', 'architect', 'technician']
        if any(keyword in career.lower() for keyword in technical_keywords):
            generic_questions.append({
                "question": f"Walk me through your approach to a technical problem you recently solved.",
                "type": "technical",
                "focus": "technical problem-solving",
                "difficulty": difficulty,
                "tips": "Explain your thought process, tools used, and how you validated the solution."
            })
        
        return generic_questions[:num_questions]

    def prepare_interview(self, career: str) -> Dict:
        """
        Prepare comprehensive interview guide for a career
        """
        print(f"📘 Preparing interview guide for {career}")
        
        # Get interview questions
        questions = self.get_interview_questions(career, "mixed", 8)
        
        # Create interview guide
        guide = f"""
    # Interview Preparation Guide: {career}

    ## 📋 Overview
    This guide provides comprehensive preparation materials for interviews for the position of **{career}**.

    ## 🎯 Common Interview Questions

    """
        
        # Add questions by type
        question_types = {}
        for q in questions:
            q_type = q.get("type", "general")
            if q_type not in question_types:
                question_types[q_type] = []
            question_types[q_type].append(q)
        
        for q_type, type_questions in question_types.items():
            guide += f"\n### {q_type.title()} Questions\n"
            for i, q in enumerate(type_questions, 1):
                guide += f"\n**Q{i}. {q['question']}**\n"
                guide += f"- **Focus:** {q['focus']}\n"
                guide += f"- **Difficulty:** {q['difficulty']}\n"
                guide += f"- **Tips:** {q['tips']}\n"
        
        # Add preparation tips
        guide += f"""
    ## 💡 Preparation Tips

    ### 1. Research the Role
    - Understand the specific responsibilities of a {career}
    - Research common tools and technologies used in this role
    - Learn about the industry trends affecting this position

    ### 2. Practice Your Answers
    - Use the STAR method for behavioral questions
    - Prepare specific examples from your experience
    - Practice explaining technical concepts clearly

    ### 3. Know Your Resume
    - Be ready to discuss every item on your resume
    - Quantify your achievements with numbers where possible
    - Connect your experience to the requirements of a {career}

    ### 4. Prepare Questions for the Interviewer
    - Ask about team structure and collaboration
    - Inquire about career growth opportunities
    - Ask about current projects and challenges

    ### 5. Technical Preparation
    - Review fundamental concepts relevant to {career}
    - Practice solving problems under time constraints
    - Be ready to explain your thought process

    ## 🕐 Day Before the Interview
    - Review your notes and practice questions
    - Prepare your interview attire
    - Get a good night's sleep

    ## ✅ Day of the Interview
    - Arrive 10-15 minutes early (for virtual interviews, test your technology)
    - Bring copies of your resume
    - Stay calm and confident

    Good luck with your {career} interview!
    """
        
        return {
            "career": career,
            "guide": guide,
            "question_count": len(questions),
            "questions": questions
        }

# Singleton instance
_qa_engine = None

def get_qa_engine():
    global _qa_engine
    if _qa_engine is None:
        _qa_engine = QAEngine()
    return _qa_engine