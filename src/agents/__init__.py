# src/agents/__init__.py
"""
Agentic AI components for career recommendation system

This module provides the agent framework for intelligent career planning,
including memory, tools, planning, and the main career agent.
"""

from .career_agent import CareerPlanningAgent
from .memory import AgentMemory
from .tools import AgentTools
from .planner import PlanningEngine

# Define public API
__all__ = [
    'CareerPlanningAgent',
    'AgentMemory', 
    'AgentTools',
    'PlanningEngine'
]

# Version information
__version__ = '1.0.0'
__author__ = 'Career Recommendation System Team'
__description__ = 'Agentic AI components for intelligent career planning'

# Export main classes directly for easy imports
CareerAgent = CareerPlanningAgent  # Alias for convenience

# Optional: Export helper functions if they exist in any module
try:
    from .career_agent import create_agent, get_agent_summary
    __all__.extend(['create_agent', 'get_agent_summary'])
except ImportError:
    pass

# Configuration constants
DEFAULT_AGENT_CONFIG = {
    'memory_size': 100,
    'learning_rate': 0.1,
    'max_tools_per_query': 3,
    'response_timeout': 30,
    'enable_learning': True
}

# Agent types for categorization
AGENT_TYPES = {
    'career_advisor': 'Provides career recommendations and planning',
    'interview_coach': 'Helps with interview preparation',
    'skill_analyzer': 'Analyzes skill gaps and learning paths',
    'job_matcher': 'Matches users with job opportunities'
}

def get_agent_type_description(agent_type: str) -> str:
    """
    Get description for a specific agent type
    
    Args:
        agent_type: Type of agent
        
    Returns:
        Description string or default message
    """
    return AGENT_TYPES.get(agent_type, "Unknown agent type")

def create_default_agent(qa_engine, user_id: str = "default") -> CareerPlanningAgent:
    """
    Create a default configured CareerPlanningAgent
    
    Args:
        qa_engine: Q&A engine instance
        user_id: User identifier for memory
        
    Returns:
        Configured CareerPlanningAgent instance
    """
    return CareerPlanningAgent(qa_engine=qa_engine, user_id=user_id)

def list_available_tools() -> dict:
    """
    List all available tools in the agent system
    
    Returns:
        Dictionary of tool names and descriptions
    """
    from .tools import AgentTools
    tools_instance = AgentTools()
    return {name: info["description"] for name, info in tools_instance.tool_registry.items()}

# Module initialization
print(f"✅ Agent system initialized (v{__version__})")
print(f"📊 Available agents: {', '.join(AGENT_TYPES.keys())}")