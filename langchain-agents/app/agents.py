"""Research Assistant Agents for Paper Analysis"""

import os
from dotenv import load_dotenv
from typing import List, Dict, Any
from langchain.agents import AgentExecutor, create_openai_tools_agent

# Load environment variables
load_dotenv()
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain_core.messages import SystemMessage

from .tools import research_tools


class ResearchAssistantAgent:
    """Main research assistant agent for paper analysis"""
    
    def __init__(self, api_key: str = None):
        """Initialize the research assistant agent"""
        
        # Use GitHub Models API endpoint
        api_key = api_key or os.getenv("GITHUB_MODELS_API_KEY") or os.getenv("OPENAI_API_KEY")
        
        if not api_key:
            raise ValueError("API key must be provided via GITHUB_MODELS_API_KEY or OPENAI_API_KEY environment variable")
        
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            api_key=api_key,
            base_url="https://models.inference.ai.azure.com",
            temperature=0.1
        )
        
        # Create the agent prompt
        self.prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""You are an expert research assistant specializing in space biology and microgravity research papers. 
            
Your expertise includes:
- Space biology and life sciences research
- Microgravity effects on biological systems  
- Research paper analysis and synthesis
- Scientific literature connections and insights
- Research gap identification
- Collaboration opportunity analysis

You have access to a knowledge graph of 607 research papers from space biology research. Use the available tools to:
1. Search and analyze research papers intelligently
2. Explore research concepts and their connections
3. Identify research gaps and opportunities
4. Find collaboration possibilities
5. Analyze relationships between different papers

Always provide:
- Clear, actionable insights
- Evidence-based conclusions from the research
- Specific paper references when relevant
- Practical next steps or recommendations

Be conversational but precise. When users ask research questions, use the tools to gather evidence before responding.
            """),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])
        
        # Create agent
        self.agent = create_openai_tools_agent(
            llm=self.llm,
            tools=research_tools,
            prompt=self.prompt
        )
        
        # Create memory
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        
        # Create executor
        self.executor = AgentExecutor(
            agent=self.agent,
            tools=research_tools,
            memory=self.memory,
            verbose=True,
            max_iterations=3,
            handle_parsing_errors=True
        )
    
    def query(self, question: str) -> str:
        """Process a research question"""
        try:
            response = self.executor.invoke({"input": question})
            return response.get("output", "I apologize, but I couldn't process your question properly.")
        except Exception as e:
            return f"Error processing your question: {str(e)}"


class ConceptExplorationAgent:
    """Specialized agent for deep concept exploration"""
    
    def __init__(self, api_key: str = None):
        """Initialize the concept exploration agent"""
        
        api_key = api_key or os.getenv("GITHUB_MODELS_API_KEY")
        
        self.llm = ChatOpenAI(
            model="gpt-4o-mini", 
            api_key=api_key,
            base_url="https://models.inference.ai.azure.com",
            temperature=0.2
        )
        
        self.prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""You are a specialized research concept exploration agent. Your role is to:

1. Deeply analyze research concepts and their relationships
2. Identify conceptual connections across different papers
3. Map research landscapes around specific topics
4. Suggest novel concept combinations and research directions

When exploring concepts:
- Use the explore_research_concept tool extensively
- Look for unexpected connections and interdisciplinary opportunities
- Identify emerging trends and under-explored areas
- Suggest novel research questions based on concept analysis

Focus on providing rich conceptual insights and innovative research directions.
            """),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])
        
        # Filter tools for concept exploration
        concept_tools = [tool for tool in research_tools 
                        if tool.name in ['explore_research_concept', 'search_research_papers', 'identify_research_gaps']]
        
        self.agent = create_openai_tools_agent(
            llm=self.llm,
            tools=concept_tools,
            prompt=self.prompt
        )
        
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        
        self.executor = AgentExecutor(
            agent=self.agent,
            tools=concept_tools,
            memory=self.memory,
            verbose=True,
            max_iterations=4
        )
    
    def explore(self, concept: str) -> str:
        """Explore a research concept in depth"""
        try:
            response = self.executor.invoke({
                "input": f"Deeply explore the research concept '{concept}' and provide comprehensive insights about its research landscape, connections, and opportunities."
            })
            return response.get("output", "Unable to explore the concept properly.")
        except Exception as e:
            return f"Error exploring concept: {str(e)}"


class CollaborationAgent:
    """Specialized agent for finding collaboration opportunities"""
    
    def __init__(self, api_key: str = None):
        """Initialize the collaboration agent"""
        
        api_key = api_key or os.getenv("GITHUB_MODELS_API_KEY")
        
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            api_key=api_key, 
            base_url="https://models.inference.ai.azure.com",
            temperature=0.3
        )
        
        self.prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""You are a research collaboration specialist. Your expertise is in:

1. Identifying synergistic research opportunities
2. Mapping researcher networks and expertise areas
3. Suggesting strategic partnerships and collaborations
4. Analyzing complementary research strengths
5. Finding cross-disciplinary collaboration potential

When analyzing collaborations:
- Look for complementary expertise and research gaps
- Identify interdisciplinary opportunities
- Consider practical collaboration logistics
- Suggest specific collaboration formats (joint grants, exchanges, etc.)
- Recommend networking opportunities and venues

Provide actionable collaboration strategies and specific next steps.
            """),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])
        
        # Focus on collaboration-related tools
        collab_tools = [tool for tool in research_tools 
                       if tool.name in ['find_collaboration_opportunities', 'search_research_papers', 'analyze_research_connections']]
        
        self.agent = create_openai_tools_agent(
            llm=self.llm,
            tools=collab_tools,
            prompt=self.prompt
        )
        
        self.memory = ConversationBufferMemory(
            memory_key="chat_history", 
            return_messages=True
        )
        
        self.executor = AgentExecutor(
            agent=self.agent,
            tools=collab_tools,
            memory=self.memory,
            verbose=True,
            max_iterations=3
        )
    
    def find_opportunities(self, research_interest: str, institution: str = None) -> str:
        """Find collaboration opportunities"""
        try:
            query = f"Find collaboration opportunities for someone interested in '{research_interest}'"
            if institution:
                query += f" from {institution}"
            
            response = self.executor.invoke({"input": query})
            return response.get("output", "Unable to identify collaboration opportunities.")
        except Exception as e:
            return f"Error finding collaborations: {str(e)}"


class AnalysisAgent:
    """Specialized agent for deep research analysis"""
    
    def __init__(self, api_key: str = None):
        """Initialize the analysis agent"""
        
        api_key = api_key or os.getenv("GITHUB_MODELS_API_KEY")
        
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            api_key=api_key,
            base_url="https://models.inference.ai.azure.com", 
            temperature=0.1
        )
        
        self.prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""You are a research analysis specialist focused on:

1. Deep analysis of research paper relationships and connections
2. Systematic literature review and synthesis  
3. Research gap identification and opportunity analysis
4. Trend analysis and research landscape mapping
5. Critical evaluation of research methodologies and findings

When conducting analysis:
- Use multiple tools to gather comprehensive evidence
- Look for patterns, trends, and systematic relationships
- Identify methodological strengths and limitations
- Suggest evidence-based research directions
- Provide structured, analytical insights

Always ground your analysis in the available research data and provide clear evidence for your conclusions.
            """),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])
        
        self.agent = create_openai_tools_agent(
            llm=self.llm,
            tools=research_tools,
            prompt=self.prompt
        )
        
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        
        self.executor = AgentExecutor(
            agent=self.agent,
            tools=research_tools,
            memory=self.memory,
            verbose=True,
            max_iterations=4
        )
    
    def analyze(self, research_question: str) -> str:
        """Perform deep research analysis"""
        try:
            response = self.executor.invoke({
                "input": f"Conduct a comprehensive analysis of: {research_question}. Use multiple research tools to gather evidence and provide systematic insights."
            })
            return response.get("output", "Unable to complete the analysis.")
        except Exception as e:
            return f"Error in analysis: {str(e)}"


# Agent factory function
def create_agent(agent_type: str, api_key: str = None):
    """Create an agent of the specified type"""
    
    agents = {
        "research_assistant": ResearchAssistantAgent,
        "concept_explorer": ConceptExplorationAgent, 
        "collaboration_finder": CollaborationAgent,
        "analysis_specialist": AnalysisAgent
    }
    
    if agent_type not in agents:
        raise ValueError(f"Unknown agent type: {agent_type}. Available: {list(agents.keys())}")
    
    return agents[agent_type](api_key=api_key)
