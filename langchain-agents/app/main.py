"""FastAPI server for LangChain research agents"""

import os
import json
from dotenv import load_dotenv
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, HTTPException

# Load environment variables
load_dotenv()
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Import our agents
try:
    from .agents import create_agent
    from .tools import research_tools
except ImportError:
    # Fallback for when dependencies aren't installed yet
    print("LangChain dependencies not installed. Run 'uv sync' to install.")
    create_agent = None
    research_tools = []


app = FastAPI(title="Research Assistant Agents", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request models
class QueryRequest(BaseModel):
    query: str
    agent_type: str = "research_assistant"
    context: Optional[Dict[str, Any]] = None


class ConceptExploreRequest(BaseModel):
    concept: str
    depth: int = 2


class CollaborationRequest(BaseModel):
    research_interest: str
    institution: Optional[str] = None


class AnalysisRequest(BaseModel):
    research_question: str
    focus_areas: Optional[List[str]] = None


# Global agent instances (initialized on first use)
_agents: Dict[str, Any] = {}


def get_agent(agent_type: str):
    """Get or create an agent instance"""
    if create_agent is None:
        raise HTTPException(status_code=503, detail="LangChain dependencies not installed")
    
    if agent_type not in _agents:
        try:
            _agents[agent_type] = create_agent(agent_type)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to create agent: {str(e)}")
    
    return _agents[agent_type]


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "ok",
        "service": "Research Assistant Agents",
        "langchain_available": create_agent is not None,
        "available_agents": ["research_assistant", "concept_explorer", "collaboration_finder", "analysis_specialist"],
        "tools_count": len(research_tools)
    }


@app.post("/agent/query")
async def agent_query(request: QueryRequest):
    """Query any research agent"""
    try:
        agent = get_agent(request.agent_type)
        
        if hasattr(agent, 'query'):
            response = agent.query(request.query)
        elif hasattr(agent, 'executor'):
            result = agent.executor.invoke({"input": request.query})
            response = result.get("output", "No response generated")
        else:
            raise HTTPException(status_code=400, detail=f"Agent {request.agent_type} doesn't support queries")
        
        return {
            "agent_type": request.agent_type,
            "query": request.query,
            "response": response,
            "status": "success"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent query failed: {str(e)}")


@app.post("/agent/research")
async def research_assistant_query(request: QueryRequest):
    """Query the main research assistant agent"""
    try:
        agent = get_agent("research_assistant")
        response = agent.query(request.query)
        
        return {
            "query": request.query,
            "response": response,
            "agent": "research_assistant",
            "status": "success"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Research query failed: {str(e)}")


@app.post("/agent/explore-concept")
async def explore_concept(request: ConceptExploreRequest):
    """Explore a research concept using the concept exploration agent"""
    try:
        agent = get_agent("concept_explorer")
        response = agent.explore(request.concept)
        
        return {
            "concept": request.concept,
            "depth": request.depth,
            "exploration": response,
            "agent": "concept_explorer",
            "status": "success"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Concept exploration failed: {str(e)}")


@app.post("/agent/find-collaborations")
async def find_collaborations(request: CollaborationRequest):
    """Find collaboration opportunities using the collaboration agent"""
    try:
        agent = get_agent("collaboration_finder")
        response = agent.find_opportunities(request.research_interest, request.institution)
        
        return {
            "research_interest": request.research_interest,
            "institution": request.institution,
            "opportunities": response,
            "agent": "collaboration_finder", 
            "status": "success"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Collaboration search failed: {str(e)}")


@app.post("/agent/analyze")
async def deep_analysis(request: AnalysisRequest):
    """Perform deep research analysis using the analysis agent"""
    try:
        agent = get_agent("analysis_specialist")
        response = agent.analyze(request.research_question)
        
        return {
            "research_question": request.research_question,
            "focus_areas": request.focus_areas,
            "analysis": response,
            "agent": "analysis_specialist",
            "status": "success"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.get("/tools")
async def list_tools():
    """List available research tools"""
    if not research_tools:
        return {"tools": [], "message": "LangChain dependencies not installed"}
    
    tools_info = []
    for tool in research_tools:
        tools_info.append({
            "name": tool.name,
            "description": tool.description,
            "args": tool.args if hasattr(tool, 'args') else {}
        })
    
    return {
        "tools": tools_info,
        "count": len(research_tools)
    }


@app.get("/agents")
async def list_agents():
    """List available agent types and their status"""
    agent_types = ["research_assistant", "concept_explorer", "collaboration_finder", "analysis_specialist"]
    
    agents_status = []
    for agent_type in agent_types:
        status = {
            "type": agent_type,
            "initialized": agent_type in _agents,
            "available": create_agent is not None
        }
        agents_status.append(status)
    
    return {
        "agents": agents_status,
        "langchain_available": create_agent is not None
    }


@app.post("/agent/reset/{agent_type}")
async def reset_agent(agent_type: str):
    """Reset an agent's memory and state"""
    if agent_type in _agents:
        del _agents[agent_type]
        return {"message": f"Agent {agent_type} reset successfully"}
    else:
        return {"message": f"Agent {agent_type} was not initialized"}


if __name__ == "__main__":
    import uvicorn
    
    # Check if running in development
    port = int(os.getenv("PORT", 8000))
    
    print(f"Starting Research Assistant Agents server on port {port}")
    print(f"LangChain available: {create_agent is not None}")
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=port,
        reload=True,
        log_level="info"
    )
