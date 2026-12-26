from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Literal
import operator
import re

load_dotenv()

class State(TypedDict):
    messages: Annotated[list, operator.add]
    team: str
    handoff_to: str
    completed_by: Annotated[list, operator.add]
    iteration: int

llm = ChatOpenAI(model="gpt-4o-mini")

# RAG knowledge base (lazy initialization)
vectorstore = None

def get_vectorstore():
    global vectorstore
    if vectorstore is None:
        docs = [
            Document(page_content="API design: Use REST principles, versioning, proper status codes."),
            Document(page_content="Testing: Unit tests, integration tests, load tests, security tests."),
            Document(page_content="DevOps: CI/CD pipelines, containerization, monitoring, auto-scaling."),
            Document(page_content="Security: OWASP Top 10, encryption, authentication, authorization."),
            Document(page_content="Frontend: Responsive design, accessibility, performance optimization.")
        ]
        vectorstore = FAISS.from_documents(docs, OpenAIEmbeddings())
    return vectorstore

@tool
def create_ticket(title: str, assignee: str) -> str:
    """Create a task ticket."""
    return f"Ticket created: {title} → {assignee}"

@tool
def run_tests(test_type: str) -> str:
    """Run automated tests."""
    return f"Tests passed: {test_type}"

@tool
def deploy_service(environment: str) -> str:
    """Deploy to environment."""
    return f"Deployed to {environment}"

@tool
def search_knowledge(query: str) -> str:
    """Search best practices knowledge base."""
    try:
        results = get_vectorstore().similarity_search(query, k=1)
        return results[0].page_content if results else "No results"
    except Exception as e:
        return f"Search failed: {str(e)}"

@tool
def handoff_task(agent: str, reason: str) -> str:
    """Hand off task to another agent."""
    return f"Handed off to {agent}: {reason}"

tools = [create_ticket, run_tests, deploy_service, search_knowledge, handoff_task]
llm_with_tools = llm.bind_tools(tools)

# Team 1: Development
def backend_dev(state: State):
    sys = SystemMessage(content="You are a backend developer. Use search_knowledge for best practices. Use handoff_task if you need QA or DevOps help.")
    response = llm_with_tools.invoke([sys] + state["messages"])
    return {"messages": [response], "team": "dev", "completed_by": ["backend_dev"], "iteration": state.get("iteration", 0) + 1}

def frontend_dev(state: State):
    sys = SystemMessage(content="You are a frontend developer. Use search_knowledge for design patterns. Use handoff_task if you need backend or QA help.")
    response = llm_with_tools.invoke([sys] + state["messages"])
    return {"messages": [response], "team": "dev", "completed_by": ["frontend_dev"], "iteration": state.get("iteration", 0) + 1}

def devops(state: State):
    sys = SystemMessage(content="You are a DevOps engineer. Use deploy_service and search_knowledge. Use handoff_task if you need QA validation.")
    response = llm_with_tools.invoke([sys] + state["messages"])
    return {"messages": [response], "team": "dev", "completed_by": ["devops"], "iteration": state.get("iteration", 0) + 1}

# Team 2: Research
def ml_researcher(state: State):
    sys = SystemMessage(content="You are an ML researcher. Use search_knowledge for algorithms. Use handoff_task if you need data scientist help.")
    response = llm_with_tools.invoke([sys] + state["messages"])
    return {"messages": [response], "team": "research", "completed_by": ["ml_researcher"], "iteration": state.get("iteration", 0) + 1}

def data_scientist(state: State):
    sys = SystemMessage(content="You are a data scientist. Use search_knowledge for analysis techniques. Use handoff_task if you need ML researcher help.")
    response = llm_with_tools.invoke([sys] + state["messages"])
    return {"messages": [response], "team": "research", "completed_by": ["data_scientist"], "iteration": state.get("iteration", 0) + 1}

# Team 3: Quality
def qa_engineer(state: State):
    sys = SystemMessage(content="You are a QA engineer. Use run_tests and search_knowledge. Use handoff_task if you find security issues.")
    response = llm_with_tools.invoke([sys] + state["messages"])
    return {"messages": [response], "team": "qa", "completed_by": ["qa_engineer"], "iteration": state.get("iteration", 0) + 1}

def security_expert(state: State):
    sys = SystemMessage(content="You are a security expert. Use search_knowledge for OWASP guidelines. Use handoff_task if you need dev team fixes.")
    response = llm_with_tools.invoke([sys] + state["messages"])
    return {"messages": [response], "team": "qa", "completed_by": ["security_expert"], "iteration": state.get("iteration", 0) + 1}

# Team 4: Management
def product_manager(state: State):
    sys = SystemMessage(content="You are a product manager. Use create_ticket and handoff_task to delegate work.")
    response = llm_with_tools.invoke([sys] + state["messages"])
    return {"messages": [response], "team": "management", "completed_by": ["product_manager"], "iteration": state.get("iteration", 0) + 1}

def tech_lead(state: State):
    sys = SystemMessage(content="You are a tech lead. Use search_knowledge for architecture patterns. Use handoff_task to delegate implementation.")
    response = llm_with_tools.invoke([sys] + state["messages"])
    return {"messages": [response], "team": "management", "completed_by": ["tech_lead"], "iteration": state.get("iteration", 0) + 1}

def _message_text(msg) -> str:
    """Safely extract lowercase text from a message whose content may be a
    string, a list of content parts, or None."""
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content.lower()
    if isinstance(content, list):
        parts = [
            p if isinstance(p, str) else p.get("text", "")
            for p in content
            if isinstance(p, (str, dict))
        ]
        return " ".join(parts).lower()
    return ""

def tools_node(state: State):
    result = ToolNode(tools).invoke(state)
    # The AI message that requested the tools is the last message in the
    # incoming state (ToolNode appends its ToolMessages to result["messages"]).
    last_msg = state["messages"][-1]
    
    # Check for handoff requests, guarding against malformed tool calls.
    handoff_to = ""
    for tc in getattr(last_msg, "tool_calls", None) or []:
        if tc.get("name") == "handoff_task":
            args = tc.get("args") or {}
            handoff_to = args.get("agent", "") or ""
    
    return {"messages": result["messages"], "completed_by": ["tools"], "handoff_to": handoff_to, "iteration": state.get("iteration", 0) + 1}

def supervisor(state: State) -> Literal["backend_dev", "frontend_dev", "devops", "ml_researcher", 
                                         "data_scientist", "qa_engineer", "security_expert", 
                                         "product_manager", "tech_lead", "tools", "end"]:
    msg = state["messages"][-1]
    
    # Prevent infinite loops
    if state.get("iteration", 0) > 6:
        return "end"
    
    # Check for tool calls
    if getattr(msg, "tool_calls", None):
        return "tools"
    
    # If an agent has responded with a final answer (no tool calls) and the last
    # message is not itself a tool result, the current agent has finished, so end
    # the workflow. A pending handoff does not reach this branch: it is consumed
    # by after_tools immediately after the tools node runs, while the last message
    # is still a tool result (last_is_tool_result is True there).
    completed = state.get("completed_by", [])
    last_is_tool_result = getattr(msg, "type", None) == "tool"
    if (
        completed
        and any(a != "tools" for a in completed)
        and not last_is_tool_result
    ):
        return "end"
    
    # Route based on the original user query (first HumanMessage)
    user_query = ""
    for m in state["messages"]:
        if isinstance(m, HumanMessage):
            user_query = _message_text(m)
            break
    
    if not user_query:
        return "tech_lead"
    
    # Match standalone keywords so production, latest and build don't trigger
    # product, test or UI routing. Keep common inflections explicit.
    words = set(re.findall(r"\w+", user_query))

    # Management team (check first for high-level tasks)
    if "requirement" in user_query or words & {"product", "products"} or "priority" in user_query or "roadmap" in user_query:
        return "product_manager"
    if "architecture" in user_query or "tech lead" in user_query or "technical decision" in user_query:
        return "tech_lead"
    
    # Quality team
    if words & {"test", "tests", "testing", "tester", "testers", "tested"} or "qa" in user_query or "quality" in user_query or "bug" in user_query:
        return "qa_engineer"
    if "security" in user_query or "vulnerability" in user_query or "penetration" in user_query or "exploit" in user_query:
        return "security_expert"
    
    # Research team
    if "machine learning" in user_query or "ml model" in user_query or "neural" in user_query or "train" in user_query:
        return "ml_researcher"
    if "data analysis" in user_query or "dataset" in user_query or "visualization" in user_query or "statistics" in user_query:
        return "data_scientist"
    
    # Development team
    if "api" in user_query or "backend" in user_query or "database" in user_query or "server" in user_query:
        return "backend_dev"
    if "ui" in words or "frontend" in user_query or "interface" in user_query or "react" in user_query or "css" in user_query:
        return "frontend_dev"
    if "deploy" in user_query or "infrastructure" in user_query or "devops" in user_query or "ci/cd" in user_query or "kubernetes" in user_query:
        return "devops"
    
    # Default to tech lead for ambiguous tasks
    return "tech_lead"

def after_tools(state: State):
    """Route to handoff target or back to original agent"""
    handoff = state.get("handoff_to", "")
    if handoff:
        agent_map = {
            "backend": "backend_dev",
            "frontend": "frontend_dev",
            "devops": "devops",
            "qa": "qa_engineer",
            "security": "security_expert",
            "ml": "ml_researcher",
            "data": "data_scientist",
            "pm": "product_manager",
            "lead": "tech_lead"
        }
        for key, agent in agent_map.items():
            if key in handoff.lower():
                return agent
    
    # Route back to the LAST non-tools agent (most recent caller)
    completed = state.get("completed_by", [])
    for agent in reversed(completed):
        if agent != "tools":
            return agent
    return "tech_lead"

# Build graph
graph = StateGraph(State)

# Add all agents
graph.add_node("backend_dev", backend_dev)
graph.add_node("frontend_dev", frontend_dev)
graph.add_node("devops", devops)
graph.add_node("ml_researcher", ml_researcher)
graph.add_node("data_scientist", data_scientist)
graph.add_node("qa_engineer", qa_engineer)
graph.add_node("security_expert", security_expert)
graph.add_node("product_manager", product_manager)
graph.add_node("tech_lead", tech_lead)
graph.add_node("tools", tools_node)

# Route from START
graph.add_conditional_edges(START, supervisor, {
    "backend_dev": "backend_dev",
    "frontend_dev": "frontend_dev",
    "devops": "devops",
    "ml_researcher": "ml_researcher",
    "data_scientist": "data_scientist",
    "qa_engineer": "qa_engineer",
    "security_expert": "security_expert",
    "product_manager": "product_manager",
    "tech_lead": "tech_lead",
    "end": END
})

# Agents with tools can route to tools node
for agent in ["backend_dev", "frontend_dev", "devops", "qa_engineer", "product_manager", 
              "ml_researcher", "data_scientist", "security_expert", "tech_lead"]:
    graph.add_conditional_edges(agent, supervisor, {"tools": "tools", "end": END})

# Tools route back to agent or handoff target
graph.add_conditional_edges("tools", after_tools, {
    "backend_dev": "backend_dev",
    "frontend_dev": "frontend_dev",
    "devops": "devops",
    "qa_engineer": "qa_engineer",
    "security_expert": "security_expert",
    "ml_researcher": "ml_researcher",
    "data_scientist": "data_scientist",
    "product_manager": "product_manager",
    "tech_lead": "tech_lead"
})

memory = MemorySaver()
app = graph.compile(checkpointer=memory)

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "1"}}
    
    task = "Design a secure REST API with authentication and deploy it"
    result = app.invoke({
        "messages": [HumanMessage(content=task)],
        "team": "",
        "handoff_to": "",
        "completed_by": [],
        "iteration": 0
    }, config)
    
    print(f"Task: {task}")
    print(f"Team: {result['team']}")
    print(f"Workflow: {' → '.join(result['completed_by'])}")
    print(f"\nFinal: {result['messages'][-1].content[:300]}...")
