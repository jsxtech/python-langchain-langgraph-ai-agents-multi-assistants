from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langgraph.graph import StateGraph, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.tools import tool
from dotenv import load_dotenv
import os
import requests
import ipaddress
import socket
from urllib.parse import urlparse
from datetime import datetime

load_dotenv()

# RAG knowledge base (lazy initialization)
vectorstore = None

def get_vectorstore():
    global vectorstore
    if vectorstore is None:
        docs = [
            Document(page_content="Python: Use list comprehensions, type hints, and virtual environments."),
            Document(page_content="Web APIs: REST principles, proper HTTP methods, status codes, authentication."),
            Document(page_content="Math: Order of operations (PEMDAS), basic algebra, statistics.")
        ]
        vectorstore = FAISS.from_documents(docs, OpenAIEmbeddings())
    return vectorstore

@tool
def search_knowledge(query: str) -> str:
    """Search knowledge base for information."""
    try:
        results = get_vectorstore().similarity_search(query, k=2)
        return "\n".join([doc.page_content for doc in results])
    except Exception as e:
        return f"Search failed: {str(e)}"

@tool
def calculate(expression: str) -> str:
    """Calculate a mathematical expression in a restricted sandbox.

    Security note: builtins are stripped so import/attribute escapes are blocked,
    but CPU/memory are not bounded (e.g. ``(9**9)**9`` can DoS). For untrusted
    input prefer ``ast.literal_eval`` or a dedicated expression parser.
    """
    try:
        allowed_names = {"abs": abs, "round": round, "min": min, "max": max, "pow": pow}
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return f"Result: {result}"
    except (SyntaxError, TypeError, ZeroDivisionError, NameError) as e:
        return f"Invalid expression: {str(e)}"

def _is_blocked_ip(ip_str: str) -> bool:
    """Return True if the resolved IP is in a range we must not reach."""
    ip_obj = ipaddress.ip_address(ip_str)
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
    )

@tool
def fetch_url(url: str) -> str:
    """Fetch content from a public URL with SSRF protections."""
    if not url.startswith(("http://", "https://")):
        return "Invalid URL: must start with http:// or https://"
    # SSRF protection: block internal/private networks.
    #
    # NOTE: This validates the address(es) the hostname resolves to *now*. A
    # TOCTOU / DNS-rebinding gap remains because requests re-resolves the name
    # when it connects. Fully closing it requires pinning the validated IP for
    # the connection (e.g. a custom adapter). Redirects are disabled below so a
    # public URL cannot bounce to an internal one.
    try:
        hostname = urlparse(url).hostname
        if not hostname:
            return "Invalid URL: no hostname found"
        # Check every address the host resolves to (IPv4 and IPv6).
        addr_infos = socket.getaddrinfo(hostname, None)
        resolved = {info[4][0] for info in addr_infos}
        if not resolved:
            return "Invalid URL: hostname could not be resolved"
        for ip in resolved:
            if _is_blocked_ip(ip):
                return "Access denied: cannot access private/internal networks"
    except socket.gaierror:
        return "Invalid URL: hostname could not be resolved"
    except ValueError:
        return "Invalid URL: could not validate host address"
    try:
        # Disable redirects so a public URL cannot 3xx to an internal target.
        response = requests.get(
            url,
            timeout=5,
            headers={"User-Agent": "Mozilla/5.0"},
            allow_redirects=False,
        )
        response.raise_for_status()
        return response.text[:500]
    except requests.RequestException as e:
        return f"Failed to fetch: {str(e)}"

@tool
def get_time() -> str:
    """Get current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@tool
def save_note(content: str) -> str:
    """Append a timestamped note to the local notes file (notes.txt in CWD)."""
    try:
        # Fixed, non-user-controlled filename so this tool cannot be used to
        # write to arbitrary paths.
        notes_path = os.path.join(os.getcwd(), "notes.txt")
        with open(notes_path, "a") as f:
            f.write(f"{datetime.now()}: {content}\n")
        return "Note saved successfully"
    except Exception as e:
        return f"Failed to save: {str(e)}"

# Initialize model with tools and memory
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
tools = [search_knowledge, calculate, fetch_url, get_time, save_note]
llm_with_tools = llm.bind_tools(tools)
memory = MemorySaver()

# Define agent with system prompt
def agent(state: MessagesState):
    messages = state["messages"]
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content="You are a helpful AI assistant with tools. Use search_knowledge for facts.")] + messages
    return {"messages": [llm_with_tools.invoke(messages)]}

# Build graph with memory
graph = StateGraph(MessagesState)
graph.add_node("agent", agent)
graph.add_node("tools", ToolNode(tools))
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", tools_condition)
graph.add_edge("tools", "agent")

app = graph.compile(checkpointer=memory)

# Run agent with conversation memory
if __name__ == "__main__":
    config = {"configurable": {"thread_id": "1"}}
    
    queries = [
        "What are Python best practices?",
        "Calculate 25 * 4 + 10",
        "What time is it?"
    ]
    
    for query in queries:
        response = app.invoke({"messages": [HumanMessage(content=query)]}, config)
        print(f"\nQuery: {query}")
        print(f"Agent: {response['messages'][-1].content}")
