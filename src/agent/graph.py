# src/agent/graph.py
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "../nodes"))

from typing import Literal, Optional, List, Dict
from pydantic import BaseModel
from langgraph.graph import StateGraph, END, START  

from node_classifier import decide_if_product_query  
from node_chat import chat_node
from node_scrapper import scraper_node

# --- State ---
class AgentState(BaseModel):
    user_input: str
    decision: Optional[str] = None
    products: Optional[List[Dict]] = None
    text: Optional[str] = None

# --- Node functions ---
def node_classifier(state: AgentState) -> AgentState:
    decision = decide_if_product_query(state.user_input)
    state.decision = decision
    return state

def node_chat(state: AgentState) -> AgentState:
    state.text = chat_node(state.user_input)
    return state

def node_scraper(state: AgentState) -> AgentState:
    if state.decision != "product":
        return state
    state.products = scraper_node(state.user_input)
    return state

# --- Routing function ---
def route_after_classifier(state: AgentState) -> Literal["chat", "scraper"]:
    return "chat" if state.decision == "general" else "scraper"

# --- Build the graph ---
graph = StateGraph(AgentState)

graph.add_node("classifier", node_classifier)
graph.add_node("chat", node_chat)
graph.add_node("scraper", node_scraper)

# --- Conditional edges from classifier ---
graph.add_edge(START, "classifier")
graph.add_conditional_edges(
    "classifier",
    route_after_classifier,
    {
        "chat": "chat",
        "scraper": "scraper"
    }
)

# --- Regular edges ---
graph.add_edge("scraper", END)
graph.add_edge("chat", END)

graph.compile()
