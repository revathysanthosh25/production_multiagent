import os
import re
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

load_dotenv()

llm = ChatOpenAI(
    model="openai/gpt-oss-20b",
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    task_type: str


PII_PATTERNS = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "phone": re.compile(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
}


def check_input_guardrail(text: str):
    for label, pattern in PII_PATTERNS.items():
        if pattern.search(text):
            return False, f"Input blocked: possible {label} detected."
    return True, "ok"


def check_output_guardrail(text: str):
    if not text or len(text.strip()) < 3:
        return False, "Output blocked: response too short or empty."
    return True, "ok"


def input_guardrail_node(state: AgentState):
    user_msg = state["messages"][-1].content
    is_safe, reason = check_input_guardrail(user_msg)
    if not is_safe:
        return {"task_type": "blocked", "messages": [("ai", reason)]}
    return {}


def route_after_input_guardrail(state: AgentState):
    return "blocked" if state.get("task_type") == "blocked" else "triager"


def triager_node(state: AgentState):
    user_msg = state["messages"][-1].content
    prompt = (
        "Classify this request as either 'coder' or 'writer'. "
        "Reply with ONLY one word: coder or writer.\n\n"
        f"Request: {user_msg}"
    )
    response = llm.invoke(prompt)
    task_type = response.content.strip().lower()
    task_type = "coder" if "code" in task_type else "writer"
    return {"task_type": task_type}


def route_after_triager(state: AgentState):
    return state["task_type"]


def coder_node(state: AgentState):
    user_msg = state["messages"][-1].content
    response = llm.invoke([
        ("system", "You are an expert software engineer. Answer coding questions clearly and concisely, with code examples when helpful."),
        ("user", user_msg),
    ])
    return {"messages": [response]}


def writer_node(state: AgentState):
    user_msg = state["messages"][-1].content
    response = llm.invoke([
        ("system", "You are a skilled writing assistant. Help with drafting, editing, and improving written content."),
        ("user", user_msg),
    ])
    return {"messages": [response]}


def output_guardrail_node(state: AgentState):
    last_msg = state["messages"][-1].content
    is_safe, reason = check_output_guardrail(last_msg)
    if not is_safe:
        return {"messages": [("ai", reason)]}
    return {}


graph = StateGraph(AgentState)
graph.add_node("input_guardrail", input_guardrail_node)
graph.add_node("triager", triager_node)
graph.add_node("coder", coder_node)
graph.add_node("writer", writer_node)
graph.add_node("output_guardrail", output_guardrail_node)

graph.add_edge(START, "input_guardrail")
graph.add_conditional_edges(
    "input_guardrail",
    route_after_input_guardrail,
    {"blocked": END, "triager": "triager"},
)
graph.add_conditional_edges(
    "triager",
    route_after_triager,
    {"coder": "coder", "writer": "writer"},
)
graph.add_edge("coder", "output_guardrail")
graph.add_edge("writer", "output_guardrail")
graph.add_edge("output_guardrail", END)

app_graph = graph.compile()