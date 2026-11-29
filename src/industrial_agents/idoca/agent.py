"""Run the document tools in a LangGraph model-to-tool loop."""

import logging
import re
from collections.abc import Iterator
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from .rag import DocumentRAG

logger = logging.getLogger(__name__)

AGENT_INSTRUCTIONS = (
    "You are an industrial documents assistant. Use the document knowledge base for facts about "
    "uploaded materials, and the numerical tool for conversions. If a conversion depends on a "
    "value in a document, query the knowledge base first and send the reported value and requested "
    "unit to the numerical tool in a later step. Treat the general information tool as simulated "
    "information. If the sources do not contain a requested fact, say so. Reply in the language "
    "of the question."
)


@tool
def search_for_general_information(query: str) -> str:
    """Simulate a search for broad industrial information beyond the uploaded documents."""
    text = query.lower()
    if "eaf" in text and "temperature" in text:
        return "Sim:EAF Mn alloy temps 1400-1600°C."
    if "ppe" in text and "furnace" in text:
        return "Sim:PPE furnace:hard hats,shields,heat-gear,boots,respirators."
    if "manganese alloy" in text and "uses" in text:
        return "Sim:Mn alloys in steel(deoxidizers,alloying)&cast iron."
    return f"Sim search for '{query}':General info..."


@tool
def analyze_numerical_parameters(parameter_query: str) -> str:
    """Convert C to/from F or bar/psi/kPa/mbar, or explain a supported industrial value."""
    text = parameter_query.lower()
    celsius = re.search(r"(-?\d+\.?\d*)\s*°?c", text)
    fahrenheit = re.search(r"(-?\d+\.?\d*)\s*°?f", text)
    if celsius and ("to f" in text or "fahrenheit" in text):
        value = float(celsius.group(1))
        return f"{value}°C is {value * 9 / 5 + 32:.1f}°F."
    if fahrenheit and ("to c" in text or "celsius" in text):
        value = float(fahrenheit.group(1))
        return f"{value}°F is {(value - 32) * 5 / 9:.1f}°C."

    # Keep the unsigned pressure pattern from the reference release.
    pressure = re.search(r"(\d+\.?\d*)\s*(bar|psi|kpa|mbar)", text)
    if pressure:
        value = float(pressure.group(1))
        unit = pressure.group(2)
        if unit == "bar":
            return f"{value}bar≈{value * 100:.1f}kPa≈{value * 14.5:.1f}psi.(1bar≈atm)."
        if unit == "kpa":
            return f"{value}kPa≈{value / 100:.2f}bar≈{value * 0.145:.2f}psi.(101.3kPa≈atm)."
        if unit == "psi":
            return f"{value}psi≈{value / 14.5:.2f}bar≈{value * 6.89:.2f}kPa.(Tires~30-40psi)."
        return f"{value}mbar={value / 10:.1f}kPa.(Neg mbar=vacuum)."
    if "1600" in text and "°c" in text:
        return "1600°C very high, EAF smelting."
    if "35" in text and "mw" in text:
        return "35MW high power, EAFs."
    if "10" in text and "mg/nm" in text:
        return "10mg/Nm³ emission limit particulates."
    return f"Num.analysis for '{parameter_query}':No rule."


class DocumentAgent:
    def __init__(self, rag: DocumentRAG, model=None):
        @tool
        def query_document_knowledge_base(query: str) -> str:
            """Look up a specific fact, limit, procedure, or specification in the uploaded documents and images."""
            result = rag.query(query)
            if "error" in result:
                return f"Err KB:{result['error']}"
            sources = [Path(chunk.metadata.get("source", "?")).name
                       for chunk in result["source_documents"][:2]]
            return f"{result['result'][:1000]} (Srcs:{', '.join(sources) or 'N/A'})"

        self.tools = [query_document_knowledge_base, search_for_general_information, analyze_numerical_parameters]
        if model is None:
            model = ChatOllama(model=rag.chat_model, temperature=0, reasoning=False)
        runnable = model.bind_tools(self.tools)

        def call_model(state: MessagesState):
            messages = [SystemMessage(content=AGENT_INSTRUCTIONS), *state["messages"]]
            return {"messages": [runnable.invoke(messages)]}

        graph = StateGraph(MessagesState)
        graph.add_node("agent", call_model)
        graph.add_node("tools", ToolNode(self.tools))
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
        graph.add_edge("tools", "agent")
        self.graph = graph.compile()

    def stream(self, question: str) -> Iterator[dict]:
        if not question.strip():
            yield {"role": "assistant", "content": "Enter a question."}
            return
        try:
            for step in self.graph.stream(
                {"messages": [HumanMessage(content=question)]},
                config={"recursion_limit": 15},
                stream_mode="updates",
            ):
                for node in step.values():
                    for message in node.get("messages", []):
                        if isinstance(message, AIMessage) and message.tool_calls:
                            calls = "\n".join(
                                f"{call['name']}({call['args']!r})" for call in message.tool_calls
                            )
                            yield {"role": "assistant", "content": calls, "metadata": {"title": "Tool calls"}}
                        elif isinstance(message, ToolMessage):
                            yield {"role": "assistant", "content": str(message.content)[:300],
                                   "metadata": {"title": f"Tool output · {message.name}"}}
                        elif isinstance(message, AIMessage) and message.text:
                            yield {"role": "assistant", "content": message.text}
        except Exception as error:
            logger.exception("Document agent failed")
            yield {"role": "assistant", "content": f"❌ Agent error: {error}"}
