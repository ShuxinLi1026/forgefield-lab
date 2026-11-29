"""Run the document tools in a LangGraph model-to-tool loop."""

import logging
import re
from collections.abc import Iterator
from decimal import Decimal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from .manual_index import DocumentRAG, final_answer_text, format_answer

logger = logging.getLogger(__name__)

AGENT_INSTRUCTIONS = (
    "You are the ForgeField Manual Desk assistant. Use lookup_manual_sections for facts about "
    "uploaded materials and convert_engineering_reading for conversions. If a conversion depends "
    "on a value in a document, look up the value first and send it with the requested unit to the "
    "conversion tool in a later step. Treat consult_training_reference results as simulated "
    "information. If the sources do not contain a requested fact, say so. Reply in the language of "
    "the question."
)


@tool
def consult_training_reference(topic: str) -> str:
    """Simulate a search for broad industrial information beyond the uploaded documents."""
    text = topic.lower()
    if "eaf" in text and "temperature" in text:
        return "Sim:EAF Mn alloy temps 1400-1600°C."
    if "ppe" in text and "furnace" in text:
        return "Sim:PPE furnace:hard hats,shields,heat-gear,boots,respirators."
    if "manganese alloy" in text and "uses" in text:
        return "Sim:Mn alloys in steel(deoxidizers,alloying)&cast iron."
    return f"Sim search for '{topic}':General info..."


def _decimal_reading(value: Decimal) -> str:
    text = format(value.normalize(), "f")
    return text if "." in text else f"{text}.0"


@tool
def convert_engineering_reading(reading: str) -> str:
    """Convert C to/from F or bar/psi/kPa/mbar, or explain a supported industrial value."""
    text = reading.lower().replace("−", "-")
    number = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))"
    celsius = re.search(rf"{number}\s*°?c\b", text)
    fahrenheit = re.search(rf"{number}\s*°?f\b", text)
    if celsius and ("to f" in text or "fahrenheit" in text):
        value = float(celsius.group(1))
        return f"{value}°C is {value * 9 / 5 + 32:.1f}°F."
    if fahrenheit and ("to c" in text or "celsius" in text):
        value = float(fahrenheit.group(1))
        return f"{value}°F is {(value - 32) * 5 / 9:.1f}°C."

    pressure = re.search(rf"{number}\s*(mbar|bar|psi|kpa)\b", text)
    if pressure:
        value = Decimal(pressure.group(1))
        shown = _decimal_reading(value)
        unit = pressure.group(2)
        if unit == "bar":
            return f"{shown}bar≈{_decimal_reading(value * 100)}kPa≈{value * Decimal('14.5'):.1f}psi.(1bar≈atm)."
        if unit == "kpa":
            return f"{shown}kPa≈{_decimal_reading(value / 100)}bar≈{value * Decimal('0.145'):.2f}psi.(101.3kPa≈atm)."
        if unit == "psi":
            return f"{shown}psi≈{value / Decimal('14.5'):.2f}bar≈{value * Decimal('6.89'):.2f}kPa.(Tires~30-40psi)."
        return f"{shown}mbar={_decimal_reading(value / 10)}kPa.(Neg mbar=vacuum)."
    if "1600" in text and "°c" in text:
        return "1600°C very high, EAF smelting."
    if "35" in text and "mw" in text:
        return "35MW high power, EAFs."
    if "10" in text and "mg/nm" in text:
        return "10mg/Nm³ emission limit particulates."
    return f"Num.analysis for '{reading}':No rule."


class DocumentAgent:
    def __init__(self, rag: DocumentRAG, model=None):
        @tool
        def lookup_manual_sections(question: str) -> str:
            """Look up a specific fact, limit, procedure, or specification in the uploaded documents and images."""
            return format_answer(rag.answer_from_index(question))

        self.tools = [lookup_manual_sections, consult_training_reference, convert_engineering_reading]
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
                            content = str(message.content)
                            if message.name != "lookup_manual_sections":
                                content = content[:300]
                            yield {"role": "assistant", "content": content,
                                   "metadata": {"title": f"Tool output · {message.name}"}}
                        elif isinstance(message, AIMessage):
                            answer = final_answer_text(message.text)
                            yield {"role": "assistant", "content": answer or "The model returned no final answer."}
        except Exception as error:
            logger.exception("Document agent failed")
            yield {"role": "assistant", "content": f"❌ Agent error: {error}"}
