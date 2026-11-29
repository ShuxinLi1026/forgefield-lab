"""Run the Industrial Time Series Analysis Agent in Gradio or for one CLI query."""

import argparse
import logging
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import gradio as gr
import ollama
from dotenv import load_dotenv
from smolagents import CodeAgent, LiteLLMModel, tool
from smolagents.agent_types import AgentAudio, AgentImage, AgentText
from smolagents.memory import ActionStep, FinalAnswerStep, PlanningStep

from . import itisa_tools

LOGGER = logging.getLogger(__name__)
DEFAULT_OLLAMA_MODELS = ["llama3:latest", "mistral:latest", "qwen:latest", "gemma:latest"]
DEFAULT_OLLAMA_URL = "http://localhost:11434"


def _ollama_url() -> str:
    url = os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_URL
    return url if "://" in url else f"http://{url}"


def get_ollama_models_list() -> list[str]:
    """List installed models by tag; offer the reference choices when Ollama is unavailable."""
    try:
        response = ollama.Client(host=_ollama_url(), timeout=5).list()
        models = sorted(entry.model for entry in response.models if entry.model)
        if models:
            return models
    except Exception as error:
        LOGGER.warning("Could not list Ollama models: %s", error)
    return DEFAULT_OLLAMA_MODELS.copy()


def create_itisa_agent(ollama_model_name: str = "llama3:latest", ollama_base_url: str | None = None) -> CodeAgent:
    reasoning_effort = os.environ.get("ITISA_OLLAMA_REASONING_EFFORT")
    model_options = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    model = LiteLLMModel(
        model_id=f"ollama_chat/{ollama_model_name}",
        api_base=ollama_base_url or _ollama_url(),
        temperature=0.1,
        **model_options,
    )
    operations = (
        itisa_tools.load_and_describe_data,
        itisa_tools.plot_aggregated_time_series,
        itisa_tools.plot_correlation_matrix,
        itisa_tools.detect_anomalies_iforest_and_plot,
        itisa_tools.get_trend_seasonality_summary,
    )
    agent = CodeAgent(
        tools=[tool(operation) for operation in operations],
        model=model,
        additional_authorized_imports=[
            "pandas", "numpy", "plotly.graph_objects", "json", "pathlib", "statsmodels.tsa.seasonal"
        ],
        name="ITISA_Agent",
        description=(
            "Industrial time series analysis. Start with load_and_describe_data when a new CSV is "
            "provided. Use the registered ITISA tools for analysis and give the full HTML path for plots."
        ),
        max_steps=15,
        verbosity_level=1,
    )
    agent.prompt_templates["system_prompt"] += """

For ITISA tasks, call the registered Python tools directly without defining those functions yourself.
If a CSV path is provided, start by calling load_and_describe_data with the exact path.
Print each tool's returned status so its numbers, errors and local HTML path appear in observations.
Use the observations for your final answer. Include the full HTML path for each requested plot.
"""
    return agent


@dataclass(frozen=True)
class AgentEvent:
    title: str
    content: str | dict[str, str]

    def chat_message(self) -> gr.ChatMessage:
        if self.title == "Final Answer" and isinstance(self.content, str):
            return gr.ChatMessage(role="assistant", content=f"**Final Answer**\n\n{self.content}")
        return gr.ChatMessage(
            role="assistant",
            content=self.content,
            metadata={"title": self.title, "status": "done"},
        )


def _format_step(step: ActionStep | PlanningStep | FinalAnswerStep) -> Iterator[AgentEvent]:
    if isinstance(step, PlanningStep) and step.plan:
        yield AgentEvent("Planning", str(step.plan))
    elif isinstance(step, ActionStep):
        if step.model_output:
            yield AgentEvent(f"Step {step.step_number}", str(step.model_output).strip())
        for call in step.tool_calls or ():
            arguments = (
                f"```python\n{call.arguments}\n```"
                if call.name == "python_interpreter" and isinstance(call.arguments, str)
                else str(call.arguments)
            )
            yield AgentEvent(f"Calling Tool: {call.name}", arguments)
        if step.observations:
            result = str(step.observations).strip()
            for line in result.splitlines():
                _, separator, path = line.partition(" saved to: ")
                if separator and path.lower().endswith(".html"):
                    yield AgentEvent("Plot Generated", f"Open this HTML file locally: `{path}`")
            yield AgentEvent("Tool Result", result)
        if step.error is not None:
            yield AgentEvent("Error During Action", str(step.error))
    elif isinstance(step, FinalAnswerStep):
        answer = step.output
        if isinstance(answer, (AgentAudio, AgentImage)):
            yield AgentEvent("Final Answer", {"path": answer.to_string()})
        elif answer is not None:
            text = answer.to_string() if isinstance(answer, AgentText) else str(answer)
            if text.strip():
                yield AgentEvent("Final Answer", text)


def stream_agent_responses(agent: CodeAgent, task: str, *, reset: bool) -> Iterator[AgentEvent]:
    try:
        for step in agent.run(task, stream=True, reset=reset):
            yield from _format_step(step)
    except Exception as error:
        LOGGER.error("ITISA agent run failed: %s", error)
        yield AgentEvent("Agent Error", str(error))


def handle_chat_interaction(
    message: str, history: list, uploaded_file_path: str | None, selected_model: str
) -> Iterator[tuple[list, str, None]]:
    query = message
    if uploaded_file_path:
        path = Path(uploaded_file_path).as_posix()
        query = (
            f"An input file has been provided at path: '{path}'. "
            f"Please use this file for analysis. User's request: {message}"
        )
    conversation = [*(history or []), gr.ChatMessage(role="user", content=query)]
    yield conversation.copy(), "", None
    try:
        agent = create_itisa_agent(selected_model)
        for event in stream_agent_responses(agent, query, reset=False):
            conversation.append(event.chat_message())
            yield conversation.copy(), "", None
    except Exception as error:
        conversation.append(AgentEvent("Agent Error", str(error)).chat_message())
        yield conversation.copy(), "", None


def build_gradio_ui(default_model: str, models: list[str] | None = None) -> gr.Blocks:
    choices = models or get_ollama_models_list()
    selected = default_model if default_model in choices else choices[0]
    theme = gr.themes.Soft(primary_hue=gr.themes.colors.blue, secondary_hue=gr.themes.colors.sky)
    with gr.Blocks(theme=theme, title="Industrial Time Series Analysis Agent (ITISA)") as demo:
        gr.Markdown("# Industrial Time Series Analysis Agent (ITISA)")
        gr.Markdown("Upload a CSV file, select an Ollama model, and ask a question about your time series.")
        with gr.Row():
            with gr.Column(scale=1):
                upload = gr.File(label="Upload Time Series CSV File", file_types=[".csv"], type="filepath")
                model = gr.Dropdown(choices, value=selected, label="Select Ollama Model", interactive=True)
                gr.Markdown(
                    "**Example queries**\n"
                    "- Load and describe the uploaded data.\n"
                    "- Plot the daily mean of temperature.\n"
                    "- Plot the correlation matrix for all numeric columns.\n"
                    "- Detect anomalies in temperature using Isolation Forest.\n"
                    "- Decompose pressure with a 24-observation period."
                )
            with gr.Column(scale=3):
                chat = gr.Chatbot(label="ITISA Chat", type="messages", height=600)
                query = gr.Textbox(label="Your Query", placeholder="Enter a time series question")
                send = gr.Button("Send", variant="primary")

        uploaded_path = gr.State()
        upload.upload(
            lambda file: str(file) if file else None,
            upload,
            uploaded_path,
            show_progress="hidden",
            api_name="upload_csv",
        )
        upload.clear(lambda: None, outputs=uploaded_path, api_name=False)
        inputs = [query, chat, uploaded_path, model]
        outputs = [chat, query, uploaded_path]
        send.click(handle_chat_interaction, inputs, outputs, api_name="analyze")
        query.submit(handle_chat_interaction, inputs, outputs, api_name=False)
    return demo


def _cli_query(query: str, model: str) -> int:
    print(f"User Query: {query}")
    try:
        agent = create_itisa_agent(model)
    except Exception as error:
        LOGGER.error("ITISA agent setup failed: %s", error)
        return 1
    success = False
    for event in stream_agent_responses(agent, query, reset=True):
        print(f"Assistant ({event.title}): {event.content}")
        if event.title == "Final Answer":
            success = True
    return 0 if success else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Industrial Time Series Analysis Agent (ITISA)")
    parser.add_argument("--ollama-model", help="Installed Ollama model tag")
    parser.add_argument("--no-ui", action="store_true", help="Run one command-line query")
    parser.add_argument("--query", help="Natural-language query for --no-ui")
    parser.add_argument("--share", action="store_true", help="Create a Gradio share link")
    parser.add_argument("--server_name", "--server-name", default="0.0.0.0", help="Gradio server address")
    parser.add_argument("--server_port", "--server-port", type=int, default=7860, help="Gradio server port")
    args = parser.parse_args(argv)
    if args.no_ui and not args.query:
        parser.error("--query is required with --no-ui")

    load_dotenv()
    logging.basicConfig(level=logging.INFO)
    models = get_ollama_models_list()
    model = args.ollama_model or models[0]
    if args.no_ui:
        return _cli_query(args.query, model)
    ui = build_gradio_ui(model, models)
    ui.launch(server_name=args.server_name, server_port=args.server_port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
