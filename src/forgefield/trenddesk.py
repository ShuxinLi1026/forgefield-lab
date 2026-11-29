"""Run ForgeField Trend Desk in Gradio or submit one question from the terminal."""

import argparse
import json
import logging
import os
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import gradio as gr
import ollama
from dotenv import load_dotenv
from smolagents import CodeAgent, LiteLLMModel, tool
from smolagents.agent_types import AgentAudio, AgentImage, AgentText
from smolagents.memory import ActionStep, FinalAnswerStep, PlanningStep

from . import trend_tools
from .trend_store import ACTIVE_ALIAS, UPLOAD_ALIAS, TrendRun, TrendSession

LOGGER = logging.getLogger(__name__)
APP_TITLE = "ForgeField Trend Desk"
DEFAULT_OLLAMA_MODELS = ["llama3:latest", "mistral:latest", "qwen:latest", "gemma:latest"]
DEFAULT_OLLAMA_URL = "http://localhost:11434"


def _ollama_url() -> str:
    url = os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_URL
    return url if "://" in url else f"http://{url}"


def list_local_models() -> list[str]:
    """List installed models by tag, with fallback choices when Ollama is unavailable."""
    try:
        response = ollama.Client(host=_ollama_url(), timeout=5).list()
        models = sorted(entry.model for entry in response.models if entry.model)
        if models:
            return models
    except Exception as error:
        LOGGER.warning("Could not list Ollama models: %s", error)
    return DEFAULT_OLLAMA_MODELS.copy()


def create_trend_agent(
    model_tag: str = "llama3:latest", server_url: str | None = None, *, run: TrendRun | None = None
) -> CodeAgent:
    reasoning_effort = os.environ.get("FORGEFIELD_TREND_REASONING_EFFORT")
    model_options = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    model = LiteLLMModel(
        model_id=f"ollama_chat/{model_tag}",
        api_base=server_url or _ollama_url(),
        temperature=0.1,
        **model_options,
    )
    if run is None:
        run = TrendSession(trend_tools.TREND_RUNS, web=False).start_run()
    tools = trend_tools.TrendOperations(run)
    operations = (
        tools.ingest_measurements,
        tools.chart_period_average,
        tools.chart_measurement_relationships,
        tools.flag_isolated_samples,
        tools.split_seasonal_signal,
    )
    agent = CodeAgent(
        tools=[tool(operation) for operation in operations],
        model=model,
        name="ForgeField_Trend_Desk",
        description=(
            "ForgeField Trend Desk analyzes time series. Start with ingest_measurements when a new CSV is "
            "provided. Use the registered analysis tools and give the full HTML path for each chart."
        ),
        max_steps=15,
        verbosity_level=1,
    )
    agent.prompt_templates["system_prompt"] += """

For ForgeField Trend Desk tasks, call the registered Python tools directly without defining those functions yourself.
If a new CSV is supplied, call ingest_measurements with the exact path or upload alias before analyzing it.
If a dataset is already active and there is no new CSV, use that dataset with the registered analysis tools.
Print each tool's returned status so its numbers, errors and local HTML path appear in observations.
Use the observations for your final answer. Include the full HTML path for each requested plot.
"""
    return agent


@dataclass(frozen=True)
class TrendEvent:
    title: str
    content: str | dict[str, str]

    def as_chat_message(self) -> gr.ChatMessage:
        if self.title == "Final Answer" and isinstance(self.content, str):
            return gr.ChatMessage(role="assistant", content=f"**Final Answer**\n\n{self.content}")
        return gr.ChatMessage(
            role="assistant",
            content=self.content,
            metadata={"title": self.title, "status": "done"},
        )


def _format_trend_step(step: ActionStep | PlanningStep | FinalAnswerStep) -> Iterator[TrendEvent]:
    if isinstance(step, PlanningStep) and step.plan:
        yield TrendEvent("Planning", str(step.plan))
    elif isinstance(step, ActionStep):
        if step.model_output:
            yield TrendEvent(f"Step {step.step_number}", str(step.model_output).strip())
        for call in step.tool_calls or ():
            arguments = (
                f"```python\n{call.arguments}\n```"
                if call.name == "python_interpreter" and isinstance(call.arguments, str)
                else str(call.arguments)
            )
            yield TrendEvent(f"Calling Tool: {call.name}", arguments)
        if step.observations:
            result = str(step.observations).strip()
            reported_paths = set()
            for line in result.splitlines():
                _, separator, path = line.partition(" saved to: ")
                if separator and path.lower().endswith(".html") and path not in reported_paths:
                    reported_paths.add(path)
                    yield TrendEvent("Plot Generated", f"Open this HTML file locally: `{path}`")
            yield TrendEvent("Tool Result", result)
        if step.error is not None:
            yield TrendEvent("Error During Action", str(step.error))
    elif isinstance(step, FinalAnswerStep):
        answer = step.output
        if isinstance(answer, (AgentAudio, AgentImage)):
            yield TrendEvent("Final Answer", {"path": answer.to_string()})
        elif answer is not None:
            text = answer.to_string() if isinstance(answer, AgentText) else str(answer)
            if text.strip():
                yield TrendEvent("Final Answer", text)


def stream_trend_events(agent: CodeAgent, task: str, *, reset: bool) -> Iterator[TrendEvent]:
    try:
        for step in agent.run(task, stream=True, reset=reset):
            yield from _format_trend_step(step)
    except Exception as error:
        LOGGER.error("Trend Desk run failed: %s", error)
        yield TrendEvent("Agent Error", str(error))


class TrendConversation:
    """Gradio-owned state for one browser session and its model history."""

    def __init__(self, root: Path):
        self.data = TrendSession(root, web=True)
        self.lock = Lock()
        self.messages: list[gr.ChatMessage] = []
        self.recent_turns: deque[dict[str, str]] = deque(maxlen=5)

    def __deepcopy__(self, memo: dict) -> "TrendConversation":
        # Gradio clones its initial State value for each new browser session.
        session = TrendConversation(self.data.root)
        memo[id(self)] = session
        return session

    def dataset_status(self) -> str:
        if self.data.pending:
            return f"Ready to load {self.data.pending.name}"
        if self.data.active:
            return f"Active dataset: {self.data.active.name}"
        return "No dataset loaded"

    def model_task(self, question: str) -> str:
        parts = []
        if self.data.pending:
            name = json.dumps(self.data.pending.name, ensure_ascii=False)
            parts.append(
                f"New upload: {name}. Load it with ingest_measurements(csv_path={UPLOAD_ALIAS!r}) "
                "before running any analysis. Use a different time_field only if the question requests it."
            )
        elif self.data.active:
            parts.append(
                "Use the already active measurements from this session. "
                f"Use {ACTIVE_ALIAS!r} only if the user explicitly asks to reload the active CSV."
            )
        if self.recent_turns:
            previous = json.dumps(list(self.recent_turns), ensure_ascii=False)
            parts.append(f"Recent completed turns in this session:\n{previous}")
        parts.append(f"Current question:\n{question}")
        return "\n\n".join(parts)


def stage_trend_input(file: str | None, session: TrendConversation) -> tuple[TrendConversation, str]:
    with session.lock:
        try:
            session.data.stage_upload(file)
        except (OSError, ValueError) as error:
            return session, str(error)
        return session, session.dataset_status()


def answer_trend_question(
    message: str, session: TrendConversation, selected_model: str
) -> Iterator[tuple[list, str, TrendConversation, str]]:
    with session.lock:
        session.messages.append(gr.ChatMessage(role="user", content=message))
        yield session.messages.copy(), "", session, session.dataset_status()
        try:
            run = session.data.start_run()
            agent = create_trend_agent(selected_model, run=run)
            for event in stream_trend_events(agent, session.model_task(message), reset=True):
                session.messages.append(event.as_chat_message())
                if event.title == "Final Answer" and isinstance(event.content, str):
                    session.recent_turns.append({"question": message[:500], "answer": event.content[:500]})
                yield session.messages.copy(), "", session, session.dataset_status()
        except Exception as error:
            session.messages.append(TrendEvent("Agent Error", str(error)).as_chat_message())
            yield session.messages.copy(), "", session, session.dataset_status()


def build_trend_workspace(
    default_model: str, models: list[str] | None = None, *, storage_root: Path | None = None
) -> gr.Blocks:
    choices = models or list_local_models()
    selected = default_model if default_model in choices else choices[0]
    theme = gr.themes.Soft(primary_hue=gr.themes.colors.blue, secondary_hue=gr.themes.colors.sky)
    with gr.Blocks(theme=theme, title=APP_TITLE) as demo:
        gr.Markdown(f"# {APP_TITLE}")
        gr.Markdown("Upload a CSV file, select an Ollama model, and ask a question about your time series.")
        with gr.Row():
            with gr.Column(scale=1):
                upload = gr.File(label="Measurements CSV", file_types=[".csv"], type="filepath")
                dataset = gr.Textbox(value="No dataset loaded", label="Dataset", interactive=False)
                model = gr.Dropdown(choices, value=selected, label="Local Ollama model", interactive=True)
                gr.Markdown(
                    "**Example queries**\n"
                    "- Load and describe the uploaded data.\n"
                    "- Plot the daily mean of temperature.\n"
                    "- Plot the correlation matrix for all numeric columns.\n"
                    "- Detect anomalies in temperature using Isolation Forest.\n"
                    "- Decompose pressure with a 24-observation period."
                )
            with gr.Column(scale=3):
                chat = gr.Chatbot(label="Trend Desk conversation", type="messages", height=600)
                query = gr.Textbox(label="Trend question", placeholder="Ask about the measurements")
                send = gr.Button("Run analysis", variant="primary")

        session = gr.State(TrendConversation(storage_root or trend_tools.TREND_RUNS))
        upload.upload(
            stage_trend_input,
            [upload, session],
            [session, dataset],
            show_progress="hidden",
            api_name="stage_measurements",
        )
        upload.clear(
            lambda scope: stage_trend_input(None, scope), session, [session, dataset], api_name=False
        )
        inputs = [query, session, model]
        outputs = [chat, query, session, dataset]
        send.click(answer_trend_question, inputs, outputs, api_name="run_trend_question", concurrency_limit=None)
        query.submit(answer_trend_question, inputs, outputs, api_name=False, concurrency_limit=None)
    return demo


def _run_headless_question(query: str, model: str) -> int:
    print(f"User Query: {query}")
    run = TrendSession(trend_tools.TREND_RUNS, web=False).start_run()
    try:
        agent = create_trend_agent(model, run=run)
    except Exception as error:
        LOGGER.error("Trend Desk setup failed: %s", error)
        return 1
    success = False
    for event in stream_trend_events(agent, query, reset=True):
        print(f"Assistant ({event.title}): {event.content}")
        if event.title == "Final Answer":
            success = True
    return 0 if success else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="forgefield-trends", description=APP_TITLE)
    parser.add_argument("--model", help="Installed Ollama model tag")
    parser.add_argument("--headless", action="store_true", help="Run one question from the terminal")
    parser.add_argument("--ask", help="Natural-language question for --headless")
    parser.add_argument("--public-link", action="store_true", help="Create a Gradio share link")
    parser.add_argument("--bind", default="0.0.0.0", help="Gradio server address")
    parser.add_argument("--listen-port", type=int, default=7860, help="Gradio server port")
    args = parser.parse_args(argv)
    if args.headless and not args.ask:
        parser.error("--ask is required with --headless")

    load_dotenv()
    logging.basicConfig(level=logging.INFO)
    models = list_local_models()
    model = args.model or models[0]
    if args.headless:
        return _run_headless_question(args.ask, model)
    ui = build_trend_workspace(model, models)
    ui.launch(server_name=args.bind, server_port=args.listen_port, share=args.public_link)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
