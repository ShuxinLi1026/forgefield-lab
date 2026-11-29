import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from gradio import Chatbot
from smolagents.memory import FinalAnswerStep

from industrial_agents import itisa_tools
from industrial_agents.itisa import (
    AgentEvent,
    build_gradio_ui,
    create_itisa_agent,
    handle_chat_interaction,
    stream_agent_responses,
)
from industrial_agents.timeseries import aggregate_means, aggregation_figure, load_csv
from industrial_agents.timeseries_analysis import (
    anomaly_figure,
    correlation_figure,
    correlations,
    decompose,
    decomposition_figure,
    isolation_forest,
    strong_pairs,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))["series"]
CSV = FIXTURES / EXPECTED["file"]


class ITISAAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.frame = load_csv(CSV)

    def test_aggregation_correlation_and_figures(self):
        means = aggregate_means(self.frame, columns=["x", "y"])
        traces = aggregation_figure(means, "Daily mean").data
        self.assertEqual([trace.name for trace in traces], ["x", "y"])
        self.assertEqual(list(traces[0].y), list(EXPECTED["daily_mean_x"].values()))
        self.assertEqual(len(aggregate_means(self.frame, "12h", ["x"])), 6)

        matrix = correlations(self.frame, ["x", "y"])
        self.assertEqual(matrix.loc["x", "y"], EXPECTED["correlation_x_y"])
        self.assertEqual(strong_pairs(matrix), [("x", "y", 1.0)])
        heatmap, = correlation_figure(matrix).data
        self.assertEqual(list(heatmap.x), ["x", "y"])
        self.assertEqual(list(heatmap.z[0]), [1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "at least two numeric columns"):
            correlations(self.frame, ["x"])

    def test_anomalies_and_decomposition_traces(self):
        result = isolation_forest(self.frame, "spike")
        self.assertEqual(len(result.anomalies), len(EXPECTED["spike_points"]))
        self.assertAlmostEqual(result.percentage, 100 * len(EXPECTED["spike_points"]) / len(self.frame))
        flagged = anomaly_figure(result).data[1]
        self.assertEqual(flagged.marker.color, "red")
        for spike in EXPECTED["spike_points"]:
            timestamp = pd.Timestamp(spike["timestamp"])
            self.assertEqual(result.anomalies[timestamp], spike["value"])
            self.assertIn(timestamp, flagged.x)

        period = EXPECTED["cycle"]["period_hours"]
        decomposition = decompose(self.frame, "cycle", period=period)
        self.assertAlmostEqual(decomposition.seasonal_strength, 1.0)
        self.assertEqual(decompose(self.frame, "cycle").period, period)
        self.assertEqual(decompose(self.frame, "cycle", "multiplicative", period).period, period)
        traces = decomposition_figure(decomposition).data
        self.assertEqual([trace.name for trace in traces], ["Observed", "Trend", "Seasonal", "Residual"])
        self.assertTrue(all(len(trace.y) == len(self.frame) for trace in traces))
        with self.assertRaisesRegex(ValueError, "at least 48.*47"):
            decompose(self.frame.iloc[:47], "cycle", period=24)

    def test_non_numeric_and_missing_inputs(self):
        frame = self.frame.assign(label="A")
        for operation in (isolation_forest, decompose):
            with self.assertRaisesRegex(ValueError, "not numeric"):
                operation(frame, "label")
            with self.assertRaisesRegex(ValueError, "not found"):
                operation(frame, "unknown")
        with self.assertRaisesRegex(ValueError, "numeric columns"):
            aggregate_means(frame, columns=["label"])


class ITISAToolTests(unittest.TestCase):
    def test_load_and_four_reports(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "itisa"
            with patch.object(itisa_tools, "ITISA_ROOT", root):
                self.assertIn("load data first", itisa_tools.plot_correlation_matrix())
                self.assertIn("Available columns", itisa_tools.load_and_describe_data(str(CSV), "when"))
                self.assertIn("72 rows, 4 columns", itisa_tools.load_and_describe_data(str(CSV)))
                responses = {
                    "aggregated_time_series_plot.html": itisa_tools.plot_aggregated_time_series("D", ["x"]),
                    "correlation_matrix_plot.html": itisa_tools.plot_correlation_matrix(["x", "y"]),
                    "iforest_anomalies_spike.html": itisa_tools.detect_anomalies_iforest_and_plot("spike"),
                    "seasonal_decomposition_cycle.html": itisa_tools.get_trend_seasonality_summary(
                        "cycle", period=24
                    ),
                }
                self.assertIn("x and y: 1.00", responses["correlation_matrix_plot.html"])
                self.assertIn("2.78%", responses["iforest_anomalies_spike.html"])
                self.assertIn("Period: 24", responses["seasonal_decomposition_cycle.html"])
                for filename, response in responses.items():
                    path = root / "results" / filename
                    self.assertIn(str(path), response)
                    self.assertIn("Plotly.newPlot", path.read_text(encoding="utf-8"))
                processed = pd.read_pickle(root / "data" / itisa_tools.CURRENT_DATA)
                summary = json.loads((root / "results" / itisa_tools.CURRENT_SUMMARY).read_text(encoding="utf-8"))
                self.assertTrue(processed.index.is_monotonic_increasing)
                self.assertEqual(summary["basic_stats_sample"]["x"]["mean"], EXPECTED["mean_x"])

    def test_code_agent_registration_and_the_web_callback(self):
        with patch.dict("os.environ", {"ITISA_OLLAMA_REASONING_EFFORT": "none"}):
            agent = create_itisa_agent("example-model")
        self.assertEqual(agent.max_steps, 15)
        self.assertEqual(agent.model.model_id, "ollama_chat/example-model")
        self.assertEqual(agent.model.kwargs["temperature"], 0.1)
        self.assertEqual(agent.model.kwargs["reasoning_effort"], "none")
        self.assertTrue({
            "load_and_describe_data",
            "plot_aggregated_time_series",
            "plot_correlation_matrix",
            "detect_anomalies_iforest_and_plot",
            "get_trend_seasonality_summary",
        }.issubset(agent.tools))

        ui = build_gradio_ui("example-model", ["example-model"])
        routes = {dependency["api_name"] for dependency in ui.config["dependencies"]}
        self.assertTrue({"upload_csv", "analyze"}.issubset(routes))
        query = "Plot the daily mean of x."
        responses = [
            AgentEvent("Calling Tool: python_interpreter", "plot_aggregated_time_series('D', ['x'])"),
            AgentEvent("Final Answer", "The daily mean plot is at itisa/results/aggregated_time_series_plot.html."),
        ]
        with patch.object(agent, "run", return_value=iter([FinalAnswerStep(output=responses[-1].content)])):
            self.assertEqual(list(stream_agent_responses(agent, query, reset=True)), responses[-1:])
        with (
            patch("industrial_agents.itisa.create_itisa_agent", return_value=agent) as create,
            patch("industrial_agents.itisa.stream_agent_responses", return_value=responses) as stream,
        ):
            updates = list(handle_chat_interaction(query, [], str(CSV), "example-model"))
        self.assertIn(CSV.as_posix(), updates[0][0][0].content)
        self.assertEqual([len(history) for history, _, _ in updates], [1, 2, 3])
        self.assertIsNone(updates[-1][2])
        self.assertIn(responses[-1].content, updates[-1][0][-1].content)
        chatbot = next(block for block in ui.blocks.values() if isinstance(block, Chatbot))
        self.assertEqual(len(chatbot.postprocess(updates[-1][0]).root), 3)
        create.assert_called_once_with("example-model")
        self.assertIn(query, stream.call_args.args[1])
