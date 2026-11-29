import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import ANY, patch

import pandas as pd
from gradio import Chatbot
from smolagents.memory import FinalAnswerStep

from forgefield import trend_tools
from forgefield.timeseries import aggregate_means, aggregation_figure, load_csv
from forgefield.timeseries_analysis import (
    anomaly_figure,
    correlation_figure,
    correlations,
    decompose,
    decomposition_figure,
    isolation_forest,
    strong_pairs,
)
from forgefield.trend_store import UPLOAD_ALIAS, TrendSession
from forgefield.trenddesk import (
    TrendConversation,
    TrendEvent,
    answer_trend_question,
    build_trend_workspace,
    create_trend_agent,
    main,
    stage_trend_input,
    stream_trend_events,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))["series"]
CSV = FIXTURES / EXPECTED["file"]


class TrendAnalysisTests(unittest.TestCase):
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


class TrendDeskTests(unittest.TestCase):
    def test_load_and_four_reports(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "trends"
            with (
                patch.object(trend_tools, "TREND_RUNS", root),
                patch.object(trend_tools, "LEGACY_ACTIVE_CACHE", Path(temporary) / "previous.pkl"),
            ):
                self.assertIn("load data first", trend_tools.chart_measurement_relationships())
                self.assertIn("Available columns", trend_tools.ingest_measurements(str(CSV), "when"))
                self.assertIn("72 rows, 4 columns", trend_tools.ingest_measurements(str(CSV)))
                responses = {
                    "period_averages.html": trend_tools.chart_period_average("D", ["x"]),
                    "measurement_relationships.html": trend_tools.chart_measurement_relationships(["x", "y"]),
                    "isolated_samples_spike.html": trend_tools.flag_isolated_samples("spike"),
                    "seasonal_components_cycle.html": trend_tools.split_seasonal_signal("cycle", cycle_length=24),
                }
                self.assertIn("x and y: 1.00", responses["measurement_relationships.html"])
                self.assertIn("2.78%", responses["isolated_samples_spike.html"])
                self.assertIn("Period: 24", responses["seasonal_components_cycle.html"])
                for filename, response in responses.items():
                    path = root / "reports" / filename
                    self.assertIn(str(path), response)
                    self.assertIn("Plotly.newPlot", path.read_text(encoding="utf-8"))
                processed = pd.read_pickle(root / "cache" / trend_tools.ACTIVE_MEASUREMENTS)
                summary = json.loads(
                    (root / "reports" / trend_tools.DATASET_PROFILE).read_text(encoding="utf-8")
                )
                self.assertTrue(processed.index.is_monotonic_increasing)
                self.assertEqual(summary["basic_stats_sample"]["x"]["mean"], EXPECTED["mean_x"])

    def test_current_measurements_take_priority_over_previous_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "trends"
            previous = Path(temporary) / "previous.pkl"
            sample = load_csv(CSV)
            first = sample.assign(x=sample["x"] + 100)
            first.to_pickle(previous)
            before = previous.read_bytes()
            with (
                patch.object(trend_tools, "TREND_RUNS", root),
                patch.object(trend_tools, "LEGACY_ACTIVE_CACHE", previous),
            ):
                report = root / "reports" / "period_averages.html"
                response = trend_tools.chart_period_average(measurements=["x"])
                self.assertIn(str(report), response)
                self.assertFalse((root / "cache" / trend_tools.ACTIVE_MEASUREMENTS).exists())
                self.assertEqual(trend_tools._read_active_measurements()["x"].tolist(), first["x"].tolist())

                trend_tools.ingest_measurements(str(CSV))
                self.assertEqual(trend_tools._read_active_measurements()["x"].tolist(), sample["x"].tolist())
                self.assertEqual(previous.read_bytes(), before)

    def test_code_agent_registration_and_the_web_callback(self):
        with patch.dict("os.environ", {"FORGEFIELD_TREND_REASONING_EFFORT": "none"}):
            agent = create_trend_agent("example-model")
        self.assertEqual(agent.max_steps, 15)
        self.assertEqual(agent.name, "ForgeField_Trend_Desk")
        self.assertEqual(agent.model.model_id, "ollama_chat/example-model")
        self.assertEqual(agent.model.kwargs["temperature"], 0.1)
        self.assertEqual(agent.model.kwargs["reasoning_effort"], "none")
        self.assertTrue({
            "ingest_measurements",
            "chart_period_average",
            "chart_measurement_relationships",
            "flag_isolated_samples",
            "split_seasonal_signal",
        }.issubset(agent.tools))

        ui = build_trend_workspace("example-model", ["example-model"])
        self.assertEqual(ui.config["title"], "ForgeField Trend Desk")
        routes = {dependency["api_name"] for dependency in ui.config["dependencies"]}
        self.assertTrue({"stage_measurements", "run_trend_question"}.issubset(routes))
        query = "Plot the daily mean of x."
        responses = [
            TrendEvent("Calling Tool: python_interpreter", "chart_period_average('D', ['x'])"),
            TrendEvent("Final Answer", "The daily mean plot is at forgefield_runs/trends/reports/period_averages.html."),
        ]
        with patch.object(agent, "run", return_value=iter([FinalAnswerStep(output=responses[-1].content)])):
            self.assertEqual(list(stream_trend_events(agent, query, reset=True)), responses[-1:])
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("forgefield.trenddesk.create_trend_agent", return_value=agent) as create,
            patch("forgefield.trenddesk.stream_trend_events", return_value=responses) as stream,
        ):
            session = TrendConversation(Path(temporary))
            staged, status = stage_trend_input(str(CSV), session)
            self.assertIs(staged, session)
            self.assertIn(CSV.name, status)
            updates = list(answer_trend_question(query, session, "example-model"))
        self.assertEqual(updates[0][0][0].content, query)
        self.assertEqual([len(history) for history, _, _, _ in updates], [1, 2, 3])
        self.assertIs(updates[-1][2], session)
        self.assertIn(responses[-1].content, updates[-1][0][-1].content)
        chatbot = next(block for block in ui.blocks.values() if isinstance(block, Chatbot))
        self.assertEqual(len(chatbot.postprocess(updates[-1][0]).root), 3)
        create.assert_called_once_with("example-model", run=ANY)
        self.assertIn(query, stream.call_args.args[1])
        self.assertIn(UPLOAD_ALIAS, stream.call_args.args[1])
        self.assertNotIn(CSV.as_posix(), stream.call_args.args[1])

    def test_cli_new_arguments_reach_both_entry_points(self):
        with (
            patch("forgefield.trenddesk.list_local_models", return_value=["local"]),
            patch("forgefield.trenddesk._run_headless_question", return_value=0) as ask,
            patch("forgefield.trenddesk.build_trend_workspace") as build,
        ):
            self.assertEqual(main(["--headless", "--ask", "Load data", "--model", "local"]), 0)
            ask.assert_called_once_with("Load data", "local")
            self.assertEqual(main(["--bind", "127.0.0.1", "--listen-port", "7861", "--public-link"]), 0)
            build.assert_called_once_with("local", ["local"])
            build.return_value.launch.assert_called_once_with(
                server_name="127.0.0.1", server_port=7861, share=True
            )

    def test_interleaved_sessions_keep_history_data_and_old_reports(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            alpha = TrendConversation(root / "trends")
            beta = deepcopy(alpha)
            self.assertNotEqual(alpha.data.id, beta.data.id)
            source_beta = root / "second.csv"
            sample = pd.read_csv(CSV)
            sample.assign(x=sample["x"] + 1000).to_csv(source_beta, index=False)
            calls = []

            def respond(run, task, *, reset):
                calls.append((run.session.id, task))
                tools = trend_tools.TrendOperations(run)
                if run.pending_upload:
                    self.assertIn(UPLOAD_ALIAS, task)
                    self.assertIn("Successfully loaded", tools.ingest_measurements(UPLOAD_ALIAS))
                result = tools.chart_period_average("D", ["x"])
                self.assertTrue(result.startswith("Aggregated time series plot saved to: "), result)
                yield TrendEvent("Plot Generated", result.split(" saved to: ", 1)[1])
                yield TrendEvent("Final Answer", f"Average x is {run.read()['x'].mean()}.")

            def run_answer(session, question):
                final = list(answer_trend_question(question, session, "example-model"))[-1]
                outputs = final[0]
                return Path(outputs[-2].content), outputs[-1].content

            with (
                patch("forgefield.trenddesk.create_trend_agent", side_effect=lambda model, *, run: run),
                patch("forgefield.trenddesk.stream_trend_events", side_effect=respond),
            ):
                stage_trend_input(str(CSV), alpha)
                chart_a, first_a = run_answer(alpha, "Alpha first question")
                original_html = chart_a.read_bytes()
                active_a = alpha.data.active.path
                stage_trend_input(str(source_beta), beta)
                chart_b, first_b = run_answer(beta, "Beta private question")
                followup_a, later_a = run_answer(alpha, "Plot it again")
                self.assertEqual(alpha.data.active.path, active_a)
                self.assertIn("35.5", first_a)
                self.assertIn("1035.5", first_b)
                self.assertEqual(first_a, later_a)
                self.assertEqual(len({chart_a, chart_b, followup_a}), 3)
                self.assertEqual(chart_a.read_bytes(), original_html)
                self.assertIn(b"Plotly.newPlot", original_html)
                self.assertEqual(chart_a.parent.parent.parent, followup_a.parent.parent.parent)
                self.assertTrue(chart_b.is_relative_to(beta.data.directory))
                self.assertIn("Alpha first question", calls[-1][1])
                self.assertIn("Average x is 35.5", calls[-1][1])
                self.assertNotIn("Beta private question", calls[-1][1])
                self.assertNotIn("1035.5", calls[-1][1])
                self.assertIn("Active dataset:", alpha.dataset_status())

                tools = trend_tools.TrendOperations(alpha.data.start_run())
                self.assertIn("Only a CSV uploaded", tools.ingest_measurements(str(beta.data.active.path)))
                _, rejected = stage_trend_input(str(beta.data.active.path), alpha)
                self.assertIn("outside Trend Desk session storage", rejected)
                self.assertIsNone(alpha.data.pending)
                stage_trend_input(str(source_beta), alpha)
                switched, new_a = run_answer(alpha, "Load the replacement")
                self.assertIn("1035.5", new_a)
                self.assertNotEqual(switched.parent.parent.parent, chart_a.parent.parent.parent)
                self.assertEqual(chart_a.read_bytes(), original_html)

    def test_failed_replacement_cannot_plot_the_previous_dataset_as_the_new_one(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            session = TrendConversation(root / "trends")
            stage_trend_input(str(CSV), session)
            tools = trend_tools.TrendOperations(session.data.start_run())
            self.assertIn("Successfully loaded", tools.ingest_measurements(UPLOAD_ALIAS))
            original = session.data.active
            invalid = root / "invalid.csv"
            invalid.write_text("not_time,x\n2025-01-01,5\n", encoding="utf-8")
            stage_trend_input(str(invalid), session)
            tools = trend_tools.TrendOperations(session.data.start_run())
            self.assertIn("load the newly uploaded csv", tools.chart_period_average().lower())
            self.assertIn("Available columns", tools.ingest_measurements(UPLOAD_ALIAS))
            self.assertEqual(session.data.active, original)
            self.assertIn("load the newly uploaded csv", tools.chart_period_average().lower())
            stage_trend_input(None, session)
            self.assertIn("plot saved to", tools.chart_period_average())
            self.assertEqual(session.data.active, original)

    def test_headless_scope_cannot_read_browser_data_or_the_shared_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            workbook = load_csv(CSV)
            old = root / "legacy.pkl"
            workbook.to_pickle(old)
            with patch.object(trend_tools, "LEGACY_ACTIVE_CACHE", old):
                browser = TrendConversation(root / "trends")
                stage_trend_input(str(CSV), browser)
                trend_tools.TrendOperations(browser.data.start_run()).ingest_measurements(UPLOAD_ALIAS)
                first = TrendSession(root / "trends", web=False).start_run()
                second = TrendSession(root / "trends", web=False).start_run()
                tools = trend_tools.TrendOperations(first)
                fresh_tools = trend_tools.TrendOperations(second)
                self.assertIn("load data first", tools.chart_period_average())
                self.assertIn("outside Trend Desk session storage", tools.ingest_measurements(str(browser.data.active.path)))
                self.assertIn("Successfully loaded", tools.ingest_measurements(str(CSV)))
                self.assertIn("load data first", fresh_tools.chart_period_average())
                self.assertIn("outside Trend Desk session storage", fresh_tools.ingest_measurements(str(first.session.active.path)))
                chart_path = Path(tools.chart_period_average(measurements=["x"]).split(" saved to: ", 1)[1])
                self.assertTrue(chart_path.is_relative_to(first.session.directory))
