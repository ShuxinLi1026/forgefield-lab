"""Find anomalies and verify their links to records in a read-only case bundle."""

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd

from .manualdesk.record_evidence import mentions, quote_record
from .timeseries import load_csv


DEFAULT_CASE = "events/investigation.json"
QUESTION_TIME = re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?")
DATE_ONLY = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclass(frozen=True)
class Asset:
    plant_id: str
    equipment_id: str

    @classmethod
    def from_record(cls, record: dict) -> "Asset":
        return cls(_identifier(record["plant_id"]), _identifier(record["equipment_id"]))


def _identifier(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("厂区、设备和事件编号必须是非空字符串。")
    return value.strip().upper()


def _source_path(root: Path, source: str) -> Path:
    relative = Path(source)
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"资料路径必须位于案例目录内：{source}。")
    return path


def _read_json(root: Path, source: str):
    return json.loads(_source_path(root, source).read_text(encoding="utf-8-sig"))


def _target(question: str, plant_id: str | None, assets: dict[Asset, dict]) -> Asset:
    matching = [asset for asset in assets if mentions(question, asset.equipment_id)]
    plants_in_question = {asset.plant_id for asset in assets if mentions(question, asset.plant_id)}
    if len(plants_in_question) > 1:
        raise ValueError("一次查询请选择一个厂区。")
    if plant_id is not None:
        plant_id = plant_id.strip().upper()
        if plants_in_question and plant_id not in plants_in_question:
            raise ValueError("问题中的厂区与 --site 指定的厂区不一致。")
    elif plants_in_question:
        plant_id = next(iter(plants_in_question))
    if plant_id is not None:
        matching = [asset for asset in matching if asset.plant_id == plant_id]
    if not matching:
        raise ValueError("案例中找不到对应厂区的设备。请在问题中写出设备位号。")
    if len(matching) != 1:
        choices = "、".join(f"{asset.plant_id} {asset.equipment_id}" for asset in matching)
        raise ValueError(f"请指定一个厂区和设备。可匹配到 {choices}。")
    return matching[0]


def _timestamp(value: str | pd.Timestamp, convention: str) -> pd.Timestamp:
    if not isinstance(value, (str, pd.Timestamp)):
        raise ValueError("案例时间须使用带日期和时间的文本。")
    time = pd.Timestamp(value)
    if pd.isna(time):
        raise ValueError("案例记录中出现缺失时间。")
    if convention == "utc":
        return time.tz_localize("UTC") if time.tzinfo is None else time.tz_convert("UTC")
    if convention != "naive_local" or time.tzinfo is not None:
        raise ValueError("时间格式与案例约定不一致。naive_local 使用同一当地时间，utc 使用 UTC。")
    return time


def _investigation_time(question: str, at: str | None, convention: str) -> pd.Timestamp | None:
    matches = QUESTION_TIME.findall(question)
    if len(matches) > 1:
        raise ValueError("一次查询可以指定一个时间点。")
    if (not matches and at is None and DATE_ONLY.search(question)) or (at is not None and DATE_ONLY.fullmatch(at)):
        raise ValueError("请提供日期和具体时间，例如 2025-01-02 11:00。")
    described = _timestamp(matches[0], convention) if matches else None
    if at is None:
        return described
    specified = _timestamp(at, convention)
    if described is not None and described != specified:
        raise ValueError("问题中的时间与 --at 指定的时间不一致。")
    return specified


def _event_evidence(root: Path, source: str, row: int, asset: Asset, event: dict, disallowed: tuple[str, ...]) -> dict:
    event_id = event["event_id"]
    evidence = {
        "event_id": event_id, "file": source, "record_number": row,
        "quote": event["description"],
    }
    if (record_file := event.get("record_file")) is not None:
        evidence["document"] = quote_record(
            _source_path(root, record_file), record_file, (asset.plant_id, asset.equipment_id, event_id),
            disallowed=disallowed,
        )
    return evidence


def investigate(root: Path, question: str, *, plant_id: str | None = None, at: str | None = None):
    """Return the linked records and an offline Plotly chart for a single asset."""
    from .timeseries_analysis import AnomalyDetection, anomaly_figure, isolation_forest

    root = root.resolve()
    case = _read_json(root, DEFAULT_CASE)
    if not isinstance(case, dict) or case.get("schema_version") != 1:
        raise ValueError("无法识别案例清单版本。")
    assets = {}
    for source in case["series_metadata"]:
        spec = _read_json(root, source)
        key = Asset.from_record(spec)
        if key in assets:
            raise ValueError(f"同一厂区设备有多条时序配置：{key.plant_id} {key.equipment_id}。")
        assets[key] = spec
    asset = _target(question, plant_id, assets)
    other_identifiers = tuple(sorted(
        {identifier for key in assets for identifier in (key.plant_id, key.equipment_id)}
        - {asset.plant_id, asset.equipment_id}
    ))
    spec = assets[asset]
    convention = spec["time_convention"]
    requested = _investigation_time(question, at, convention)
    data = load_csv(_source_path(root, spec["source"]), spec["timestamp_column"])
    data.index = pd.DatetimeIndex([_timestamp(time, convention) for time in data.index], name=data.index.name)
    if not data.index.is_unique:
        raise ValueError("一个厂区设备在同一时刻应有唯一的测量行。")
    analysis = isolation_forest(data, spec["signal_column"])

    source = case["events"]
    events_by_time = defaultdict(dict)
    event_ids = set()
    for number, event in enumerate(_read_json(root, source), start=1):
        if Asset.from_record(event) != asset:
            continue
        event_id = _identifier(event["event_id"])
        if event_id in event_ids:
            raise ValueError(f"设备 {asset.equipment_id} 的事件编号重复：{event_id}。")
        event_ids.add(event_id)
        stamp = _timestamp(event["timestamp"], convention)
        events_by_time[stamp][event_id] = (number, event)

    links = defaultdict(list)
    for item in spec.get("event_links", []):
        stamp = _timestamp(item["timestamp"], convention)
        event_id = _identifier(item["event_id"])
        if stamp not in data.index or event_id not in events_by_time.get(stamp, {}):
            raise ValueError(f"无法在本厂区设备和时间点核对测量事件编号 {event_id}。")
        if event_id in links[stamp]:
            raise ValueError(f"测量事件编号重复：{event_id}。")
        links[stamp].append(event_id)

    flagged = analysis.anomalies if requested is None else analysis.anomalies[analysis.anomalies.index == requested]
    observations = []
    for stamp, value in flagged.items():
        records = {
            event_id: _event_evidence(root, source, number, asset, event, other_identifiers)
            for event_id, (number, event) in events_by_time.get(stamp, {}).items()
        }
        explicit = links.get(stamp, [])
        observations.append({
            "timestamp": stamp.isoformat(), "value": float(value), "unit": spec["signal_unit"],
            "id_links": [records[event_id] for event_id in explicit],
            "same_time_records": [evidence for event_id, evidence in records.items() if event_id not in explicit],
        })

    manual_references = [
        quote_record(_source_path(root, manual["file"]), manual["file"],
                     (asset.plant_id, asset.equipment_id), manual.get("section"),
                     identity_section=manual.get("identity_section"), disallowed=other_identifiers)
        for manual in case.get("manuals", []) if Asset.from_record(manual) == asset
    ]
    chart = anomaly_figure(AnomalyDetection(analysis.observed, flagged))
    chart.data[0].name = "测量序列"
    chart.data[1].name = "标记异常"
    chart.update_layout(title_text=f"{asset.plant_id} · {asset.equipment_id} · {spec['signal_column']}",
                        yaxis_title=spec["signal_unit"])
    return {
        "plant_id": asset.plant_id, "equipment_id": asset.equipment_id,
        "series_source": spec["source"], "time_convention": convention,
        "requested_time": requested.isoformat() if requested is not None else None,
        "requested_measurement_present": requested in analysis.observed.index if requested is not None else None,
        "observations": observations, "manuals": manual_references,
        "note": "同一时间的记录只表示同时出现。测量单位与手册限值单位需要分别核对。",
    }, chart


def _save_result(result: dict, chart, destination: Path | None) -> Path:
    automatic = destination is None
    if automatic:
        root = Path("forgefield_runs/investigations")
        root.mkdir(parents=True, exist_ok=True)
        destination = Path(mkdtemp(prefix="case-", dir=root))
    else:
        destination.mkdir(parents=True, exist_ok=True)
    chart_path = destination / "anomalies.html"
    result_path = destination / "investigation.json"
    if chart_path.exists() or result_path.exists():
        raise FileExistsError(f"{destination} 已有联查结果，请指定新的 --destination。")
    created = []
    try:
        report = json.dumps({**result, "chart": chart_path.name}, indent=2, ensure_ascii=False) + "\n"
        for path, content in ((chart_path, chart.to_html()), (result_path, report)):
            with path.open("x", encoding="utf-8") as file:
                created.append(path)
                file.write(content)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        if automatic:
            destination.rmdir()
        raise
    return chart_path.resolve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="forgefield-investigate", description="联查异常测量、事件记录和手册。")
    parser.add_argument("question", help="可包含厂区、设备位号及时间的查询")
    parser.add_argument("--data-root", type=Path, default=Path("fixtures"), help="包含案例清单的资料目录")
    parser.add_argument("--site", help="厂区代号，例如 DEMO-A")
    parser.add_argument("--at", help="查询某个 ISO 时间点")
    parser.add_argument("--destination", type=Path, help="新的图表和联查结果目录")
    args = parser.parse_args(argv)
    try:
        result, chart = investigate(args.data_root, args.question, plant_id=args.site, at=args.at)
        output = _save_result(result, chart, args.destination)
    except ModuleNotFoundError as error:
        parser.exit(1, f"缺少依赖 {error.name}，请使用 uv sync --extra trends 安装时序工具。\n")
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"联查失败：{error}\n")

    print(f"{result['plant_id']} / {result['equipment_id']}")
    if result["requested_measurement_present"] is False:
        print("所查时间没有有效测量值。")
    elif not result["observations"]:
        print("所查范围内未标记异常。")
    for point in result["observations"]:
        print(f"{point['timestamp']}  {point['value']:g} {point['unit']}")
        if not (point["id_links"] or point["same_time_records"]):
            print("  尚无对应记录。")
        for field, label in (("id_links", "按编号关联"), ("same_time_records", "同时间记录")):
            for item in point[field]:
                print(f"  {label}  {item['event_id']}  {item['quote']} ({item['file']} 第 {item['record_number']} 条)")
                if "document" in item:
                    doc = item["document"]
                    print(f"    文档 {doc['file']} 第 {doc['start_line']}–{doc['end_line']} 行")
    for manual in result["manuals"]:
        print(f"手册  {manual['file']} 第 {manual['start_line']}–{manual['end_line']} 行")
        print(manual["quote"])
    print(result["note"])
    print(f"异常曲线  {output}")
    print(f"联查结果  {output.with_name('investigation.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
