from __future__ import annotations

import random
from datetime import datetime
from io import BytesIO
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Circle, Polygon, Rectangle
from PIL import Image, ImageDraw, ImageFont
from reportlab.platypus import Image as PDFImage
from reportlab.platypus import Spacer

from .model import Equipment, SiteRun, sensor_tag
from .reports import text, write_pdf


FOLDER = "site_views"


def _draw_card(path: Path, title: str, lines: list[str]) -> None:
    fonts = (
        Path("C:/Windows/Fonts/arial.ttf"), Path("/Library/Fonts/Arial.ttf"),
        Path("/usr/share/fonts/truetype/msttcorefonts/arial.ttf"),
    )
    font_path = next((str(path) for path in fonts if path.is_file()), "DejaVuSans.ttf")
    try:
        title_font = ImageFont.truetype(font_path, 24)
        content_font = ImageFont.truetype(font_path, 16)
    except OSError:
        title_font = ImageFont.load_default()
        content_font = title_font

    image = Image.new("RGB", (800, 600), color=(230, 230, 230))
    draw = ImageDraw.Draw(image)
    left, _, right, _ = draw.textbbox((0, 0), title, font=title_font)
    draw.text(((800 - right + left) / 2, 20), title, font=title_font, fill="black")
    for row, line in enumerate(lines):
        draw.text((30, 80 + row * 25), line, font=content_font, fill="black")
    draw.rectangle([(10, 10), (790, 590)], outline=(50, 50, 50), width=2)
    image.save(path)


def _write_flow_overview(run: SiteRun, date: str) -> None:
    crusher = next(e.tag for e in run.equipment if e.kind == "Crusher")
    furnace = next(e.tag for e in run.equipment if e.kind == "EAF")
    silo = run.equipment_tag("YRD", "SILO")
    conveyor = run.equipment_tag("YRD", "CONV")
    weight = sensor_tag(conveyor, "W")
    figure = Figure(figsize=(7, 5))
    chart = figure.subplots()
    chart.set(xlim=(0, 10), ylim=(0, 7), xticks=[], yticks=[],
              title=f"{run.code} Material Intake Flow")
    chart.add_patch(Rectangle((1, 3), 2, 3, edgecolor="black", facecolor="lightgray"))
    chart.add_patch(Polygon(((3.5, 4.5), (4.5, 5.5), (5.5, 4.5), (4.5, 3.5)),
                            edgecolor="black", facecolor="lightblue"))
    chart.add_patch(Circle((8, 4.5), 1, edgecolor="black", facecolor="orange"))
    chart.add_patch(Circle((6.5, 4.8), 0.2, edgecolor="green", facecolor="white"))
    chart.plot([2, 3.5], [3.5, 4.5], "k-", linewidth=2)
    chart.plot([5.5, 7], [4.5, 4.5], "k-", linewidth=2)
    for x, y, label in (
        (2, 4.5, f"{silo}\n(Ore)"), (4.5, 4.5, crusher), (8, 4.5, furnace),
        (6.25, 4.3, conveyor), (6.5, 5.2, weight),
    ):
        chart.text(x, y, label, ha="center", va="center", fontsize=8)

    path = run.path(FOLDER, f"{run.code}-flow-overview-{date}.pdf")
    with BytesIO() as image:
        figure.savefig(image, format="png", bbox_inches="tight", backend="agg")
        image.seek(0)
        write_pdf(path, [
            text(f"Material Intake Flow Overview - {run.code}", "h1"),
            Spacer(1, 12), PDFImage(image, width=440, height=320),
            text(f"Figure 1: Simplified Process Flow Diagram for {silo} -> {crusher} -> {furnace}.", "Italic"),
        ])
    run.add_file(path, "Simplified P&ID/PFD for the Feed Yard.", date,
                 tags=[silo, crusher, furnace, conveyor, weight])


def _hmi_measurements(equipment: Equipment) -> list[str]:
    tag = equipment.tag
    values = []
    match equipment.kind:
        case "EAF":
            values = [
                ("TE", 1, str(random.randint(1450, 1600)), "°C"),
                ("W", 1, f"{random.uniform(20, 30):.1f}", "MW"),
                ("P", 1, f"{random.uniform(95, 115):.0f}", "kPa"),
            ]
        case "Crusher":
            values = [
                ("W", 1, f"{random.uniform(80, 120):.1f}", "t/h"),
                ("W", 2, f"{random.uniform(15, 25):.1f}", "MW"),
                ("V", 1, f"{random.uniform(2, 8):.1f}", "mm/s"),
            ]
        case "Refinery":
            values = [
                ("TE", 1, str(random.randint(1550, 1650)), "°C"),
                ("F", 1, f"{random.uniform(450, 550):.0f}", "Nm³/h"),
            ]
        case "Boiler":
            values = [
                ("TE", 1, str(random.randint(380, 420)), "°C"),
                ("P", 1, f"{random.uniform(100, 120):.0f}", "kPa"),
                ("L", 1, f"{random.uniform(60, 90):.0f}", "%"),
            ]
    return [f"{sensor_tag(tag, key, index)}: {value} {unit}" for key, index, value, unit in values]


def _write_console_view(run: SiteRun, equipment: Equipment) -> None:
    now = datetime.now()
    tag = equipment.tag
    status = random.choice(("RUNNING", "IDLE", "ALARM", "MAINTENANCE"))
    content = [
        f"Equipment: {tag} ({equipment.kind})", f"Timestamp: {now:%Y-%m-%d %H:%M:%S}",
        "--- Key Parameters ---", *_hmi_measurements(equipment), f"Status: {status}", "--- Alarms ---",
    ]
    links: dict[str, list[str]] = {"ActiveAlarmID": [], "MWO_ID": []}
    if status == "ALARM":
        alarm = random.choice(run.alarms)["AlarmID"]
        kind = random.choice(("Temp High", "Pressure Low", "Overload", "Vibration High"))
        content.extend([f"Active Alarm ID: {alarm.rsplit('-', 1)[-1]}", f"Alarm Type: {kind}"])
        links["ActiveAlarmID"].append(alarm)
    elif status == "MAINTENANCE":
        order = random.choice(run.maintenance)["MWO_ID"]
        content.append(f"Under Maintenance (Service order: {order.rsplit('-', 1)[-1]})")
        links["MWO_ID"].append(order)
    else:
        content.append("Active Alarms: None")
    path = run.path(FOLDER, f"{tag}-console-view-{now:%Y%m%d%H%M%S}.png")
    _draw_card(path, f"{tag} Equipment Console - {now:%H:%M:%S}", content)
    run.add_file(path, f"Simulated operator console for {tag}.", f"{now:%Y-%m-%d %H:%M:%S}", tags=[tag], links=links)


def write_site_views(run: SiteRun) -> None:
    date = f"{datetime.now():%Y%m%d}"
    _write_flow_overview(run, date)
    equipment = [e for e in run.equipment if e.kind in ("EAF", "Crusher", "Refinery", "Boiler")]
    for item in random.sample(equipment, min(3, len(equipment))):
        _write_console_view(run, item)

    area = random.choice(list(run.site.areas))
    order = random.choice(run.maintenance)["MWO_ID"]
    inspector = random.choice(("Shift Supervisor", "Safety Officer"))
    gas_sensor = sensor_tag(f"{run.code}-{area}-AREA", "A")
    path = run.path(FOLDER, f"{run.code}-inspection-card-{date}.png")
    _draw_card(path, "Shift Inspection Card", [
        f"DAILY SAFETY INSPECTION - {run.code}", f"Date: {date}",
        f"Inspector: {inspector}", f"Area: {run.site.areas[area]} ({area})", "---",
        "[X] Emergency exits clear", f"[X] Fire extinguishers checked (Tag: FE-{area}-01)",
        f"[ ] PPE stock levels adequate (Action: Restock gloves - Ref: {order.rsplit('-', 1)[-1]})",
        "[X] Walkways clear of obstructions", f"[X] Gas detection system online (Tag: {gas_sensor})",
    ])
    run.add_file(path, f"Daily safety inspection checklist for area {area}.", date, links={"MWO_ID": [order]})
