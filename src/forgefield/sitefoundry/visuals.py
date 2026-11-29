from __future__ import annotations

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
    crusher = next(e.tag for e in run.equipment if e.kind == "CRUSH")
    furnace = next(e.tag for e in run.equipment if e.kind == "EAF")
    silo = run.equipment_tag("YRD", "SILO")
    conveyor = run.equipment_tag("YRD", "CONV")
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
        (6.25, 4.3, conveyor), (6.5, 5.2, "Illustrative weight transmitter"),
    ):
        chart.text(x, y, label, ha="center", va="center", fontsize=8)

    path = run.path(FOLDER, f"{run.code}-flow-overview-{date}.pdf")
    with BytesIO() as image:
        figure.savefig(image, format="png", bbox_inches="tight", backend="agg")
        image.seek(0)
        write_pdf(run, path, [
            text(f"Material Intake Flow Overview - {run.code}", "h1"),
            Spacer(1, 12), PDFImage(image, width=440, height=320),
            text(f"Figure 1: Simplified Process Flow Diagram for {silo} -> {crusher} -> {furnace}.", "Italic"),
        ])
    run.add_file(path, "Simplified P&ID/PFD for the Feed Yard.", date,
                 tags=[silo, crusher, furnace, conveyor])


def _write_console_view(run: SiteRun, equipment: Equipment) -> None:
    now = run.as_of
    tag = equipment.tag
    equipment_alarms = [row for row in run.alarms if row["EquipmentTag"] == tag]
    equipment_orders = [row for row in run.maintenance if row["EquipmentTag"] == tag]
    statuses = ["RUNNING", "IDLE"]
    if equipment_alarms:
        statuses.append("ALARM")
    if equipment_orders:
        statuses.append("MAINTENANCE")
    status = run.rng.choice(statuses)
    measurements = [f"{sensor}: {value:.1f} {unit}" for sensor, value, unit in run.latest_telemetry[tag]]
    content = [
        f"Equipment: {tag} ({equipment.name})", f"Timestamp: {now:%Y-%m-%d %H:%M:%S}",
        "--- Key Parameters ---", *measurements, f"Status: {status}", "--- Alarms ---",
    ]
    links: dict[str, list[str]] = {"ActiveAlarmID": [], "MWO_ID": []}
    if status == "ALARM":
        alarm = run.rng.choice(equipment_alarms)
        identifier = alarm["AlarmID"]
        content.extend([f"Active Alarm ID: {identifier}", f"Alarm Type: {alarm['AlarmType']}"])
        links["ActiveAlarmID"].append(identifier)
    elif status == "MAINTENANCE":
        order = run.rng.choice(equipment_orders)["MWO_ID"]
        content.append(f"Under Maintenance (Service order: {order})")
        links["MWO_ID"].append(order)
    else:
        content.append("Active Alarms: None")
    path = run.path(FOLDER, f"{tag}-console-view-{now:%Y%m%d%H%M%S}.png")
    _draw_card(path, f"{tag} Equipment Console - {now:%H:%M:%S}", content)
    run.add_file(path, f"Simulated operator console for {tag}.", f"{now:%Y-%m-%d %H:%M:%S}", tags=[tag], links=links)


def write_site_views(run: SiteRun) -> None:
    date = f"{run.as_of:%Y%m%d}"
    _write_flow_overview(run, date)
    equipment = run.equipment
    for item in run.rng.sample(equipment, min(3, len(equipment))):
        _write_console_view(run, item)

    area = run.rng.choice(list(run.site.areas))
    order = run.rng.choice(run.maintenance)["MWO_ID"]
    inspector = run.rng.choice(("Shift Supervisor", "Safety Officer"))
    gas_cleaner = next(e.tag for e in run.equipment if e.kind == "GASCLN")
    gas_sensor = sensor_tag(gas_cleaner, "A")
    path = run.path(FOLDER, f"{run.code}-inspection-card-{date}.png")
    _draw_card(path, "Shift Inspection Card", [
        f"DAILY SAFETY INSPECTION - {run.code}", f"Date: {date}",
        f"Inspector: {inspector}", f"Area: {run.site.areas[area]} ({area})", "---",
        "[X] Emergency exits clear", f"[X] Fire extinguishers checked (Tag: FE-{area}-01)",
        f"[ ] PPE stock levels adequate (Action: Restock gloves - Ref: {order.rsplit('-', 1)[-1]})",
        "[X] Walkways clear of obstructions", f"[X] Gas detection system online (Tag: {gas_sensor})",
    ])
    run.add_file(path, f"Daily safety inspection checklist for area {area}.", date, links={"MWO_ID": [order]})
