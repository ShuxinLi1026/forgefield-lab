from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from random import Random
from xml.sax.saxutils import escape

from docx import Document
from pptx import Presentation
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .model import AREA_NAMES, HAZARDS, ROLES, Record, SiteRun, sensor_tag
from .records import TIME_FORMAT, write_excel


_PDF_STYLES = getSampleStyleSheet()
_SUPERVISORS = ("Shift Supervisor", "Safety Officer")


def text(value: str, style: str = "Normal") -> Paragraph:
    return Paragraph(escape(value), _PDF_STYLES[style])


def write_pdf(run: SiteRun, path: Path, story: list) -> None:
    def canvas_at_reference(*args, **kwargs) -> Canvas:
        canvas = Canvas(*args, **kwargs)
        canvas.setDateFormatter(lambda *_: f"D:{run.as_of:%Y%m%d%H%M%S}Z")
        return canvas

    SimpleDocTemplate(str(path), pagesize=letter, invariant=True).build(story, canvasmaker=canvas_at_reference)


def _table(rows: list[list[str]], header=colors.grey, body=colors.beige) -> Table:
    table = Table(rows, hAlign="CENTER")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), header),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 12),
        ("BACKGROUND", (0, 1), (-1, -1), body),
        ("GRID", (0, 0), (-1, -1), 1, colors.black),
    ]))
    return table


def _lab_composition(alloy: str, rng: Random) -> dict[str, float]:
    result = {
        "Mn": round(rng.uniform(64, 79) * rng.uniform(0.98, 1.02), 2),
        "Si": round(rng.uniform(13, 21) * rng.uniform(0.95, 1.05), 2)
        if "SiMn" in alloy else round(rng.uniform(0.4, 1.6) * rng.uniform(0.8, 1.2), 2),
        "C": round(rng.uniform(6, 7.8) * rng.uniform(0.98, 1.02), 2)
        if "HC" in alloy else round(rng.uniform(1, 2.5) * rng.uniform(0.9, 1.1), 2),
        "P": round(rng.uniform(0.05, 0.35) * rng.uniform(0.8, 1.2), 3),
        "S": round(rng.uniform(0.005, 0.05) * rng.uniform(0.7, 1.3), 3),
    }
    result["Fe"] = max(0, round(100 - sum(result.values()), 2))
    return {f"{element}_pct": value for element, value in result.items()}


def write_assay_certificates(run: SiteRun) -> None:
    if not run.batches:
        return
    end = run.as_of
    month = f"{end:%Y%m}"
    count = len(run.batches)
    records = []
    for index, batch in enumerate(run.batches, start=1):
        date = min(datetime.fromisoformat(batch["Date"]).date() + timedelta(days=run.rng.randint(0, 2)), end.date())
        records.append({
            "LabAnalysisID": f"ASY-{run.code}-{date:%Y%m%d}-{index:03d}",
            "AnalysisDate": f"{date:%Y-%m-%d}", "ProductionBatchID": batch["BatchID"],
            **_lab_composition(batch["AlloyType"], run.rng),
            "Analyst": run.rng.choice(("Lab Analyst", "Shift Supervisor")),
        })

    path = run.path("assay", f"{run.code}-assay-sheet-{month}.xlsx")
    write_excel(path, records)
    run.add_file(path, f"Lab analysis results for production batches in {month}.", month,
                 links={"ProductionBatchID": [row["ProductionBatchID"] for row in records]})

    for row in run.rng.sample(records, min(5, count)):
        batch_id, when = row["ProductionBatchID"], row["AnalysisDate"]
        path = run.path("assay", f"{batch_id}-assay-certificate-{when}.pdf")
        composition = [["Element", "Result (%)"]]
        composition.extend([key[:-4], f"{value:.3f}"] for key, value in row.items() if key.endswith("_pct"))
        write_pdf(run, path, [
            text(f"Assay Certificate - {run.site.name}", "h1"), Spacer(1, 12),
            text(f"Assay ID: {row['LabAnalysisID']}"),
            text(f"Production Batch ID: {batch_id}"), text(f"Analysis Date: {when}"),
            text(f"Analyst: {row['Analyst']}"), Spacer(1, 12),
            text("Chemical Composition (% by weight):", "h3"), _table(composition),
            Spacer(1, 24), text("--- End of Report ---"),
        ])
        run.add_file(path, f"Certificate of Analysis for Batch {batch_id}.", when,
                     links={"ProductionBatchID": [batch_id]})


def _short(id_value: str) -> str:
    return id_value.rsplit("-", 1)[-1]


def write_production_digest(run: SiteRun) -> None:
    now = run.as_of
    month = f"{now:%B %Y}"
    # The reference's monthly report includes records since the first day of
    # the previous month. Its nominal 30-day argument is unused.
    start = (now.replace(day=1) - timedelta(days=1)).replace(day=1)
    batches = [row for row in run.batches if datetime.fromisoformat(row["Date"]) >= start]
    downtime = [row for row in run.downtime if datetime.strptime(row["StartTime"], TIME_FORMAT) >= start]
    maintenance = [row for row in run.maintenance if datetime.fromisoformat(row["Date"]) >= start]
    total_hours = sum(row["DurationHours"] for row in downtime)
    maintenance_cost = sum(row["Cost"] for row in maintenance)
    ratios = [row["Energy_kWh"] / row["TapWeight_tons"] for row in batches if row["TapWeight_tons"] > 0]
    average_energy = sum(ratios) / len(ratios) if ratios else 0
    doc = Document()
    doc.add_heading(f"{run.site.name} - Production Digest - {month}", level=1)
    doc.add_paragraph(f"Report Date: {now:%Y-%m-%d}")
    doc.add_paragraph(f"Site Code: {run.code}")
    doc.add_heading("1. Executive Summary", level=2)
    alarm = run.rng.choice(run.alarms)["AlarmID"]
    order = run.rng.choice(run.maintenance)["MWO_ID"]
    doc.add_paragraph(
        f"Production for {month} yielded {len(batches)} batches. "
        f"Avg Energy Consumption ~{average_energy:.0f} kWh/ton. "
        f"Total recorded equipment downtime was {total_hours:.1f} hours. "
        f"Maintenance activities cost approx ${maintenance_cost:,.2f}. "
        f"Significant maintenance included service order {order}. Notable alarms included {alarm}."
    )

    doc.add_heading("2. Production Figures", level=2)
    if batches:
        groups = defaultdict(list)
        for row in batches:
            groups[row["AlloyType"]].append(row)
        table = doc.add_table(rows=1, cols=4)
        table.style = "Table Grid"
        for cell, name in zip(table.rows[0].cells, ("Alloy", "Batches", "Actual (tons)", "Avg Energy (kWh/ton)")):
            cell.text = name
        for alloy, rows in groups.items():
            tons = sum(row["TapWeight_tons"] for row in rows)
            energy = sum(row["Energy_kWh"] for row in rows)
            for cell, value in zip(table.add_row().cells, (alloy, str(len(rows)), f"{tons:.1f}", f"{energy / tons:.0f}")):
                cell.text = value
    else:
        doc.add_paragraph("No production batches recorded for this period.")

    recent_downtime = sorted(
        (row for row in downtime if row["DurationHours"] > 4),
        key=lambda row: row["DurationHours"], reverse=True,
    )[:5]
    doc.add_heading("3. Major Downtime Events (>4h)", level=2)
    for row in recent_downtime:
        doc.add_paragraph(
            f"ID: {_short(row['DowntimeID'])}, Equip: {row['EquipmentTag']}, "
            f"Dur: {row['DurationHours']}h, Reason: {row['Reason']}"
            + _references(row, ("TriggeringAlarmID", "Alarm"), ("RelatedMWO_ID", "Service order")),
            style="List Bullet",
        )
    if not recent_downtime:
        doc.add_paragraph("No significant downtime events (>4 hours) recorded.")

    recent_maintenance = sorted(
        (row for row in maintenance if row["Cost"] > 1000 or row["MaintenanceType"] == "Breakdown"),
        key=lambda row: row["Cost"], reverse=True,
    )[:5]
    doc.add_heading("4. Key Maintenance Activities (Cost > $1k or Breakdown)", level=2)
    for row in recent_maintenance:
        doc.add_paragraph(
            f"Service order: {_short(row['MWO_ID'])}, Equip: {row['EquipmentTag']}, "
            f"Type: {row['MaintenanceType']}, Cost: ${row['Cost']:.0f}"
            + _references(row, ("TriggeringAlarmID", "Alarm"), ("RelatedDowntimeID", "Downtime")),
            style="List Bullet",
        )
    if not recent_maintenance:
        doc.add_paragraph("No high-cost or breakdown maintenance recorded.")

    doc.add_heading("5. Financial Summary (Simplified)", level=2)
    energy_cost = average_energy * sum(row["TapWeight_tons"] for row in batches) * run.rng.uniform(0.05, 0.15)
    doc.add_paragraph(f"Estimated Energy Cost: ${energy_cost:,.0f}")
    doc.add_paragraph(f"Total Maintenance Cost: ${maintenance_cost:,.2f}")
    doc.add_paragraph(f"Raw Material Cost (Est.): ${run.rng.randint(500000, 1000000):,.2f}")
    path = run.path("operations_docs", f"{run.code}-production-digest-{now:%Y_%m}.docx")
    doc.save(str(path))
    run.add_file(path, f"Monthly production report for {month}.", f"{now:%Y_%m}", links={
        "BatchID": [row["BatchID"] for row in batches],
        "DowntimeID": [row["DowntimeID"] for row in recent_downtime],
        "MWO_ID": list(dict.fromkeys([order, *(row["MWO_ID"] for row in recent_maintenance)])),
        "AlarmID": [alarm],
    })


def _references(row: Record, *fields: tuple[str, str]) -> str:
    return "".join(f" ({label}: {_short(row[key])})" for key, label in fields if row.get(key))


def write_emissions_digests(run: SiteRun, months: int = 3) -> None:
    now = run.as_of
    gas_cleaner = next(e.tag for e in run.equipment if e.kind == "GASCLN")
    for index in range(months):
        period = now - timedelta(days=index * 30)
        period_code = f"{period:%Y_%m}"
        emissions = [
            ["Parameter", "Value", "Unit", "Limit", "Compliance"],
            ["CO2 eq.", f"{run.rng.randint(5000, 15000):,}", "tons/month", "N/A", "N/A"],
            ["SOx", f"{run.rng.uniform(10, 50):.1f}", "tons/month", "60", "Compliant"],
            ["NOx", f"{run.rng.uniform(5, 25):.1f}", "tons/month", "30", "Compliant"],
            ["Dust (Stack)", f"{run.rng.uniform(0.5, 5):.2f}", "tons/month", "5.0",
             "Compliant" if run.rng.random() > 0.05 else "Action Required"],
            ["Dust (Fugitive)", f"{run.rng.uniform(1, 10):.1f}", "tons/month", "N/A", "Monitored"],
        ]
        slag = f"Processed via {run.code}-RES-PROC1" if "RES" in run.site.areas else "Partially reused/sold"
        path = run.path("emissions", f"{run.code}-emissions-digest-{period:%Y-%m-%d}.pdf")
        write_pdf(run, path, [
            text(f"Emissions and Resource Digest - {run.site.name}", "h1"),
            text(f"Period: {period:%B %Y}", "h2"), text(f"Report Date: {now:%Y-%m-%d}"),
            Spacer(1, 12), text("1. Emissions Summary (Estimated)", "h3"),
            text(f"Stack emissions monitored via sensors on {gas_cleaner}", "Italic"),
            _table(emissions, colors.darkgreen, colors.lightgrey),
            Spacer(1, 12), text("2. Water Usage & Discharge", "h3"),
            text(f"Total Water Intake: {run.rng.randint(10000, 50000):,} m³/month"),
            text(f"Discharge Volume: {run.rng.randint(8000, 45000):,} m³/month"),
            text(f"Discharge Quality: Meets permit requirements (Ref: Permit {run.code}-WQ-101)"),
            Spacer(1, 12), text("3. Waste Management", "h3"),
            text(f"Slag Produced: {run.rng.randint(1500, 4000):,} tons/month ({slag})"),
            text(f"Hazardous Waste Disposed: {run.rng.uniform(1, 5):.1f} tons/month (Manifest ID: WST-{run.code}-{period_code})"),
            text(f"Recycled Materials: {run.rng.uniform(10, 50):.1f} tons/month (Cardboard, Scrap Metal)"),
        ])
        run.add_file(path, f"Monthly environmental summary report for {period:%B %Y}.", period_code, tags=[gas_cleaner])


def write_incident_files(run: SiteRun, days: int = 90) -> None:
    start = run.as_of - timedelta(days=days)
    incident_types = (
        "Near Miss", "First Aid Injury", "Medical Treatment Injury", "Lost Time Injury",
        "Property Damage", "Environmental Spill",
    )
    for _ in range(run.rng.randint(10, 25)):
        incident_id = run.event_id("HSE")
        date = start + timedelta(days=run.rng.randrange(days), hours=run.rng.randint(6, 20))
        kind = run.rng.choice(incident_types)
        severities = ["Minor", "Moderate", "Serious"]
        if kind == "Near Miss":
            severities = ["Minor"]
        elif "Injury" not in kind:
            severities.append("Major")
        severity = run.rng.choice(severities)
        area = run.rng.choice(list(run.site.areas))
        location = f"{run.site.areas[area]} Area"
        local_equipment = [item.tag for item in run.equipment if item.tag.split("-")[1] == area]
        tag = run.rng.choice(local_equipment) if local_equipment and run.rng.random() < 0.7 else "N/A"
        people = ", ".join(run.rng.choices(ROLES, k=run.rng.randint(1, 3)))
        hazard = run.rng.choice(HAZARDS)
        reporter = run.rng.choice(_SUPERVISORS)
        description = f"Incident Type: {kind}. Severity: {severity}. Hazard: {hazard}."
        if kind == "Near Miss":
            description += f" Personnel [{people}] narrowly avoided the hazard near {tag} in {location}."
        elif "Injury" in kind:
            description += f" Personnel sustained an injury while working near {tag}."
            if severity == "Serious":
                description += " Medical transport required."
        elif kind == "Property Damage":
            description += f" Damage to {tag}. Estimated cost: ${run.rng.randint(500, 50000)}."
        elif kind == "Environmental Spill":
            material = run.rng.choice(("hydraulic oil", "lubricant", "process water"))
            description += f" Spill of {material} near {tag}. Contained and cleaned up."

        actions = ["Area secured.", "First aid administered."] if "Injury" in kind else ["Area inspected."]
        links = {}
        if severity in ("Serious", "Major") or kind == "Property Damage":
            actions.append("Equipment shut down for inspection.")
            orders = [row["MWO_ID"] for row in run.maintenance if row["EquipmentTag"] == tag]
            if orders:
                action_id = run.rng.choice(orders)
                actions.append(f"See service history record {action_id}.")
                links["MWO_ID"] = [action_id]
        if severity in ("Serious", "Major"):
            actions.append("Incident escalated for review.")

        doc = Document()
        doc.add_heading(f"Safety Incident File - {run.site.name}", level=1)
        doc.add_paragraph().add_run(f"Incident ID: {incident_id}").bold = True
        for label, value in (
            ("Date & Time", f"{date:%Y-%m-%d %H:%M}"), ("Location", f"{location} (Area: {area})"),
            ("Equipment Involved", tag), ("Incident Type", kind), ("Severity", severity),
            ("Personnel Involved", people), ("Reported By", reporter),
        ):
            doc.add_paragraph(f"{label}: {value}")
        doc.add_heading("Incident Description", level=2)
        doc.add_paragraph(description)
        doc.add_heading("Immediate Actions Taken", level=2)
        for action in actions:
            doc.add_paragraph(action, style="List Bullet")
        doc.add_heading("Potential Contributing Factors (Initial)", level=2)
        factors = ("Human error", "Equipment malfunction", "Procedure not followed", "Inadequate PPE", "Poor housekeeping")
        doc.add_paragraph(run.rng.choice(factors), style="List Bullet")
        if run.rng.random() > 0.5:
            second_factor = run.rng.choice(("Lack of training", "Communication issue", "Design flaw", "External factor"))
            doc.add_paragraph(second_factor, style="List Bullet")

        path = run.path("incident_files", f"{incident_id}-incident-file.docx")
        doc.save(str(path))
        run.add_file(path, f"Safety Incident Report for {kind} ({severity}).", f"{date:%Y-%m-%d}",
                     tags=[] if tag == "N/A" else [tag], links=links)
        run.incidents.append({
            "IncidentID": incident_id, "Severity": severity, "EquipmentTag": tag,
            "Date": f"{date:%Y-%m-%d}", "Description": description, **links,
        })


_WORK_INSTRUCTION_TEMPLATES = (
    (
        "Furnace Operator", "EAF Tapping", "MLT", "EAF", "TAP-101",
        ("Molten metal splash", "High temperature", "Radiant heat"),
        (
            "Verify furnace temperature ({TE_SENSOR}) and the pre-tap analysis.",
            "Confirm the ladle and PPE are ready before proceeding.",
            "Clear the work area and follow the approved tapping sequence.",
            "Monitor metal flow into the ladle and confirm the tap-hole is closed.",
            "Take a ladle sample (Ref Lab Instruction MET-302).",
        ),
    ),
    (
        "Maintenance Technician", "Crusher Bearing Lubrication", "YRD", "CRUSH", "LUB-203",
        ("Moving machinery", "Pinch points", "Stored energy"),
        (
            "Perform Lock-Out/Tag-Out (LOTO) on {EQUIP_TAG}.",
            "Clean grease fittings and use the specified lubricant.",
            "Check for leaks or excess grease and clean up spills.",
            "Restore operation under the approved LOTO procedure.",
        ),
    ),
    (
        "Lab Analyst", "Metal Sample Preparation", "QA", "ASSAY-EQUIP", "MET-302",
        ("Sharp edges", "Hot metal", "Dust inhalation", "Noise"),
        (
            "Receive ladle sample (Ref Batch {BATCH_ID}).", "Allow the sample to cool.",
            "Cut and grind the sample to prepare the surface.",
            "Analyze it using a spectrometer (Ref Instruction MET-305).",
            "Record results against the batch ID in LIMS.",
        ),
    ),
    (
        "Refinery Operator", "Starting Oxygen Lance", "RFL", "REF", "OXY-401",
        ("Molten metal ejection", "High pressure gas", "Lance failure"),
        (
            "Verify lance position and cooling water flow.",
            "Check the approved oxygen pressure and flow setpoints.",
            "Monitor lance condition and bath reaction according to plant procedures.",
            "Review simulated process target Si: {SI_TARGET}%.",
        ),
    ),
    (
        "Electrician", "Electrode Slipping", "MLT", "EAF", "ELD-502",
        ("Electrical shock", "Falling objects (electrode)", "Hydraulic pressure release"),
        (
            "Coordinate with the furnace operator and isolate the equipment.",
            "Verify controls on the electrode holder and clamp system.",
            "Follow the approved procedure to adjust position and secure the clamps.",
            "Confirm electrode position and electrical contact.",
        ),
    ),
)


def write_work_instructions(run: SiteRun) -> None:
    now = run.as_of
    revisions: dict[str, set[str]] = defaultdict(set)
    for _ in range(run.rng.randint(5, 8)):
        role, task, area, kind, suffix, hazards, steps = run.rng.choice(_WORK_INSTRUCTION_TEMPLATES)
        options = [equipment.tag for equipment in run.equipment if equipment.kind == kind and equipment.tag.split("-")[1] == area]
        tag = run.rng.choice(options) if options else run.equipment_tag(area, kind)
        document_id = f"WI-{run.code}-{area}-{suffix}"
        revision = run.rng.choice([
            f"{major}.{minor}" for major in range(1, 6) for minor in range(10)
            if f"{major}.{minor}" not in revisions[document_id]
        ])
        revisions[document_id].add(revision)
        date = now - timedelta(days=run.rng.randint(30, 365))
        task_location = AREA_NAMES[area] if kind == "ASSAY-EQUIP" else tag
        ppe = run.rng.choice(("Standard PPE", "Heat resistant PPE", "Aluminized Suit", "Chemical resistant gloves"))
        story = [
            text(f"ForgeField Work Instruction - {run.site.name}", "h1"),
            text(f"Task: {task} ({task_location})", "h2"),
            text(f"Document ID: {document_id} Rev {revision}"), text(f"Effective Date: {date:%Y-%m-%d}"),
            text(f"Applies To: {role}"), Spacer(1, 12), text("1. Purpose:", "h3"),
            text(f"To define the standard procedure for safely performing '{task}'."),
            text("2. Scope:", "h3"), text(f"Applies to all {role}s in the {AREA_NAMES[area]} ({area})."),
            text("3. Safety Precautions:", "h3"), text(f"Required PPE: {ppe}"),
            *(text(f"Hazard: {hazard}") for hazard in hazards),
        ]
        if "(LOTO)" in steps[0]:
            story.append(text(f"Lock-Out/Tag-Out required on {tag}."))
        story.append(text("4. Procedure Steps:", "h3"))
        batch_id = None
        for index, step in enumerate(steps, start=1):
            if "{BATCH_ID}" in step:
                batch_id = run.rng.choice(run.batches)["BatchID"]
                step = step.replace("{BATCH_ID}", batch_id)
            if "{SI_TARGET}" in step:
                step = step.replace("{SI_TARGET}", f"{run.rng.uniform(0.5, 1.5)}")
            step = step.replace("{EQUIP_TAG}", tag).replace("{TE_SENSOR}", sensor_tag(tag, "TE"))
            story.append(text(f"4.{index}. {step}"))

        story.extend([Spacer(1, 12), text("5. Related Documents:", "h3"), text("General Site Safety Rules (SAFE-SITE-100)")])
        if "(LOTO)" in steps[0]:
            story.append(text("Energy Isolation Procedure (SAFE-ENERGY-110)"))
        if any("MET-302" in step for step in steps):
            story.append(text(f"Lab Sample Preparation Instruction (WI-{run.code}-QA-MET-302)"))
        if any("MET-305" in step for step in steps):
            story.append(text(f"Spectrometer Operation Instruction (WI-{run.code}-QA-MET-305)"))
        task_slug = "-".join(task.lower().split())
        path = run.path("operations_docs", f"{document_id}-v{revision}-{task_slug}.pdf")
        write_pdf(run, path, story)
        run.add_file(path, f"Work instruction for {role} performing {task}.", f"{date:%Y-%m-%d}",
                     tags=[] if kind == "ASSAY-EQUIP" else [tag],
                     links={"BatchID": [batch_id]} if batch_id else {})


def write_event_reviews(run: SiteRun, days: int = 90) -> None:
    now = run.as_of
    triggers = [
        row["IncidentID"] for row in run.incidents
        if row["Severity"] in ("Serious", "Major") and row["EquipmentTag"] != "N/A"
    ]
    triggers.extend(
        row["DowntimeID"] for row in run.downtime if row["DurationHours"] > 24 and run.rng.random() < 0.6
    )
    triggers.extend(
        row["MWO_ID"] for row in run.maintenance
        if (row["Cost"] > 5000 or row["MaintenanceType"] == "Breakdown") and run.rng.random() < 0.5
    )
    for trigger in run.rng.sample(triggers, min(len(triggers), run.rng.randint(5, 10))):
        description, date, tag, links = _review_context(run, trigger)
        earliest_analysis = max(now.date() - timedelta(days=days // 2), datetime.fromisoformat(date).date())
        analysis_date = earliest_analysis + timedelta(days=run.rng.randint(0, max(0, (now.date() - earliest_analysis).days)))
        review_id = run.event_id("REV")
        method = run.rng.choice(("5 Whys", "Fishbone (Ishikawa)", "Fault Tree Analysis (Simplified Text)"))
        lead = run.rng.choice(_SUPERVISORS)
        members = run.rng.sample([role for role in ROLES if role != lead], run.rng.randint(2, 4))
        factors = [
            run.rng.choice(("Component failure", "Incorrect operation", "External factor")),
            run.rng.choice(("Lack of maintenance", "Inadequate training", "Poor design")),
            run.rng.choice(("Resource constraints", "Procedure not updated", "Complacency")),
            run.rng.choice(("Budget cuts", "Management oversight", "Process change ignored")),
            run.rng.choice(HAZARDS),
        ]
        root_cause = run.rng.choice(("Lack of communication", "Insufficient review process", "Systemic issue"))
        actions = [
            f"Update WI-{run.code}-{tag.split('-')[1]}-{run.rng.choice(('TAP', 'LUB', 'ELD'))}-XXX",
            f"Conduct refresher training for {run.rng.choice(ROLES)}s",
            f"Introduce an enhanced pre-use checklist for {tag}",
            f"Review maintenance schedule for {tag.split('-')[2]}",
            f"Assign responsibility: {run.rng.choice(members)} by {analysis_date + timedelta(days=30):%Y-%m-%d}",
        ]

        doc = Document()
        doc.add_heading(f"Causal Event Review - {run.site.name}", level=1)
        doc.add_paragraph().add_run(f"Event Review ID: {review_id}").bold = True
        for label, value in (
            ("Date of Analysis", f"{analysis_date:%Y-%m-%d}"), ("Triggering Event ID", trigger),
            ("Event Date", date), ("Equipment/Area", tag), ("Analysis Method", method),
            ("Team Lead", lead), ("Team Members", ", ".join(members)),
        ):
            doc.add_paragraph(f"{label}: {value}")
        doc.add_heading("1. Problem Statement", level=2)
        doc.add_paragraph(f"Determine the root cause of: {description}")
        doc.add_heading("2. Analysis (Example: 5 Whys)", level=2)
        if method == "5 Whys":
            questions = (
                f"Why did {tag} fail or the event occur?", "Why did the component or operation fail?",
                "Why was maintenance or training inadequate?", "Why were resources or procedures inadequate?",
                "Why was the process oversight missed?",
            )
            for question, answer in zip(questions, factors[:4] + [root_cause]):
                doc.add_paragraph(f"{question} - {answer}", style="List Bullet")
        else:
            doc.add_paragraph(f"Analysis using {method} considered potential causal chains.")
            doc.add_paragraph("Factors considered: Human Factors, Equipment Condition, Procedures, Environment.")
        doc.add_heading("3. Contributing Factors", level=2)
        for factor in factors:
            doc.add_paragraph(factor, style="List Bullet")
        doc.add_heading("4. Identified Root Cause(s)", level=2)
        doc.add_paragraph(root_cause)
        doc.add_heading("5. Recommended Corrective Actions", level=2)
        for action in actions:
            doc.add_paragraph(action, style="List Bullet")
        path = run.path("event_review", f"{review_id}-causal-review.docx")
        doc.save(str(path))
        run.add_file(path, f"Causal review for event {trigger} using {method}.", f"{analysis_date:%Y-%m-%d}", tags=[tag], links=links)

        path = run.path("event_review", f"{review_id}-review-deck.pptx")
        presentation = Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[0])
        slide.shapes.title.text = f"Event Review for {trigger}"
        slide.placeholders[1].text = f"{run.site.name} ({run.code})\nDate: {analysis_date:%Y-%m-%d}\nEvent Review ID: {review_id}"
        for title, bullets in (
            ("Event Description", [f"Event ID: {trigger}", f"Date: {date}", f"Equipment: {tag}", f"Summary: {description[:150]}..."]),
            ("Identified Root Cause & Contributing Factors", [f"Root Cause: {root_cause}", "Contributing Factors:", *factors[:3]]),
            ("Corrective Actions", actions[:4]),
        ):
            slide = presentation.slides.add_slide(presentation.slide_layouts[1])
            slide.shapes.title.text = title
            body = slide.placeholders[1].text_frame
            body.text = bullets[0]
            for bullet in bullets[1:]:
                body.add_paragraph().text = bullet
        presentation.save(str(path))
        run.add_file(path, f"Review deck for event {trigger}.", f"{analysis_date:%Y-%m-%d}", tags=[tag], links=links)


def _review_context(run: SiteRun, trigger: str) -> tuple[str, str, str, dict[str, list[str]]]:
    if trigger.startswith("INT-"):
        row = next(row for row in run.downtime if row["DowntimeID"] == trigger)
        description = f"Downtime Event: {row['Reason']} on {row['EquipmentTag']} ({row['DurationHours']}h)"
        links = {"DowntimeID": [trigger]}
        for field, key in (("TriggeringAlarmID", "AlarmID"), ("RelatedMWO_ID", "MWO_ID")):
            if row.get(field):
                links[key] = [row[field]]
        return description, row["StartTime"][:10], row["EquipmentTag"], links

    if trigger.startswith("SVC-"):
        row = next(row for row in run.maintenance if row["MWO_ID"] == trigger)
        description = f"Maintenance Event: {row['MaintenanceType']} on {row['EquipmentTag']} (Cost: ${row['Cost']:.0f})"
        links = {"MWO_ID": [trigger]}
        for field, key in (("TriggeringAlarmID", "AlarmID"), ("RelatedDowntimeID", "DowntimeID")):
            if row.get(field):
                links[key] = [row[field]]
        return description, row["Date"], row["EquipmentTag"], links

    incident = next(row for row in run.incidents if row["IncidentID"] == trigger)
    links = {"IncidentID": [trigger]}
    if "MWO_ID" in incident:
        links["MWO_ID"] = incident["MWO_ID"]
    return incident["Description"], incident["Date"], incident["EquipmentTag"], links
