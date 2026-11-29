from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from lxml import etree


_CORE_PROPERTIES = "docProps/core.xml"
_DATE_NAMESPACE = "http://purl.org/dc/terms/"


def stamp_office_file(path: Path, as_of: datetime) -> None:
    """Give generated Office metadata and archive entries a repeatable reference date."""
    archive_date = as_of if 1980 <= as_of.year <= 2107 else datetime(1980, 1, 1)
    date_text = as_of.isoformat(timespec="seconds") + "Z"
    buffer = BytesIO()
    with ZipFile(path) as original, ZipFile(buffer, "w") as stamped:
        for item in sorted(original.infolist(), key=lambda value: value.filename):
            content = original.read(item)
            if item.filename == _CORE_PROPERTIES:
                properties = etree.fromstring(content)
                for property_name in ("created", "modified"):
                    node = properties.find(f"{{{_DATE_NAMESPACE}}}{property_name}")
                    if node is not None:
                        node.text = date_text
                content = etree.tostring(properties)
            entry = ZipInfo(item.filename, date_time=archive_date.timetuple()[:6])
            entry.compress_type = ZIP_DEFLATED
            stamped.writestr(entry, content)
    path.write_bytes(buffer.getbuffer())
