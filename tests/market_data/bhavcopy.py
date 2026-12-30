"""Build zipped price files for tests from small made-up files in NSE's format."""

import io
import zipfile
from pathlib import Path

from kasauti.config import Settings, load_toml
from kasauti.market_data import MarketDataConfig

CONFIG = load_toml(Settings().config_dir / "market_data.toml", MarketDataConfig)
FIXTURES = Path(__file__).parent / "fixtures"
NEW = "BhavCopy_NSE_CM_0_0_0_20261229_F_0000.csv.zip"
OLD = "cm05JUL2024bhav.csv.zip"


def csv_text(name: str) -> str:
    return (FIXTURES / name.removesuffix(".zip")).read_text(encoding="utf-8")


def zipped(text: str, *, members: tuple[str, ...] = ("prices.csv",)) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for member in members:
            # A fixed date keeps the bytes the same on every run.
            archive.writestr(zipfile.ZipInfo(member, (2024, 1, 1, 0, 0, 0)), text)
    return buffer.getvalue()


def old_file(day: str) -> tuple[str, bytes]:
    """Return an old-format file for a day written like 04JUL2024."""
    stamp = f"{day[:2]}-{day[2:5]}-{day[5:]}"
    return f"cm{day}bhav.csv.zip", zipped(csv_text(OLD).replace("05-JUL-2024", stamp))
