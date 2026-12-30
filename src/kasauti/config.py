"""Settings, and loading of the TOML files in the config folder."""

import tomllib
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="KASAUTI_")

    config_dir: Path = PROJECT_ROOT / "config"
    data_dir: Path = PROJECT_ROOT / "data"


def load_toml[M: BaseModel](path: Path, model: type[M]) -> M:
    """Load and validate a TOML file, reading its decimals exactly."""
    with path.open("rb") as file:
        return model.model_validate(tomllib.load(file, parse_float=Decimal))
