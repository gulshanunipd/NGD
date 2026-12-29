"""Validated user-facing configuration (pydantic).  Units are in the field names."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Literal
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]
F_MIN, F_MAX, N_F = 2.0e9, 4.0e9, 801
PERIOD_MM = 12.0


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class MaterialSpec(Strict):
    name: str = Field("FR4", max_length=60)
    eps_r: float = Field(4.2, ge=3.0, le=4.8)
    tan_d: float = Field(0.02, ge=0.002, le=0.03)
    h_mm: float = Field(1.6, ge=0.5, le=2.0)
    sigma_s_per_m: float = Field(5.8e7, gt=1e6, le=7e7)
    metal_um: float = Field(35.0, ge=5, le=105)


class FabSpec(Strict):
    min_width_mm: float = Field(0.20, ge=0.05, le=1.0)
    min_gap_mm: float = Field(0.20, ge=0.05, le=1.0)


class NgdTarget(Strict):
    f_center_ghz: float = Field(ge=2.1, le=3.9)
    delay_ns: float = Field(lt=0, ge=-8, description="Group delay wanted at the centre")
    band_mhz: float = Field(20.0, ge=5, le=200)
    max_insertion_loss_db: float = Field(12.0, ge=1, le=20)
    min_return_loss_db: float = Field(0.0, ge=0, le=20)


class TargetSpec(Strict):
    """What the user asks for; saved as JSON next to every run."""
    name: str = Field("target", pattern=r"^[A-Za-z0-9_.-]{1,60}$")
    ngd: NgdTarget
    material: MaterialSpec = MaterialSpec()
    fab: FabSpec = FabSpec()

    @model_validator(mode="after")
    def _band(self):
        h = self.ngd.band_mhz / 2e3
        if self.ngd.f_center_ghz - h < F_MIN / 1e9 or self.ngd.f_center_ghz + h > F_MAX / 1e9:
            raise ValueError("target band must lie inside the 2-4 GHz operating range")
        return self


def load_target(path) -> TargetSpec:
    p = Path(path)
    if p.stat().st_size > 100_000:
        raise ValueError("configuration file is larger than 100 kB")
    d = yaml.safe_load(p.read_text())
    if not isinstance(d, dict):
        raise ValueError("configuration must be a mapping")
    return TargetSpec(**d)


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]
