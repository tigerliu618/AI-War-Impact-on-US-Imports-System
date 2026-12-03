from __future__ import annotations
import sys


# 3. Imports, deterministic seeds, display options, and environment report.
import json
import math
import os
import random
import textwrap
import warnings
import zipfile
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
from IPython.display import HTML, Markdown, display

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import folium
from branca.colormap import linear
from folium.plugins import Fullscreen, MiniMap

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 160)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
except Exception as exc:
    TORCH_AVAILABLE = False
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None
    print("PyTorch is unavailable; the notebook will use a scikit-learn neural-network fallback.")
    print("Reason:", exc)



@dataclass(frozen=True)
class OriginNode:
    name: str
    latitude: float
    longitude: float


@dataclass(frozen=True)
class ProductProfile:
    name: str
    hs_code_proxy: str
    unit: str
    baseline_price_usd: float
    baseline_tariff_pct: float
    import_dependency: float
    baseline_inventory_days: float
    substitution_index: float
    demand_elasticity_abs: float
    energy_sensitivity: float
    freight_sensitivity: float
    electronics_sensitivity: float
    agriculture_sensitivity: float
    origins: tuple[OriginNode, ...]
    preferred_ports: tuple[str, ...]


@dataclass(frozen=True)
class ScenarioProfile:
    name: str
    latitude: float
    longitude: float
    radius_km: float
    energy_shock: float
    container_shock: float
    electronics_shock: float
    agriculture_shock: float
    insurance_shock: float
    cyber_shock: float
    narrative: str


@dataclass(frozen=True)
class SimulationConfig:
    product: str
    scenario: str
    severity: float = 72.0
    duration_months: int = 12
    forecast_horizon_months: int = 12
    us_market: str = "National"
    local_sales_tax_pct: float = 0.0
    emergency_tariff_delta_pct: float = 1.5
    policy_budget_level: str = "Moderate"
    custom_conflict_latitude: float | None = None
    custom_conflict_longitude: float | None = None
    custom_conflict_radius_km: float | None = None
    random_seed: int = SEED


PORTS = {
    "Los Angeles / Long Beach": (33.75, -118.25),
    "Houston": (29.73, -95.27),
    "New York / New Jersey": (40.67, -74.05),
    "Savannah": (32.08, -81.09),
    "Seattle / Tacoma": (47.30, -122.42),
    "Norfolk": (36.85, -76.29),
}

DEMAND_CENTERS = pd.DataFrame(
    [
        ("New York", 40.7128, -74.0060, "Northeast", 1.18),
        ("Washington, DC", 38.9072, -77.0369, "Northeast", 1.08),
        ("Chicago", 41.8781, -87.6298, "Midwest", 1.02),
        ("Atlanta", 33.7490, -84.3880, "South", 1.00),
        ("Miami", 25.7617, -80.1918, "South", 1.05),
        ("Houston", 29.7604, -95.3698, "South", 0.98),
        ("Dallas", 32.7767, -96.7970, "South", 1.00),
        ("Denver", 39.7392, -104.9903, "West", 1.04),
        ("Los Angeles", 34.0522, -118.2437, "West", 1.12),
        ("San Francisco", 37.7749, -122.4194, "West", 1.16),
        ("Seattle", 47.6062, -122.3321, "West", 1.08),
        ("Phoenix", 33.4484, -112.0740, "West", 1.01),
    ],
    columns=["market", "latitude", "longitude", "region", "cost_multiplier"],
)

PRODUCTS: dict[str, ProductProfile] = {
    "Gasoline / refined fuel": ProductProfile(
        name="Gasoline / refined fuel",
        hs_code_proxy="2710",
        unit="USD per gallon",
        baseline_price_usd=3.55,
        baseline_tariff_pct=0.5,
        import_dependency=0.22,
        baseline_inventory_days=24,
        substitution_index=0.28,
        demand_elasticity_abs=0.22,
        energy_sensitivity=1.00,
        freight_sensitivity=0.45,
        electronics_sensitivity=0.00,
        agriculture_sensitivity=0.00,
        origins=(
            OriginNode("Persian Gulf energy hub", 26.3, 52.6),
            OriginNode("Northwest Europe refining hub", 51.9, 4.5),
        ),
        preferred_ports=("Houston", "New York / New Jersey"),
    ),
    "Smartphones (iPhone-class proxy)": ProductProfile(
        name="Smartphones (iPhone-class proxy)",
        hs_code_proxy="851713",
        unit="USD per device",
        baseline_price_usd=999.0,
        baseline_tariff_pct=0.0,
        import_dependency=0.92,
        baseline_inventory_days=38,
        substitution_index=0.52,
        demand_elasticity_abs=0.78,
        energy_sensitivity=0.12,
        freight_sensitivity=0.62,
        electronics_sensitivity=1.00,
        agriculture_sensitivity=0.00,
        origins=(
            OriginNode("East China electronics hub", 31.2, 121.5),
            OriginNode("Vietnam electronics hub", 21.0, 105.8),
            OriginNode("South India electronics hub", 12.9, 80.2),
        ),
        preferred_ports=("Los Angeles / Long Beach", "Seattle / Tacoma"),
    ),
    "Imported grocery basket": ProductProfile(
        name="Imported grocery basket",
        hs_code_proxy="COMPOSITE",
        unit="USD per basket index",
        baseline_price_usd=100.0,
        baseline_tariff_pct=2.5,
        import_dependency=0.18,
        baseline_inventory_days=21,
        substitution_index=0.72,
        demand_elasticity_abs=0.30,
        energy_sensitivity=0.48,
        freight_sensitivity=0.78,
        electronics_sensitivity=0.00,
        agriculture_sensitivity=1.00,
        origins=(
            OriginNode("Latin America food-export hub", 9.9, -84.1),
            OriginNode("Mediterranean food-export hub", 37.9, 23.7),
        ),
        preferred_ports=("Savannah", "New York / New Jersey", "Houston"),
    ),
    "Semiconductors": ProductProfile(
        name="Semiconductors",
        hs_code_proxy="8542",
        unit="USD index",
        baseline_price_usd=100.0,
        baseline_tariff_pct=0.0,
        import_dependency=0.88,
        baseline_inventory_days=52,
        substitution_index=0.20,
        demand_elasticity_abs=0.50,
        energy_sensitivity=0.18,
        freight_sensitivity=0.52,
        electronics_sensitivity=1.00,
        agriculture_sensitivity=0.00,
        origins=(
            OriginNode("Taiwan semiconductor hub", 24.1, 120.7),
            OriginNode("South Korea semiconductor hub", 37.4, 127.1),
            OriginNode("Malaysia electronics hub", 5.4, 100.3),
        ),
        preferred_ports=("Los Angeles / Long Beach", "Seattle / Tacoma"),
    ),
    "Fertilizer": ProductProfile(
        name="Fertilizer",
        hs_code_proxy="3105",
        unit="USD index",
        baseline_price_usd=100.0,
        baseline_tariff_pct=1.8,
        import_dependency=0.47,
        baseline_inventory_days=46,
        substitution_index=0.34,
        demand_elasticity_abs=0.26,
        energy_sensitivity=0.88,
        freight_sensitivity=0.68,
        electronics_sensitivity=0.00,
        agriculture_sensitivity=0.92,
        origins=(
            OriginNode("Canadian fertilizer hub", 52.1, -106.7),
            OriginNode("North Africa fertilizer hub", 33.6, -7.6),
        ),
        preferred_ports=("Houston", "Norfolk", "Savannah"),
    ),
    "Medicines": ProductProfile(
        name="Medicines",
        hs_code_proxy="3004",
        unit="USD index",
        baseline_price_usd=100.0,
        baseline_tariff_pct=0.0,
        import_dependency=0.72,
        baseline_inventory_days=62,
        substitution_index=0.24,
        demand_elasticity_abs=0.08,
        energy_sensitivity=0.10,
        freight_sensitivity=0.42,
        electronics_sensitivity=0.15,
        agriculture_sensitivity=0.00,
        origins=(
            OriginNode("Ireland pharmaceutical hub", 53.35, -6.26),
            OriginNode("India pharmaceutical hub", 19.08, 72.88),
            OriginNode("Switzerland pharmaceutical hub", 47.38, 8.54),
        ),
        preferred_ports=("New York / New Jersey", "Norfolk", "Savannah"),
    ),
}

SCENARIOS: dict[str, ScenarioProfile] = {
    "Persian Gulf / Strait of Hormuz disruption": ScenarioProfile(
        name="Persian Gulf / Strait of Hormuz disruption",
        latitude=26.55,
        longitude=56.25,
        radius_km=650,
        energy_shock=1.00,
        container_shock=0.55,
        electronics_shock=0.20,
        agriculture_shock=0.25,
        insurance_shock=0.95,
        cyber_shock=0.40,
        narrative="A regional escalation disrupts energy flows, marine insurance, and selected shipping lanes.",
    ),
    "Red Sea / Bab el-Mandeb disruption": ScenarioProfile(
        name="Red Sea / Bab el-Mandeb disruption",
        latitude=12.60,
        longitude=43.35,
        radius_km=700,
        energy_shock=0.55,
        container_shock=1.00,
        electronics_shock=0.45,
        agriculture_shock=0.55,
        insurance_shock=1.00,
        cyber_shock=0.25,
        narrative="Shipping rerouting increases transit time, freight cost, insurance, and port congestion.",
    ),
    "Black Sea disruption": ScenarioProfile(
        name="Black Sea disruption",
        latitude=44.50,
        longitude=34.00,
        radius_km=850,
        energy_shock=0.62,
        container_shock=0.50,
        electronics_shock=0.12,
        agriculture_shock=1.00,
        insurance_shock=0.70,
        cyber_shock=0.35,
        narrative="Agricultural, fertilizer, energy, and regional maritime flows face elevated risk.",
    ),
    "Taiwan Strait disruption": ScenarioProfile(
        name="Taiwan Strait disruption",
        latitude=24.20,
        longitude=119.70,
        radius_km=700,
        energy_shock=0.35,
        container_shock=0.88,
        electronics_shock=1.00,
        agriculture_shock=0.15,
        insurance_shock=0.92,
        cyber_shock=0.78,
        narrative="Electronics and semiconductor supply chains face severe production and maritime constraints.",
    ),
    "Generic custom conflict zone": ScenarioProfile(
        name="Generic custom conflict zone",
        latitude=30.00,
        longitude=45.00,
        radius_km=500,
        energy_shock=0.50,
        container_shock=0.50,
        electronics_shock=0.50,
        agriculture_shock=0.50,
        insurance_shock=0.60,
        cyber_shock=0.40,
        narrative="A user-defined stress scenario with balanced cross-sector disruption assumptions.",
    ),
}

product_catalog_df = pd.DataFrame(
    [
        {
            "product": p.name,
            "HS proxy": p.hs_code_proxy,
            "baseline price": p.baseline_price_usd,
            "unit": p.unit,
            "import dependency": p.import_dependency,
            "inventory days": p.baseline_inventory_days,
            "substitution index": p.substitution_index,
        }
        for p in PRODUCTS.values()
    ]
)
scenario_catalog_df = pd.DataFrame(
    [
        {
            "scenario": s.name,
            "center": f"({s.latitude:.2f}, {s.longitude:.2f})",
            "radius_km": s.radius_km,
            "energy": s.energy_shock,
            "container": s.container_shock,
            "electronics": s.electronics_shock,
            "agriculture": s.agriculture_shock,
        }
        for s in SCENARIOS.values()
    ]
)



CONFIG = SimulationConfig(
    product="Gasoline / refined fuel",
    scenario="Persian Gulf / Strait of Hormuz disruption",
    severity=76.0,                 # 0 to 100
    duration_months=10,            # duration of elevated disruption
    forecast_horizon_months=12,    # 3 to 24 is recommended for the prototype
    us_market="National",         # National, Northeast, South, Midwest, or West
    local_sales_tax_pct=0.0,       # user-provided checkout tax assumption
    emergency_tariff_delta_pct=1.5,
    policy_budget_level="Moderate",  # Low, Moderate, or High
    custom_conflict_latitude=None,
    custom_conflict_longitude=None,
    custom_conflict_radius_km=None,
    random_seed=SEED,
)

assert CONFIG.product in PRODUCTS
assert CONFIG.scenario in SCENARIOS
assert 0 <= CONFIG.severity <= 100
assert 1 <= CONFIG.duration_months <= 36
assert 1 <= CONFIG.forecast_horizon_months <= 36
assert CONFIG.us_market in {"National", "Northeast", "South", "Midwest", "West"}



def _safe_request_json(
    url: str,
    *,
    params: Mapping[str, Any] | None = None,
    timeout_seconds: int = 30,
) -> Any:
    """Request JSON with clear errors and a descriptive user agent."""
    headers = {"User-Agent": "Yunqi-Liu-War-Import-Educational-Prototype/1.0"}
    response = requests.get(url, params=params, headers=headers, timeout=timeout_seconds)
    response.raise_for_status()
    return response.json()


def month_strings(start: str, end: str) -> list[str]:
    dates = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="MS")
    return [d.strftime("%Y-%m") for d in dates]


def fetch_census_monthly_imports(
    *,
    api_key: str,
    hs_code: str,
    country_code: str,
    start_month: str,
    end_month: str,
) -> pd.DataFrame:
    """Fetch monthly U.S. import values from the Census International Trade API.

    Notes:
    - Verify the appropriate HS detail level and country code before production use.
    - Current Census examples require an API key.
    - This function loops by month for predictable, auditable requests.
    """
    if not api_key:
        raise ValueError("A Census API key is required.")
    endpoint = "https://api.census.gov/data/timeseries/intltrade/imports/hs"
    records: list[dict[str, Any]] = []
    for month in month_strings(start_month, end_month):
        params = {
            "get": "I_COMMODITY_SDESC,GEN_VAL_MO,CON_VAL_MO,CAL_DUT_MO,CTY_NAME",
            "time": month,
            "I_COMMODITY": hs_code,
            "CTY_CODE": country_code,
            "key": api_key,
        }
        payload = _safe_request_json(endpoint, params=params)
        if not payload or len(payload) < 2:
            continue
        header = payload[0]
        for row in payload[1:]:
            record = dict(zip(header, row))
            record["time"] = month
            records.append(record)
    frame = pd.DataFrame(records)
    for column in ["GEN_VAL_MO", "CON_VAL_MO", "CAL_DUT_MO"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def fetch_eia_series_v2(
    *,
    api_key: str,
    route: str,
    data_fields: Sequence[str],
    start: str | None = None,
    end: str | None = None,
    frequency: str | None = None,
    facets: Mapping[str, Sequence[str]] | None = None,
    length: int = 5000,
) -> pd.DataFrame:
    """Generic EIA API v2 connector. Example route: 'petroleum/pri/gnd'."""
    if not api_key:
        raise ValueError("An EIA API key is required.")
    endpoint = f"https://api.eia.gov/v2/{route.strip('/')}/data/"
    params: list[tuple[str, str | int]] = [("api_key", api_key), ("length", length)]
    for index, field in enumerate(data_fields):
        params.append((f"data[{index}]", field))
    if start:
        params.append(("start", start))
    if end:
        params.append(("end", end))
    if frequency:
        params.append(("frequency", frequency))
    for facet_name, values in (facets or {}).items():
        for value in values:
            params.append((f"facets[{facet_name}][]", value))
    payload = _safe_request_json(endpoint, params=dict(params))
    data = payload.get("response", {}).get("data", [])
    return pd.DataFrame(data)


def fetch_gdelt_news_timeline(
    query: str,
    *,
    timespan: str = "3months",
) -> pd.DataFrame:
    """Fetch a GDELT DOC timeline-volume signal.

    This is a media-coverage indicator, not a verified measure of conflict severity.
    The API response format can evolve; parsing is intentionally defensive.
    """
    endpoint = "https://api.gdeltproject.org/api/v2/doc/doc"
    params = {
        "query": query,
        "mode": "timelinevolraw",
        "format": "json",
        "timespan": timespan,
    }
    payload = _safe_request_json(endpoint, params=params)
    timeline = payload.get("timeline", payload.get("data", [])) if isinstance(payload, dict) else []
    if isinstance(timeline, dict):
        timeline = timeline.get("data", timeline.get("series", []))
    frame = pd.DataFrame(timeline if isinstance(timeline, list) else [])
    return frame


def validate_user_trade_csv(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate a user-supplied training table and return a defensive copy."""
    required = {
        "date",
        "product",
        "scenario",
        "severity",
        "import_dependency",
        "inventory_days",
        "energy_index",
        "freight_index",
        "port_delay_days",
        "tariff_rate_pct",
        "demand_index",
        "price_change_pct",
        "shortage_risk_pct",
        "import_volume_index",
        "supply_index",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    clean = frame.copy()
    clean["date"] = pd.to_datetime(clean["date"], errors="raise")
    if clean.empty:
        raise ValueError("CSV contains no rows.")
    if clean[list(required - {"date", "product", "scenario"})].isna().any().any():
        raise ValueError("Required numeric columns contain missing values.")
    return clean



def clipped_sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    x_arr = np.clip(x, -30, 30)
    return 1.0 / (1.0 + np.exp(-x_arr))


def product_scenario_exposure(product: ProductProfile, scenario: ScenarioProfile) -> float:
    weighted = (
        product.energy_sensitivity * scenario.energy_shock
        + product.freight_sensitivity * scenario.container_shock
        + product.electronics_sensitivity * scenario.electronics_shock
        + product.agriculture_sensitivity * scenario.agriculture_shock
    )
    normalizer = max(
        0.25,
        product.energy_sensitivity
        + product.freight_sensitivity
        + product.electronics_sensitivity
        + product.agriculture_sensitivity,
    )
    return float(np.clip(product.import_dependency * weighted / normalizer * 1.55, 0.03, 1.25))


def scenario_coordinates(config: SimulationConfig) -> tuple[float, float, float]:
    scenario = SCENARIOS[config.scenario]
    lat = config.custom_conflict_latitude if config.custom_conflict_latitude is not None else scenario.latitude
    lon = config.custom_conflict_longitude if config.custom_conflict_longitude is not None else scenario.longitude
    radius = config.custom_conflict_radius_km if config.custom_conflict_radius_km is not None else scenario.radius_km
    return float(lat), float(lon), float(radius)


def generate_synthetic_panel(
    start: str = "2017-01-01",
    end: str = "2026-07-01",
    seed: int = SEED,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="MS")
    rows: list[dict[str, Any]] = []

    scenario_names = list(SCENARIOS)
    product_names = list(PRODUCTS)

    # Persistent but synthetic macro processes.
    macro_energy = 100.0
    macro_freight = 100.0
    macro_fx = 100.0

    for t, date in enumerate(dates):
        month = date.month
        macro_energy = 0.86 * macro_energy + 0.14 * (100 + 8 * np.sin(2 * np.pi * month / 12) + 0.04 * t) + rng.normal(0, 2.8)
        macro_freight = 0.82 * macro_freight + 0.18 * (100 + 10 * np.sin(2 * np.pi * (month + 2) / 12) + 0.03 * t) + rng.normal(0, 3.6)
        macro_fx = 0.90 * macro_fx + 0.10 * (100 + 4 * np.sin(2 * np.pi * (month + 5) / 12)) + rng.normal(0, 1.2)

        # A latent global risk factor produces calm months and occasional stress pulses.
        global_risk = 100 * rng.beta(1.35, 4.6)
        if rng.random() < 0.10:
            global_risk += rng.uniform(25, 58)
        global_risk = float(np.clip(global_risk, 0, 100))

        for scenario_name in scenario_names:
            scenario = SCENARIOS[scenario_name]
            scenario_bias = 12 * np.mean(
                [scenario.energy_shock, scenario.container_shock, scenario.electronics_shock, scenario.agriculture_shock]
            )
            severity = float(np.clip(0.78 * global_risk + scenario_bias + rng.normal(0, 9.0), 0, 100))
            duration = int(np.clip(round(2 + severity / 8 + rng.normal(0, 2.5)), 1, 24))

            for product_name in product_names:
                product = PRODUCTS[product_name]
                exposure = product_scenario_exposure(product, scenario)
                conflict_pressure = severity / 100.0 * exposure

                insurance_index = 100 + severity * scenario.insurance_shock * (0.36 + 0.28 * product.import_dependency) + rng.normal(0, 3.0)
                cyber_disruption_index = 100 + severity * scenario.cyber_shock * (0.24 + 0.36 * product.electronics_sensitivity) + rng.normal(0, 2.5)
                energy_index = macro_energy + severity * scenario.energy_shock * 0.12 + rng.normal(0, 2.0)
                freight_index = macro_freight + severity * scenario.container_shock * 0.22 + rng.normal(0, 3.0)
                fx_index = macro_fx + rng.normal(0, 1.0)

                port_delay_days = max(
                    0.0,
                    0.8
                    + 8.8 * conflict_pressure * (0.45 + product.freight_sensitivity)
                    + 0.025 * max(0, freight_index - 100)
                    + rng.normal(0, 1.0),
                )
                tariff_rate_pct = max(
                    0.0,
                    product.baseline_tariff_pct
                    + 0.025 * severity * (0.30 + scenario.cyber_shock)
                    + rng.normal(0, 0.55),
                )
                inventory_days = max(
                    3.0,
                    product.baseline_inventory_days
                    * (1 - 0.47 * conflict_pressure)
                    + 2.4 * np.sin(2 * np.pi * (month + 1) / 12)
                    + rng.normal(0, 3.0),
                )
                demand_index = (
                    100
                    + 3.0 * np.sin(2 * np.pi * (month + 3) / 12)
                    + 0.025 * t
                    + rng.normal(0, 2.4)
                )
                inventory_gap = max(0.0, (product.baseline_inventory_days - inventory_days) / product.baseline_inventory_days)

                price_change_pct = (
                    0.32 * (energy_index - 100) * product.energy_sensitivity
                    + 0.13 * (freight_index - 100) * product.freight_sensitivity
                    + 0.075 * (insurance_index - 100) * product.import_dependency
                    + 21.0 * conflict_pressure
                    + 0.72 * port_delay_days * product.import_dependency
                    + 0.78 * tariff_rate_pct
                    + 9.0 * inventory_gap
                    + 8.0 * conflict_pressure**2
                    + 0.035 * (fx_index - 100) * product.import_dependency
                    - 3.0 * product.substitution_index
                    + rng.normal(0, 2.0)
                )
                price_change_pct = float(np.clip(price_change_pct, -12, 85))

                shortage_logit = (
                    -4.1
                    + 5.4 * conflict_pressure
                    + 0.21 * port_delay_days
                    + 2.8 * inventory_gap
                    + 1.25 * product.import_dependency
                    - 1.55 * product.substitution_index
                    + 0.012 * (freight_index - 100)
                    + 0.006 * (cyber_disruption_index - 100)
                )
                shortage_risk_pct = 100 * clipped_sigmoid(shortage_logit) + rng.normal(0, 2.2)
                shortage_risk_pct = float(np.clip(shortage_risk_pct, 0.2, 99.5))

                import_volume_index = (
                    100
                    + 0.25 * (demand_index - 100)
                    - 29.0 * conflict_pressure
                    - 1.55 * port_delay_days
                    + 5.2 * product.substitution_index
                    - 0.42 * tariff_rate_pct
                    - 0.035 * (insurance_index - 100)
                    + rng.normal(0, 3.2)
                )
                import_volume_index = float(np.clip(import_volume_index, 18, 145))

                domestic_share = 1.0 - product.import_dependency
                supply_index = (
                    domestic_share * 100
                    + product.import_dependency * import_volume_index
                    + 0.08 * (inventory_days - product.baseline_inventory_days)
                    + rng.normal(0, 1.8)
                )
                supply_index = float(np.clip(supply_index, 30, 135))

                rows.append(
                    {
                        "date": date,
                        "product": product_name,
                        "scenario": scenario_name,
                        "month": month,
                        "year": date.year,
                        "severity": severity,
                        "duration_months": duration,
                        "route_exposure": exposure,
                        "import_dependency": product.import_dependency,
                        "baseline_inventory_days": product.baseline_inventory_days,
                        "inventory_days": inventory_days,
                        "substitution_index": product.substitution_index,
                        "demand_elasticity_abs": product.demand_elasticity_abs,
                        "energy_sensitivity": product.energy_sensitivity,
                        "freight_sensitivity": product.freight_sensitivity,
                        "electronics_sensitivity": product.electronics_sensitivity,
                        "agriculture_sensitivity": product.agriculture_sensitivity,
                        "energy_index": energy_index,
                        "freight_index": freight_index,
                        "insurance_cost_index": insurance_index,
                        "cyber_disruption_index": cyber_disruption_index,
                        "fx_index": fx_index,
                        "port_delay_days": port_delay_days,
                        "tariff_rate_pct": tariff_rate_pct,
                        "demand_index": demand_index,
                        "price_change_pct": price_change_pct,
                        "shortage_risk_pct": shortage_risk_pct,
                        "import_volume_index": import_volume_index,
                        "supply_index": supply_index,
                    }
                )

    frame = pd.DataFrame(rows).sort_values(["date", "scenario", "product"]).reset_index(drop=True)
    return frame


synthetic_data = generate_synthetic_panel(seed=CONFIG.random_seed)


TARGET_COLUMNS = [
    "price_change_pct",
    "shortage_risk_pct",
    "import_volume_index",
    "supply_index",
]

CATEGORICAL_FEATURES = ["product", "scenario"]
NUMERIC_FEATURES = [
    "month",
    "year",
    "severity",
    "duration_months",
    "route_exposure",
    "import_dependency",
    "baseline_inventory_days",
    "inventory_days",
    "substitution_index",
    "demand_elasticity_abs",
    "energy_sensitivity",
    "freight_sensitivity",
    "electronics_sensitivity",
    "agriculture_sensitivity",
    "energy_index",
    "freight_index",
    "insurance_cost_index",
    "cyber_disruption_index",
    "fx_index",
    "port_delay_days",
    "tariff_rate_pct",
    "demand_index",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Time-based split: all rows through 2024 train; 2025 onward test.
train_mask = synthetic_data["date"] < pd.Timestamp("2025-01-01")
train_df = synthetic_data.loc[train_mask].copy()
test_df = synthetic_data.loc[~train_mask].copy()

try:
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
except TypeError:  # compatibility with older scikit-learn
    encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", encoder, CATEGORICAL_FEATURES),
        ("numeric", StandardScaler(), NUMERIC_FEATURES),
    ],
    remainder="drop",
)

X_train = preprocessor.fit_transform(train_df[FEATURE_COLUMNS]).astype(np.float32)
X_test = preprocessor.transform(test_df[FEATURE_COLUMNS]).astype(np.float32)
y_train = train_df[TARGET_COLUMNS].to_numpy(dtype=np.float32)
y_test = test_df[TARGET_COLUMNS].to_numpy(dtype=np.float32)



# Random-forest multi-output forecasting model.
rf_model = RandomForestRegressor(
    n_estimators=260,
    max_depth=16,
    min_samples_leaf=2,
    max_features=0.78,
    random_state=CONFIG.random_seed,
    n_jobs=2,
)
rf_model.fit(X_train, y_train)
rf_test_pred = rf_model.predict(X_test)


# Deep neural network model with early stopping.
class ImpactDNN(nn.Module if TORCH_AVAILABLE else object):
    def __init__(self, input_dim: int, output_dim: int):
        if not TORCH_AVAILABLE:
            return
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.08),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.06),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, output_dim),
        )

    def forward(self, x):
        return self.network(x)


def train_deep_model(
    X: np.ndarray,
    y: np.ndarray,
    *,
    seed: int = SEED,
) -> tuple[Any, StandardScaler, list[float], str]:
    target_scaler = StandardScaler()
    y_scaled = target_scaler.fit_transform(y).astype(np.float32)

    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        order = np.arange(len(X))
        rng.shuffle(order)
        split = int(len(order) * 0.86)
        train_idx, val_idx = order[:split], order[split:]

        X_train_t = torch.tensor(X[train_idx], dtype=torch.float32)
        y_train_t = torch.tensor(y_scaled[train_idx], dtype=torch.float32)
        X_val_t = torch.tensor(X[val_idx], dtype=torch.float32)
        y_val_t = torch.tensor(y_scaled[val_idx], dtype=torch.float32)

        loader = DataLoader(
            TensorDataset(X_train_t, y_train_t),
            batch_size=128,
            shuffle=True,
        )
        model = ImpactDNN(X.shape[1], y.shape[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.6e-3, weight_decay=1e-4)
        loss_fn = nn.SmoothL1Loss()

        best_state = None
        best_val = float("inf")
        patience = 12
        stale = 0
        history: list[float] = []

        for epoch in range(120):
            model.train()
            batch_losses = []
            for xb, yb in loader:
                optimizer.zero_grad()
                pred = model(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                optimizer.step()
                batch_losses.append(float(loss.item()))

            model.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(model(X_val_t), y_val_t).item())
            history.append(val_loss)

            if val_loss < best_val - 1e-5:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        return model, target_scaler, history, "PyTorch DNN"

    fallback = MLPRegressor(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        learning_rate_init=0.0015,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.14,
        n_iter_no_change=15,
        random_state=seed,
    )
    fallback.fit(X, y_scaled)
    history = list(getattr(fallback, "loss_curve_", []))
    return fallback, target_scaler, history, "scikit-learn MLP fallback"


def deep_predict(model: Any, target_scaler: StandardScaler, X: np.ndarray) -> np.ndarray:
    if TORCH_AVAILABLE and isinstance(model, ImpactDNN):
        with torch.no_grad():
            pred_scaled = model(torch.tensor(X, dtype=torch.float32)).cpu().numpy()
    else:
        pred_scaled = model.predict(X)
    return target_scaler.inverse_transform(pred_scaled)


deep_model, target_scaler, deep_loss_history, deep_model_name = train_deep_model(
    X_train,
    y_train,
    seed=CONFIG.random_seed,
)
deep_test_pred = deep_predict(deep_model, target_scaler, X_test)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> list[dict[str, Any]]:
    rows = []
    for index, target in enumerate(TARGET_COLUMNS):
        rows.append(
            {
                "model": model_name,
                "target": target,
                "MAE": mean_absolute_error(y_true[:, index], y_pred[:, index]),
                "RMSE": float(np.sqrt(mean_squared_error(y_true[:, index], y_pred[:, index]))),
                "R2": r2_score(y_true[:, index], y_pred[:, index]),
            }
        )
    return rows

# Blend models. Random forest receives a larger weight because it also supplies tree-based uncertainty intervals.
ENSEMBLE_RF_WEIGHT = 0.62
ENSEMBLE_DNN_WEIGHT = 1.0 - ENSEMBLE_RF_WEIGHT
ensemble_test_pred = ENSEMBLE_RF_WEIGHT * rf_test_pred + ENSEMBLE_DNN_WEIGHT * deep_test_pred

metrics_df = pd.DataFrame(
    regression_metrics(y_test, rf_test_pred, "Random forest")
    + regression_metrics(y_test, deep_test_pred, deep_model_name)
    + regression_metrics(y_test, ensemble_test_pred, "Weighted ensemble")
)
metrics_df = metrics_df.sort_values(["target", "RMSE"]).reset_index(drop=True)


# Random-forest feature importance with one-hot feature names.
encoded_feature_names = preprocessor.get_feature_names_out()
importance_df = pd.DataFrame(
    {
        "feature": encoded_feature_names,
        "importance": rf_model.feature_importances_,
    }
).sort_values("importance", ascending=False)

# Clean the transformer prefixes for readability.
importance_df["feature"] = (
    importance_df["feature"]
    .str.replace("categorical__", "", regex=False)
    .str.replace("numeric__", "", regex=False)
)



def _regional_multiplier(us_market: str) -> float:
    return {
        "National": 1.00,
        "Northeast": 1.05,
        "South": 0.99,
        "Midwest": 1.01,
        "West": 1.08,
    }[us_market]


def build_forecast_features(config: SimulationConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_seed + 1001)
    product = PRODUCTS[config.product]
    scenario = SCENARIOS[config.scenario]
    exposure = product_scenario_exposure(product, scenario)
    latest_date = synthetic_data["date"].max()
    dates = pd.date_range(latest_date + pd.offsets.MonthBegin(1), periods=config.forecast_horizon_months, freq="MS")

    recent = synthetic_data[synthetic_data["date"] >= synthetic_data["date"].max() - pd.DateOffset(months=12)]
    base_energy = float(recent["energy_index"].mean())
    base_freight = float(recent["freight_index"].mean())
    base_fx = float(recent["fx_index"].mean())

    rows: list[dict[str, Any]] = []
    current_inventory = product.baseline_inventory_days

    for step, date in enumerate(dates):
        if step < config.duration_months:
            severity = config.severity * (1 - 0.012 * step)
        else:
            severity = config.severity * math.exp(-0.22 * (step - config.duration_months + 1))
        severity = float(np.clip(severity + rng.normal(0, 1.8), 0, 100))
        conflict_pressure = severity / 100 * exposure

        energy_index = base_energy + severity * scenario.energy_shock * 0.17 + 2.2 * np.sin(2 * np.pi * date.month / 12)
        freight_index = base_freight + severity * scenario.container_shock * 0.30 + 2.8 * np.sin(2 * np.pi * (date.month + 2) / 12)
        insurance_index = 100 + severity * scenario.insurance_shock * (0.42 + 0.30 * product.import_dependency)
        cyber_index = 100 + severity * scenario.cyber_shock * (0.28 + 0.38 * product.electronics_sensitivity)
        fx_index = base_fx + 1.7 * np.sin(2 * np.pi * (date.month + 4) / 12)
        port_delay = max(
            0.0,
            0.9
            + 9.2 * conflict_pressure * (0.48 + product.freight_sensitivity)
            + 0.028 * max(0, freight_index - 100),
        )
        tariff_rate = max(
            0.0,
            product.baseline_tariff_pct
            + config.emergency_tariff_delta_pct
            + 0.014 * severity * (0.25 + scenario.cyber_shock),
        )

        inventory_draw = product.baseline_inventory_days * 0.080 * conflict_pressure
        replenishment = product.baseline_inventory_days * 0.025 * product.substitution_index
        current_inventory = np.clip(current_inventory - inventory_draw + replenishment, 3, product.baseline_inventory_days * 1.12)
        demand_index = (
            100
            + 3.0 * np.sin(2 * np.pi * (date.month + 3) / 12)
            + 0.25 * step
            - 1.5 * conflict_pressure * product.demand_elasticity_abs
        )

        rows.append(
            {
                "date": date,
                "product": config.product,
                "scenario": config.scenario,
                "month": date.month,
                "year": date.year,
                "severity": severity,
                "duration_months": config.duration_months,
                "route_exposure": exposure,
                "import_dependency": product.import_dependency,
                "baseline_inventory_days": product.baseline_inventory_days,
                "inventory_days": float(current_inventory),
                "substitution_index": product.substitution_index,
                "demand_elasticity_abs": product.demand_elasticity_abs,
                "energy_sensitivity": product.energy_sensitivity,
                "freight_sensitivity": product.freight_sensitivity,
                "electronics_sensitivity": product.electronics_sensitivity,
                "agriculture_sensitivity": product.agriculture_sensitivity,
                "energy_index": float(energy_index),
                "freight_index": float(freight_index),
                "insurance_cost_index": float(insurance_index),
                "cyber_disruption_index": float(cyber_index),
                "fx_index": float(fx_index),
                "port_delay_days": float(port_delay),
                "tariff_rate_pct": float(tariff_rate),
                "demand_index": float(demand_index),
            }
        )
    return pd.DataFrame(rows)


def predict_scenario(config: SimulationConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_frame = build_forecast_features(config)
    X_future = preprocessor.transform(feature_frame[FEATURE_COLUMNS]).astype(np.float32)
    rf_pred = rf_model.predict(X_future)
    dnn_pred = deep_predict(deep_model, target_scaler, X_future)
    pred = ENSEMBLE_RF_WEIGHT * rf_pred + ENSEMBLE_DNN_WEIGHT * dnn_pred

    # Tree-wise uncertainty plus model residual floor.
    tree_predictions = np.stack([tree.predict(X_future) for tree in rf_model.estimators_], axis=0)
    tree_low = np.quantile(tree_predictions, 0.10, axis=0)
    tree_high = np.quantile(tree_predictions, 0.90, axis=0)
    ensemble_residuals = y_test - ensemble_test_pred
    residual_floor = np.std(ensemble_residuals, axis=0)
    low = tree_low - 0.45 * residual_floor
    high = tree_high + 0.45 * residual_floor

    result = feature_frame.copy()
    for index, target in enumerate(TARGET_COLUMNS):
        result[target] = pred[:, index]
        result[f"{target}_low"] = low[:, index]
        result[f"{target}_high"] = high[:, index]

    result["price_change_pct"] = result["price_change_pct"].clip(-10, 100)
    result["price_change_pct_low"] = result["price_change_pct_low"].clip(-15, 100)
    result["price_change_pct_high"] = result["price_change_pct_high"].clip(-10, 120)
    result["shortage_risk_pct"] = result["shortage_risk_pct"].clip(0, 100)
    result["shortage_risk_pct_low"] = result["shortage_risk_pct_low"].clip(0, 100)
    result["shortage_risk_pct_high"] = result["shortage_risk_pct_high"].clip(0, 100)
    result["import_volume_index"] = result["import_volume_index"].clip(5, 160)
    result["supply_index"] = result["supply_index"].clip(5, 160)

    product = PRODUCTS[config.product]
    market_multiplier = _regional_multiplier(config.us_market)
    result["baseline_price_usd"] = product.baseline_price_usd * market_multiplier
    result["projected_pre_tax_price_usd"] = result["baseline_price_usd"] * (1 + result["price_change_pct"] / 100)
    result["local_checkout_tax_usd"] = result["projected_pre_tax_price_usd"] * config.local_sales_tax_pct / 100
    result["projected_checkout_price_usd"] = result["projected_pre_tax_price_usd"] + result["local_checkout_tax_usd"]
    result["supply_demand_gap_index"] = result["supply_index"] - result["demand_index"]
    result["availability_index"] = (100 - result["shortage_risk_pct"]) * 0.55 + result["supply_index"] * 0.45
    return result, feature_frame




def create_impact_map(config: SimulationConfig, forecast: pd.DataFrame) -> folium.Map:
    product = PRODUCTS[config.product]
    scenario = SCENARIOS[config.scenario]
    conflict_lat, conflict_lon, radius_km = scenario_coordinates(config)
    peak_price_change = float(forecast["price_change_pct"].max())
    peak_shortage = float(forecast["shortage_risk_pct"].max())

    impact_map = folium.Map(
        location=[25, -25],
        zoom_start=2,
        tiles="CartoDB positron",
        control_scale=True,
    )
    Fullscreen(position="topright").add_to(impact_map)
    MiniMap(toggle_display=True).add_to(impact_map)

    folium.Circle(
        location=[conflict_lat, conflict_lon],
        radius=radius_km * 1000,
        color="#9b1c31",
        fill=True,
        fill_opacity=0.16,
        tooltip=f"Illustrative disruption zone: {config.scenario}",
    ).add_to(impact_map)
    folium.Marker(
        [conflict_lat, conflict_lon],
        tooltip=config.scenario,
        popup=folium.Popup(
            f"<b>{config.scenario}</b><br>Severity: {config.severity:.0f}/100<br>"
            f"Duration: {config.duration_months} months<br>{scenario.narrative}",
            max_width=350,
        ),
        icon=folium.Icon(color="red", icon="warning-sign"),
    ).add_to(impact_map)

    origin_group = folium.FeatureGroup(name="Representative origin hubs", show=True)
    port_group = folium.FeatureGroup(name="Representative U.S. ports", show=True)
    route_group = folium.FeatureGroup(name="Illustrative supply links", show=True)
    demand_group = folium.FeatureGroup(name="U.S. demand-center impacts", show=True)

    for origin in product.origins:
        folium.Marker(
            [origin.latitude, origin.longitude],
            tooltip=origin.name,
            popup=f"Representative origin for {product.name}",
            icon=folium.Icon(color="blue", icon="industry", prefix="fa"),
        ).add_to(origin_group)
        folium.PolyLine(
            locations=[(conflict_lat, conflict_lon), (origin.latitude, origin.longitude)],
            weight=1.2,
            opacity=0.40,
            dash_array="5, 8",
            tooltip="Illustrative conflict-to-origin exposure link",
        ).add_to(route_group)

        for port_name in product.preferred_ports:
            port_lat, port_lon = PORTS[port_name]
            folium.PolyLine(
                locations=[(origin.latitude, origin.longitude), (port_lat, port_lon)],
                weight=2.2,
                opacity=0.52,
                tooltip=f"Illustrative supply link: {origin.name} → {port_name}",
            ).add_to(route_group)

    for port_name in product.preferred_ports:
        port_lat, port_lon = PORTS[port_name]
        folium.Marker(
            [port_lat, port_lon],
            tooltip=port_name,
            popup=f"Representative U.S. entry point for {product.name}",
            icon=folium.Icon(color="green", icon="anchor", prefix="fa"),
        ).add_to(port_group)

    center_impacts = DEMAND_CENTERS.copy()
    center_impacts["price_impact_pct"] = peak_price_change * center_impacts["cost_multiplier"]
    if config.us_market != "National":
        center_impacts.loc[center_impacts["region"] == config.us_market, "price_impact_pct"] *= 1.08
    colormap = linear.YlOrRd_09.scale(
        max(0.0, float(center_impacts["price_impact_pct"].min())),
        max(1.0, float(center_impacts["price_impact_pct"].max())),
    )
    colormap.caption = "Projected peak price impact (%)"
    colormap.add_to(impact_map)

    for _, row in center_impacts.iterrows():
        impact = float(row["price_impact_pct"])
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=max(5, min(18, 5 + impact / 3.2)),
            color=colormap(impact),
            fill=True,
            fill_color=colormap(impact),
            fill_opacity=0.70,
            tooltip=f"{row['market']}: ~{impact:.1f}% peak price pressure",
            popup=folium.Popup(
                f"<b>{row['market']}</b><br>Region: {row['region']}<br>"
                f"Projected peak price pressure: {impact:.1f}%<br>"
                f"Scenario peak shortage risk: {peak_shortage:.1f}%",
                max_width=320,
            ),
        ).add_to(demand_group)

    origin_group.add_to(impact_map)
    port_group.add_to(impact_map)
    route_group.add_to(impact_map)
    demand_group.add_to(impact_map)
    folium.LayerControl(collapsed=False).add_to(impact_map)
    return impact_map




RL_ACTIONS = [
    {
        "name": "Monitor and communicate",
        "severity_relief": 0.00,
        "inventory_boost": 0.00,
        "delay_relief": 0.00,
        "tariff_relief": 0.00,
        "demand_relief": 0.00,
        "cost": 0.8,
    },
    {
        "name": "Diversify suppliers",
        "severity_relief": 0.08,
        "inventory_boost": 0.08,
        "delay_relief": 0.10,
        "tariff_relief": 0.00,
        "demand_relief": 0.00,
        "cost": 4.8,
    },
    {
        "name": "Expedite logistics and ports",
        "severity_relief": 0.02,
        "inventory_boost": 0.05,
        "delay_relief": 0.24,
        "tariff_relief": 0.00,
        "demand_relief": 0.00,
        "cost": 5.5,
    },
    {
        "name": "Temporary duty/tariff relief",
        "severity_relief": 0.00,
        "inventory_boost": 0.00,
        "delay_relief": 0.00,
        "tariff_relief": 0.38,
        "demand_relief": 0.00,
        "cost": 4.2,
    },
    {
        "name": "Release emergency inventory",
        "severity_relief": 0.01,
        "inventory_boost": 0.22,
        "delay_relief": 0.02,
        "tariff_relief": 0.00,
        "demand_relief": 0.00,
        "cost": 7.5,
    },
    {
        "name": "Demand management and substitution",
        "severity_relief": 0.00,
        "inventory_boost": 0.04,
        "delay_relief": 0.00,
        "tariff_relief": 0.00,
        "demand_relief": 0.12,
        "cost": 2.8,
    },
]

SEVERITY_BINS = np.array([20, 40, 60, 80])
INVENTORY_RATIO_BINS = np.array([0.45, 0.70, 0.95])
SHORTAGE_BINS = np.array([20, 40, 60, 80])


def discretize_state(severity: float, inventory_ratio: float, shortage: float) -> tuple[int, int, int]:
    return (
        int(np.digitize(severity, SEVERITY_BINS)),
        int(np.digitize(inventory_ratio, INVENTORY_RATIO_BINS)),
        int(np.digitize(shortage, SHORTAGE_BINS)),
    )


def policy_cost_multiplier(level: str) -> float:
    return {"Low": 1.35, "Moderate": 1.00, "High": 0.72}[level]


def train_q_policy(
    product: ProductProfile,
    scenario: ScenarioProfile,
    *,
    budget_level: str,
    episodes: int = 6500,
    seed: int = SEED,
) -> np.ndarray:
    rng = np.random.default_rng(seed + 2701)
    q = np.zeros((5, 4, 5, len(RL_ACTIONS)), dtype=np.float64)
    alpha = 0.11
    gamma = 0.93
    exposure = product_scenario_exposure(product, scenario)
    budget_cost = policy_cost_multiplier(budget_level)

    for episode in range(episodes):
        severity = rng.uniform(5, 100)
        inventory_ratio = rng.uniform(0.25, 1.10)
        shortage = rng.uniform(2, 95)
        epsilon = max(0.04, 0.85 * (1 - episode / episodes))

        for _ in range(16):
            state = discretize_state(severity, inventory_ratio, shortage)
            if rng.random() < epsilon:
                action_idx = int(rng.integers(len(RL_ACTIONS)))
            else:
                action_idx = int(np.argmax(q[state]))
            action = RL_ACTIONS[action_idx]

            effective_severity = severity * (1 - action["severity_relief"])
            next_inventory = np.clip(
                inventory_ratio
                - 0.10 * (effective_severity / 100) * exposure
                + action["inventory_boost"]
                + rng.normal(0, 0.025),
                0.12,
                1.30,
            )
            next_shortage = np.clip(
                shortage
                + 14 * (effective_severity / 100) * exposure
                - 34 * action["inventory_boost"]
                - 16 * action["delay_relief"]
                - 10 * action["demand_relief"]
                + rng.normal(0, 2.5),
                0,
                100,
            )
            price_pressure = np.clip(
                5
                + 34 * (effective_severity / 100) * exposure
                + 0.24 * next_shortage
                - 16 * action["tariff_relief"]
                - 7 * action["delay_relief"]
                - 4 * action["demand_relief"],
                0,
                120,
            )
            reward = -(
                0.55 * price_pressure
                + 0.42 * next_shortage
                + budget_cost * action["cost"]
                + 7 * max(0, 0.45 - next_inventory)
            )

            next_severity = np.clip(effective_severity * rng.uniform(0.93, 1.03) - 1.2, 0, 100)
            next_state = discretize_state(next_severity, next_inventory, next_shortage)
            td_target = reward + gamma * np.max(q[next_state])
            q[state + (action_idx,)] += alpha * (td_target - q[state + (action_idx,)])
            severity, inventory_ratio, shortage = next_severity, next_inventory, next_shortage

    return q


def recommend_policy_actions(
    config: SimulationConfig,
    forecast: pd.DataFrame,
    q_table: np.ndarray,
) -> pd.DataFrame:
    product = PRODUCTS[config.product]
    recommendations = []
    for _, row in forecast.iterrows():
        inventory_ratio = row["inventory_days"] / product.baseline_inventory_days
        state = discretize_state(row["severity"], inventory_ratio, row["shortage_risk_pct"])
        action_idx = int(np.argmax(q_table[state]))
        action = RL_ACTIONS[action_idx]
        recommendations.append(
            {
                "date": row["date"],
                "recommended_action": action["name"],
                "synthetic_policy_cost": action["cost"] * policy_cost_multiplier(config.policy_budget_level),
                "state_severity": row["severity"],
                "state_inventory_ratio": inventory_ratio,
                "state_shortage_risk": row["shortage_risk_pct"],
            }
        )
    return pd.DataFrame(recommendations)




def risk_label(value: float) -> str:
    if value < 20:
        return "Low"
    if value < 40:
        return "Moderate"
    if value < 60:
        return "Elevated"
    if value < 80:
        return "High"
    return "Severe"


def generate_agent_report(
    config: SimulationConfig,
    forecast: pd.DataFrame,
    metrics: pd.DataFrame,
    feature_importance: pd.DataFrame,
) -> str:
    product = PRODUCTS[config.product]
    scenario = SCENARIOS[config.scenario]
    peak_price_row = forecast.loc[forecast["price_change_pct"].idxmax()]
    peak_shortage_row = forecast.loc[forecast["shortage_risk_pct"].idxmax()]
    worst_gap_row = forecast.loc[forecast["supply_demand_gap_index"].idxmin()]
    top_drivers = feature_importance.head(7)["feature"].tolist()
    dominant_actions = forecast["recommended_action"].value_counts().head(3).index.tolist()

    ensemble_metrics = metrics[metrics["model"] == "Weighted ensemble"].copy()
    metric_lines = "\n".join(
        f"- {row.target}: MAE {row.MAE:.2f}, RMSE {row.RMSE:.2f}, R² {row.R2:.3f}"
        for row in ensemble_metrics.itertuples()
    )

    first = forecast.iloc[0]
    last = forecast.iloc[-1]
    report = f"""
# AI War–Import Impact Report

**Author:** Yunqi Liu  
**Mentor:** Dr. Qingyang Xiao  
**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  
**Product:** {config.product} ({product.hs_code_proxy})  
**Scenario:** {config.scenario}  
**U.S. market:** {config.us_market}

## Executive summary

The simulator evaluates a **{config.severity:.0f}/100** disruption lasting approximately **{config.duration_months} months**. For the selected product, the scenario-to-product route exposure score is **{product_scenario_exposure(product, scenario):.2f}** and import dependence is **{product.import_dependency:.0%}**.

The modeled peak price change is **{peak_price_row['price_change_pct']:.1f}%** in **{peak_price_row['date'].strftime('%B %Y')}**, with an approximate interval from **{peak_price_row['price_change_pct_low']:.1f}% to {peak_price_row['price_change_pct_high']:.1f}%**. Peak shortage risk is **{peak_shortage_row['shortage_risk_pct']:.1f}% ({risk_label(float(peak_shortage_row['shortage_risk_pct']))})**. The most negative modeled supply–demand gap is **{worst_gap_row['supply_demand_gap_index']:.1f} index points** in **{worst_gap_row['date'].strftime('%B %Y')}**.

The first-month projected pre-tax price is **${first['projected_pre_tax_price_usd']:,.2f}**, and the final-month projection is **${last['projected_pre_tax_price_usd']:,.2f}**. With the user-entered local checkout tax assumption of **{config.local_sales_tax_pct:.2f}%**, the first-month checkout estimate is **${first['projected_checkout_price_usd']:,.2f}**.

## Scenario interpretation

{scenario.narrative}

- Baseline inventory: {product.baseline_inventory_days:.0f} days
- Forecast minimum inventory: {forecast['inventory_days'].min():.1f} days
- Forecast maximum port delay: {forecast['port_delay_days'].max():.1f} days
- Forecast minimum import-volume index: {forecast['import_volume_index'].min():.1f}
- Forecast maximum effective tariff/duty assumption: {forecast['tariff_rate_pct'].max():.2f}%

## Main modeled drivers

The random-forest explainability layer ranks these features most highly across all four targets: **{', '.join(top_drivers)}**. Feature importance describes predictive contribution in the synthetic model; it does not prove causation.

## RL mitigation experiment

The policy agent most often selects: **{'; '.join(dominant_actions)}**. These actions minimize a synthetic reward function and require legal, budget, equity, and feasibility review in any real application.

## Stakeholder guidance

### Residents

- Build a flexible household budget rather than reacting to a single point forecast.
- Compare substitutes and total ownership/usage cost; avoid panic buying that can worsen shortages.
- Use official consumer-protection and emergency-management communications for verified local guidance.

### Sellers and buyers

- Track supplier concentration, lead time, inventory days, contract exposure, and port bottlenecks together.
- Prequalify alternate suppliers and transport modes, but verify quality, compliance, sanctions, and customs requirements.
- Communicate price and availability changes transparently and document the basis for emergency surcharges.

### Government and public agencies

- Monitor verified trade, energy, port, inventory, and consumer-price indicators at a regular cadence.
- Evaluate targeted logistics support, temporary duty relief, emergency inventories, and demand-management measures with legal authority and distributional impacts in mind.
- Separate public communication from speculative model outputs and publish uncertainty and data freshness.

## Model holdout diagnostics

{metric_lines}

## Limitations and responsible AI

1. The default training data are synthetic stress tests, not historical evidence of a specific real conflict.
2. News volume is not ground truth; live data must be triangulated across authoritative sources.
3. Forecast intervals represent model dispersion and residual error, not the full uncertainty of geopolitics.
4. Product HS classification, tariff law, sanctions, state/local taxes, and policy authority require expert verification.
5. The map is illustrative and must not be used for navigation, targeting, or operational planning.
6. Results can change materially with different severity, duration, substitution, inventory, and demand assumptions.
"""
    return textwrap.dedent(report).strip()


