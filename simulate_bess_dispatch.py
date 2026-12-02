"""Simulate 2024 BESS dispatch and 10-year project economics."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


PROJECT_ROOT = Path(__file__).parent
MASTER_FILE = PROJECT_ROOT / "data" / "processed" / "bess_master_data_2024.parquet"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

POWER_MW = 5.0
CAPACITY_MWH = 10.0
SOC_MIN = 0.10
SOC_MAX = 0.90
ROUND_TRIP_EFFICIENCY = 0.86
CHARGE_EFFICIENCY = ROUND_TRIP_EFFICIENCY**0.5
DISCHARGE_EFFICIENCY = ROUND_TRIP_EFFICIENCY**0.5
MAX_DAILY_EQUIVALENT_CYCLES = 1.5

CAPEX_EUR_PER_MWH = 450_000.0
CAPEX_EUR = CAPEX_EUR_PER_MWH * CAPACITY_MWH
ANNUAL_OPEX_RATE = 0.015
LIFETIME_YEARS = 10
WACC = 0.085

# Charge-side tariff only; the user-selected baseline models storage as exempt.
RHD_EUR_PER_MWH = 0.0
CAPACITY_FEE_EUR_PER_MW_H = 0.0
CAPACITY_AVAILABILITY_RATIO = 0.0

# Upper-bound scenario: all observed system activation energy is offered to this BESS,
# capped by its power and SoC. This is not a contracted award or realized revenue.
ACTIVATION_PARTICIPATION_RATIO = 1.0
CALENDAR_DEGRADATION_PER_YEAR = 0.01
CYCLIC_DEGRADATION_PER_EFC = 0.01 / (MAX_DAILY_EQUIVALENT_CYCLES * 366)
INTERVAL_HOURS = 0.25
TIMEZONE = "Europe/Budapest"

SCENARIOS = {
    "HUPX DAM arbitrage": False,
    "Multi-market (HUPX + MAVIR activation)": True,
}

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger("bess_simulation")


def _validate_configuration() -> None:
    if not 0 <= SOC_MIN < SOC_MAX <= 1:
        raise ValueError("SOC_MIN and SOC_MAX must satisfy 0 <= minimum < maximum <= 1")
    if not 0 < CHARGE_EFFICIENCY <= 1 or not 0 < DISCHARGE_EFFICIENCY <= 1:
        raise ValueError("Charge and discharge efficiencies must be in (0, 1]")
    if not np.isclose(
        CHARGE_EFFICIENCY * DISCHARGE_EFFICIENCY, ROUND_TRIP_EFFICIENCY
    ):
        raise ValueError("Charge and discharge efficiencies must multiply to the RTE")
    if POWER_MW <= 0 or CAPACITY_MWH <= 0 or CAPEX_EUR <= 0:
        raise ValueError("Power, capacity, and CAPEX must be positive")
    if not 0 <= CAPACITY_AVAILABILITY_RATIO <= 1:
        raise ValueError("CAPACITY_AVAILABILITY_RATIO must be in [0, 1]")
    if not 0 <= ACTIVATION_PARTICIPATION_RATIO <= 1:
        raise ValueError("ACTIVATION_PARTICIPATION_RATIO must be in [0, 1]")
    if RHD_EUR_PER_MWH < 0:
        raise ValueError("RHD_EUR_PER_MWH cannot be negative")


def _read_market_data() -> pd.DataFrame:
    if not MASTER_FILE.is_file():
        raise FileNotFoundError(f"Master dataset not found: {MASTER_FILE}")

    market = pd.read_parquet(MASTER_FILE)
    required = {
        "timestamp_utc",
        "hupx_dam_eur",
        "mavir_pos_imbalance_eur",
        "mavir_neg_imbalance_eur",
        "mavir_pos_mfrr_rr_activated_kwh",
        "mavir_pos_afrr_activated_kwh",
        "mavir_neg_mfrr_rr_activated_kwh",
        "mavir_neg_afrr_activated_kwh",
    }
    missing_columns = required - set(market.columns)
    if missing_columns:
        raise ValueError(
            "Master dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    if len(market) != 366 * 96:
        raise ValueError(f"Expected 35,136 master rows; found {len(market):,}")
    if market[list(required)].isna().any().any():
        raise ValueError("Master dataset contains missing simulation inputs")

    market["timestamp_utc"] = pd.to_datetime(market["timestamp_utc"], utc=True)
    market = market.sort_values("timestamp_utc").reset_index(drop=True)
    if market["timestamp_utc"].duplicated().any():
        raise ValueError("Master dataset contains duplicate UTC timestamps")

    positive = market["mavir_pos_imbalance_eur"]
    negative = market["mavir_neg_imbalance_eur"]
    if positive.equals(negative):
        LOGGER.info(
            "MAVIR positive/negative prices match in every interval; using the "
            "single imbalance price in both directions."
        )
    else:
        LOGGER.info("MAVIR positive and negative imbalance prices are distinct.")

    return market


def _prepare_daily_data(market: pd.DataFrame) -> pd.DataFrame:
    data = market.copy()
    local_time = data["timestamp_utc"].dt.tz_convert(TIMEZONE)
    local_date = local_time.dt.tz_localize(None).dt.normalize()

    data["local_time"] = local_time
    data["local_date"] = local_date
    data["mavir_balancing_eur"] = data["mavir_pos_imbalance_eur"]
    data["mavir_up_activation_kwh"] = (
        data["mavir_pos_mfrr_rr_activated_kwh"]
        + data["mavir_pos_afrr_activated_kwh"]
    )
    data["mavir_down_activation_kwh"] = (
        data["mavir_neg_mfrr_rr_activated_kwh"]
        + data["mavir_neg_afrr_activated_kwh"]
    )
    return data


def _daily_dispatch(
    day: pd.DataFrame,
    use_mavir: bool,
    activation_participation_ratio: float = ACTIVATION_PARTICIPATION_RATIO,
) -> pd.DataFrame:
    count = len(day)
    if count not in {92, 96, 100}:
        raise ValueError(
            f"Expected 92, 96, or 100 quarter-hours in local day; found {count}"
        )

    capacity = CAPACITY_MWH
    soc_floor = SOC_MIN * capacity
    soc_ceiling = SOC_MAX * capacity
    initial_soc = 0.5 * capacity
    usable_capacity = soc_ceiling - soc_floor

    hupx_price = day["hupx_dam_eur"].to_numpy(dtype=float)
    balancing_price = day["mavir_balancing_eur"].to_numpy(dtype=float)
    if not day["mavir_pos_imbalance_eur"].equals(day["mavir_neg_imbalance_eur"]):
        raise ValueError(
            "This model requires the audited single imbalance price to match "
            "between MAVIR directions."
        )

    if use_mavir:
        up_energy_mwh = (
            day["mavir_up_activation_kwh"].to_numpy(dtype=float)
            / 1000
            * activation_participation_ratio
        )
        down_energy_mwh = (
            day["mavir_down_activation_kwh"].to_numpy(dtype=float)
            / 1000
            * activation_participation_ratio
        )
        up_power_limit = np.minimum(up_energy_mwh, POWER_MW * INTERVAL_HOURS) / INTERVAL_HOURS
        down_power_limit = (
            np.minimum(down_energy_mwh, POWER_MW * INTERVAL_HOURS) / INTERVAL_HOURS
        )
    else:
        up_power_limit = np.zeros(count)
        down_power_limit = np.zeros(count)

    charge_index = np.arange(count)
    discharge_index = count + charge_index
    up_index = 2 * count + charge_index
    down_index = 3 * count + charge_index
    soc_index = 4 * count + charge_index
    mode_index = 5 * count + charge_index
    variable_count = 6 * count

    objective = np.zeros(variable_count)
    objective[charge_index] = INTERVAL_HOURS * (
        hupx_price + RHD_EUR_PER_MWH
    )
    objective[discharge_index] = -INTERVAL_HOURS * hupx_price
    objective[up_index] = -INTERVAL_HOURS * balancing_price
    objective[down_index] = INTERVAL_HOURS * (
        balancing_price + RHD_EUR_PER_MWH
    )

    lower_bounds = np.zeros(variable_count)
    upper_bounds = np.full(variable_count, POWER_MW)
    upper_bounds[up_index] = up_power_limit
    upper_bounds[down_index] = down_power_limit
    lower_bounds[soc_index] = soc_floor
    upper_bounds[soc_index] = soc_ceiling
    lower_bounds[mode_index] = 0
    upper_bounds[mode_index] = 1
    lower_bounds[soc_index[-1]] = initial_soc
    upper_bounds[soc_index[-1]] = initial_soc

    constraint_rows: list[int] = []
    constraint_columns: list[int] = []
    constraint_values: list[float] = []
    constraint_lower = np.full(3 * count + 1, -np.inf)
    constraint_upper = np.full(3 * count + 1, np.inf)

    def add_constraint(
        row: int, columns: list[int], values: list[float], lower: float, upper: float
    ) -> None:
        constraint_rows.extend([row] * len(columns))
        constraint_columns.extend(columns)
        constraint_values.extend(values)
        constraint_lower[row] = lower
        constraint_upper[row] = upper

    for interval in range(count):
        row = interval
        columns = [
            soc_index[interval],
            charge_index[interval],
            discharge_index[interval],
            up_index[interval],
            down_index[interval],
        ]
        values = [
            1.0,
            -CHARGE_EFFICIENCY * INTERVAL_HOURS,
            INTERVAL_HOURS / DISCHARGE_EFFICIENCY,
            INTERVAL_HOURS / DISCHARGE_EFFICIENCY,
            -CHARGE_EFFICIENCY * INTERVAL_HOURS,
        ]
        rhs = initial_soc
        if interval:
            columns.append(soc_index[interval - 1])
            values.append(-1.0)
            rhs = 0.0
        add_constraint(row, columns, values, rhs, rhs)

        # Keep daily throughput within the cycle-life assumption used for degradation.
        add_constraint(
            count + 2 * interval,
            [charge_index[interval], down_index[interval], mode_index[interval]],
            [1.0, 1.0, -POWER_MW],
            -np.inf,
            0.0,
        )
        add_constraint(
            count + 2 * interval + 1,
            [discharge_index[interval], up_index[interval], mode_index[interval]],
            [1.0, 1.0, POWER_MW],
            -np.inf,
            POWER_MW,
        )

    add_constraint(
        3 * count,
        list(discharge_index) + list(up_index),
        [INTERVAL_HOURS] * (2 * count),
        -np.inf,
        MAX_DAILY_EQUIVALENT_CYCLES * usable_capacity,
    )

    matrix = coo_matrix(
        (constraint_values, (constraint_rows, constraint_columns)),
        shape=(3 * count + 1, variable_count),
    ).tocsr()
    result = milp(
        c=objective,
        integrality=np.isin(np.arange(variable_count), mode_index).astype(np.int8),
        bounds=Bounds(lower_bounds, upper_bounds),
        constraints=LinearConstraint(matrix, constraint_lower, constraint_upper),
        options={"mip_rel_gap": 1e-5},
    )
    if not result.success or result.x is None:
        raise RuntimeError(
            f"Dispatch optimization failed for {day['local_date'].iloc[0]}: "
            f"{result.message}"
        )

    solution = result.x
    dispatch = pd.DataFrame(
        {
            "timestamp_utc": day["timestamp_utc"].to_numpy(),
            "timestamp_cet": day["local_time"].to_numpy(),
            "local_date": day["local_date"].to_numpy(),
            "hupx_dam_eur": hupx_price,
            "mavir_balancing_eur": balancing_price,
            "charge_mw": solution[charge_index],
            "discharge_mw": solution[discharge_index],
            "mavir_up_discharge_mw": solution[up_index],
            "mavir_down_charge_mw": solution[down_index],
            "soc_mwh": np.concatenate(([initial_soc], solution[soc_index][:-1])),
            "soc_end_mwh": solution[soc_index],
        }
    )
    dispatch["total_charge_mw"] = (
        dispatch["charge_mw"] + dispatch["mavir_down_charge_mw"]
    )
    dispatch["total_discharge_mw"] = (
        dispatch["discharge_mw"] + dispatch["mavir_up_discharge_mw"]
    )
    return dispatch


def _simulate_scenario(
    data: pd.DataFrame,
    use_mavir: bool,
    activation_participation_ratio: float = ACTIVATION_PARTICIPATION_RATIO,
    price_erosion_ratio: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    if not 0 <= price_erosion_ratio <= 1:
        raise ValueError("price_erosion_ratio must be in [0, 1]")
    scenario_data = data
    if price_erosion_ratio:
        scenario_data = data.copy()
        scenario_data["mavir_balancing_eur"] = (
            data["hupx_dam_eur"]
            + (data["mavir_pos_imbalance_eur"] - data["hupx_dam_eur"])
            * (1 - price_erosion_ratio)
        )
    daily_dispatch = [
        _daily_dispatch(
            day,
            use_mavir,
            activation_participation_ratio,
        )
        for _, day in scenario_data.groupby("local_date", sort=True)
    ]
    dispatch = pd.concat(daily_dispatch, ignore_index=True)
    if len(dispatch) != len(scenario_data):
        raise AssertionError("Dispatch output must contain one row per market interval")

    dispatch["interval_hours"] = INTERVAL_HOURS
    dispatch["hupx_revenue_eur"] = (
        dispatch["discharge_mw"] - dispatch["charge_mw"]
    ) * dispatch["hupx_dam_eur"] * INTERVAL_HOURS
    dispatch["mavir_activation_revenue_eur"] = (
        dispatch["mavir_up_discharge_mw"] - dispatch["mavir_down_charge_mw"]
    ) * dispatch["mavir_balancing_eur"] * INTERVAL_HOURS
    dispatch["rhd_cost_eur"] = (
        dispatch["total_charge_mw"] * RHD_EUR_PER_MWH * INTERVAL_HOURS
    )
    dispatch["variable_market_cash_flow_eur"] = (
        dispatch["hupx_revenue_eur"]
        + dispatch["mavir_activation_revenue_eur"]
    )

    activation_revenue = float(dispatch["mavir_activation_revenue_eur"].sum())
    hupx_revenue = float(dispatch["hupx_revenue_eur"].sum())
    rhd_cost = float(dispatch["rhd_cost_eur"].sum())
    charge_mwh = float(dispatch["total_charge_mw"].sum() * INTERVAL_HOURS)
    discharge_mwh = float(dispatch["total_discharge_mw"].sum() * INTERVAL_HOURS)
    equivalent_cycles = discharge_mwh / (CAPACITY_MWH * (SOC_MAX - SOC_MIN))

    annual_calendar_fade = CALENDAR_DEGRADATION_PER_YEAR
    annual_cyclic_fade = CYCLIC_DEGRADATION_PER_EFC * equivalent_cycles
    annual_total_fade = min(annual_calendar_fade + annual_cyclic_fade, 0.99)

    return dispatch, {
        "hupx_revenue_eur": hupx_revenue,
        "mavir_activation_revenue_eur": activation_revenue,
        "variable_market_cash_flow_eur": hupx_revenue + activation_revenue,
        "rhd_cost_eur": rhd_cost,
        "charge_mwh": charge_mwh,
        "discharge_mwh": discharge_mwh,
        "equivalent_cycles": equivalent_cycles,
        "calendar_fade_per_year": annual_calendar_fade,
        "cyclic_fade_per_year": annual_cyclic_fade,
        "total_capacity_fade_per_year": annual_total_fade,
    }


def _npv(rate: float, cash_flows: np.ndarray) -> float:
    periods = np.arange(len(cash_flows), dtype=float)
    return float(np.sum(cash_flows / ((1 + rate) ** periods)))


def _irr(cash_flows: np.ndarray) -> float:
    if not (np.any(cash_flows < 0) and np.any(cash_flows > 0)):
        return float("nan")
    low = -0.9999
    high = 1.0
    low_value = _npv(low, cash_flows)
    high_value = _npv(high, cash_flows)
    while low_value * high_value > 0 and high < 1_000_000:
        high = high * 2 + 1
        high_value = _npv(high, cash_flows)
    if low_value * high_value > 0:
        return float("nan")
    for _ in range(200):
        middle = (low + high) / 2
        middle_value = _npv(middle, cash_flows)
        if abs(middle_value) < 1e-7:
            return middle
        if low_value * middle_value <= 0:
            high = middle
            high_value = middle_value
        else:
            low = middle
            low_value = middle_value
    return (low + high) / 2


def _payback(cash_flows: np.ndarray, rate: float = 0.0) -> float:
    discounted = cash_flows / (1 + rate) ** np.arange(len(cash_flows))
    cumulative = np.cumsum(discounted)
    recovered = np.flatnonzero(cumulative >= 0)
    if not len(recovered):
        return float("nan")
    period = int(recovered[0])
    if period == 0:
        return 0.0
    previous = cumulative[period - 1]
    current = cumulative[period]
    if current == previous:
        return float(period)
    return period - 1 + (-previous / (current - previous))


def _lifecycle_cash_flows(
    metrics: dict[str, float],
    include_capacity_revenue: bool,
    capacity_fee_eur_per_mw_h: float | None = None,
    capacity_availability_ratio: float | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    opex = CAPEX_EUR * ANNUAL_OPEX_RATE
    capacity_fee = (
        CAPACITY_FEE_EUR_PER_MW_H
        if capacity_fee_eur_per_mw_h is None
        else capacity_fee_eur_per_mw_h
    )
    availability_ratio = (
        CAPACITY_AVAILABILITY_RATIO
        if capacity_availability_ratio is None
        else capacity_availability_ratio
    )
    if capacity_fee < 0:
        raise ValueError("capacity_fee_eur_per_mw_h cannot be negative")
    if not 0 <= availability_ratio <= 1:
        raise ValueError("capacity_availability_ratio must be in [0, 1]")
    capacity_retention = 1.0
    rows = [
        {
            "year": 0,
            "capacity_retention": 1.0,
            "gross_cash_flow_eur": 0.0,
            "opex_eur": 0.0,
            "rhd_cost_eur": 0.0,
            "capacity_revenue_eur": 0.0,
            "net_cash_flow_eur": -CAPEX_EUR,
            "discounted_cash_flow_eur": -CAPEX_EUR,
        }
    ]
    for year in range(1, LIFETIME_YEARS + 1):
        variable_cash_flow = metrics["variable_market_cash_flow_eur"] * capacity_retention
        rhd = metrics["rhd_cost_eur"] * capacity_retention
        capacity_revenue = 0.0
        if include_capacity_revenue:
            capacity_revenue = (
                POWER_MW
                * capacity_fee
                * availability_ratio
                * 24
                * 366
            )
        gross = variable_cash_flow + capacity_revenue
        net = gross - opex - rhd
        rows.append(
            {
                "year": year,
                "capacity_retention": capacity_retention,
                "gross_cash_flow_eur": gross,
                "opex_eur": opex,
                "rhd_cost_eur": rhd,
                "capacity_revenue_eur": capacity_revenue,
                "net_cash_flow_eur": net,
                "discounted_cash_flow_eur": net / (1 + WACC) ** year,
            }
        )
        capacity_retention *= 1 - metrics["total_capacity_fade_per_year"]

    cash_flow_table = pd.DataFrame(rows)
    cash_flows = cash_flow_table["net_cash_flow_eur"].to_numpy()
    operating_years = cash_flow_table.loc[cash_flow_table["year"] > 0]
    discount_factors = (1 + WACC) ** operating_years["year"].to_numpy(dtype=float)
    discounted_energy = float(
        np.sum(
            metrics["discharge_mwh"]
            * operating_years["capacity_retention"].to_numpy(dtype=float)
            / discount_factors
        )
    )
    discounted_costs = CAPEX_EUR + float(
        np.sum(
            (
                operating_years["opex_eur"].to_numpy(dtype=float)
                + operating_years["rhd_cost_eur"].to_numpy(dtype=float)
            )
            / discount_factors
        )
    )
    financials = {
        "annual_gross_cash_flow_eur": float(
            cash_flow_table.loc[cash_flow_table["year"] == 1, "gross_cash_flow_eur"].iloc[0]
        ),
        "annual_net_cash_flow_eur": float(
            cash_flow_table.loc[cash_flow_table["year"] == 1, "net_cash_flow_eur"].iloc[0]
        ),
        "npv_eur": _npv(WACC, cash_flows),
        "irr_percent": _irr(cash_flows) * 100,
        "simple_payback_years": _payback(cash_flows),
        "discounted_payback_years": _payback(cash_flows, WACC),
        "lcos_eur_per_mwh": (
            discounted_costs / discounted_energy
            if discounted_energy > 0
            else float("nan")
        ),
        "annual_opex_eur": opex,
        "annual_capacity_revenue_eur": float(
            cash_flow_table.loc[
                cash_flow_table["year"] == 1, "capacity_revenue_eur"
            ].iloc[0]
        ),
    }
    return cash_flow_table, financials


def _make_figures(
    dispatch_by_scenario: dict[str, pd.DataFrame],
    cashflows_by_scenario: dict[str, pd.DataFrame],
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    multi_market_name = "Multi-market (HUPX + MAVIR activation)"
    chosen = dispatch_by_scenario[multi_market_name].copy()
    local_time = pd.to_datetime(chosen["timestamp_cet"])
    quarter_index = local_time.dt.hour * 4 + local_time.dt.minute // 15
    chosen["quarter_index"] = quarter_index
    chosen["soc_percent"] = chosen["soc_mwh"] / CAPACITY_MWH * 100
    daily_profile = chosen.groupby(["local_date", "quarter_index"]).agg(
        charge_mw=("total_charge_mw", "mean"),
        discharge_mw=("total_discharge_mw", "mean"),
        soc_percent=("soc_percent", "mean"),
    )
    profile = daily_profile.groupby("quarter_index").mean()
    x_hours = profile.index.to_numpy() / 4

    figure, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    axes[0].plot(x_hours, profile["charge_mw"], label="Töltés (MW)", color="#277da1")
    axes[0].plot(
        x_hours,
        profile["discharge_mw"],
        label="Kisütés (MW)",
        color="#f3722c",
    )
    axes[0].set_ylabel("Átlagos teljesítmény (MW)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].plot(
        x_hours,
        profile["soc_percent"],
        label="Töltöttségi szint - SoC (%)",
        color="#43aa8b",
    )
    axes[1].set_ylabel("Töltöttségi szint - SoC (%)")
    axes[1].set_xlabel("Idő (óra)")
    axes[1].set_xticks(range(0, 25, 2))
    axes[1].grid(alpha=0.25)
    figure.suptitle("Átlagos napi BESS üzemeltetési profil (többpiacos szcenárió)")
    figure.savefig(FIGURES_DIR / "daily_average_dispatch.png", dpi=300)
    figure.savefig(FIGURES_DIR / "daily_average_dispatch.svg", dpi=300)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(11, 6), constrained_layout=True)
    scenario_labels = {
        "HUPX DAM arbitrage": "HUPX DAM arbitrázs",
        "Multi-market (HUPX + MAVIR activation)": "Többpiacos (HUPX + MAVIR aktiválás)",
    }
    maximum = 0.0
    for scenario, cashflows in cashflows_by_scenario.items():
        years = cashflows["year"].to_numpy()
        cumulative = cashflows["net_cash_flow_eur"].cumsum().to_numpy() / 1_000_000
        discounted = cashflows["discounted_cash_flow_eur"].to_numpy().copy()
        discounted[0] = -CAPEX_EUR
        discounted_cumulative = np.cumsum(discounted) / 1_000_000
        maximum = max(
            maximum,
            float(np.max(cumulative)),
            float(np.max(discounted_cumulative)),
        )
        label = scenario_labels.get(scenario, scenario)
        axis.plot(years, cumulative, marker="o", label=f"{label}: kumulált cash-flow")
        axis.plot(
            years,
            discounted_cumulative,
            marker=".",
            linestyle="--",
            label=f"{label}: kumulált diszkontált NPV",
        )
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Projektév (év)")
    axis.set_ylabel("Kumulált cash-flow és diszkontált NPV (millió EUR)")
    upper_limit = max(10.0, float(np.ceil((maximum + 1) / 2) * 2))
    axis.set_yticks(np.arange(-4, upper_limit + 0.1, 2))
    axis.set_ylim(-4, upper_limit)
    axis.set_title("10 éves kumulált cash-flow és diszkontált NPV")
    axis.set_xticks(range(0, LIFETIME_YEARS + 1))
    axis.grid(alpha=0.25)
    axis.legend(fontsize="small")
    figure.savefig(FIGURES_DIR / "lifecycle_cashflow_npv.png", dpi=300)
    figure.savefig(FIGURES_DIR / "lifecycle_cashflow_npv.svg", dpi=300)
    plt.close(figure)


def main() -> None:
    _validate_configuration()
    market = _read_market_data()
    data = _prepare_daily_data(market)

    scenario_rows: list[dict[str, float | str]] = []
    dispatch_by_scenario: dict[str, pd.DataFrame] = {}
    cashflows_by_scenario: dict[str, pd.DataFrame] = {}
    for scenario, use_mavir in SCENARIOS.items():
        LOGGER.info("Optimizing %s.", scenario)
        dispatch, operating = _simulate_scenario(data, use_mavir)
        cashflows, financials = _lifecycle_cash_flows(operating, use_mavir)
        dispatch_by_scenario[scenario] = dispatch
        cashflows_by_scenario[scenario] = cashflows
        scenario_rows.append(
            {
                "scenario": scenario,
                **operating,
                **financials,
                "capex_eur": CAPEX_EUR,
                "wacc_percent": WACC * 100,
                "lifetime_years": LIFETIME_YEARS,
                "rhd_eur_per_mwh": RHD_EUR_PER_MWH,
                "capacity_fee_eur_per_mw_h": CAPACITY_FEE_EUR_PER_MW_H,
                "capacity_availability_ratio": CAPACITY_AVAILABILITY_RATIO,
                "activation_participation_ratio": (
                    ACTIVATION_PARTICIPATION_RATIO if use_mavir else 0.0
                ),
            }
        )

    summary = pd.DataFrame(scenario_rows)
    annual = pd.concat(
        [
            cashflows.assign(scenario=scenario)
            for scenario, cashflows in cashflows_by_scenario.items()
        ],
        ignore_index=True,
    )
    dispatch_output = pd.concat(
        [
            dispatch.assign(scenario=scenario)
            for scenario, dispatch in dispatch_by_scenario.items()
        ],
        ignore_index=True,
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(PROCESSED_DIR / "bess_simulation_summary_2024.csv", index=False)
    annual.to_csv(
        PROCESSED_DIR / "bess_simulation_annual_cashflows.csv", index=False
    )
    dispatch_output.to_csv(
        PROCESSED_DIR / "bess_simulation_dispatch_2024.csv", index=False
    )
    _make_figures(dispatch_by_scenario, cashflows_by_scenario)

    LOGGER.info("Master rows: %s", len(market))
    LOGGER.info(
        "Average positive balancing energy price: %.2f EUR/MWh",
        market["mavir_pos_imbalance_eur"].mean(),
    )
    LOGGER.info(
        "Average negative balancing energy price: %.2f EUR/MWh",
        market["mavir_neg_imbalance_eur"].mean(),
    )
    LOGGER.info(
        "Positive and negative prices equal in every interval: %s",
        market["mavir_pos_imbalance_eur"].equals(
            market["mavir_neg_imbalance_eur"]
        ),
    )
    LOGGER.info("RHD baseline: %.2f EUR/MWh (charging only)", RHD_EUR_PER_MWH)
    LOGGER.info(
        "Capacity fee baseline: %.2f EUR/MW/h; availability %.0f%%",
        CAPACITY_FEE_EUR_PER_MW_H,
        CAPACITY_AVAILABILITY_RATIO * 100,
    )
    LOGGER.info(
        "MAVIR activation participation: %.0f%% of observed system activation, "
        "subject to BESS constraints; this is an optimistic upper bound, not an award.",
        ACTIVATION_PARTICIPATION_RATIO * 100,
    )
    LOGGER.info(
        "The 10-year projection repeats 2024 market conditions without price "
        "escalation, tax, or financing cash flows."
    )
    LOGGER.info(
        "Capacity fade: 1.00%% calendar/year plus cycling degradation at "
        "%.2f simulated EFC/year.",
        operating["equivalent_cycles"],
    )
    for row in summary.itertuples(index=False):
        print(
            f"{row.scenario}: NPV EUR {row.npv_eur:,.0f}; "
            f"IRR {row.irr_percent:.2f}%"
        )
    LOGGER.info(
        "Simulation summary: %s",
        (PROCESSED_DIR / "bess_simulation_summary_2024.csv").relative_to(PROJECT_ROOT),
    )
    LOGGER.info(
        "Annual cash flows: %s",
        (PROCESSED_DIR / "bess_simulation_annual_cashflows.csv").relative_to(PROJECT_ROOT),
    )
    LOGGER.info(
        "Dispatch profiles: %s",
        (PROCESSED_DIR / "bess_simulation_dispatch_2024.csv").relative_to(PROJECT_ROOT),
    )
    LOGGER.info("Figures: %s", FIGURES_DIR.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
