"""Run 4.3.1-4.3.2 BESS dispatch, revenue, and price-erosion sensitivities."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import simulate_bess_dispatch as simulation


WIN_RATES = (1.00, 0.75, 0.50, 0.35, 0.25, 0.15)
CAPACITY_FEES_EUR_PER_MW_H = (0.0, 5.0, 10.0, 15.0, 20.0)
# Availability scales capacity payments; no outage schedule is provided to derate dispatch.
CAPACITY_AVAILABILITY = 0.90
PRICE_EROSION_RATES = (0.10, 0.20, 0.30)

PROCESSED_DIR = simulation.PROCESSED_DIR
FIGURES_DIR = simulation.FIGURES_DIR
LOGGER = logging.getLogger("bess_sensitivity")


def _financial_metrics(
    operating_metrics: dict[str, float],
    capacity_fee: float,
    capacity_availability: float,
) -> dict[str, float]:
    _, financials = simulation._lifecycle_cash_flows(
        operating_metrics,
        include_capacity_revenue=True,
        capacity_fee_eur_per_mw_h=capacity_fee,
        capacity_availability_ratio=capacity_availability,
    )
    return financials


def _find_break_even_win_rate(
    data: pd.DataFrame, matrix: pd.DataFrame
) -> float | None:
    _, zero_win_operating = simulation._simulate_scenario(
        data,
        use_mavir=True,
        activation_participation_ratio=0.0,
    )
    zero_win_npv = _financial_metrics(
        zero_win_operating, capacity_fee=0.0, capacity_availability=0.0
    )["npv_eur"]
    points = matrix.loc[
        matrix["capacity_fee_eur_per_mw_h"] == 0,
        ["win_rate_percent", "npv_eur"],
    ].sort_values("win_rate_percent")
    rates = np.insert(points["win_rate_percent"].to_numpy(dtype=float) / 100, 0, 0)
    npvs = np.insert(points["npv_eur"].to_numpy(dtype=float), 0, zero_win_npv)
    if zero_win_npv >= 0:
        return 0.0

    crossings = np.flatnonzero((npvs[:-1] < 0) & (npvs[1:] >= 0))
    if not len(crossings):
        return None

    index = int(crossings[0])
    low_rate, high_rate = rates[index : index + 2]
    low_npv, high_npv = npvs[index : index + 2]
    # Interpolate between simulated win-rate cases; no extra dispatch solves.
    return float(low_rate + (0 - low_npv) * (high_rate - low_rate) / (high_npv - low_npv))


def _build_capacity_matrix(data: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    for win_rate in WIN_RATES:
        LOGGER.info("Evaluating MAVIR win rate %.0f%%.", win_rate * 100)
        _, operating = simulation._simulate_scenario(
            data,
            use_mavir=True,
            activation_participation_ratio=win_rate,
        )
        for capacity_fee in CAPACITY_FEES_EUR_PER_MW_H:
            financials = _financial_metrics(
                operating,
                capacity_fee=capacity_fee,
                capacity_availability=CAPACITY_AVAILABILITY,
            )
            rows.append(
                {
                    "win_rate_percent": win_rate * 100,
                    "capacity_fee_eur_per_mw_h": capacity_fee,
                    "capacity_availability_percent": CAPACITY_AVAILABILITY * 100,
                    "npv_eur": financials["npv_eur"],
                    "irr_percent": financials["irr_percent"],
                    "annual_gross_cash_flow_eur": financials[
                        "annual_gross_cash_flow_eur"
                    ],
                    "annual_net_cash_flow_eur": financials[
                        "annual_net_cash_flow_eur"
                    ],
                    "simple_payback_years": financials["simple_payback_years"],
                    "discounted_payback_years": financials[
                        "discounted_payback_years"
                    ],
                    "lcos_eur_per_mwh": financials["lcos_eur_per_mwh"],
                    "mavir_activation_revenue_eur": operating[
                        "mavir_activation_revenue_eur"
                    ],
                    "equivalent_cycles_per_year": operating["equivalent_cycles"],
                }
            )
    return pd.DataFrame(rows)


def _build_price_erosion(data: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    for erosion in PRICE_EROSION_RATES:
        LOGGER.info("Evaluating MAVIR-DAM spread erosion of %.0f%%.", erosion * 100)
        _, operating = simulation._simulate_scenario(
            data,
            use_mavir=True,
            activation_participation_ratio=1.0,
            price_erosion_ratio=erosion,
        )
        financials = _financial_metrics(
            operating, capacity_fee=0.0, capacity_availability=0.0
        )
        rows.append(
            {
                "mavir_dam_spread_erosion_percent": erosion * 100,
                "win_rate_percent": 100.0,
                "capacity_availability_percent": CAPACITY_AVAILABILITY * 100,
                "capacity_fee_eur_per_mw_h": 0.0,
                "npv_eur": financials["npv_eur"],
                "irr_percent": financials["irr_percent"],
                "annual_gross_cash_flow_eur": financials[
                    "annual_gross_cash_flow_eur"
                ],
                "annual_net_cash_flow_eur": financials[
                    "annual_net_cash_flow_eur"
                ],
                "mavir_activation_revenue_eur": operating[
                    "mavir_activation_revenue_eur"
                ],
            }
        )
    return pd.DataFrame(rows)


def _print_capacity_matrix(matrix: pd.DataFrame) -> None:
    print("\nNPV (IRR) matrix — 90% capacity availability")
    fees = sorted(matrix["capacity_fee_eur_per_mw_h"].unique())
    header = "Win rate".ljust(12) + "".join(f"{fee:>24.0f} EUR/MW/h" for fee in fees)
    print(header)
    for win_rate in WIN_RATES:
        row = matrix.loc[matrix["win_rate_percent"] == win_rate * 100].set_index(
            "capacity_fee_eur_per_mw_h"
        )
        values = "".join(
            f"{row.loc[fee, 'npv_eur'] / 1_000_000:>9.2f} M€ / "
            f"{row.loc[fee, 'irr_percent']:>6.2f}%"
            for fee in fees
        )
        print(f"{win_rate:>7.0%}    {values}")


def _plot_capacity_matrix(matrix: pd.DataFrame) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pivot_npv = matrix.pivot(
        index="win_rate_percent",
        columns="capacity_fee_eur_per_mw_h",
        values="npv_eur",
    ).sort_index(ascending=True)
    pivot_irr = matrix.pivot(
        index="win_rate_percent",
        columns="capacity_fee_eur_per_mw_h",
        values="irr_percent",
    ).reindex(index=pivot_npv.index, columns=pivot_npv.columns)
    values = pivot_npv.to_numpy() / 1_000_000

    figure, axis = plt.subplots(figsize=(12, 7), constrained_layout=True)
    image = axis.imshow(values, aspect="auto", cmap="RdYlGn", origin="lower")
    axis.set_xticks(
        np.arange(len(pivot_npv.columns)),
        labels=[f"{fee:.0f}" for fee in pivot_npv.columns],
    )
    axis.set_yticks(
        np.arange(len(pivot_npv.index)),
        labels=[f"{rate:.0f}%" for rate in pivot_npv.index],
    )
    axis.set_xlabel("Kapacitásdíj (EUR/MW/h)")
    axis.set_ylabel("MAVIR aktiválási elnyerési arány (%)")
    axis.set_title(
        "NPV és IRR érzékenysége az aktiválási arányra és kapacitásdíjra "
        "(90% rendelkezésre állás)"
    )
    for row in range(len(pivot_npv.index)):
        for column in range(len(pivot_npv.columns)):
            color = "black" if abs(values[row, column]) > 1.5 else "white"
            axis.text(
                column,
                row,
                f"{values[row, column]:.2f} M€\n"
                f"{pivot_irr.iloc[row, column]:.1f}% IRR",
                ha="center",
                va="center",
                color=color,
                fontsize=8,
            )
    colorbar = figure.colorbar(image, ax=axis)
    colorbar.set_label("NPV (millió EUR)")
    output = FIGURES_DIR / "sensitivity_matrix.png"
    figure.savefig(output, dpi=300)
    plt.close(figure)
    return output


def main() -> None:
    simulation._validate_configuration()
    data = simulation._prepare_daily_data(simulation._read_market_data())

    matrix = _build_capacity_matrix(data)
    erosion = _build_price_erosion(data)
    break_even = _find_break_even_win_rate(data, matrix)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(PROCESSED_DIR / "bess_sensitivity_matrix_2024.csv", index=False)
    erosion.to_csv(
        PROCESSED_DIR / "bess_sensitivity_price_erosion_2024.csv", index=False
    )
    figure_path = _plot_capacity_matrix(matrix)

    _print_capacity_matrix(matrix)
    if break_even is None:
        print(
            "\nBreak-even MAVIR win rate: NPV remains below zero at a 100% "
            "activation win rate with no capacity fee."
        )
    else:
        print(
            f"\nBreak-even MAVIR win rate: {break_even:.2%} "
            "(linear interpolation between the simulated 0% baseline and "
            "the first positive sensitivity case; no capacity fee)."
        )

    LOGGER.info("MARI/PICASSO balancing-price spread erosion sensitivity:")
    print(
        erosion[
            [
                "mavir_dam_spread_erosion_percent",
                "npv_eur",
                "irr_percent",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:,.2f}")
    )
    LOGGER.info(
        "Assumptions: 90% annual capacity availability; win rate scales observed "
        "system activation; capacity revenue = 5 MW x fee x availability x 8,784 h. "
        "The 2024 market profile repeats over the project life; tax and financing "
        "cash flows are excluded."
    )
    LOGGER.info(
        "Sensitivity figure: %s",
        figure_path.relative_to(simulation.PROJECT_ROOT),
    )
    LOGGER.info(
        "Sensitivity matrix: %s",
        (PROCESSED_DIR / "bess_sensitivity_matrix_2024.csv").relative_to(
            simulation.PROJECT_ROOT
        ),
    )
    LOGGER.info(
        "Price erosion results: %s",
        (PROCESSED_DIR / "bess_sensitivity_price_erosion_2024.csv").relative_to(
            simulation.PROJECT_ROOT
        ),
    )


if __name__ == "__main__":
    main()
