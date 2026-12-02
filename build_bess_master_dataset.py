"""Build the 2024 BESS master dataset from the supplied real market data."""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path

import pandas as pd


YEAR = 2024
TIMEZONE = "Europe/Budapest"
PROJECT_ROOT = Path(__file__).parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MAVIR_DIR = RAW_DATA_DIR / "mavir"

OUTPUT_COLUMNS = [
    "timestamp_utc",
    "timestamp_cet",
    "quarter_hour_index",
    "hupx_dam_eur",
    "mavir_pos_imbalance_eur",
    "mavir_neg_imbalance_eur",
    "mavir_pos_mfrr_rr_activated_kwh",
    "mavir_pos_mfrr_rr_activated_fee_huf",
    "mavir_pos_afrr_activated_kwh",
    "mavir_pos_afrr_activated_fee_huf",
    "mavir_neg_mfrr_rr_activated_kwh",
    "mavir_neg_mfrr_rr_activated_fee_huf",
    "mavir_neg_afrr_activated_kwh",
    "mavir_neg_afrr_activated_fee_huf",
]

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger("bess_master")


def _input_file(filename: str) -> Path:
    canonical_path = RAW_DATA_DIR / filename
    legacy_path = PROJECT_ROOT / filename
    return canonical_path if canonical_path.is_file() else legacy_path


def _key(value: object) -> str:
    normalized = unicodedata.normalize("NFKD", str(value).lower())
    ascii_name = "".join(
        character for character in normalized if not unicodedata.combining(character)
    )
    return re.sub(r"[^a-z0-9]+", "", ascii_name)


def _cell_key(value: object) -> str:
    return "" if pd.isna(value) else _key(value)


def _numeric(values: pd.Series, column: str) -> pd.Series:
    def parse_value(value: object) -> object:
        if pd.isna(value) or isinstance(value, (int, float)):
            return value
        text = str(value).strip().replace("\u00a0", "").replace(" ", "")
        if "," in text and "." in text:
            if text.rfind(",") > text.rfind("."):
                text = text.replace(".", "").replace(",", ".")
            else:
                text = text.replace(",", "")
        else:
            text = text.replace(",", ".")
        return text

    normalized = values.map(parse_value)
    parsed = pd.to_numeric(normalized, errors="coerce")
    invalid = parsed.isna() & values.notna() & values.astype(str).str.strip().ne("")
    if invalid.any():
        raise ValueError(f"Column {column!r} contains non-numeric values")
    return parsed.astype(float)


def _find_column(
    columns: list[object], predicate: Callable[[str], bool], label: str
) -> int:
    matches = [
        index for index, name in enumerate(columns) if predicate(_key(name))
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one {label} column; found {len(matches)} in {columns}"
        )
    return matches[0]


def _local_to_utc(values: pd.Series, label: str) -> pd.Series:
    timestamps = pd.to_datetime(values, errors="coerce", dayfirst=True)
    if timestamps.isna().any():
        raise ValueError(f"{label} contains {int(timestamps.isna().sum())} invalid timestamps")
    if timestamps.dt.tz is not None:
        return timestamps.dt.tz_convert("UTC")
    try:
        localized = _localize_naive_timestamps(timestamps, label)
    except ValueError as error:
        raise ValueError(f"{label} could not be localized to {TIMEZONE}: {error}") from error
    return pd.Series(localized.tz_convert("UTC"), index=values.index, name=values.name)


def _localize_naive_timestamps(
    values: pd.Series | pd.DatetimeIndex, label: str
) -> pd.DatetimeIndex:
    timestamps = pd.DatetimeIndex(values)
    duplicates = timestamps.duplicated(keep=False)
    if duplicates.any():
        counts = pd.Series(timestamps[duplicates]).value_counts()
        if (counts > 2).any():
            raise ValueError(f"{label} contains a local timestamp more than twice")
    ambiguous = ~timestamps.duplicated(keep="first")
    return timestamps.tz_localize(
        TIMEZONE, ambiguous=ambiguous, nonexistent="raise"
    )


def _year_timeline(frequency: str) -> pd.DatetimeIndex:
    # Define 2024 in the Hungarian market timezone before converting to UTC.
    local_start = pd.Timestamp(f"{YEAR}-01-01", tz=TIMEZONE)
    local_end = pd.Timestamp(f"{YEAR + 1}-01-01", tz=TIMEZONE)
    return pd.date_range(
        local_start, local_end, freq=frequency, inclusive="left"
    ).tz_convert("UTC")


def _read_hupx() -> pd.DataFrame:
    path = _input_file("hupx_dam_2024.xlsx")
    if not path.is_file():
        raise FileNotFoundError(f"Required HUPX source not found: {path}")

    source = pd.read_excel(
        path,
        header=None,
        skiprows=3,
        usecols=[0, 1],
        names=["local_timestamp", "hupx_dam_eur"],
    ).dropna(how="all")
    source["timestamp_utc"] = _local_to_utc(source["local_timestamp"], "HUPX timestamps")
    source["hupx_dam_eur"] = _numeric(source["hupx_dam_eur"], "HUPX price")
    result = source[["timestamp_utc", "hupx_dam_eur"]].sort_values(
        "timestamp_utc", kind="stable"
    )

    expected = _year_timeline("h")
    if not result["timestamp_utc"].reset_index(drop=True).equals(
        pd.Series(expected, name="timestamp_utc")
    ):
        raise ValueError("HUPX hourly timestamps do not cover every hour of 2024 exactly once")
    if result["hupx_dam_eur"].isna().any():
        raise ValueError("HUPX source contains missing day-ahead prices")
    return result.reset_index(drop=True)


def _read_mnb_rates() -> pd.Series:
    path = _input_file("mnb_eurhuf_2024.xlsx")
    if not path.is_file():
        raise FileNotFoundError(f"Required MNB source not found: {path}")

    source = pd.read_excel(path)
    columns = list(source.columns)
    date_column = _find_column(columns, lambda name: name == "datumiso", "MNB date")
    rate_column = _find_column(columns, lambda name: name == "eur", "MNB EUR rate")

    dates = pd.to_datetime(source.iloc[:, date_column], errors="coerce", dayfirst=True)
    rates = _numeric(source.iloc[:, rate_column], str(columns[rate_column]))
    if dates.isna().any():
        raise ValueError(f"MNB source contains {int(dates.isna().sum())} invalid dates")
    if (rates.dropna() <= 0).any():
        raise ValueError("MNB EUR/HUF rates must be positive")

    daily = pd.DataFrame({"date": dates.dt.normalize(), "eur_huf": rates}).dropna(
        subset=["eur_huf"]
    )
    daily = daily.drop_duplicates("date", keep="last").set_index("date")["eur_huf"]
    calendar = pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31", freq="D")
    daily = daily.reindex(calendar).ffill().bfill()
    if daily.isna().any():
        raise ValueError("MNB rates do not provide an exchange rate for every day in 2024")
    return daily


def _mavir_month_files(direction: str) -> dict[int, Path]:
    file_prefix = {"positive": "Poz", "negative": "Neg"}[direction]
    legacy_directory = PROJECT_ROOT / "mavir_raw"
    canonical_files = list(
        MAVIR_DIR.glob(f"{file_prefix}_KE_egysegar_2024??_*.xlsx")
    )
    directory = MAVIR_DIR if canonical_files else legacy_directory
    files: dict[int, Path] = {}
    for path in directory.glob(f"{file_prefix}_KE_egysegar_2024??_*.xlsx"):
        match = re.search(r"_2024(\d{2})_", path.name)
        if match:
            month = int(match.group(1))
            if month in files:
                raise ValueError(f"Multiple {direction} MAVIR files found for month {month}")
            files[month] = path

    expected_months = set(range(1, 13))
    if set(files) != expected_months:
        missing = sorted(expected_months - set(files))
        raise FileNotFoundError(
            f"Expected 12 {direction} MAVIR monthly files in {directory}; "
            f"missing months: {missing}"
        )
    return files


def _mavir_header(raw: pd.DataFrame, path: Path) -> tuple[int, list[str]]:
    header_row: int | None = None
    for row_index in range(5, min(8, len(raw))):
        names = [_cell_key(value) for value in raw.iloc[row_index].tolist()]
        has_date = any(name == "datum" for name in names)
        has_period = any(
            "kiegyenlitoenergiaelszamolas" in name and "idoszak" in name
            for name in names
        )
        if has_date and has_period:
            header_row = row_index
            break
    if header_row is None:
        raise ValueError(f"Could not locate the MAVIR table header in rows 6-8 of {path.name}")

    current = raw.iloc[header_row].tolist()
    following = raw.iloc[header_row + 1].tolist() if header_row + 1 < len(raw) else []
    headers = [
        _cell_key(first) + _cell_key(second)
        for first, second in zip(current, following)
    ]
    return header_row, headers


def _read_mavir_month(path: Path, direction: str) -> pd.DataFrame:
    raw = pd.read_excel(path, header=None, dtype=object)
    header_row, headers = _mavir_header(raw, path)
    side = {"positive": "pozitiv", "negative": "negativ"}[direction]

    date_column = _find_column(
        headers, lambda name: name == "datum", f"{direction} MAVIR date"
    )
    period_column = _find_column(
        headers,
        lambda name: "kiegyenlitoenergiaelszamolas" in name and "idoszak" in name,
        f"{direction} MAVIR settlement period",
    )
    price_column = _find_column(
        headers,
        lambda name: "merlegkorikiegyenlitoenergiaegysegar" in name,
        f"{direction} MAVIR balancing price",
    )

    def measure_column(kind: str, fee: bool) -> int:
        def matches(name: str) -> bool:
            if side not in name or kind not in name or "aktivalt" not in name:
                return False
            if "kiegyenlitoszabalyozasienergia" not in name:
                return False
            return ("dija" in name) == fee

        return _find_column(
            headers,
            matches,
            f"{direction} MAVIR {kind} {'fee' if fee else 'activated energy'}",
        )

    columns = {
        "local_date": date_column,
        "settlement_period": period_column,
        "price_huf_kwh": price_column,
        "mfrr_rr_activated_kwh": measure_column("mfrr", False),
        "mfrr_rr_activated_fee_huf": measure_column("mfrr", True),
        "afrr_activated_kwh": measure_column("afrr", False),
        "afrr_activated_fee_huf": measure_column("afrr", True),
    }

    data = raw.iloc[header_row + 1 :].copy()
    date_values = data.iloc[:, date_column]
    period_values = data.iloc[:, period_column]
    has_date = date_values.notna() & date_values.astype(str).str.strip().ne("")
    has_period = period_values.notna() & period_values.astype(str).str.strip().ne("")
    data = data.loc[has_date | has_period]
    date_values = data.iloc[:, date_column]
    period_values = data.iloc[:, period_column]
    if (date_values.isna() | period_values.isna()).any():
        raise ValueError(f"{path.name} contains a row with an incomplete date or interval")

    dates = pd.to_datetime(date_values, errors="coerce")
    if dates.isna().any() or (dates.dt.year != YEAR).any():
        raise ValueError(f"{path.name} contains invalid or non-2024 dates")
    interval_starts = period_values.astype(str).str.extract(
        r"^\s*(\d{1,2}[:+]\d{2})", expand=False
    )
    if interval_starts.isna().any():
        raise ValueError(f"{path.name} contains an invalid settlement period")
    interval_starts = interval_starts.str.replace("+", ":", regex=False)
    offsets = pd.to_timedelta(interval_starts + ":00", errors="coerce")
    if offsets.isna().any():
        raise ValueError(f"{path.name} contains an invalid settlement-period start time")

    prefix = {"positive": "mavir_pos", "negative": "mavir_neg"}[direction]
    result = pd.DataFrame(
        {
            "local_timestamp": dates.dt.normalize().to_numpy() + offsets.to_numpy(),
            f"{prefix}_price_huf_kwh": _numeric(
                data.iloc[:, price_column], "MAVIR HUF/kWh price"
            ),
            **{
                f"{prefix}_{name}": _numeric(
                    data.iloc[:, column], f"{direction} {name}"
                )
                for name, column in columns.items()
                if name not in {"local_date", "settlement_period", "price_huf_kwh"}
            },
        }
    )
    month_match = re.search(r"_2024(\d{2})_", path.name)
    expected_month = int(month_match.group(1)) if month_match else None
    if expected_month is None or (dates.dt.month != expected_month).any():
        raise ValueError(f"{path.name} contains records outside its named month")
    return result


def _read_mavir(direction: str) -> pd.DataFrame:
    monthly_files = _mavir_month_files(direction)
    monthly = [
        _read_mavir_month(monthly_files[month], direction)
        for month in range(1, 13)
    ]
    result = pd.concat(monthly, ignore_index=True).sort_values(
        "local_timestamp", kind="stable"
    )
    try:
        timestamps = _localize_naive_timestamps(result["local_timestamp"], direction)
    except ValueError as error:
        raise ValueError(
            f"{direction} MAVIR timestamps could not be localized to {TIMEZONE}: {error}"
        ) from error
    result["timestamp_utc"] = timestamps.tz_convert("UTC")
    result = result.drop(columns="local_timestamp").sort_values(
        "timestamp_utc", kind="stable"
    )
    if result["timestamp_utc"].duplicated().any():
        raise ValueError(f"{direction} MAVIR files contain duplicate UTC intervals")

    expected = _year_timeline("15min")
    if not result["timestamp_utc"].reset_index(drop=True).equals(
        pd.Series(expected, name="timestamp_utc")
    ):
        raise ValueError(
            f"{direction} MAVIR timestamps do not cover every 15-minute interval of 2024"
        )
    value_columns = result.columns.drop("timestamp_utc")
    if result[value_columns].isna().any().any():
        missing = result[value_columns].isna().sum()
        missing = missing[missing > 0]
        raise ValueError(
            f"{direction} MAVIR source contains missing values: "
            + ", ".join(f"{name}={count}" for name, count in missing.items())
        )
    return result.reset_index(drop=True)


def _merge_market_data(
    hupx: pd.DataFrame, positive: pd.DataFrame, negative: pd.DataFrame, fx_rates: pd.Series
) -> pd.DataFrame:
    mavir = positive.merge(
        negative, on="timestamp_utc", how="inner", validate="one_to_one"
    )
    if len(mavir) != 366 * 96:
        raise ValueError(
            f"Positive and negative MAVIR data do not align; found {len(mavir):,} intervals"
        )

    local_dates = (
        mavir["timestamp_utc"]
        .dt.tz_convert(TIMEZONE)
        .dt.tz_localize(None)
        .dt.normalize()
    )
    eur_huf = local_dates.map(fx_rates)
    if eur_huf.isna().any():
        raise ValueError("MNB EUR/HUF rates do not cover all MAVIR settlement dates")
    mavir["mavir_pos_imbalance_eur"] = (
        mavir["mavir_pos_price_huf_kwh"] * 1000 / eur_huf
    )
    mavir["mavir_neg_imbalance_eur"] = (
        mavir["mavir_neg_price_huf_kwh"] * 1000 / eur_huf
    )
    mavir = mavir.drop(
        columns=["mavir_pos_price_huf_kwh", "mavir_neg_price_huf_kwh"]
    )

    timeline = pd.DataFrame({"timestamp_utc": _year_timeline("15min")})
    master = pd.merge_asof(
        timeline,
        hupx.sort_values("timestamp_utc"),
        on="timestamp_utc",
        direction="backward",
    ).merge(mavir, on="timestamp_utc", how="left", validate="one_to_one")

    master["timestamp_cet"] = master["timestamp_utc"].dt.tz_convert(TIMEZONE)
    master["quarter_hour_index"] = (
        master["timestamp_utc"].dt.hour * 4
        + master["timestamp_utc"].dt.minute // 15
        + 1
    )
    master = master[OUTPUT_COLUMNS]
    if len(master) != 366 * 96:
        raise AssertionError(f"Expected 35,136 rows for 2024; got {len(master):,}")
    missing = master.isna().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        raise ValueError(
            "Real input data leave missing master values: "
            + ", ".join(f"{column}={count}" for column, count in missing.items())
        )
    return master


def _log_summary(master: pd.DataFrame, hupx_hourly: pd.DataFrame) -> None:
    missing_count = int(master.isna().sum().sum())
    negative_hours = int((hupx_hourly["hupx_dam_eur"] < 0).sum())

    LOGGER.info("Data mode: REAL DATA")
    LOGGER.info("Master dataset: %s rows, %s columns", len(master), len(master.columns))
    LOGGER.info("Missing values: %s", missing_count)
    LOGGER.info("Average HUPX price: %.2f EUR/MWh", master["hupx_dam_eur"].mean())
    LOGGER.info("Negative HUPX price hours in 2024: %s", negative_hours)
    LOGGER.info(
        "Average positive balancing energy price: %.2f EUR/MWh",
        master["mavir_pos_imbalance_eur"].mean(),
    )
    LOGGER.info(
        "Average negative balancing energy price: %.2f EUR/MWh",
        master["mavir_neg_imbalance_eur"].mean(),
    )


def main() -> None:
    hupx = _read_hupx()
    fx_rates = _read_mnb_rates()
    positive = _read_mavir("positive")
    negative = _read_mavir("negative")
    master = _merge_market_data(hupx, positive, negative, fx_rates)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    parquet_path = PROCESSED_DIR / "bess_master_data_2024.parquet"
    csv_path = PROCESSED_DIR / "bess_master_data_2024.csv"
    master.to_parquet(parquet_path, index=False)
    master.to_csv(csv_path, index=False)

    _log_summary(master, hupx)
    LOGGER.info("Saved Parquet: %s", parquet_path.relative_to(PROJECT_ROOT))
    LOGGER.info("Saved CSV: %s", csv_path.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
