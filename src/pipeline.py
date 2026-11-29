#!/usr/bin/env python3
"""Reproducible, chunked analysis of the UCI household power time series."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLUMNS = [
    "Date", "Time", "Global_active_power", "Global_reactive_power", "Voltage",
    "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
]
NUMERIC = COLUMNS[2:]
SUBMETERS = ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
SEASONS = {12: "Зима", 1: "Зима", 2: "Зима", 3: "Весна", 4: "Весна", 5: "Весна", 6: "Лето", 7: "Лето", 8: "Лето", 9: "Осень", 10: "Осень", 11: "Осень"}


def energy_balance(global_power_kw, sub1_wh, sub2_wh, sub3_wh) -> dict:
    """Compare kWh from active power with partial-circuit Wh on complete rows."""
    arrays = [np.asarray(a, dtype=float) for a in (global_power_kw, sub1_wh, sub2_wh, sub3_wh)]
    if len({a.shape for a in arrays}) != 1:
        raise ValueError("Все входные массивы должны иметь одинаковую форму")
    valid = np.logical_and.reduce([np.isfinite(a) for a in arrays])
    active_kwh = float(np.sum(arrays[0][valid]) / 60.0)
    metered_kwh = float(np.sum(arrays[1][valid] + arrays[2][valid] + arrays[3][valid]) / 1000.0)
    residual = active_kwh - metered_kwh
    return {
        "paired_minutes": int(valid.sum()),
        "global_active_energy_kwh": active_kwh,
        "three_submeters_energy_kwh": metered_kwh,
        "unmetered_residual_kwh": residual,
        "submeters_share_of_global_active_energy": metered_kwh / active_kwh if active_kwh else None,
        "residual_share_of_global_active_energy": residual / active_kwh if active_kwh else None,
        "residual_nonnegative": bool(residual >= -1e-10),
    }


def _combine_partials(parts: list[pd.DataFrame], index_name: str, columns: list[str]) -> pd.DataFrame:
    if not parts:
        return pd.DataFrame(columns=columns, index=pd.DatetimeIndex([], name=index_name))
    combined = pd.concat(parts).groupby(level=0).sum().sort_index()
    combined.index.name = index_name
    return combined


def _read_chunked(data_path: Path, chunksize: int) -> tuple[pd.DataFrame, dict]:
    hourly_parts: list[pd.DataFrame] = []
    missing = {column: 0 for column in NUMERIC}
    total_rows = parsed_rows = invalid_timestamps = 0
    duplicate_transitions = out_of_order_transitions = gap_transitions = missing_timestamp_estimate = irregular_transitions = 0
    previous = None
    first_timestamp = last_timestamp = None
    balance_sums = np.zeros(4, dtype=float)  # paired minutes, paired global kWh, submeter kWh, negative residual minutes
    minute_active_energy_kwh = 0.0
    minute_active_valid_minutes = 0
    for chunk in pd.read_csv(data_path, sep=";", dtype=str, na_values=["?"], keep_default_na=True, chunksize=chunksize):
        if list(chunk.columns) != COLUMNS:
            raise ValueError(f"Ожидались столбцы {COLUMNS}, получены {list(chunk.columns)}")
        count = len(chunk)
        total_rows += count
        for column in NUMERIC:
            chunk[column] = pd.to_numeric(chunk[column], errors="coerce")
            missing[column] += int(chunk[column].isna().sum())
        timestamps = pd.to_datetime(chunk["Date"] + " " + chunk["Time"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
        invalid_timestamps += int(timestamps.isna().sum())
        valid_idx = timestamps.notna()
        if not valid_idx.any():
            continue
        times = timestamps.loc[valid_idx].reset_index(drop=True)
        parsed_rows += len(times)
        if first_timestamp is None:
            first_timestamp = times.iloc[0]
        if previous is not None:
            deltas = times.diff().dt.total_seconds().dropna().to_numpy()
            deltas = np.concatenate(([float((times.iloc[0] - previous).total_seconds())], deltas))
        else:
            deltas = times.diff().dt.total_seconds().dropna().to_numpy()
        if len(deltas):
            duplicate_transitions += int(np.count_nonzero(deltas == 0))
            out_of_order_transitions += int(np.count_nonzero(deltas < 0))
            gaps = deltas > 60
            gap_transitions += int(gaps.sum())
            irregular_transitions += int(np.count_nonzero((deltas > 0) & (deltas % 60 != 0)))
            missing_timestamp_estimate += int(np.maximum(np.floor(deltas[gaps] / 60).astype(int) - 1, 0).sum())
        previous = times.iloc[-1]
        last_timestamp = previous
        valid_chunk = chunk.loc[valid_idx].copy()
        valid_chunk["timestamp"] = timestamps.loc[valid_idx].to_numpy()
        minute_active_energy_kwh += float(valid_chunk["Global_active_power"].sum() / 60.0)
        minute_active_valid_minutes += int(valid_chunk["Global_active_power"].notna().sum())
        complete = valid_chunk[["Global_active_power", *SUBMETERS]].notna().all(axis=1)
        if complete.any():
            g = valid_chunk.loc[complete, "Global_active_power"].to_numpy(dtype=float)
            subs = valid_chunk.loc[complete, SUBMETERS].to_numpy(dtype=float)
            balance_sums += [int(complete.sum()), float(g.sum() / 60), float(subs.sum() / 1000), int(np.count_nonzero(g / 60 - subs.sum(axis=1) / 1000 < 0))]
        valid_chunk["_hour"] = valid_chunk["timestamp"].dt.floor("h")
        valid_chunk["_active_kwh"] = valid_chunk["Global_active_power"] / 60.0
        for i, column in enumerate(SUBMETERS, 1):
            valid_chunk[f"_sub{i}_kwh"] = valid_chunk[column] / 1000.0
        agg = valid_chunk.groupby("_hour").agg(
            records=("timestamp", "size"),
            active_valid_minutes=("Global_active_power", "count"),
            active_energy_kwh=("_active_kwh", "sum"),
            sub1_valid_minutes=("Sub_metering_1", "count"), sub1_energy_kwh=("_sub1_kwh", "sum"),
            sub2_valid_minutes=("Sub_metering_2", "count"), sub2_energy_kwh=("_sub2_kwh", "sum"),
            sub3_valid_minutes=("Sub_metering_3", "count"), sub3_energy_kwh=("_sub3_kwh", "sum"),
        )
        hourly_parts.append(agg)
    if total_rows == 0:
        raise ValueError("Входной файл пуст")
    hourly_cols = ["records", "active_valid_minutes", "active_energy_kwh", "sub1_valid_minutes", "sub1_energy_kwh", "sub2_valid_minutes", "sub2_energy_kwh", "sub3_valid_minutes", "sub3_energy_kwh"]
    hourly = _combine_partials(hourly_parts, "hour", hourly_cols)
    if not hourly.empty:
        full_hours = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h", name="hour")
        hourly = hourly.reindex(full_hours, fill_value=0)
    metrics = {
        "rows": total_rows, "parsed_timestamp_rows": parsed_rows, "invalid_timestamp_rows": invalid_timestamps,
        "first_timestamp": first_timestamp.isoformat() if first_timestamp is not None else None,
        "last_timestamp": last_timestamp.isoformat() if last_timestamp is not None else None,
        "missing_by_numeric_column": missing,
        "minute_active_energy_kwh": minute_active_energy_kwh,
        "minute_active_valid_minutes": minute_active_valid_minutes,
        "rows_with_any_numeric_missing": None,
        "duplicate_transitions": duplicate_transitions, "out_of_order_transitions": out_of_order_transitions,
        "gap_transitions_over_one_minute": gap_transitions, "estimated_missing_minute_timestamps": missing_timestamp_estimate,
        "positive_nonminute_transitions": irregular_transitions,
        "energy_balance": {
            "paired_minutes": int(balance_sums[0]), "global_active_energy_kwh": float(balance_sums[1]),
            "three_submeters_energy_kwh": float(balance_sums[2]),
            "unmetered_residual_kwh": float(balance_sums[1] - balance_sums[2]),
            "submeters_share_of_global_active_energy": float(balance_sums[2] / balance_sums[1]) if balance_sums[1] else None,
            "residual_share_of_global_active_energy": float((balance_sums[1] - balance_sums[2]) / balance_sums[1]) if balance_sums[1] else None,
            "negative_residual_complete_minutes": int(balance_sums[3]),
        },
    }
    return hourly, metrics


def build_aggregates(hourly: pd.DataFrame, outputs: Path) -> dict[str, pd.DataFrame]:
    h = hourly.copy()
    h["timestamp"] = h.index
    h["date"] = h.index.date.astype(str)
    h["weekday"] = h.index.day_of_week
    h["hour_of_day"] = h.index.hour
    h["year"] = h.index.year
    h["month"] = h.index.month
    h["season"] = [SEASONS[m] for m in h["month"]]
    h["mean_power_kw"] = np.where(h["active_valid_minutes"] > 0, h["active_energy_kwh"] * 60 / h["active_valid_minutes"], np.nan)
    h["active_coverage_fraction"] = h["active_valid_minutes"] / 60.0
    hourly_out = h[["timestamp", "records", "active_valid_minutes", "active_coverage_fraction", "active_energy_kwh", "mean_power_kw", "sub1_valid_minutes", "sub1_energy_kwh", "sub2_valid_minutes", "sub2_energy_kwh", "sub3_valid_minutes", "sub3_energy_kwh"]].copy()
    hourly_out.to_csv(outputs / "hourly_aggregates.csv", index=False, float_format="%.10g")

    daily = h.groupby("date", as_index=False).agg(
        records=("records", "sum"), active_valid_minutes=("active_valid_minutes", "sum"), active_energy_kwh=("active_energy_kwh", "sum"),
        sub1_valid_minutes=("sub1_valid_minutes", "sum"), sub1_energy_kwh=("sub1_energy_kwh", "sum"),
        sub2_valid_minutes=("sub2_valid_minutes", "sum"), sub2_energy_kwh=("sub2_energy_kwh", "sum"),
        sub3_valid_minutes=("sub3_valid_minutes", "sum"), sub3_energy_kwh=("sub3_energy_kwh", "sum"),
    )
    daily["active_coverage_fraction"] = daily["active_valid_minutes"] / 1440.0
    daily["mean_power_kw"] = np.where(daily["active_valid_minutes"] > 0, daily["active_energy_kwh"] * 60 / daily["active_valid_minutes"], np.nan)
    daily.to_csv(outputs / "daily_aggregates.csv", index=False, float_format="%.10g")

    week = h.groupby(["weekday", "hour_of_day"], as_index=False).agg(
        observed_hours=("records", lambda x: int((x > 0).sum())),
        active_valid_minutes=("active_valid_minutes", "sum"), active_energy_kwh=("active_energy_kwh", "sum"),
    )
    complete_week_index = pd.MultiIndex.from_product([range(7), range(24)], names=["weekday", "hour_of_day"])
    week = week.set_index(["weekday", "hour_of_day"]).reindex(complete_week_index, fill_value=0).reset_index()
    week["mean_power_kw"] = np.where(week["active_valid_minutes"] > 0, week["active_energy_kwh"] * 60 / week["active_valid_minutes"], np.nan)
    week.to_csv(outputs / "hour_of_week_profile.csv", index=False, float_format="%.10g")

    peak_candidates = h.loc[(h["active_valid_minutes"] == 60) & (h["records"] == 60), ["timestamp", "active_energy_kwh", "mean_power_kw"]]
    peaks = peak_candidates.nlargest(20, "mean_power_kw").sort_values("mean_power_kw", ascending=False).reset_index(drop=True)
    peaks.insert(0, "rank", np.arange(1, len(peaks) + 1))
    peaks.to_csv(outputs / "top_20_complete_peak_hours.csv", index=False, float_format="%.10g")

    seasonal_parts = []
    stability = []
    overall_agg = h.groupby("hour_of_day").agg(_energy=("active_energy_kwh", "sum"), _minutes=("active_valid_minutes", "sum")).reindex(range(24))
    overall = np.where(overall_agg["_minutes"].to_numpy() > 0, overall_agg["_energy"].to_numpy() * 60 / np.maximum(overall_agg["_minutes"].to_numpy(), 1), 0.0)
    overall_norm = overall / overall.sum() if overall.sum() else overall
    season_hour = h.groupby(["year", "season", "hour_of_day"], as_index=False).agg(active_valid_minutes=("active_valid_minutes", "sum"), active_energy_kwh=("active_energy_kwh", "sum"))
    season_hour["mean_power_kw"] = np.where(season_hour["active_valid_minutes"] > 0, season_hour["active_energy_kwh"] * 60 / season_hour["active_valid_minutes"], np.nan)
    for (year, season), group in season_hour.groupby(["year", "season"]):
        vec = group.set_index("hour_of_day")["mean_power_kw"].reindex(range(24)).to_numpy(dtype=float)
        valid = np.isfinite(vec)
        filled = np.where(valid, vec, 0.0)
        norm = filled / filled.sum() if filled.sum() else filled
        cosine = float(np.dot(norm, overall_norm) / (np.linalg.norm(norm) * np.linalg.norm(overall_norm))) if np.linalg.norm(norm) and np.linalg.norm(overall_norm) else None
        corr = float(np.corrcoef(filled[valid], overall[valid])[0, 1]) if valid.sum() > 1 and np.std(filled[valid]) and np.std(overall[valid]) else None
        l1_pp = float(np.abs(norm - overall_norm).sum() / 2 * 100) if norm.sum() else None
        stability.append({"year": int(year), "season": season, "hours_with_data": int(valid.sum()), "mean_load_shape_correlation": corr,
                          "load_shape_cosine_similarity": cosine, "total_variation_distance_percentage_points": l1_pp,
                          "interpretation": "Форма нормирована до долей суточной нагрузки; не является сравнением абсолютного уровня потребления."})
        group = group.copy()
        group["load_shape_share"] = group["hour_of_day"].map({i: float(norm[i]) for i in range(24)})
        group["hourly_shape_share_overall"] = group["hour_of_day"].map({i: float(overall_norm[i]) for i in range(24)})
        seasonal_parts.append(group)
    seasonal_profile = pd.concat(seasonal_parts, ignore_index=True) if seasonal_parts else season_hour
    seasonal_profile.to_csv(outputs / "year_season_hourly_profiles.csv", index=False, float_format="%.10g")
    pd.DataFrame(stability).to_csv(outputs / "year_season_shape_stability.csv", index=False, float_format="%.10g")

    outputs_dir = outputs
    plot_week_profile(week, outputs_dir / "hourly-weekly-profile.png")
    return {"hourly": hourly_out, "daily": daily, "week": week, "peaks": peaks, "stability": pd.DataFrame(stability)}


def plot_week_profile(week: pd.DataFrame, destination: Path) -> None:
    matrix = week.pivot(index="weekday", columns="hour_of_day", values="mean_power_kw").reindex(index=range(7), columns=range(24))
    fig, ax = plt.subplots(figsize=(12, 5.8), constrained_layout=True)
    image = ax.imshow(matrix.to_numpy(), aspect="auto", cmap="magma", interpolation="nearest")
    ax.set_xticks(range(0, 24, 2), [f"{h:02d}:00" for h in range(0, 24, 2)])
    ax.set_yticks(range(7), ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"])
    ax.set_xlabel("Час начала интервала")
    ax.set_ylabel("День недели")
    ax.set_title("Средняя активная мощность по часу недели\n(энергия / фактические минуты с валидной мощностью)")
    cb = fig.colorbar(image, ax=ax)
    cb.set_label("Средняя мощность, кВт")
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def run(data_path: Path, project_dir: Path, chunksize: int = 200_000) -> dict:
    outputs = project_dir / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    hourly, metrics = _read_chunked(data_path, chunksize)
    aggregate_result = build_aggregates(hourly, outputs)
    rows_with_missing = None
    # A single inexpensive second pass counts rows containing at least one missing numerical measurement.
    for chunk in pd.read_csv(data_path, sep=";", dtype=str, na_values=["?"], keep_default_na=True, chunksize=chunksize):
        numeric = chunk[NUMERIC].apply(pd.to_numeric, errors="coerce")
        n = int(numeric.isna().any(axis=1).sum())
        rows_with_missing = (rows_with_missing or 0) + n
    metrics["rows_with_any_numeric_missing"] = rows_with_missing
    numeric_cell_count = metrics["rows"] * len(NUMERIC)
    metrics["missing_numeric_cells"] = int(sum(metrics["missing_by_numeric_column"].values()))
    metrics["numeric_cell_missing_fraction"] = metrics["missing_numeric_cells"] / numeric_cell_count if numeric_cell_count else None
    metrics["rows_with_any_numeric_missing_fraction"] = (rows_with_missing / metrics["rows"]) if metrics["rows"] else None
    metrics["aggregation_validation"] = {
        "minute_derived_active_energy_kwh": metrics["minute_active_energy_kwh"],
        "hourly_active_energy_kwh": float(aggregate_result["hourly"]["active_energy_kwh"].sum()),
        "daily_active_energy_kwh": float(aggregate_result["daily"]["active_energy_kwh"].sum()),
        "hourly_valid_minutes": int(aggregate_result["hourly"]["active_valid_minutes"].sum()),
        "daily_valid_minutes": int(aggregate_result["daily"]["active_valid_minutes"].sum()),
    }
    metrics["aggregation_validation"]["hourly_energy_abs_diff_kwh"] = abs(metrics["aggregation_validation"]["minute_derived_active_energy_kwh"] - metrics["aggregation_validation"]["hourly_active_energy_kwh"])
    metrics["aggregation_validation"]["daily_energy_abs_diff_kwh"] = abs(metrics["aggregation_validation"]["minute_derived_active_energy_kwh"] - metrics["aggregation_validation"]["daily_active_energy_kwh"])
    metrics["aggregate_hourly_coverage_matches_minute"] = metrics["aggregation_validation"]["hourly_valid_minutes"] == metrics["minute_active_valid_minutes"]
    metrics["aggregate_daily_coverage_matches_minute"] = metrics["aggregation_validation"]["daily_valid_minutes"] == metrics["minute_active_valid_minutes"]
    metrics["calendar_hour_bins"] = int(len(aggregate_result["hourly"]))
    metrics["calendar_daily_bins"] = int(len(aggregate_result["daily"]))
    active_missing = metrics["missing_by_numeric_column"]["Global_active_power"]
    metrics["active_power_nonmissing_rows"] = metrics["rows"] - active_missing
    metrics["daily_coverage_note"] = "Coverage fraction is valid active-power minutes divided by 1,440; first/last dates are partial if the source period begins or ends mid-day."
    metrics["hourly_coverage_note"] = "Coverage fraction is valid active-power minutes divided by 60; zero-coverage hours in the observed date span are retained."
    peaks = aggregate_result["peaks"]
    metrics["top_peak_hour"] = peaks.iloc[0].to_dict() if not peaks.empty else None
    metrics["peak_hour_selection"] = "Top 20 by mean kW among intervals with exactly 60 source rows and 60 valid active-power minutes."
    metrics["shape_stability_method"] = "Each year-season's 24 hourly mean-kW values are normalized to sum to 1; reported correlation/cosine/total-variation compare shape with the all-record hour-of-day profile."
    metrics["scope_warning"] = "Наблюдения относятся только к одному домохозяйству в Ссо (Франция); они не обосновывают выводы о других домах, причинах поведения или экономическом эффекте."
    (outputs / "summary.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=_json_default) + "\n", encoding="utf-8")
    return metrics


def _json_default(value):
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value)
    if isinstance(value, (np.bool_,)): return bool(value)
    if isinstance(value, (pd.Timestamp,)): return value.isoformat()
    raise TypeError(f"Not JSON serializable: {type(value)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "raw" / "household_power_consumption.txt")
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--chunksize", type=int, default=200_000)
    args = parser.parse_args()
    if not args.data.exists():
        raise SystemExit(f"Не найден локальный набор данных: {args.data}. Сначала запустите python src/download_data.py")
    result = run(args.data, args.project_dir, args.chunksize)
    print(json.dumps({k: result[k] for k in ("rows", "first_timestamp", "last_timestamp", "numeric_cell_missing_fraction", "gap_transitions_over_one_minute", "energy_balance", "aggregation_validation")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
