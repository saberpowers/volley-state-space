from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl


@dataclass
class ModelData:
    team_ids: list[str]
    is_offseason: list[bool]
    last_season: int
    last_week_start: date
    matches: pl.DataFrame


def read_matches(path: Path) -> pl.DataFrame:
    return pl.read_csv(
        path,
        schema_overrides={
            "match_id": pl.String,
            "season": pl.Int64,
            "date": pl.Date,
            "home": pl.String,
            "away": pl.String,
            "is_neutral_site": pl.Boolean,
            "home_serves_total": pl.Int64,
            "home_serve_points": pl.Int64,
            "away_serves_total": pl.Int64,
            "away_serve_points": pl.Int64,
        },
    )


def validate_matches(matches: pl.DataFrame) -> pl.DataFrame:
    if matches["match_id"].null_count() or matches["match_id"].n_unique() != matches.height:
        raise ValueError("Each match must have a unique, non-null ID.")

    for column in ("season", "date", "home", "away", "is_neutral_site"):
        if matches[column].null_count():
            match_id = matches.filter(pl.col(column).is_null())["match_id"][0]
            raise ValueError(f"Match {match_id} is missing {column}.")

    serve_stats = pl.col(
        "home_serves_total", "home_serve_points", "away_serves_total", "away_serve_points"
    )
    is_complete = pl.all_horizontal(serve_stats.is_not_null())
    is_upcoming = pl.all_horizontal(serve_stats.is_null())

    incomplete = matches.filter(~is_complete & ~is_upcoming)
    if not incomplete.is_empty():
        raise ValueError(f"Match {incomplete['match_id'][0]} has incomplete service statistics.")

    for side in ("home", "away"):
        points = pl.col(f"{side}_serve_points")
        total = pl.col(f"{side}_serves_total")
        invalid = matches.filter(is_complete & ~points.is_between(0, total))
        if not invalid.is_empty():
            raise ValueError(f"Match {invalid['match_id'][0]} has invalid {side} serve counts.")

    return matches.with_columns(is_complete=is_complete)


def index_teams(matches: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    team_ids = pl.concat([matches["home"], matches["away"]]).unique().sort()

    matches = matches.with_columns(
        home_idx=team_ids.search_sorted(matches["home"]),
        away_idx=team_ids.search_sorted(matches["away"]),
    )
    return matches, team_ids.to_list()


def index_weeks(matches: pl.DataFrame) -> tuple[pl.DataFrame, list[bool], int, date]:
    # Identify the Monday which starts the week of each match
    matches = matches.with_columns(week_start=pl.col("date").dt.truncate("1w"))
    weeks = (
        matches
        .sort("date")
        .group_by("season", maintain_order=True)
        .agg(week_start=pl.date_ranges(pl.min("week_start"), pl.max("week_start"), interval="1w"))
        .explode("week_start")
        .with_row_index("week_idx")
    )

    matches = (
        matches
        .join(weeks, on=["season", "week_start"], how="left", maintain_order="left")
        .drop("week_start")
    )
    seasons = weeks["season"]
    is_offseason = (seasons[:-1] != seasons[1:]).to_list()

    return matches, is_offseason, seasons[-1], weeks["week_start"][-1]


def prepare_data(path: Path) -> ModelData:
    matches = read_matches(path)
    matches = validate_matches(matches)
    matches, team_ids = index_teams(matches)

    matches = matches.filter(pl.col("is_complete"))
    if matches.is_empty():
        raise ValueError("At least one completed match is required.")

    matches, is_offseason, last_season, last_week_start = index_weeks(matches)

    matches = matches.select(
        "week_idx", "home_idx", "away_idx", "is_neutral_site",
        "home_serves_total", "home_serve_points", "away_serves_total", "away_serve_points",
    )

    return ModelData(
        team_ids=team_ids,
        is_offseason=is_offseason,
        last_season=last_season,
        last_week_start=last_week_start,
        matches=matches,
    )


def prepare_schedule(
    path: Path,
    last_season: int,
    last_week_start: date,
) -> tuple[pl.DataFrame, list[bool]]:
    matches = validate_matches(read_matches(path))
    schedule = (
        matches
        .filter(~pl.col("is_complete"), pl.col("date") >= last_week_start)
        .select("match_id", "season", "date", "home", "away", "is_neutral_site")
        .sort("date", "match_id")
    )

    last_week = pl.DataFrame({"season": [last_season], "date": [last_week_start]})
    calendar = last_week.vstack(schedule.select("season", "date"))
    calendar, is_offseason, _, _ = index_weeks(calendar)
    return schedule.with_columns(calendar["week_idx"][1:]), is_offseason
