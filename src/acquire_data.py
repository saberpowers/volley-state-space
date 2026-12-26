import argparse
from pathlib import Path

import polars as pl
from pyvolleydata import load_pbp, load_schedule, load_sets


def count_sideouts(pbp: pl.DataFrame) -> pl.DataFrame:
    return (
        pbp
        .filter(
            pl.col("play_number") == 1,
            pl.col("action_name") == "serve",
            pl.col("point_winner") != pl.col("team_involved"),
        )
        .group_by("season", "match_id")
        .agg(
            home_sideouts=(pl.col("point_winner") == "home").sum(),
            away_sideouts=(pl.col("point_winner") == "away").sum(),
        )
    )


def count_points(sets: pl.DataFrame) -> pl.DataFrame:
    return (
        sets
        .group_by("season", "match_id")
        .agg(
            home_points=pl.col("points_scored").filter(team_involved="home").sum(),
            away_points=pl.col("points_scored").filter(team_involved="away").sum(),
        )
    )


def calculate_serve_stats(points: pl.DataFrame, sideouts: pl.DataFrame) -> pl.DataFrame:
    return (
        points
        .join(sideouts, on=["season", "match_id"], how="left", validate="1:1")
        .with_columns(
            home_serve_points=pl.col("home_points") - pl.col("home_sideouts"),
            away_serve_points=pl.col("away_points") - pl.col("away_sideouts"),
        )
        .with_columns(
            home_serves_total=pl.col("home_serve_points") + pl.col("away_sideouts"),
            away_serves_total=pl.col("away_serve_points") + pl.col("home_sideouts"),
        )
        .select(
            "season", "match_id",
            "home_serves_total", "home_serve_points", "away_serves_total", "away_serve_points",
        )
    )


def transform_schedule(schedule: pl.DataFrame) -> pl.DataFrame:
    return (
        schedule
        .filter(pl.col("game_type") != "all-star")
        .with_columns(
            date=pl.col("start_time_utc").dt.convert_time_zone("America/New_York").dt.date(),
            home="home_team_id",
            away="away_team_id",
        )
        .select("match_id", "season", "date", "home", "away", "is_neutral_site")
    )


def transform_matches(schedule: pl.DataFrame, serve_stats: pl.DataFrame) -> pl.DataFrame:
    matches = (
        schedule
        .join(serve_stats, on=["season", "match_id"], how="left", validate="m:1")
        .with_columns(
            pl.col("match_id").fill_null(pl.concat_str("date", "home", "away", separator="_"))
        )
    )

    if matches["match_id"].null_count() or matches["match_id"].n_unique() != matches.height:
        raise ValueError("Each match must have a unique, non-null ID.")

    return matches


def build_matches(league: str) -> pl.DataFrame:
    schedule = pl.from_pandas(load_schedule(league))
    sets = pl.from_pandas(load_sets(league))
    pbp = pl.from_pandas(load_pbp(league))

    serve_stats = calculate_serve_stats(points=count_points(sets), sideouts=count_sideouts(pbp))
    return transform_matches(schedule=transform_schedule(schedule), serve_stats=serve_stats)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--league", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    matches = build_matches(league=args.league)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    matches.write_csv(args.output)


if __name__ == "__main__":
    main()
