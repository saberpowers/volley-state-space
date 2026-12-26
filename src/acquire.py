import polars as pl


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
            home_points=(
                pl.col("points_scored")
                .filter(team_involved="home")
                .sum()
            ),
            away_points=(
                pl.col("points_scored")
                .filter(team_involved="away")
                .sum()
            ),
        )
    )
