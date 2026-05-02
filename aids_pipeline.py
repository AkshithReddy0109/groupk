from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dotenv import load_dotenv
from sqlalchemy import create_engine, text


DATA_PATH = Path(__file__).resolve().parent / "data" / "aids.csv"
RAW_TABLE = "aids_raw"
CLEAN_TABLE = "aids_cleaned"


def _get_mysql_engine():
    # Create the target database
    load_dotenv()
    host = os.getenv("MYSQL_HOST", "localhost")
    port = os.getenv("MYSQL_PORT", "3306")
    user = os.getenv("MYSQL_USER", "root")
    password = os.getenv("MYSQL_PASSWORD", "")
    database = os.getenv("MYSQL_DATABASE", "analytics_project")

    admin_engine = create_engine(
        f"mysql+pymysql://{user}:{password}@{host}:{port}/mysql",
        future=True,
    )
    with admin_engine.connect() as connection:
        connection.execute(text(f"CREATE DATABASE IF NOT EXISTS `{database}`"))
        connection.commit()

    return create_engine(
        f"mysql+pymysql://{user}:{password}@{host}:{port}/{database}",
        future=True,
    )


def load_raw_to_db(file_path: str | Path = DATA_PATH) -> pd.DataFrame:
    # Load the source CSV
    df = pd.read_csv(file_path)
    engine = _get_mysql_engine()
    df.to_sql(RAW_TABLE, con=engine, if_exists="replace", index=False)
    print(f"Loaded raw AIDS data into MySQL table '{RAW_TABLE}'")
    return df


def preprocess_and_store() -> pd.DataFrame:
    # Read the  data and standardize it for analysis.
    engine = _get_mysql_engine()
    df = pd.read_sql(f"SELECT * FROM {RAW_TABLE}", con=engine)

    def normalize_column(col: str) -> str:
        # Convert column names to a SQL-friendly format
        col = col.strip().lower()
        col = col.replace(".", "_")
        col = col.replace(" ", "_")
        col = col.replace("-", "_")
        return col

    print("number of null values", int(df.isnull().sum().sum()))
    print("number of duplicate rows", int(df.duplicated().sum()))

    df.columns = [normalize_column(col) for col in df.columns]
    df["country"] = df["country"].astype(str).str.strip()
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")

    # Convert every metric column to numeric values
    for col in df.columns:
        if col != "country":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df.to_sql(CLEAN_TABLE, con=engine, if_exists="replace", index=False)
    print(f"Stored cleaned AIDS data in MySQL table '{CLEAN_TABLE}'")
    return df


def build_figures() -> dict:
    # Build the dashboard charts and summary metrics
    engine = _get_mysql_engine()
    df = pd.read_sql(f"SELECT * FROM {CLEAN_TABLE}", con=engine)
    df["year"] = pd.to_numeric(df["year"], errors="coerce")

    #  long-term HIV burden trend
    yearly_hiv = (
        df.groupby("year", dropna=True)["data_people_living_with_hiv_total"]
        .sum()
        .reset_index()
        .sort_values("year")
    )
    fig_hiv_trend = px.line(
        yearly_hiv,
        x="year",
        y="data_people_living_with_hiv_total",
        markers=True,
        title="Global Trend of People Living with HIV",
    )
    fig_hiv_trend.update_traces(line_color="crimson", line_width=3)
    fig_hiv_trend.update_layout(
        xaxis_title="Year",
        yaxis_title="Total People Living with HIV",
        template="plotly_white",
    )
    hiv_annotations = yearly_hiv[yearly_hiv["year"] % 5 == 0]
    for _, row in hiv_annotations.iterrows():
        fig_hiv_trend.add_annotation(
            x=row["year"],
            y=row["data_people_living_with_hiv_total"],
            text=f"{int(row['data_people_living_with_hiv_total']):,}",
            showarrow=False,
            yshift=12,
            font=dict(size=10, color="black"),
        )

    latest_year = int(df["year"].dropna().max())
    latest_df = df[df["year"] == latest_year].copy()

    # Compare adult and child deaths among top  countries
    stack_df = latest_df.nlargest(5, "data_aids_related_deaths_adults")[
        [
            "country",
            "data_aids_related_deaths_adults",
            "data_aids_related_deaths_children",
        ]
    ].copy()
    fig_stacked = go.Figure()
    fig_stacked.add_bar(
        x=stack_df["country"],
        y=stack_df["data_aids_related_deaths_adults"],
        name="Adults",
        marker_color="#c0392b",
        text=stack_df["data_aids_related_deaths_adults"].round(0),
        texttemplate="%{text:,.0f}",
    )
    fig_stacked.add_bar(
        x=stack_df["country"],
        y=stack_df["data_aids_related_deaths_children"],
        name="Children",
        marker_color="#3498db",
        text=stack_df["data_aids_related_deaths_children"].round(0),
        texttemplate="%{text:,.0f}",
    )
    fig_stacked.update_layout(
        barmode="stack",
        title=f"Top 5 Countries: AIDS-Related Deaths in Adults and Children ({latest_year})",
        xaxis_title="Country",
        yaxis_title="Deaths",
        template="plotly_white",
    )

    #  infections and deaths  movement over time
    yearly_infections = (
        df.groupby("year", dropna=True)["data_new_hiv_infections_all_ages"]
        .sum()
        .reset_index()
        .sort_values("year")
    )
    yearly_deaths = (
        df.groupby("year", dropna=True)["data_aids_related_deaths_all_ages"]
        .sum()
        .reset_index()
        .sort_values("year")
    )
    fig_infections_deaths = go.Figure()
    fig_infections_deaths.add_trace(
        go.Scatter(
            x=yearly_infections["year"],
            y=yearly_infections["data_new_hiv_infections_all_ages"],
            mode="lines+markers",
            name="New HIV Infections",
            line=dict(color="darkorange", width=3),
        )
    )
    fig_infections_deaths.add_trace(
        go.Scatter(
            x=yearly_deaths["year"],
            y=yearly_deaths["data_aids_related_deaths_all_ages"],
            mode="lines+markers",
            name="AIDS-Related Deaths",
            line=dict(color="purple", width=3),
        )
    )
    fig_infections_deaths.update_layout(
        title="Global Trend of New HIV Infections and AIDS-Related Deaths",
        xaxis_title="Year",
        yaxis_title="Count",
        template="plotly_white",
    )
    annot_infections = yearly_infections[yearly_infections["year"] % 5 == 0]
    for _, row in annot_infections.iterrows():
        fig_infections_deaths.add_annotation(
            x=row["year"],
            y=row["data_new_hiv_infections_all_ages"],
            text=f"{int(row['data_new_hiv_infections_all_ages']):,}",
            showarrow=False,
            yshift=12,
            font=dict(size=9, color="darkorange"),
        )
    annot_deaths = yearly_deaths[yearly_deaths["year"] % 5 == 0]
    for _, row in annot_deaths.iterrows():
        fig_infections_deaths.add_annotation(
            x=row["year"],
            y=row["data_aids_related_deaths_all_ages"],
            text=f"{int(row['data_aids_related_deaths_all_ages']):,}",
            showarrow=False,
            yshift=-14,
            font=dict(size=9, color="purple"),
        )

    # Highlight the countries with the highest HIV totals in the latest year
    top_hiv_countries = latest_df.nlargest(10, "data_people_living_with_hiv_total")
    fig_top_hiv = px.bar(
        top_hiv_countries,
        x="data_people_living_with_hiv_total",
        y="country",
        orientation="h",
        color="data_people_living_with_hiv_total",
        color_continuous_scale="viridis",
        text="data_people_living_with_hiv_total",
        title=f"Top 10 Countries by People Living with HIV ({latest_year})",
    )
    fig_top_hiv.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
    fig_top_hiv.update_layout(
        xaxis_title="People Living with HIV",
        yaxis_title="Country",
        template="plotly_white",
        coloraxis_showscale=False,
    )

    #  overall adult HIV distribution by gender
    gender_totals = (
        df[
            [
                "data_people_living_with_hiv_male_adults",
                "data_people_living_with_hiv_female_adults",
            ]
        ]
        .sum()
        .reset_index()
    )
    gender_totals.columns = ["category", "value"]
    gender_totals["category"] = ["Male Adults", "Female Adults"]
    fig_gender = px.pie(
        gender_totals,
        names="category",
        values="value",
        title="Total Gender Distribution of Adults Living with HIV (All Years)",
        color="category",
        color_discrete_map={"Male Adults": "#3498db", "Female Adults": "#e74c3c"},
    )
    fig_gender.update_traces(textinfo="percent+label")

    return {
        "data": df,
        "figures": {
            "hiv_trend": fig_hiv_trend,
            "deaths_stacked": fig_stacked,
            "infections_vs_deaths": fig_infections_deaths,
            "top_hiv_countries": fig_top_hiv,
            "gender_distribution": fig_gender,
        },
        "metrics": {
            "latest_year": latest_year,
            "country_count": int(df["country"].nunique()),
            "total_records": int(len(df)),
            "latest_hiv_total": float(
                latest_df["data_people_living_with_hiv_total"].sum()
            ),
        },
    }


def main():
    # Run the full extract, clean, and visualization workflow
    load_raw_to_db()
    preprocess_and_store()
    build_figures()
    print("AIDS pipeline completed successfully")


if __name__ == "__main__":
    main()
