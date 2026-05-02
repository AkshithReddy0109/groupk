from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dotenv import load_dotenv
from pymongo import MongoClient
from sqlalchemy import create_engine, text


DATA_PATH = Path(__file__).resolve().parent / "data" / "smoking.json"
MONGO_COLLECTION = "smoking_raw_json"
CLEAN_TABLE = "smoking_json_cleaned"


def _get_mysql_engine():
    # Create the MySQL database 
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


def _get_mongo_collection():
    # Connect to the MongoDB collection 
    load_dotenv()
    mongo_uri = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
    mongo_database = os.getenv("MONGO_DATABASE", "analytics_project")
    client = MongoClient(mongo_uri)
    return client[mongo_database][MONGO_COLLECTION]


def load_raw_to_db(file_path: str | Path = DATA_PATH) -> list[dict]:
    # Load the JSON dataset into MongoDB.
    df = pd.read_json(file_path)
    records = df.to_dict(orient="records")
    collection = _get_mongo_collection()
    collection.delete_many({})
    if records:
        collection.insert_many(records)
    print(f"Loaded raw smoking JSON data into MongoDB collection '{MONGO_COLLECTION}'")
    return records


def preprocess_and_store() -> pd.DataFrame:
    # Flatten nested JSON fields and store a cleaned SQL version
    collection = _get_mongo_collection()
    raw_records = list(collection.find({}, {"_id": 0}))

    df = pd.json_normalize(raw_records, sep="_")
    # Rename normalized JSON keys to cleaner analytical names
    rename_map = {
        "Country": "country",
        "Year": "year",
        "Data_Daily cigarettes": "data_daily_cigarettes",
        "Data_Percentage_Male": "data_percentage_male",
        "Data_Percentage_Female": "data_percentage_female",
        "Data_Percentage_Total": "data_percentage_total",
        "Data_Smokers_Total": "data_smokers_total",
        "Data_Smokers_Female": "data_smokers_female",
        "Data_Smokers_Male": "data_smokers_male",
    }
    df = df.rename(columns=rename_map)

    expected_columns = list(rename_map.values())
    df = df[expected_columns]
    df["country"] = df["country"].astype(str).str.strip()
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    for col in expected_columns:
        if col not in {"country", "year"}:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    engine = _get_mysql_engine()
    df.to_sql(CLEAN_TABLE, con=engine, if_exists="replace", index=False)
    print(f"Stored cleaned smoking JSON data in MySQL table '{CLEAN_TABLE}'")
    return df


def build_figures() -> dict:
    # Build the charts and metrics
    engine = _get_mysql_engine()
    df = pd.read_sql(f"SELECT * FROM {CLEAN_TABLE}", con=engine)
    df["year"] = pd.to_numeric(df["year"], errors="coerce")

    # yearly smoker totals for male and female populations
    yearly_gender_smokers = (
        df.groupby("year", dropna=True)[["data_smokers_female", "data_smokers_male"]]
        .sum()
        .reset_index()
        .sort_values("year")
    )
    fig_gender_trend = go.Figure()
    fig_gender_trend.add_trace(
        go.Scatter(
            x=yearly_gender_smokers["year"],
            y=yearly_gender_smokers["data_smokers_female"],
            mode="lines+markers",
            name="Female Smokers",
            line=dict(color="#e91e63", width=3),
        )
    )
    fig_gender_trend.add_trace(
        go.Scatter(
            x=yearly_gender_smokers["year"],
            y=yearly_gender_smokers["data_smokers_male"],
            mode="lines+markers",
            name="Male Smokers",
            line=dict(color="#3498db", width=3),
        )
    )
    fig_gender_trend.update_layout(
        title="Yearly Trend of Female and Male Smokers",
        xaxis_title="Year",
        yaxis_title="Number of Smokers",
        template="plotly_white",
    )
    gender_annotations = yearly_gender_smokers[yearly_gender_smokers["year"] % 5 == 0]
    for _, row in gender_annotations.iterrows():
        fig_gender_trend.add_annotation(
            x=row["year"],
            y=row["data_smokers_female"],
            text=f"{int(row['data_smokers_female']):,}",
            showarrow=False,
            yshift=12,
            font=dict(size=9, color="#e91e63"),
        )
        fig_gender_trend.add_annotation(
            x=row["year"],
            y=row["data_smokers_male"],
            text=f"{int(row['data_smokers_male']):,}",
            showarrow=False,
            yshift=-14,
            font=dict(size=9, color="#3498db"),
        )

    # Highlight the countries with the largest smoker totals overall
    top_5_countries = (
        df[df["country"].str.lower() != "world"]
        .groupby("country", dropna=True)["data_smokers_total"]
        .sum()
        .reset_index()
        .sort_values("data_smokers_total", ascending=False)
        .head(5)
    )
    fig_top_countries = px.bar(
        top_5_countries,
        x="country",
        y="data_smokers_total",
        color="country",
        text="data_smokers_total",
        color_discrete_sequence=px.colors.sequential.Viridis,
        title="Top 5 Countries by Total Smokers Across All Years",
    )
    fig_top_countries.update_traces(texttemplate="%{text:,.0f}")
    fig_top_countries.update_layout(
        xaxis_title="Country",
        yaxis_title="Total Smokers",
        template="plotly_white",
        showlegend=False,
    )

    # daily cigarette consumption changes over time
    yearly_cigs = (
        df.groupby("year", dropna=True)["data_daily_cigarettes"]
        .mean()
        .reset_index()
        .sort_values("year")
    )
    fig_cigs = go.Figure()
    fig_cigs.add_trace(
        go.Scatter(
            x=yearly_cigs["year"],
            y=yearly_cigs["data_daily_cigarettes"],
            mode="lines+markers",
            fill="tozeroy",
            line=dict(color="#d35400", width=3),
            fillcolor="rgba(243, 156, 18, 0.35)",
            name="Average Daily Cigarettes",
        )
    )
    fig_cigs.update_layout(
        title="Average Daily Cigarettes by Year",
        xaxis_title="Year",
        yaxis_title="Average Daily Cigarettes",
        template="plotly_white",
    )
    cigs_annotations = yearly_cigs[yearly_cigs["year"] % 5 == 0]
    for _, row in cigs_annotations.iterrows():
        fig_cigs.add_annotation(
            x=row["year"],
            y=row["data_daily_cigarettes"],
            text=f"{row['data_daily_cigarettes']:.1f}",
            showarrow=False,
            yshift=12,
            font=dict(size=10, color="black"),
        )

    #  table for the highest-total countries
    top_5_gender_table = (
        df[df["country"].str.lower() != "world"]
        .groupby("country", dropna=True)[
            ["data_smokers_male", "data_smokers_female", "data_smokers_total"]
        ]
        .sum()
        .reset_index()
        .sort_values("data_smokers_total", ascending=False)
        .head(5)
    )

    return {
        "data": df,
        "figures": {
            "gender_trend": fig_gender_trend,
            "top_countries": fig_top_countries,
            "daily_cigarettes": fig_cigs,
        },
        "summary_table": top_5_gender_table,
        "metrics": {
            "total_records": int(len(df)),
            "country_count": int(df["country"].nunique()),
            "year_span": f"{int(df['year'].min())} - {int(df['year'].max())}",
            "global_smokers_total": float(
                df.loc[df["country"].str.lower() == "world", "data_smokers_total"].sum()
            ),
        },
    }


def main():
    # Run the end-to-end JSON ingestion and visualization pipeline
    load_raw_to_db()
    preprocess_and_store()
    build_figures()
    print("Smoking JSON pipeline completed successfully")


if __name__ == "__main__":
    main()
