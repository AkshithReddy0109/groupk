from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sqlalchemy import create_engine, text


DATA_PATH = Path(__file__).resolve().parent / "data" / "smoking.csv"
RAW_TABLE = "smoking_survey_raw"
CLEAN_TABLE = "smoking_survey_cleaned"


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


def load_raw_to_db(file_path: str | Path = DATA_PATH) -> pd.DataFrame:
    # Load the raw survey CSV file into mysql
    df = pd.read_csv(file_path)
    engine = _get_mysql_engine()
    df.to_sql(RAW_TABLE, con=engine, if_exists="replace", index=False)
    print(f"Loaded raw smoking survey data into MySQL table '{RAW_TABLE}'")
    return df


def preprocess_and_store() -> pd.DataFrame:
    # Clean  data and store before analysis and modeling
    engine = _get_mysql_engine()
    df = pd.read_sql(f"SELECT * FROM {RAW_TABLE}", con=engine)

    duplicate_count = int(df.duplicated().sum())
    print("Duplicate rows :", duplicate_count)
    print("\nNull values before cleaning:")
    print(df.isnull().sum())

    # Dropping columns 
    cols_to_drop = ["amt_weekends", "amt_weekdays", "Unnamed: 0"]
    df = df.drop(columns=cols_to_drop, errors="ignore")

    if "value" in df.columns:
        df["value"] = df["value"].fillna("unknown_type")

    # Normalize text fields and restore missing markers
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()
        df.loc[df[col].isin(["nan", "None"]), col] = pd.NA

    if "age" in df.columns:
        df["age"] = pd.to_numeric(df["age"], errors="coerce")

    print("\nNull values after cleaning:")
    print(df.isnull().sum())

    df.to_sql(CLEAN_TABLE, con=engine, if_exists="replace", index=False)
    print(f"Stored cleaned smoking survey data in MySQL table '{CLEAN_TABLE}'")
    return df


def build_model_results(df: pd.DataFrame) -> dict:
    # Train a simple classifier to estimate smoking status
    model_df = df.copy()
    model_df = model_df[model_df["smoke"].isin(["Yes", "No"])].copy()

    target = model_df["smoke"].map({"Yes": 1, "No": 0})
    feature_df = model_df.drop(columns=["smoke","type"]).copy()

    categorical_columns = [
        "gender",
        "marital_status",
        "highest_qualification",
        "nationality",
        "ethnicity",
        "gross_income",
        "region",
 
    ]
    numeric_columns = [
        column for column in feature_df.columns if column not in categorical_columns
    ]

    # Encode categorical inputs into model-friendly numeric values
    for column in categorical_columns:
        if column in feature_df.columns:
            feature_df[column] = feature_df[column].fillna("Unknown").astype(str)
            encoder = LabelEncoder()
            feature_df[column] = encoder.fit_transform(feature_df[column])


    for column in numeric_columns:
        feature_df[column] = pd.to_numeric(feature_df[column], errors="coerce")
        feature_df[column] = feature_df[column].fillna(feature_df[column].median())

    X_train, X_test, y_train, y_test = train_test_split(
        feature_df,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    feature_importance_df = pd.DataFrame(
        {
            "feature": feature_df.columns,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False).head(5)

    # Visualize the strongest model features
    feature_importance_fig = px.bar(
        feature_importance_df.sort_values("importance"),
        x="importance",
        y="feature",
        orientation="h",
        text="importance",
        color="importance",
        color_continuous_scale="Tealgrn",
        title="Top 5 Feature Importance for Smoking Prediction",
    )
    feature_importance_fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    feature_importance_fig.update_layout(
        xaxis_title="Importance",
        yaxis_title="Feature",
        template="plotly_white",
        coloraxis_showscale=False,
    )

    return {
        "accuracy": float(accuracy),
        "feature_importance_df": feature_importance_df.reset_index(drop=True),
        "feature_importance_fig": feature_importance_fig,
    }


def build_figures() -> dict:
    # Build all charts and metrics
    engine = _get_mysql_engine()
    df = pd.read_sql(f"SELECT * FROM {CLEAN_TABLE}", con=engine)

    # Compare smoking status across genders
    gender_smoke = pd.crosstab(df["gender"], df["smoke"]).reset_index()
    gender_smoke_long = gender_smoke.melt(
        id_vars="gender", var_name="smoke", value_name="count"
    )
    fig_gender_smoke = px.bar(
        gender_smoke_long,
        x="gender",
        y="count",
        color="smoke",
        barmode="group",
        text="count",
        color_discrete_sequence=px.colors.qualitative.Set2,
        title="Smoking Status by Gender",
    )
    fig_gender_smoke.update_layout(
        xaxis_title="Gender",
        yaxis_title="Count",
        template="plotly_white",
    )

    # confirmed smokers by region
    smokers_df = df[df["smoke"] == "Yes"].copy()
    region_smokers = smokers_df["region"].value_counts().reset_index()
    region_smokers.columns = ["region", "count"]
    fig_region = px.bar(
        region_smokers,
        x="region",
        y="count",
        color="region",
        text="count",
        color_discrete_sequence=px.colors.sequential.Viridis,
        title="Number of Smokers by Region",
    )
    fig_region.update_layout(
        xaxis_title="Region",
        yaxis_title="Smoker Count",
        template="plotly_white",
        showlegend=False,
    )

    # Overlay age distributions for smokers and non-smokers
    age_series = []
    age_labels = []
    age_colors = []
    display_bin_size = 4
    display_bins = np.arange(0, 104, display_bin_size)
    annotation_points = [20, 40, 60, 80]
    age_count_lookup = {}

    for label, color in [("Yes", "#c0392b"), ("No", "#27ae60")]:
        values = df.loc[df["smoke"] == label, "age"].dropna().astype(float)
        if not values.empty:
            age_series.append(values.tolist())
            age_labels.append(label)
            age_colors.append(color)
            counts, edges = np.histogram(values, bins=display_bins)
            age_count_lookup[label] = {"counts": counts, "edges": edges}

    fig_age = ff.create_distplot(
        age_series,
        age_labels,
        colors=age_colors,
        show_hist=True,
        show_rug=False,
        curve_type="kde",
        bin_size=display_bin_size,
    )
    fig_age.update_layout(
        title="Age Distribution by Smoking Status",
        xaxis_title="Age",
        yaxis_title="Frequency",
        template="plotly_white",
        legend_title_text="smoke",
    )
    fig_age.update_traces(opacity=0.6, histnorm="", selector=dict(type="histogram"))

    annotation_offsets = {"Yes": 4, "No": 10}
    annotation_colors = {"Yes": "#c0392b", "No": "#27ae60"}
    for label, histogram_data in age_count_lookup.items():
        counts = histogram_data["counts"]
        edges = histogram_data["edges"]
        for point in annotation_points:
            bin_index = np.searchsorted(edges, point, side="right") - 1
            if 0 <= bin_index < len(counts):
                count = counts[bin_index]
            else:
                count = 0
            if count > 0:
                fig_age.add_annotation(
                    x=point,
                    y=int(count),
                    text=str(int(count)),
                    showarrow=False,
                    yshift=annotation_offsets[label],
                    font=dict(size=9, color=annotation_colors[label]),
                )

    # Compare smoking status across education levels
    qual_smoke = pd.crosstab(df["highest_qualification"], df["smoke"]).reset_index()
    qual_smoke_long = qual_smoke.melt(
        id_vars="highest_qualification", var_name="smoke", value_name="count"
    )
    fig_qualification = px.bar(
        qual_smoke_long,
        x="highest_qualification",
        y="count",
        color="smoke",
        barmode="group",
        text="count",
        color_discrete_sequence=px.colors.diverging.RdBu,
        title="Smoking Status by Highest Qualification",
    )
    fig_qualification.update_layout(
        xaxis_title="Highest Qualification",
        yaxis_title="Count",
        template="plotly_white",
    )

    # Type of Smoking Product Among Smokers
    type_counts = smokers_df["type"].fillna("Unknown").value_counts().reset_index()
    type_counts.columns = ["type", "count"]
    fig_type = px.pie(
        type_counts,
        names="type",
        values="count",
        hole=0.45,
        color_discrete_sequence=px.colors.sequential.Magma,
        title="Type of Smoking Product Among Smokers",
    )
    fig_type.update_traces(textinfo="percent+label")

    model_results = build_model_results(df)

    return {
        "data": df,
        "figures": {
            "gender_smoke": fig_gender_smoke,
            "region_smokers": fig_region,
            "age_distribution": fig_age,
            "qualification_smoke": fig_qualification,
            "smoking_type": fig_type,
        },
        "metrics": {
            "total_records": int(len(df)),
            "smoker_count": int((df["smoke"] == "Yes").sum()),
            "region_count": int(df["region"].nunique()),
            "average_age": float(df["age"].dropna().mean()),
        },
        "model_results": model_results,
    }


def main():
    # Run the full CSV pipeline
    load_raw_to_db()
    preprocess_and_store()
    build_figures()
    print("Smoking CSV pipeline completed successfully")


if __name__ == "__main__":
    main()
