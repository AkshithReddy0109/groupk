from __future__ import annotations

import streamlit as st

import aids_pipeline
import smoking_csv_pipeline
import smoking_json_pipeline


st.set_page_config(
    page_title="Multi-Dataset Health Analytics Dashboard",
    page_icon=":bar_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .hero {
        padding: 1.4rem 1.6rem;
        border-radius: 18px;
        background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 45%, #38bdf8 100%);
        color: white;
        margin-bottom: 1.25rem;
        box-shadow: 0 16px 40px rgba(15, 23, 42, 0.18);
    }
    .metric-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 1rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
    }
    .insight {
        background: #fffdf5;
        border-left: 4px solid #d97706;
        padding: 0.8rem 1rem;
        border-radius: 8px;
        margin-top: 0.5rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def run_pipeline(label: str, pipeline_module):
    # Execute a pipeline and report its status in the sidebar
    try:
        with st.spinner(f"Running {label} pipeline..."):
            pipeline_module.main()
        st.sidebar.success(f"{label} pipeline completed.")
    except Exception as exc:
        st.sidebar.error(f"{label} pipeline failed: {exc}")


def load_bundle(pipeline_module):
    # Safely load figures
    try:
        return pipeline_module.build_figures()
    except Exception as exc:
        return {"error": str(exc)}


def render_metric_cards(metrics: dict):
    # summary metric 
    columns = st.columns(len(metrics))
    for column, (label, value) in zip(columns, metrics.items()):
        with column:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div style="font-size:0.9rem;color:#475569;">{label}</div>
                    <div style="font-size:1.5rem;font-weight:700;color:#0f172a;">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_empty_state(error_message: str):
    st.warning(
        "Cleaned data is not available yet. Run the pipeline manually in code to populate the database."
    )
    st.caption(f"Details: {error_message}")


def render_aids_tab():
    # Render all visuals for the AIDS dataset
    bundle = load_bundle(aids_pipeline)
    if "error" in bundle:
        render_empty_state(bundle["error"])
        return

    figures = bundle["figures"]

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(figures["hiv_trend"], use_container_width=True)
    with col2:
        st.plotly_chart(figures["infections_vs_deaths"], use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(figures["deaths_stacked"], use_container_width=True)
    with col4:
        st.plotly_chart(figures["top_hiv_countries"], use_container_width=True)

    st.plotly_chart(figures["gender_distribution"], use_container_width=True)


def render_smoking_csv_tab():
    # Render survey charts and model results from the CSV pipeline
    bundle = load_bundle(smoking_csv_pipeline)
    if "error" in bundle:
        render_empty_state(bundle["error"])
        return

    figures = bundle["figures"]
    model_results = bundle["model_results"]

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(figures["gender_smoke"], use_container_width=True)
    with col2:
        st.plotly_chart(figures["region_smokers"], use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(figures["age_distribution"], use_container_width=True)
    with col4:
        st.plotly_chart(figures["qualification_smoke"], use_container_width=True)

    st.plotly_chart(figures["smoking_type"], use_container_width=True)

    st.subheader("Random Forest Modeling")
    render_metric_cards(
        {
            "Model Accuracy": f"{model_results['accuracy']:.3f}",
        }
    )
    st.write("")
    st.plotly_chart(model_results["feature_importance_fig"], use_container_width=True)


def render_smoking_json_tab():
    # Render charts  from the JSON pipeline
    bundle = load_bundle(smoking_json_pipeline)
    if "error" in bundle:
        render_empty_state(bundle["error"])
        return

    figures = bundle["figures"]
    summary_table = bundle["summary_table"].copy()

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(figures["gender_trend"], use_container_width=True)
    with col2:
        st.plotly_chart(figures["top_countries"], use_container_width=True)

    st.plotly_chart(figures["daily_cigarettes"], use_container_width=True)

    styled_table = summary_table.style.format(
        {
            "data_smokers_male": "{:,.0f}",
            "data_smokers_female": "{:,.0f}",
            "data_smokers_total": "{:,.0f}",
        }
    ).background_gradient(subset=["data_smokers_male"], cmap="Blues").background_gradient(
        subset=["data_smokers_female"], cmap="Reds"
    ).background_gradient(subset=["data_smokers_total"], cmap="Purples")

    st.subheader("Top 5 Countries by Total Smokers")
    st.dataframe(styled_table, use_container_width=True)


st.markdown(
    """
    <div class="hero">
        <h1 style="margin-bottom:0.3rem;">Multi-Dataset Health Analytics Dashboard</h1>
        <p style="font-size:1rem;max-width:900px;margin:0;">
            This dashboard integrates structured and semi-structured health datasets through MySQL and MongoDB pipelines,
            then presents research-oriented exploratory analysis for HIV and smoking trends in one interactive workspace.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tabs = st.tabs(["AIDS Dataset", "Smoking Survey CSV", "Smoking JSON"])
# Map each tab
with tabs[0]:
    render_aids_tab()
with tabs[1]:
    render_smoking_csv_tab()
with tabs[2]:
    render_smoking_json_tab()
