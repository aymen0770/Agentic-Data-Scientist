import os
import json
import zipfile
import urllib.request
from pathlib import Path
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score,
    classification_report, confusion_matrix, make_scorer
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data"
ARTIFACT_DIR = APP_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "best_automl_model.pkl"
RESULTS_PATH = ARTIFACT_DIR / "automl_results.csv"
DATA_DIR.mkdir(exist_ok=True)
ARTIFACT_DIR.mkdir(exist_ok=True)

st.set_page_config(
    page_title="Agentic Data Scientist",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_data(show_spinner="Loading Student Performance dataset...")
def load_dataset():
    csv_path = DATA_DIR / "student-mat.csv"
    if not csv_path.exists():
        url = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
        archive = DATA_DIR / "student_performance.zip"
        urllib.request.urlretrieve(url, archive)
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(DATA_DIR / "extracted")
        nested = DATA_DIR / "extracted" / "student.zip"
        if nested.exists():
            with zipfile.ZipFile(nested, "r") as zf:
                zf.extractall(DATA_DIR / "extracted")
        candidates = list((DATA_DIR / "extracted").rglob("student-mat.csv"))
        if not candidates:
            raise FileNotFoundError("student-mat.csv was not found in the UCI archive.")
        csv_path.write_bytes(candidates[0].read_bytes())
    data = pd.read_csv(csv_path, sep=";")
    data["Pass"] = (data["G3"] >= 10).astype(int)
    return data

def prepare_data(data):
    X = data.drop(columns=["G1", "G2", "G3", "Pass"])
    y = data["Pass"]
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, num_cols),
        ("cat", categorical_pipe, cat_cols),
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    return X, y, num_cols, cat_cols, preprocessor, X_train, X_test, y_train, y_test

def dataset_analysis_tool():
    data = load_dataset()
    X, y, num_cols, cat_cols, *_ = prepare_data(data)
    return {
        "dataset_rows": int(data.shape[0]),
        "dataset_columns": int(data.shape[1]),
        "input_features": int(X.shape[1]),
        "missing_values": int(X.isna().sum().sum()),
        "duplicate_rows": int(data.duplicated().sum()),
        "numerical_features": len(num_cols),
        "categorical_features": len(cat_cols),
        "target_distribution": {str(k): int(v) for k, v in y.value_counts().items()},
    }

def data_cleaning_tool():
    data = load_dataset().copy()
    initial_rows = len(data)
    initial_missing = int(data.isna().sum().sum())
    initial_duplicates = int(data.duplicated().sum())
    cleaned = data.drop_duplicates().copy()
    num_cols = cleaned.select_dtypes(include=["number"]).columns
    cat_cols = cleaned.select_dtypes(include=["object", "category", "bool"]).columns
    for col in num_cols:
        if cleaned[col].isna().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())
    for col in cat_cols:
        if cleaned[col].isna().any():
            modes = cleaned[col].mode()
            cleaned[col] = cleaned[col].fillna(modes.iloc[0] if not modes.empty else "Unknown")
    cleaned.to_csv(DATA_DIR / "student-mat-cleaned.csv", index=False)
    return {
        "initial_rows": int(initial_rows),
        "final_rows": int(len(cleaned)),
        "initial_missing_values": initial_missing,
        "remaining_missing_values": int(cleaned.isna().sum().sum()),
        "initial_duplicates": initial_duplicates,
        "remaining_duplicates": int(cleaned.duplicated().sum()),
        "cleaned_file": "data/student-mat-cleaned.csv",
        "message": "Cleaned dataset saved as a separate file; original data was preserved.",
    }

def build_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Balanced Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(),
    }

def run_automl_tool():
    data = load_dataset()
    X, y, _, _, preprocessor, X_train, X_test, y_train, y_test = prepare_data(data)
    models = build_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "macro_f1": "f1_macro",
        "accuracy": "accuracy",
        "fail_recall": make_scorer(recall_score, pos_label=0, zero_division=0),
    }
    rows = []
    for name, algorithm in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("classifier", algorithm)])
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append({
            "Model": name,
            "Macro F1": float(scores["test_macro_f1"].mean()),
            "Accuracy": float(scores["test_accuracy"].mean()),
            "Fail Recall": float(scores["test_fail_recall"].mean()),
        })
    results = pd.DataFrame(rows).sort_values("Macro F1", ascending=False).reset_index(drop=True)
    best_name = results.iloc[0]["Model"]
    final_model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", models[best_name]),
    ])
    final_model.fit(X_train, y_train)
    predictions = final_model.predict(X_test)
    evaluation = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "macro_f1": round(float(f1_score(y_test, predictions, average="macro")), 4),
        "fail_recall": round(float(recall_score(y_test, predictions, pos_label=0, zero_division=0)), 4),
    }
    joblib.dump(final_model, MODEL_PATH)
    results.to_csv(RESULTS_PATH, index=False)
    return {
        "selected_model": best_name,
        "cv_best_macro_f1": round(float(results.iloc[0]["Macro F1"]), 4),
        "test_results": evaluation,
        "model_saved": True,
        "model_path": str(MODEL_PATH),
        "all_results": results.to_dict(orient="records"),
    }

def model_evaluation_tool():
    if not MODEL_PATH.exists():
        return {"error": "No saved model found. Run AutoML first or add best_automl_model.pkl to artifacts/."}
    data = load_dataset()
    X, y, _, _, _, _, X_test, _, y_test = prepare_data(data)
    model = joblib.load(MODEL_PATH)
    predictions = model.predict(X_test)
    report = classification_report(
        y_test, predictions, labels=[0, 1], target_names=["Fail", "Pass"],
        output_dict=True, zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "macro_f1": round(float(f1_score(y_test, predictions, average="macro")), 4),
        "fail_recall": round(float(recall_score(y_test, predictions, pos_label=0, zero_division=0)), 4),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
    }

def report_generation_tool():
    summary = dataset_analysis_tool()
    evaluation = model_evaluation_tool()
    automl = None
    if RESULTS_PATH.exists():
        automl = pd.read_csv(RESULTS_PATH).to_dict(orient="records")
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_summary": summary,
        "automl_results": automl,
        "model_evaluation": evaluation,
    }

TOOL_FUNCTIONS = [
    dataset_analysis_tool,
    data_cleaning_tool,
    model_evaluation_tool,
    run_automl_tool,
    report_generation_tool,
]

def ask_data_science_agent(user_request, api_key):
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=user_request,
        config=types.GenerateContentConfig(
            system_instruction="""
You are an intelligent Data Science Agent for a student performance project.
Available Python tools: dataset_analysis_tool, data_cleaning_tool,
model_evaluation_tool, run_automl_tool, report_generation_tool.
Understand the request, call the appropriate tool(s), then explain the actual
returned results in the user's language. Never invent metrics.
Do not run AutoML or retrain a model unless the user explicitly requests it.
The target is Pass=1 when G3 >= 10, otherwise Fail=0. Fail Recall measures
recall for class 0 (Fail). Do not describe weak metrics as excellent.
""",
            tools=TOOL_FUNCTIONS,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(maximum_remote_calls=5),
            temperature=0.2,
        ),
    )
    return response.text or "Gemini returned an empty response."

# Sidebar
st.sidebar.title("📊 Agentic Data Scientist")
page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Dataset Analysis", "Data Cleaning", "Model Evaluation", "AutoML", "AI Agent", "Report"],
)
st.sidebar.caption("Student Performance • UCI dataset")

st.title("📊 Agentic Data Scientist")
st.caption("A multi-tool data science assistant powered by Python, scikit-learn and Gemini.")

try:
    df = load_dataset()
    X, y, num_cols, cat_cols, preprocessor, X_train, X_test, y_train, y_test = prepare_data(df)
except Exception as exc:
    st.error(f"Dataset loading failed: {exc}")
    st.stop()

if page == "Overview":
    st.subheader("Project Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", f"{len(df):,}")
    c2.metric("Input features", len(X.columns))
    c3.metric("Numerical", len(num_cols))
    c4.metric("Categorical", len(cat_cols))
    st.markdown("This application provides five tools: dataset analysis, data cleaning, model evaluation, AutoML and report generation.")
    st.markdown("**Target definition:** Pass = 1 when G3 ≥ 10; otherwise Pass = 0 (Fail).")
    st.dataframe(df.head(10), use_container_width=True)
    st.bar_chart(y.value_counts().sort_index().rename(index={0: "Fail (0)", 1: "Pass (1)"}))
    st.info("The original G1, G2 and G3 columns are excluded from model inputs to avoid using grade columns to predict the target derived from G3.")

elif page == "Dataset Analysis":
    st.subheader("Dataset Analysis")
    result = dataset_analysis_tool()
    a, b, c = st.columns(3)
    a.metric("Rows", result["dataset_rows"])
    b.metric("Columns", result["dataset_columns"])
    c.metric("Missing values", result["missing_values"])
    st.json(result)
    st.write("**Numerical features**", num_cols)
    st.write("**Categorical features**", cat_cols)
    st.write("**Target distribution**")
    st.bar_chart(y.value_counts().sort_index().rename(index={0: "Fail (0)", 1: "Pass (1)"}))

elif page == "Data Cleaning":
    st.subheader("Data Cleaning")
    st.write("This tool removes duplicate rows and fills missing numeric/categorical values. It saves a separate cleaned CSV and preserves the original dataset.")
    if st.button("Run Data Cleaning", type="primary"):
        result = data_cleaning_tool()
        st.success(result["message"])
        st.json(result)
        cleaned_path = DATA_DIR / "student-mat-cleaned.csv"
        if cleaned_path.exists():
            st.download_button("Download cleaned CSV", cleaned_path.read_bytes(), "student-mat-cleaned.csv", "text/csv")

elif page == "Model Evaluation":
    st.subheader("Model Evaluation")
    if not MODEL_PATH.exists():
        st.warning("No saved model is currently available. Run AutoML first, or place your existing best_automl_model.pkl file in the artifacts folder.")
    else:
        result = model_evaluation_tool()
        if "error" in result:
            st.error(result["error"])
        else:
            a, b, c = st.columns(3)
            a.metric("Accuracy", f'{result["accuracy"]:.2%}')
            b.metric("Macro F1", f'{result["macro_f1"]:.4f}')
            c.metric("Fail Recall", f'{result["fail_recall"]:.2%}')
            st.write("Confusion matrix (rows = actual [Fail, Pass], columns = predicted [Fail, Pass])")
            st.dataframe(pd.DataFrame(result["confusion_matrix"], index=["Actual Fail", "Actual Pass"], columns=["Predicted Fail", "Predicted Pass"]))
            st.write("Classification report")
            st.dataframe(pd.DataFrame(result["classification_report"]).T)

elif page == "AutoML":
    st.subheader("AutoML")
    st.write("Compares six classifiers using 5-fold StratifiedKFold cross-validation. The best model is selected by Macro F1 and evaluated on the held-out test set.")
    if st.button("Run AutoML and train selected model", type="primary"):
        with st.spinner("Comparing models and training the selected model..."):
            result = run_automl_tool()
        st.success(f'Selected model: {result["selected_model"]}')
        a, b, c = st.columns(3)
        a.metric("CV Macro F1", f'{result["cv_best_macro_f1"]:.4f}')
        b.metric("Test Accuracy", f'{result["test_results"]["accuracy"]:.2%}')
        c.metric("Test Fail Recall", f'{result["test_results"]["fail_recall"]:.2%}')
        st.dataframe(pd.DataFrame(result["all_results"]), use_container_width=True)
        st.info(f'Model saved to {result["model_path"]}')

elif page == "AI Agent":
    st.subheader("Gemini AI Agent")
    st.write("Ask the agent to use one or more of the registered data science tools.")
    api_key = st.text_input("Gemini API Key", type="password", value=os.getenv("GEMINI_API_KEY", ""))
    request = st.text_area("Your request", placeholder="Analyze my dataset and explain its structure.")
    if st.button("Ask Agent", type="primary", disabled=not api_key or not request.strip()):
        with st.spinner("Gemini is processing your request..."):
            try:
                answer = ask_data_science_agent(request, api_key)
                st.markdown(answer)
            except Exception as exc:
                st.error(f"Agent error: {exc}")
    st.caption("For deployment, store GEMINI_API_KEY in Streamlit secrets or an environment variable instead of entering it in the interface.")

elif page == "Report":
    st.subheader("Report Generation")
    if st.button("Generate report", type="primary"):
        report = report_generation_tool()
        st.session_state["latest_report"] = report
    report = st.session_state.get("latest_report")
    if report:
        st.json(report)
        report_text = "# Agentic Data Scientist Report\n\n" + json.dumps(report, indent=2, ensure_ascii=False)
        st.download_button("Download JSON report", report_text, "data_science_report.json", "application/json")
        md = f"""# Agentic Data Scientist Report

Generated: {report['generated_at']}

## Dataset Summary

```json
{json.dumps(report['dataset_summary'], indent=2)}
```

## AutoML Results

```json
{json.dumps(report['automl_results'], indent=2)}
```

## Model Evaluation

```json
{json.dumps(report['model_evaluation'], indent=2)}
```
"""
        st.download_button("Download Markdown report", md, "data_science_report.md", "text/markdown")
    else:
        st.info("Click Generate report to create a report using the current dataset and saved model.")
