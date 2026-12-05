# Agentic Data Scientist 🔬

A simple and interactive **Streamlit application** built as part of a student project in Data Science.

This project brings together several data science tools in one place. It helps users explore a dataset, clean data, evaluate machine learning models, and find the best model automatically.

The application uses a **Gemini AI Agent** to understand user requests and guide them to the right data science tools.

The project is based on the **Student Performance dataset** and focuses on predicting whether a student passes or fails.

## ✨ Main Features

The application includes six main tools:

1. **Dataset Analysis** – Explore the dataset and understand its main features through statistics and visualizations.
2. **Data Cleaning** – Check data quality, handle missing values, and prepare the dataset for analysis.
3. **Model Evaluation** – Evaluate machine learning models using different performance metrics.
4. **AutoML** – Compare six machine learning models and automatically select the best one.
5. **Report Generation** – Generate reports with useful information about the analysis and model results.
6. **Gemini AI Agent** – Understand user requests and direct them to the most suitable tools.

## 🛠️ Technologies Used

- Python
- Streamlit
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Google Gemini API

## 🚀 Getting Started

Follow these steps to run the project on your computer.

### 1. Clone the repository

```bash
git clone https://github.com/aymen0770/Agentic-Data-Scientist.git
cd Agentic-Data-Scientist
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```powershell
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 3. Install the required packages

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your web browser.

**Note:** The `student-mat.csv` dataset is downloaded automatically from the UCI archive when the application runs for the first time.

## 🤖 Gemini API Setup

The Gemini AI Agent requires a Google Gemini API key.

You can provide your API key directly from the AI Agent page or set it as an environment variable.

**Windows PowerShell:**

```powershell
$env:GEMINI_API_KEY="YOUR_API_KEY"
streamlit run app.py
```

Replace `YOUR_API_KEY` with your own API key.

For security reasons, never upload your real API key to GitHub.

## 📊 Machine Learning Approach

The project uses the following methodology:

- **Target variable:** `Pass`
  - `1` = Pass (G3 >= 10)
  - `0` = Fail (G3 < 10)
- **Input features:** `G1`, `G2`, and `G3` are excluded to avoid using final or previous grades as input features.
- **Data splitting:** 80% for training and 20% for testing.
- **Random state:** 42.
- **Stratification:** Used to keep the same class proportions in both datasets.
- **Model selection:** Six machine learning models are compared using 5-fold Stratified Cross-Validation.
- **Selection metric:** Macro F1-score.
- **Fail Recall:** Measures how well the model identifies students who fail (class 0).

## 💾 Saved Model

The trained model file (`.pkl`) is not included in the repository.

To create it:

1. Open the AutoML page.
2. Run the AutoML process.
3. The best model will be saved automatically at:

```text
artifacts/best_automl_model.pkl
```

If you already have a trained model, you can also copy it into this location.

## 📁 Project Structure

```text
Agentic-Data-Scientist/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── .streamlit/
│   └── secrets.toml.example
│
├── data/
│   └── (dataset files created or downloaded automatically)
│
└── artifacts/
    └── (saved models and AutoML results)
```

## 📝 Important Notes

- The original dataset is kept unchanged during data cleaning.
- Cleaned data is saved separately.
- The model is selected based on Macro F1-score, not accuracy alone.
- The application is designed for educational purposes and to demonstrate how different data science tools can work together.

## 👨‍🎓 About This Project

This project was developed as a practical university project to explore the use of AI agents in Data Science workflows.

The main idea is to make common data science tasks easier to access by bringing several tools together in one interactive application.

**Thanks for checking out this project!** ⭐