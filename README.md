# Agentic Data Scientist — Streamlit

واجهة Streamlit لمشروع Multi-Tool Data Science Agent الخاص ببيانات Student Performance.

## الأدوات
1. Dataset Analysis
2. Data Cleaning
3. Model Evaluation
4. AutoML
5. Report Generation
6. Gemini AI Agent لتوجيه الطلبات إلى الأدوات المناسبة

## التشغيل محلياً

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

سيتم تنزيل ملف `student-mat.csv` من أرشيف UCI عند أول تشغيل.

## Gemini API Key

يمكن إدخال المفتاح من صفحة AI Agent. أو وضعه في متغير بيئة `GEMINI_API_KEY`.

على Windows PowerShell:
```powershell
$env:GEMINI_API_KEY="YOUR_API_KEY"
streamlit run app.py
```

## النموذج المحفوظ

لا يحتوي ملف Notebook المرفق على ملف النموذج الثنائي `.pkl` نفسه. لذلك:
- شغّل AutoML مرة واحدة من صفحة AutoML لإنشاء `artifacts/best_automl_model.pkl`.
- أو انسخ نموذجك السابق إلى هذا المسار إذا كان متاحاً.

## ملاحظات منهجية
- الهدف: `Pass = 1` عندما `G3 >= 10` وإلا `0`.
- تستبعد `G1`, `G2`, `G3` من المدخلات.
- تقسيم التدريب/الاختبار: 80/20، `random_state=42`، مع `stratify=y`.
- AutoML يقارن ستة نماذج عبر 5-fold StratifiedKFold ويختار باستخدام Macro F1.
- Fail Recall محسوب للفئة `0` (Fail).
- التنظيف يحفظ نسخة منفصلة ولا يستبدل الملف الأصلي.

## هيكل المشروع

```text
agentic_data_scientist_streamlit/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── secrets.toml.example
├── data/          # يُنشأ تلقائياً
└── artifacts/     # النموذج ونتائج AutoML
```
