# Amazon Product Categorization (PySpark + Streamlit)

Predicts the category of an Amazon product from its title.

**Dataset:** [Amazon Products Dataset 2023 (1.4M Products)](https://www.kaggle.com/datasets/asaniczka/amazon-products-dataset-2023-1-4m-products),
by *asaniczka* on Kaggle. Check the license on the dataset page. The CSV files are not included in this folder.

---

## طريقة التشغيل (بالعربي)

### 1) سطّب البرامج دي مرة واحدة
- **Python 3.11** من python.org (علّم على **Add python.exe to PATH**)
- **Java JDK 17** من https://adoptium.net (اختار **Set JAVA_HOME** وانت بتسطب)
- **VS Code** ومعاه Extension اسمها **Python**

### 2) افتح المشروع
فك الضغط، ويفضل في مسار قصير بحروف إنجليزي زي `C:\projects\product-categorization`.
بعدها من VS Code: **File → Open Folder**.

### 3) سطّب المكتبات (على Windows)
افتح **Terminal → New Terminal** واكتب:
```
.\setup_windows.bat
```
وبعدين: `Ctrl+Shift+P` → **Python: Select Interpreter** → اختار اللي فيه `.venv`.

على Mac / Linux:
```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 4) حط الداتا
نزّل الـ dataset من Kaggle، فك الضغط، وحط `amazon_products.csv` و `amazon_categories.csv` جوه فولدر `data`.

### 5) شغّل
من **Run and Debug** (`Ctrl+Shift+D`) اختار بالترتيب:
1. **Quick trial run**: تجربة سريعة تتأكد بيها إن كل حاجة شغالة (من غير Logistic Regression).
2. **Full pipeline**: التشغيل النهائي. **لازم تعمله قبل التسليم.**
3. **Dashboard**: بتفتح على http://localhost:8501

أو من الـ Terminal:
```
.venv\Scripts\python run_pipeline.py --quick
.venv\Scripts\python run_pipeline.py
.venv\Scripts\python -m streamlit run dashboard/app.py
```

### 6) ملفات التسليم
بعد التشغيل الكامل هتلاقي في فولدر `outputs`:
`Project_Report.docx` و `Presentation.pptx` و `charts/`، وفيهم أرقام التشغيل بتاعك.
اكتب أسماء الفريق، وراجع النتايج وافهمها قبل المناقشة.

### مشاكل ممكن تقابلك
| المشكلة | الحل |
|---|---|
| `Java was not found` أو `JAVA_GATEWAY_EXITED` | سطّب JDK 17، اتأكد من `JAVA_HOME`، واقفل VS Code وافتحه تاني |
| تحذير `winutils.exe` / `HADOOP_HOME` | المشروع مش بيكتب ملفات بـ Spark، فغالبًا تقدر تتجاهله لو التشغيل مكمل |
| `Java heap space` | اقفل البرامج التانية أو قلل `MAX_PER_CATEGORY` في `src/config.py` |
| `PermissionError` على `outputs` | اقفل التقرير أو العرض والداشبورد وشغّل تاني |
| `--download` مش شغال | نزّل الملفات يدوي من Kaggle |

---

## Quick start (English)
Requirements: Python 3.11, JDK 17, about 8 GB RAM.
Install `requirements.txt`, put the two CSV files in `data/`, then:
```
python run_pipeline.py
python -m streamlit run dashboard/app.py
```

## How it meets the project requirements
| Requirement | Where |
|---|---|
| Data collection and source | this README, `run_pipeline.py --download` |
| Preprocessing, missing values | `src/data_prep.py` |
| Apache Spark / PySpark | `src/data_prep.py`, `src/eda.py` (DataFrames, Spark SQL, join, windows), `src/modeling.py` (MLlib) |
| EDA | `src/eda.py` |
| Machine Learning and evaluation | `src/modeling.py`: Naive Bayes vs Logistic Regression; accuracy, precision, recall, F1, baseline, confusions |
| Interactive dashboard | `dashboard/app.py` |
| Report, presentation | generated into `outputs/` by `src/reporting.py` |

## Method notes
- EDA uses all cleaned rows. Modelling removes duplicate titles and caps each category (`MAX_PER_CATEGORY`).
- Stratified 70/15/15 split. Features are fitted on train only. The model is chosen on validation and scored on test.
- The dashboard predicts with the exported model weights, so it does not need to start Spark.

## Folder structure
```
run_pipeline.py        main entry point
src/                   config, cleaning, EDA, modelling, predictor, report builder
dashboard/app.py       Streamlit dashboard
data/                  put the CSV files here
outputs/               created by the pipeline
tests/smoke_test.py    code check with synthetic rows (not real results)
.vscode/               run configurations
```

See [dataset attribution and license](DATASET_NOTICE.md). The included outputs allow the Streamlit dashboard to run without retraining.
