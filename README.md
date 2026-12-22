# Automated Data Analysis & Visualization Platform
Upload any CSV or Excel file to explore, clean, analyze, chart, preprocess and export it.

## Run
    pip install -r requirements.txt
    streamlit run app.py

## Structure
- `app.py`: interface, one function per section
- `core/data.py`: loading, type detection, cleaning, preprocessing
- `core/report.py`: PDF report
- `core/questions.py`: answers to the survey analysis questions (shown only for the survey dataset)

## Use
Upload a file, pick the sheet (Excel), then choose a section. Cleaning steps are logged and can be reset.
Charts download as interactive HTML; the chart toolbar saves PNG.

## Limits
Near-duplicates are found only by comparing chosen columns. Invalid values need judgment (filter them in Data Explorer).

## Notes
If an upload fails with a network error, try another network; the app itself is not the cause.
Tested on the Stack Overflow survey dataset and on Attrition.csv (1,470 rows, 35 columns).
