# Automated Data Analysis & Visualization Platform
Upload any CSV or Excel file to explore, clean, analyze, chart, preprocess and export it.

## Run
    pip install -r requirements.txt
    streamlit run app.py

## Structure
- `app.py`: interface, one function per section
- `core/data.py`: loading, type detection, cleaning, preprocessing
- `core/report.py`: PDF report

## Use
Upload a file, pick the sheet (Excel), then choose a section. Cleaning steps are logged and can be reset.
Charts download as interactive HTML; the chart toolbar saves PNG.

## Limits
Near-duplicates are found only by comparing chosen columns. Invalid values need judgment (filter them in Data Explorer).

## Before submitting
Test with a dataset not used in development.
