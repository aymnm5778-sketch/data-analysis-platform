import io
import pandas as pd
from xml.sax.saxutils import escape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer
from reportlab.lib import colors
from .data import quality

def pdf_report(df, name, log):
    buf, st = io.BytesIO(), getSampleStyleSheet()
    p = lambda t, s="BodyText": Paragraph(escape(str(t)), st[s])
    def table(frame):
        rows = [["column", *frame.columns]] + [[i, *r] for i, r in zip(frame.index, frame.values)]
        width = 450 / len(rows[0])
        t = Table([[p(v) for v in r] for r in rows], colWidths=[width] * len(rows[0]), repeatRows=1)
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .5, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        return t
    story = [p(f"Analysis report: {name}", "Title"),
             p(f"{len(df):,} rows, {df.shape[1]} columns, {df.duplicated().sum():,} duplicate rows"),
             p("Data quality", "Heading2"), table(quality(df))]
    num = df.select_dtypes("number")
    if num.shape[1]:
        stats = num.agg(["mean", "median", "std", "min", "max"]).T.round(2)
        story += [p("Numeric statistics", "Heading2"), table(stats)]
    cats = [c for c in df if c not in num.columns][:15]
    if cats:
        top = {c: (str(df[c].mode().iloc[0]), round(df[c].value_counts(normalize=True).iloc[0] * 100, 1))
               for c in cats if df[c].notna().any()}
        story += [p("Most common value of each text column", "Heading2"),
                  table(pd.DataFrame(top, index=["most common", "share of answers %"]).T)]
    if num.shape[1] > 1:
        story += [p("Correlation (first 8 numeric columns)", "Heading2"), table(num.iloc[:, :8].corr().round(2))]
    story += [p("Cleaning steps", "Heading2")] + [p(x) for x in (log or ["None applied"])]
    SimpleDocTemplate(buf).build(story)
    return buf.getvalue()
