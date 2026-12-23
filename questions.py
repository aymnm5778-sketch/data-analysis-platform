"""Answers to the survey's analysis questions (shown only for that dataset)."""
import pandas as pd, plotly.express as px, streamlit as st
from .data import normalize_text, text_cols, placeholders_to_nan

NUMS = ["WorkExp", "YearsCode", "JobSat", "ConvertedCompYearly"]
NEEDED = set("""ResponseId Age Country Education Employment Role Industry OrgSize AISelect AIDaily
AISentiment AITrust AIWorkCurrentlyUse LanguagesHaveWorkedWith LanguagesWantToWorkWith
DatabasesHaveWorkedWith CloudPlatHaveWorkedWith WebFrameworkHaveWorkedWith DevIDEHaveWorkedWith""".split()) | set(NUMS)

def clean(raw):
    d = normalize_text(raw)
    for c in NUMS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    age = d["Age"].astype("string")
    bad = {"Age": age.notna() & ~age.str.contains("years|prefer", case=False, na=False)}
    limits = {"WorkExp": (0, 70), "YearsCode": (0, 70), "ConvertedCompYearly": (1, 1_000_000)}
    for c, (lo, hi) in limits.items():
        bad[c] = d[c].notna() & ~d[c].between(lo, hi)
    for c, mask in bad.items():
        d.loc[mask, c] = None
    d = d[~d["ResponseId"].astype(str).str.contains("_DUP", na=False)]
    d, _ = placeholders_to_nan(d)
    return d.drop_duplicates(), {c: int(m.sum()) for c, m in bad.items()}

def counts(s, n=10):
    s = s.dropna()
    t = s.value_counts().head(n)
    return pd.DataFrame({"count": t, "% of answers": (t / max(len(s), 1) * 100).round(1)})

def show(t, title):
    st.write(f"**{title}**")
    if t.empty:
        return st.write("No answers.")
    st.dataframe(t)
    st.plotly_chart(px.bar(x=t.index.astype(str), y=t.iloc[:, 0], labels={"x": "", "y": "count"}, title=title))
    st.write(f"Most common: **{t.index[0]}** ({t.iloc[0, 0]:,}, {t.iloc[0, 1]}%).")

def multi(s, n=10):
    """Count each item of a ; separated column, as a share of people who answered."""
    items = s.dropna().astype(str).str.split(";").map(lambda v: {x.strip() for x in v if x.strip()})
    t = items.map(list).explode().value_counts().head(n)
    return pd.DataFrame({"count": t, "% of respondents": (t / max(len(items), 1) * 100).round(1)})

def by_group(d, group, value, min_n=30):
    t = d.groupby(group)[value].agg(["count", "median", "mean"])
    return t[t["count"] >= min_n].sort_values("median", ascending=False).round(2)

def page(raw):
    d, bad = clean(raw)
    st.caption("Q1–Q4 describe the file as uploaded. Later answers use tidied text, no exact duplicates, "
               "Unknown / Not Specified / N/A treated as missing, and no values outside: experience 0–70 years, "
               "yearly pay 1–1,000,000 USD.")
    part = st.selectbox("Questions", ["Q1–Q5 Data quality", "Q6–Q11 People and work",
                                      "Q12–Q15 Pay and technology", "Q16–Q19 AI", "Q20–Q22 Relationships"])
    if part.startswith("Q1–"):
        st.subheader("Q1. Size")
        st.write(f"{len(raw):,} responses and {raw.shape[1]} columns.")
        st.subheader("Q2. Missing values (%)")
        miss = (raw.isna().mean() * 100).round(2)
        st.dataframe(miss[miss > 0].sort_values(ascending=False).rename("missing %"))
        st.subheader("Q3. Duplicates")
        tidy = normalize_text(raw)
        exact = int(raw.duplicated().sum())
        rest = tidy.drop_duplicates().drop(columns="ResponseId")
        near = int(rest[rest.notna().sum(axis=1) >= len(rest.columns) // 2].duplicated().sum())
        st.write(f"{exact:,} exact duplicate rows. After tidying text, {near:,} more rows match another "
                 "in every column except ResponseId (possible near-duplicates; mostly empty rows are not compared).")
        marked = int(raw["ResponseId"].astype(str).str.contains("_DUP").sum())
        st.write(f"{marked:,} rows have an ID ending in _DUP (copies with a changed ID).")
        st.subheader("Q4. Inconsistent text")
        rows = {}
        for c in text_cols(raw):
            s = raw[c].dropna()
            s = s[s.map(lambda v: isinstance(v, str))]
            spaces = int((s != s.map(lambda v: " ".join(v.split()))).sum())
            case = int((s.map(lambda v: " ".join(v.split())) != tidy.loc[s.index, c]).sum())
            if spaces or case:
                rows[c] = {"extra spaces": spaces, "different capitals": case}
        st.dataframe(pd.DataFrame(rows).T)
        st.write(f"Placeholder answers (Unknown, Not Specified, N/A): **{placeholders_to_nan(raw)[1]:,}** cells.")
        st.subheader("Q5. Invalid or implausible values")
        st.dataframe(pd.Series(bad, name="values"))
    elif part.startswith("Q6"):
        for q, col in [("Q6", "Age"), ("Q6", "Country"), ("Q7", "Education"), ("Q7", "Employment"),
                       ("Q8", "Role"), ("Q8", "Industry")]:
            show(counts(d[col]), f"{q}. {col}")
        st.subheader("Q9. Work experience and coding experience (years)")
        st.dataframe(d[["WorkExp", "YearsCode"]].describe().round(2))
        st.plotly_chart(px.histogram(d, x=["WorkExp", "YearsCode"], barmode="overlay"))
        st.write(f"Correlation between them: **{d['WorkExp'].corr(d['YearsCode']):.2f}**.")
        show(counts(d["OrgSize"]), "Q10. Organization size")
        st.subheader("Q11. Job satisfaction")
        st.plotly_chart(px.histogram(d, x="JobSat"))
        st.write(f"Median {d['JobSat'].median():.1f}, mean {d['JobSat'].mean():.2f}.")
    elif part.startswith("Q12"):
        pay = d["ConvertedCompYearly"]
        st.subheader("Q12. Yearly pay (USD)")
        st.plotly_chart(px.histogram(d.dropna(subset=["ConvertedCompYearly"]), x="ConvertedCompYearly", nbins=60,
                                     title="Distribution of yearly pay (USD)"))
        st.write(f"Median **{pay.median():,.0f}**, mean **{pay.mean():,.0f}**, from {pay.count():,} answers.")
        st.subheader("Q13. Pay by group (groups with 30+ answers)")
        bands = pd.cut(d["WorkExp"], [-1, 2, 5, 10, 20, 70], labels=["0–2", "3–5", "6–10", "11–20", "21+"])
        for label, col in [("Country", "Country"), ("Role", "Role"), ("Work experience", bands)]:
            st.write(f"**{label}**")
            tab = (d.groupby(col, observed=True)["ConvertedCompYearly"].agg(["count", "median"])
                   .query("count >= 30").sort_values("median", ascending=False).head(10))
            st.dataframe(tab)
            st.plotly_chart(px.bar(x=tab.index.astype(str), y=tab["median"], labels={"x": "", "y": "median pay"},
                                   title=f"Median yearly pay by {label.lower()}"))
        for q, col, label in [("Q14", "LanguagesHaveWorkedWith", "Languages used"),
                              ("Q14", "LanguagesWantToWorkWith", "Languages wanted"),
                              ("Q15", "DatabasesHaveWorkedWith", "Databases"),
                              ("Q15", "CloudPlatHaveWorkedWith", "Cloud platforms"),
                              ("Q15", "WebFrameworkHaveWorkedWith", "Web frameworks"),
                              ("Q15", "DevIDEHaveWorkedWith", "IDEs")]:
            show(multi(d[col]), f"{q}. {label}")
    elif part.startswith("Q16"):
        show(multi(d["AISelect"]), "Q16. AI tool selections")
        show(counts(d["AIDaily"]), "Q17. Daily AI use")
        show(counts(d["AISentiment"]), "Q18. Sentiment toward AI")
        show(counts(d["AITrust"]), "Q18. Trust in AI")
        show(multi(d["AIWorkCurrentlyUse"]), "Q19. AI use at work")
    else:
        st.subheader("Q20. Job satisfaction")
        st.write(f"Correlation with work experience: **{d['JobSat'].corr(d['WorkExp']):.2f}** "
                 "(near 0 means little linear link).")
        for col in ["Employment", "Country"]:
            st.dataframe(by_group(d, col, "JobSat").head(10))
        st.subheader("Q21. AI trust and sentiment (% within each group)")
        for group in ["Employment", "Role"]:
            top = d[d[group].isin(d[group].value_counts().head(6).index)]
            for col in ["AITrust", "AISentiment"]:
                st.write(f"**{col} by {group}**")
                tab = (pd.crosstab(top[group], top[col], normalize="index") * 100).round(1)
                st.dataframe(tab)
                st.plotly_chart(px.imshow(tab, text_auto=".0f", aspect="auto", title=f"{col} by {group} (%)"))
        st.subheader("Q22. Three main insights")
        lang = multi(d["LanguagesHaveWorkedWith"], 1)
        pay = d["ConvertedCompYearly"]
        st.markdown(f"""
1. **{lang.index[0]}** is the most used language ({lang.iloc[0, 1]}% of those who answered).
2. Median yearly pay is **{pay.median():,.0f} USD**, while the mean is **{pay.mean():,.0f}**, so the median describes a typical respondent better.
3. Work experience and job satisfaction have a correlation of **{d['JobSat'].corr(d['WorkExp']):.2f}**.
""")
