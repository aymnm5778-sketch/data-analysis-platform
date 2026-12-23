import io
import pandas as pd, plotly.express as px, streamlit as st
from core import data as D
from core.report import pdf_report
from core import questions as Q

st.set_page_config(page_title="Data Analysis Platform", layout="wide")
PAGES = ["Dashboard", "Data Explorer", "Data Cleaning", "Exploratory Data Analysis",
         "Visualization", "Data Preprocessing", "Export & Download"]

up = st.sidebar.file_uploader("Upload a dataset", type=["csv", "xlsx", "xls"])
if not up:
    st.title("Automated data analysis")
    st.info("Upload a CSV or Excel file in the sidebar to begin.")
    st.stop()
try:
    raw, sheet = up.getvalue(), None
    if not up.name.lower().endswith(".csv"):
        sheet = st.sidebar.selectbox("Sheet", pd.ExcelFile(io.BytesIO(raw)).sheet_names)
    key = (up.file_id, sheet)
    if st.session_state.get("key") != key:
        df0 = D.load(up.name, raw, sheet)
        base, steps = df0, []
        st.session_state.update(key=key, df=base, base=base, original=df0, steps=steps, log=list(steps), processed=None)
except Exception as e:
    st.error(f"Could not read this file: {e}")
    st.stop()

S = st.session_state
df = S.df
if df.empty:
    st.warning("There are no rows. Choose another sheet or file, or reset.")
    if st.button("Reset data"):
        S.df, S.log = S.base, list(S.steps)
        st.rerun()
    st.stop()
num = df.select_dtypes("number").columns.tolist()
cat = [c for c in df if c not in num]
extra = ["Analysis Questions"] if Q.NEEDED <= set(df.columns) else []
page = st.sidebar.radio("Section", PAGES + extra)
st.title(page)

def apply(new, note):
    S.df, S.processed = new, None
    S.log.append(note)
    st.rerun()

def auto_note():
    pass

def dashboard():
    auto_note()
    a, b, c, d = st.columns(4)
    a.metric("Rows", f"{len(df):,}"); b.metric("Columns", df.shape[1])
    c.metric("Missing cells", f"{df.isna().sum().sum():,}"); d.metric("Duplicate rows", f"{df.duplicated().sum():,}")
    e, f, g = st.columns(3)
    e.metric("Numeric columns", len(num)); f.metric("Categorical / other columns", len(cat))
    g.metric("Columns with missing values", int(df.isna().any().sum()))
    st.subheader("Data quality report")
    st.dataframe(D.quality(df))
    st.write("**Numeric columns:**", ", ".join(num) or "none")
    st.write("**Categorical and other columns:**", ", ".join(cat) or "none")

def explorer():
    view = df
    for c in st.multiselect("Filter by", df.columns):
        if c in num and df[c].nunique() > 1:
            lo, hi = float(df[c].min()), float(df[c].max())
            a, b = st.slider(c, lo, hi, (lo, hi))
            view = view[view[c].between(a, b)]
        else:
            pick = st.multiselect(c, sorted(df[c].dropna().astype(str).unique()))
            if pick:
                view = view[view[c].astype(str).isin(pick)]
    st.caption(f"{len(view):,} matching rows")
    if len(view):
        st.subheader("Descriptive statistics")
        if num:
            st.dataframe(view[num].describe().T)
        if cat:
            st.dataframe(view[cat].describe(include="all").T.astype(str))
    n = st.number_input("Rows to show", 1, 500, 5)
    st.write("First rows"); st.dataframe(view.head(n))
    st.write("Last rows"); st.dataframe(view.tail(n))
    st.download_button("Download filtered CSV", view.to_csv(index=False), "filtered.csv")

def cleaning():
    a, b, c = st.columns(3)
    a.metric("Rows now", f"{len(df):,}", len(df) - len(S.original))
    b.metric("Columns", df.shape[1], df.shape[1] - S.original.shape[1])
    c.metric("Missing cells", f"{df.isna().sum().sum():,}", int(df.isna().sum().sum() - S.original.isna().sum().sum()))
    st.subheader("Current data")
    st.dataframe(df.head(100))
    st.caption(f"Showing the first 100 of {len(df):,} rows.")
    gaps = D.quality(df).query("missing > 0")
    if gaps.empty:
        st.success("No missing values in the current data.")
    else:
        st.write("Columns with missing values")
        st.dataframe(gaps)
    st.subheader("Choose a cleaning operation")
    op = st.selectbox("Operation", ["Tidy text (spaces and capitals)", "Handle missing values",
        "Remove duplicate rows", "Convert column type", "Outliers (IQR)",
        "Replace Unknown / N/A with missing", "Drop columns"])
    if op.startswith("Tidy"):
        if st.button("Apply"): apply(D.normalize_text(df), op)
    elif op.startswith("Handle"):
        cols = st.multiselect("Columns", df.columns[df.isna().any()])
        how = st.selectbox("Strategy", ["Mean", "Median", "Mode", "Constant", "Drop rows"])
        value = st.text_input("Constant", "Unknown") if how == "Constant" else ""
        if st.button("Apply", disabled=not cols):
            apply(D.fill_missing(df, cols, how, value), f"{how} on {', '.join(cols)}")
    elif op.startswith("Remove"):
        st.write(f"{df.duplicated().sum():,} exact duplicates")
        cols = st.multiselect("Compare only these columns (empty means all)", df.columns)
        if st.button("Apply"):
            apply(df.drop_duplicates(subset=cols or None), f"Removed duplicates ({', '.join(cols) or 'all columns'})")
    elif op.startswith("Convert"):
        col = st.selectbox("Column", df.columns)
        kind = st.selectbox("New type", ["Number", "Text", "Category", "Date"])
        st.caption("Values that cannot be converted become missing.")
        if st.button("Apply"): apply(D.convert(df, col, kind), f"Converted {col} to {kind}")
    elif op.startswith("Replace"):
        n = D.placeholders_to_nan(df)[1]
        st.write(f"{n:,} placeholder cells found (Unknown, Not Specified, N/A, null)")
        if st.button("Apply", disabled=n == 0): apply(D.placeholders_to_nan(df)[0], op)
    elif op.startswith("Drop"):
        cols = st.multiselect("Columns to drop", df.columns)
        if st.button("Apply", disabled=not cols): apply(df.drop(columns=cols), f"Dropped columns: {', '.join(cols)}")
    elif op.startswith("Outliers") and num:
        col = st.selectbox("Column", num)
        mask = D.outliers(df[col])
        st.write(f"{mask.sum():,} outliers"); st.dataframe(df[mask].head(100))
        if st.button("Remove outlier rows"): apply(df[~mask], f"Removed outliers in {col}")
    else:
        st.info("This dataset has no numeric columns.")
    st.write("Extra steps applied:", "; ".join(S.log) or "none")
    if st.button("Reset data"):
        S.df, S.log, S.processed = S.base, list(S.steps), None
        st.rerun()

def eda():
    ids = [c for c in df if df[c].nunique() > .9 * len(df)]
    small = [c for c in cat if 2 <= df[c].nunique() <= 30]
    nums = [c for c in num if c not in ids]
    at = lambda opts, i=0: list(df.columns).index(opts[i]) if len(opts) > i else 0
    note = lambda c: st.caption(f"{c} is almost all unique values (like an ID), so this result is not meaningful.") if c in ids else None
    if num:
        stats = df[num].agg(["count", "mean", "median", "std", "min", "max"]).T
        stats["mode"] = df[num].mode().reindex([0]).iloc[0]
        st.dataframe(stats)
    st.subheader("Frequency distribution")
    col = st.selectbox("Column", df.columns, index=at(small or nums or list(df.columns)))
    note(col)
    freq = df[col].value_counts(dropna=False).head(50)
    st.dataframe(freq)
    if col in num and col not in ids:
        st.plotly_chart(px.histogram(df, x=col, title=f"Distribution of {col}"))
    elif col not in ids:
        top = freq.head(20)
        st.plotly_chart(px.bar(x=top.index.astype(str), y=top.values, labels={"x": col, "y": "count"},
                               title=f"Most frequent values of {col}"))
    st.subheader("Group and aggregate")
    g = st.selectbox("Group by", df.columns, index=at(small or list(df.columns)))
    v = st.selectbox("Value", df.columns, index=at(nums or list(df.columns)))
    f = st.selectbox("Aggregation", (["mean", "median", "sum", "min", "max"] if v in num else []) + ["count", "nunique"])
    note(g)
    grouped = df.groupby(g, dropna=False, observed=True)[v].agg(f).rename(f"{f} of {v}").sort_values(ascending=False)
    st.dataframe(grouped)
    if g not in ids:
        top = grouped.head(20)
        st.plotly_chart(px.bar(x=top.index.astype(str), y=top.values, labels={"x": g, "y": f"{f} of {v}"},
                               title=f"{f} of {v} by {g} (top 20)"))
    st.subheader("Relationship between two columns")
    x = st.selectbox("First column", df.columns, index=at(nums or list(df.columns)))
    y = st.selectbox("Second column", df.columns, index=at(nums, 1) if len(nums) > 1 else at(small or list(df.columns)))
    note(x); note(y)
    if x == y:
        st.info("Choose two different columns.")
    elif x in ids or y in ids:
        st.info("Choose columns that are not IDs.")
    elif x in num and y in num:
        st.metric("Pearson correlation", f"{df[x].corr(df[y]):.3f}")
        st.plotly_chart(px.scatter(df.sample(min(len(df), 5000), random_state=0), x=x, y=y, title=f"{y} vs {x}"))
    elif x in num or y in num:
        n, c = (x, y) if x in num else (y, x)
        st.dataframe(df.groupby(c, observed=True)[n].describe())
        keep = df[c].value_counts().head(15).index
        st.plotly_chart(px.box(df[df[c].isin(keep)], x=c, y=n, title=f"{n} by {c} (15 most frequent)"))
    else:
        top = lambda s: s.where(s.isin(s.value_counts().index[:20]))
        tab = pd.crosstab(top(df[x]), top(df[y]))
        st.dataframe(tab)
        if tab.size:
            st.plotly_chart(px.imshow(tab, text_auto=True, aspect="auto", title="Counts (20 most frequent values)"))
    if len(nums) > 1:
        st.subheader("Correlation matrix")
        corr = df[nums].corr().round(3)
        st.dataframe(corr)
        st.plotly_chart(px.imshow(corr, text_auto=".2f", aspect="auto", zmin=-1, zmax=1,
                                  color_continuous_scale="RdBu_r", title="Correlation heatmap"))

def visuals():
    kind = st.selectbox("Chart", ["Histogram", "Bar", "Pie", "Box", "Scatter", "Line", "Correlation heatmap"])
    if kind == "Correlation heatmap":
        cols = st.multiselect("Columns", num, num[:10])
        if len(cols) < 2: return st.info("Choose at least two numeric columns.")
        fig = px.imshow(df[cols].corr(), text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r")
    elif kind in ("Bar", "Pie"):
        col = st.selectbox("Column", df.columns)
        t = df[col].astype(str).where(df[col].notna(), "Missing").value_counts().head(st.slider("Top categories", 3, 30, 10))
        fig = px.bar(x=t.index, y=t.values, labels={"x": col, "y": "count"}) if kind == "Bar" else px.pie(names=t.index, values=t.values)
    else:
        if not num: return st.info("This chart needs a numeric column.")
        if kind == "Histogram":
            fig = px.histogram(df, x=st.selectbox("Column", num))
        elif kind == "Box":
            y = st.selectbox("Value", num)
            x = st.selectbox("Split by", [None] + [c for c in cat if df[c].nunique() <= 30])
            fig = px.box(df, x=x, y=y)
        else:
            x = st.selectbox("X", num if kind == "Scatter" else list(df.columns)); y = st.selectbox("Y", num)
            shown = df.sort_values(x) if kind == "Line" and x in num else df
            fig = (px.line if kind == "Line" else px.scatter)(shown, x=x, y=y)
    st.plotly_chart(fig)
    st.download_button("Download chart (HTML)", fig.to_html(), "chart.html")

def preprocessing():
    st.caption("These steps create a separate processed copy. Your cleaned data is not changed.")
    gaps = df.columns[df.isna().any()].tolist()
    miss = st.multiselect("Handle missing values in", gaps)
    how = st.selectbox("Missing value strategy", ["Mean", "Median", "Mode", "Constant", "Drop rows"])
    value = st.text_input("Constant", "Unknown", key="pp_const") if how == "Constant" else ""
    label = st.multiselect("Label encode", cat)
    hot = st.multiselect("One-hot encode (up to 50 categories)", [c for c in cat if c not in label and df[c].nunique() <= 50])
    scale = st.multiselect("Scale", num)
    scaler = st.radio("Scaler", ["StandardScaler", "MinMaxScaler"], horizontal=True)
    if st.button("Run preprocessing"):
        S.processed = D.preprocess(D.fill_missing(df, miss, how, value) if miss else df, label, hot, scale, scaler)
    if S.processed is not None:
        st.dataframe(S.processed.head(100))

def export():
    choices = {"Cleaned data": df}
    if S.processed is not None: choices["Processed data"] = S.processed
    name = st.radio("Dataset", list(choices))
    out = choices[name]
    st.download_button("Download CSV", out.to_csv(index=False), "data.csv")
    if st.button("Prepare Excel file"):
        buf = io.BytesIO(); out.to_excel(buf, index=False)
        st.download_button("Download Excel", buf.getvalue(), "data.xlsx")
    if st.button("Prepare PDF report"):
        st.download_button("Download PDF", pdf_report(df, up.name, S.log), "report.pdf")

try:
    if page == "Analysis Questions":
        Q.page(S.original)
    else:
        dict(zip(PAGES, [dashboard, explorer, cleaning, eda, visuals, preprocessing, export]))[page]()
except Exception as e:
    st.error(f"That operation failed: {e}. Check the selected columns and try again.")
