import io
import numpy as np, pandas as pd, plotly.express as px, streamlit as st
from core import data as D
from core.report import pdf_report
from core import groupby as G

st.set_page_config(page_title="Data Analysis Platform", layout="wide")
PAGES = ["Dashboard", "Data Explorer", "Data Cleaning", "Exploratory Data Analysis",
         "Group By", "Visualization", "Data Preprocessing", "Export & Download"]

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
        st.session_state.update(key=key, df=base, base=base, original=df0, steps=steps, log=list(steps), processed=None, extra_charts=0)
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
page = st.sidebar.radio("Section", PAGES)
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
        "Remove duplicate rows", "Remove copied rows (ID ends with _DUP or _copy)",
        "Set values outside a range to missing", "Set chosen values to missing", "Convert column type", "Outliers (IQR)",
        "Replace Unknown / N/A with missing", "Drop columns"])
    if op.startswith("Tidy"):
        issues = D.text_issues(df)
        if len(issues):
            st.write("Columns with inconsistent text (cells affected)")
            st.dataframe(issues)
        else:
            st.success("No inconsistent spaces or capitals found.")
        if st.button("Apply"): apply(D.normalize_text(df), op)
    elif op.startswith("Handle"):
        cols = st.multiselect("Columns", df.columns[df.isna().any()])
        how = st.selectbox("Strategy", ["Mean", "Median", "Mode", "Constant", "Drop rows"])
        value = st.text_input("Constant", "Unknown") if how == "Constant" else ""
        if st.button("Apply", disabled=not cols):
            apply(D.fill_missing(df, cols, how, value), f"{how} on {', '.join(cols)}")
    elif op.startswith("Remove duplicate"):
        skip = st.multiselect("Ignore these columns when comparing (for example an ID)", df.columns)
        cols = [c for c in df if c not in skip] or list(df.columns)
        st.write(f"**{df.duplicated(subset=cols).sum():,}** duplicate rows" + (" ignoring " + ", ".join(skip) if skip else " (exact)"))
        if st.button("Apply"):
            apply(df.drop_duplicates(subset=cols), "Removed duplicates" + (f" (ignoring {', '.join(skip)})" if skip else ""))
    elif op.startswith("Remove copied"):
        marked = D.copied_rows(df)
        st.write(f"**{marked.sum():,}** rows have an ID marked as a copy")
        if marked.any(): st.dataframe(df[marked].head(20))
        if st.button("Apply", disabled=not marked.any()): apply(df[~marked], op)
    elif op.startswith("Set values outside") and num:
        col = st.selectbox("Column", num)
        a, b = st.columns(2)
        lo = a.number_input("Lowest valid value", value=0.0, key=f"lo{col}")
        hi = b.number_input("Highest valid value", value=float(df[col].max()) if df[col].notna().any() else 0.0, key=f"hi{col}")
        bad = df[col].notna() & ~df[col].between(lo, hi)
        st.write(f"**{bad.sum():,}** values of {col} are outside {lo:,.0f} to {hi:,.0f}")
        if bad.any(): st.dataframe(df.loc[bad, col].value_counts().rename("rows"))
        if st.button("Apply", disabled=not bad.any()):
            new = df.copy(); new[col] = new[col].mask(bad)
            apply(new, f"{col}: values outside {lo:g} to {hi:g} set to missing")
    elif op.startswith("Set chosen"):
        col = st.selectbox("Column", df.columns)
        counts = df[col].dropna().astype(str).value_counts()
        st.dataframe(counts.sort_values().head(30).rename("rows (rarest first)"))
        pick = st.multiselect("Values to set as missing", counts.index)
        if st.button("Apply", disabled=not pick):
            new = df.copy(); new[col] = new[col].mask(new[col].astype(str).isin(pick))
            apply(new, f"{col}: set {', '.join(pick)} to missing")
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

def group_by():
    cols = list(df.columns)
    ids = [c for c in df if df[c].nunique() > .9 * len(df)]
    start = next((i for i, c in enumerate(cols) if c in cat and 2 <= df[c].nunique() <= 30), 0)
    a, b = st.columns(2)
    g1 = a.selectbox("Group by", cols, index=start)
    g2 = b.selectbox("Then by (optional)", [None] + [c for c in cols if c != g1])
    groups = [g1] + ([g2] if g2 else [])
    a, b = st.columns(2)
    value = a.selectbox("Value", [G.ROWS] + [c for c in cols if c not in groups])
    aggs = ["count"] if value == G.ROWS else (["median", "mean", "sum", "min", "max"] if value in num else []) + ["count", "nunique"]
    agg = b.selectbox("Aggregation", aggs)
    split = G.multi_cols(df, [c for c in groups if c not in num])
    if split and not st.checkbox(f"Count each answer separately (split by ';'): {', '.join(split)}", True):
        split = []
    edges = None
    if g1 in num and df[g1].nunique() > 15:
        text = st.text_input(f"Ranges for {g1} (optional, edges separated by commas, e.g. 0,10,20,30)")
        if text.strip():
            edges = [float(x) for x in text.split(",")]
    two = bool(g2) and value == G.ROWS
    a, b, c = st.columns(3)
    top = a.number_input("Groups to show", 1, 200, 10)
    min_rows = b.number_input("Smallest group to include (rows)", 1, 100000, 1)
    sort = c.selectbox("Sort by", ["Result", "Number of rows", "Group name"], disabled=two)
    within = two and st.checkbox(f"Show as % within each {g1}")
    for col in groups:
        if col in ids:
            st.caption(f"{col} is almost all unique values (like an ID), so grouping by it is not meaningful.")
    table, used = G.group_table(df, groups, value, agg, split, edges, min_rows, sort, top, within)
    if table.empty:
        return st.info("No groups match these settings.")
    st.subheader("Result")
    st.caption(f"Based on {used:,} rows that have a value in the chosen columns.")
    st.dataframe(table)
    name = " and ".join(groups)
    if two:
        fig = px.imshow(table, text_auto=".1f" if within else True, aspect="auto",
                        title=f"{'% within ' + g1 if within else 'Rows'}: {name}")
        fig.update_xaxes(type="category"); fig.update_yaxes(type="category")
    else:
        y = table.columns[0 if value == G.ROWS else 1]
        flat = pd.DataFrame({"group": [" | ".join(map(str, i)) if isinstance(i, tuple) else str(i) for i in table.index],
                             y: table[y].to_numpy()})
        kind = st.radio("Chart", ["Bar", "Pie", "Line"], horizontal=True)
        title = f"{y} by {name}"
        if kind == "Bar":
            fig = px.bar(flat, x="group", y=y, text_auto=".3s", title=title, labels={"group": name})
        elif kind == "Pie":
            fig = px.pie(flat, names="group", values=y, title=title)
        else:
            fig = px.line(flat, x="group", y=y, markers=True, title=title, labels={"group": name})
        fig.update_xaxes(type="category")
    st.plotly_chart(fig)
    st.download_button("Download result (CSV)", table.to_csv(), "group_by.csv")

def custom_chart():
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

def suggested():
    """Charts picked automatically from the column types, each with the reason it is useful."""
    ids = [c for c in df if df[c].nunique() > .9 * len(df)]
    nums = sorted([c for c in num if c not in ids and df[c].nunique() > 1], key=lambda c: -df[c].notna().sum())
    dates = df.select_dtypes("datetime").columns.tolist()
    cats = sorted([c for c in cat if c not in ids and c not in dates and 2 <= df[c].nunique() <= 30],
                  key=lambda c: -df[c].notna().sum())
    figs = []
    def add(fig, why, holder=st):
        holder.plotly_chart(fig); holder.caption(why); figs.append(fig)
    miss = (df.isna().mean() * 100).round(1)
    miss = miss[miss > 0].sort_values(ascending=False).head(15)
    if len(miss):
        add(px.bar(x=miss.index, y=miss.values, labels={"x": "", "y": "% missing"}, title="Missing values by column"),
            "Shows which columns need cleaning before analysis.")
    if nums:
        st.subheader("Distributions")
        cols = st.columns(2)
        for i, c in enumerate(nums[:4]):
            add(px.histogram(df, x=c, title=f"Distribution of {c}"), "Shows the shape, spread and outliers.", cols[i % 2])
    if cats:
        st.subheader("Categories")
        cols = st.columns(2)
        for i, c in enumerate(cats[:4]):
            t = df[c].value_counts().head(10)
            add(px.bar(x=t.index.astype(str), y=t.values, labels={"x": "", "y": "count"}, title=f"Most common values of {c}"),
                "Shows which groups dominate.", cols[i % 2])
        small = [c for c in cats if df[c].nunique() <= 6]
        if small:
            t = df[small[0]].value_counts()
            add(px.pie(names=t.index.astype(str), values=t.values, title=f"Share of each {small[0]}"),
                "Few groups, so shares are easy to read.")
    if len(nums) > 1:
        st.subheader("Relationships")
        use = nums[:12]
        corr = df[use].corr()
        add(px.imshow(corr, text_auto=".2f", aspect="auto", zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                      title="Correlation heatmap"), "Strong colors mark pairs of columns that move together.")
        pairs = corr.where(~np.eye(len(use), dtype=bool)).abs().stack().sort_values(ascending=False)
        if len(pairs):
            a, b = pairs.index[0]
            add(px.scatter(df.sample(min(len(df), 5000), random_state=0), x=a, y=b,
                           title=f"Strongest relationship: {a} vs {b} (r = {corr.loc[a, b]:.2f})"),
                "The numeric pair with the highest correlation.")
    if nums and cats:
        by = next((c for c in cats if df[c].nunique() <= 15), None)
        if by:
            keep = df[by].value_counts().head(10).index
            add(px.box(df[df[by].isin(keep)], x=by, y=nums[0], title=f"{nums[0]} by {by}"),
                "Compares the middle and spread of a number across groups.")
    if dates and nums:
        t = df.dropna(subset=[dates[0], nums[0]]).groupby(df[dates[0]].dt.to_period("M").dt.to_timestamp())[nums[0]].mean()
        if len(t) > 1:
            add(px.line(x=t.index, y=t.values, labels={"x": dates[0], "y": f"mean {nums[0]}"}, title=f"{nums[0]} over time"),
                "Shows the trend by month.")
    if not figs:
        return st.info("No suitable columns for automatic charts. Use the Custom chart tab.")
    html = "".join(f.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False) for i, f in enumerate(figs))
    st.download_button("Download all suggested charts (HTML)", f"<html><body>{html}</body></html>", "suggested_charts.html")

KINDS = ["Histogram", "Bar", "Pie", "Box", "Scatter", "Line", "Correlation heatmap"]

def chart_block(i, kind, pre):
    """One chart with its own controls. `kind` and `pre` are only the starting choices."""
    ns = abs(hash(str(S.key))) % 10**6
    ids = [c for c in df if df[c].nunique() > .9 * len(df)]
    nums = [c for c in num if c not in ids] or num
    small = [c for c in cat if 2 <= df[c].nunique() <= 30]
    left, right = st.columns([1, 2])
    fig = msg = None
    with left:
        st.markdown(f"**Chart {i + 1}**")
        k = st.selectbox("Chart type", KINDS, index=KINDS.index(kind), key=f"{ns}k{i}")
        key = lambda n: f"{ns}c{i}{k}{n}"
        def first(options, n, alt=None):
            if k == kind and pre.get(n) in options: return options.index(pre[n])
            return options.index(alt) if alt in options else 0
        if k != "Bar" and k != "Pie" and not num:
            msg = "This chart needs a numeric column, and this file has none."
        elif k == "Correlation heatmap":
            start = [c for c in pre.get("cols", []) if c in num] if k == kind else []
            cols = st.multiselect("Columns", num, start or nums[:10], key=key("cols"))
            if len(cols) < 2: msg = "Choose at least two numeric columns."
            else: fig = px.imshow(df[cols].corr(), text_auto=".2f", aspect="auto", zmin=-1, zmax=1,
                                  color_continuous_scale="RdBu_r", title="Correlation heatmap")
        elif k in ("Bar", "Pie"):
            col = st.selectbox("Column", list(df.columns), index=first(list(df.columns), "col", small[0] if small else None), key=key("col"))
            top = st.slider("Top categories", 3, 30, 10, key=key("n"))
            t = df[col].astype(str).where(df[col].notna(), "Missing").value_counts().head(top)
            title = f"{col}: top {len(t)} values"
            fig = (px.bar(x=t.index, y=t.values, labels={"x": col, "y": "count"}, title=title) if k == "Bar"
                   else px.pie(names=t.index, values=t.values, title=title))
        elif k == "Histogram":
            col = st.selectbox("Column", num, index=first(num, "col", nums[0] if nums else None), key=key("col"))
            fig = px.histogram(df, x=col, title=f"Distribution of {col}")
        elif k == "Box":
            y = st.selectbox("Value", num, index=first(num, "y", nums[0] if nums else None), key=key("y"))
            groups = [None] + [c for c in cat if df[c].nunique() <= 30]
            x = st.selectbox("Split by", groups, index=first(groups, "x"), key=key("x"))
            fig = px.box(df, x=x, y=y, title=f"{y}" + (f" by {x}" if x else ""))
        else:
            xs = num if k == "Scatter" else list(df.columns)
            x = st.selectbox("X", xs, index=first(xs, "x", nums[0] if nums else None), key=key("x"))
            y = st.selectbox("Y", num, index=first(num, "y", nums[1] if len(nums) > 1 else (nums[0] if nums else None)), key=key("y"))
            if k == "Scatter":
                fig = px.scatter(df.sample(min(len(df), 5000), random_state=0), x=x, y=y, title=f"{y} vs {x}")
            else:
                try:
                    shown = df.sort_values(x)
                except TypeError:
                    shown = df.assign(**{x: df[x].astype(str)}).sort_values(x)
                fig = px.line(shown, x=x, y=y, title=f"{y} by {x}")
    with right:
        if msg:
            st.info(msg)
        elif fig is not None:
            st.plotly_chart(fig, key=f"{ns}p{i}{k}")
            st.download_button("Download chart (HTML)", fig.to_html(), f"chart_{i + 1}.html", key=f"{ns}d{i}{k}")

def visuals():
    ids = [c for c in df if df[c].nunique() > .9 * len(df)]
    nums = [c for c in num if c not in ids]
    small = [c for c in cat if 2 <= df[c].nunique() <= 30]
    plan = []
    if nums: plan.append(("Histogram", {"col": nums[0]}))
    if small: plan.append(("Bar", {"col": small[0]}))
    if nums and small: plan.append(("Box", {"y": nums[0], "x": small[0]}))
    if len(nums) > 1: plan.append(("Scatter", {"x": nums[0], "y": nums[1]}))
    if len(small) > 1: plan.append(("Pie", {"col": small[1]}))
    if len(nums) > 1: plan.append(("Correlation heatmap", {"cols": nums[:10]}))
    extra = S.get("extra_charts", 0)
    blank = ("Histogram" if num else "Bar", {})
    st.caption("These charts were chosen automatically for your file. In every chart you can change the type and the columns, "
               "and you can add more charts at the bottom.")
    for i, (kind, pre) in enumerate(plan + [blank] * extra):
        with st.container(border=True):
            chart_block(i, kind, pre)
    a, b = st.columns(2)
    if a.button("Add another chart"):
        S.extra_charts = extra + 1
        st.rerun()
    if extra and b.button("Remove last added chart"):
        S.extra_charts = extra - 1
        st.rerun()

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
    dict(zip(PAGES, [dashboard, explorer, cleaning, eda, group_by, visuals, preprocessing, export]))[page]()
except Exception as e:
    st.error(f"That operation failed: {e}. Check the selected columns and try again.")
