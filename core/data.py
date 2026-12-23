import io, warnings
import numpy as np, pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler

def load(name, raw, sheet=None):
    if name.lower().endswith(".csv"):
        try:
            df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python", encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python", encoding="latin-1")
    else:
        df = pd.read_excel(io.BytesIO(raw), sheet_name=sheet)
    df.columns = df.columns.astype(str)
    return detect_types(df)

def text_cols(df):
    return [c for c in df if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c])]

def detect_types(df):
    """Turn text columns that are almost entirely numbers or dates into those types."""
    df = df.copy()
    for c in text_cols(df):
        s = df[c].dropna().astype(str).str.strip()
        if s.empty or s.str.match(r"0\d").any():  # keep codes such as 00123
            continue
        num = pd.to_numeric(s.str.replace(",", ""), errors="coerce")
        if s.nunique() > .9 * len(s) and num.isna().any():  # keep mixed ID columns as text
            continue
        if num.notna().mean() >= .95:
            df[c] = pd.to_numeric(df[c].astype(str).str.strip().str.replace(",", ""), errors="coerce")
        elif s.str.match(r"\d{1,4}[-/]\d{1,2}[-/]\d{1,4}").mean() >= .95:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df[c] = pd.to_datetime(df[c], errors="coerce")
    return df

def normalize_text(df):
    df = df.copy()
    for c in text_cols(df):
        s = df[c].map(lambda v: " ".join(v.split()) if isinstance(v, str) else v)
        common = s.dropna().astype(str).value_counts()
        canon = {}
        for v in common.index:
            canon.setdefault(v.casefold(), v)
        df[c] = s.map(lambda v: canon.get(v.casefold(), v) if isinstance(v, str) else v)
    return df

def fill_missing(df, cols, how, value=""):
    if how == "Drop rows":
        return df.dropna(subset=cols)
    df = df.copy()
    for c in cols:
        if how in ("Mean", "Median"):
            if not pd.api.types.is_numeric_dtype(df[c]):
                raise ValueError(f"{c} is not numeric. Use Mode or Constant.")
            x = df[c].mean() if how == "Mean" else df[c].median()
            df[c] = df[c].astype(float).fillna(x)
        elif how == "Mode":
            if df[c].notna().any():
                df[c] = df[c].fillna(df[c].mode().iloc[0])
        else:
            x = float(value) if pd.api.types.is_numeric_dtype(df[c]) else value
            df[c] = df[c].fillna(x)
    return df

def convert(df, col, kind):
    df = df.copy()
    if kind == "Number":
        df[col] = pd.to_numeric(df[col], errors="coerce")
    elif kind == "Date":
        df[col] = pd.to_datetime(df[col], errors="coerce")
    else:
        df[col] = df[col].astype("string" if kind == "Text" else "category")
    return df

def outliers(s):
    q1, q3 = s.quantile([.25, .75])
    gap = 1.5 * (q3 - q1)
    return (s < q1 - gap) | (s > q3 + gap)

def quality(df):
    return pd.DataFrame({"type": df.dtypes.astype(str), "missing": df.isna().sum(),
        "missing %": (df.isna().mean() * 100).round(2), "unique": df.nunique()})

def preprocess(df, label, onehot, scale, scaler):
    df = df.copy()
    for c in label:
        ok = df[c].notna()
        out = pd.Series(np.nan, index=df.index)
        out[ok] = LabelEncoder().fit_transform(df.loc[ok, c].astype(str))
        df[c] = out
    if onehot:
        df = pd.get_dummies(df, columns=onehot, dtype=int)
    if scale:
        model = StandardScaler() if scaler == "StandardScaler" else MinMaxScaler()
        df[scale] = model.fit_transform(df[scale])
    return df

DUP_ID = r"(?i)[_\- ](dup|duplicate|copy)\d*$"

def auto_clean(df):
    """Safe automatic cleaning applied on upload. Returns (clean data, list of steps)."""
    log = []
    out = normalize_text(df)
    changed = int((out.ne(df) & ~(out.isna() & df.isna())).sum().sum())
    if changed:
        log.append(f"Tidied text: {changed:,} cells (extra spaces, inconsistent capitals)")
    n = len(out)
    out = out.drop_duplicates()
    if n - len(out):
        log.append(f"Removed {n - len(out):,} exact duplicate rows")
    marked = pd.Series(False, index=out.index)
    for c in [c for c in text_cols(out) if out[c].nunique() > .9 * len(out)]:  # ID-like columns only
        marked |= out[c].astype("string").str.contains(DUP_ID, na=False)
    if marked.any():
        out = out[~marked]
        log.append(f"Removed {int(marked.sum()):,} copied rows (ID ends with _DUP, _copy or similar)")
    left = int(out.isna().sum().sum())
    log.append(f"Missing values left as they are ({left:,} cells); fill or drop them in Data Cleaning if needed")
    return out, log

DUP_MARK = r"(?i)[_\- ](?:dup|duplicate|copy)\d*$"

def auto_clean(df):
    """Automatic first-pass cleaning. Returns the cleaned data and a list of steps taken."""
    log = []
    out = normalize_text(df)
    changed = int((out.ne(df) & ~(out.isna() & df.isna())).sum().sum())
    if changed:
        log.append(f"Tidied text: {changed:,} cells (extra spaces, inconsistent capitals)")
    n = len(out)
    out = out.drop_duplicates()
    if n != len(out):
        log.append(f"Removed {n - len(out):,} exact duplicate rows")
    marked = pd.Series(False, index=out.index)
    for c in [c for c in text_cols(out) if out[c].nunique() > .9 * len(out)]:  # ID-like columns only
        marked |= out[c].astype("string").str.contains(DUP_MARK, na=False)
    if marked.any():
        log.append(f"Removed {int(marked.sum()):,} rows whose ID is marked as a copy (_DUP)")
        out = out[~marked]
    return out, log or ["Nothing needed fixing"]

PLACEHOLDER = r"(?i)(?:unknown|not specified|n/a|na|null|nan)"

def placeholders_to_nan(df):
    """Turn placeholder answers such as Unknown, Not Specified and N/A into real missing values."""
    out, n = df.copy(), 0
    for c in text_cols(out):
        m = out[c].astype("string").str.strip().str.fullmatch(PLACEHOLDER, na=False)
        n += int(m.sum())
        out.loc[m, c] = None
    return out, n
