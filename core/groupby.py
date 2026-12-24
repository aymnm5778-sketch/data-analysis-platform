"""Generic group-by that works with any dataset."""
import pandas as pd

ROWS = "(number of rows)"

def multi_cols(df, cols):
    """Columns whose cells hold several answers separated by ';'."""
    return [c for c in cols if df[c].dropna().astype(str).str.contains(";").mean() > .2]

def _split(v):
    return list(dict.fromkeys(x.strip() for x in str(v).split(";") if x.strip()))

def group_table(df, groups, value=ROWS, agg="count", split=(), edges=None,
                min_rows=1, sort="Result", top=10, within=False):
    """Return (table, rows used). `edges` turns the first (numeric) group column into ranges."""
    # a data column may itself be called "count" or "rows"
    free = lambda n: f"{n} (result)" if n in groups else n
    cols = list(groups) + ([value] if value != ROWS and value not in groups else [])
    d = df[cols].dropna(subset=list(groups) + ([value] if value != ROWS else []))
    used = len(d)
    if edges:
        g = groups[0]
        labels = [f"{a:g} to under {b:g}" for a, b in zip(edges, edges[1:])]
        d = d.assign(**{g: pd.cut(d[g], edges, right=False, labels=labels)}).dropna(subset=[g])
        used = len(d)
    for c in split:
        d = d.assign(**{c: d[c].map(_split)}).explode(c).dropna(subset=[c])
    by = d.groupby(list(groups), observed=True)
    size = by.size()
    if value == ROWS:
        out = size.to_frame(free("count"))
    else:
        out = by[value].agg(agg).to_frame(free(f"{agg} of {value}"))
        out.insert(0, free("rows"), size)
    size = size[size >= min_rows]
    out = out.loc[size.index]
    result = out.columns[-1]
    if len(groups) == 2 and value == ROWS:
        wide = size.unstack(fill_value=0)
        totals = wide.sum(axis=1)
        keep = totals.sort_values(ascending=False).head(top).index
        wide = wide.loc[keep]
        wide = wide[wide.sum().sort_values(ascending=False).index]
        if within:
            wide = (wide.div(wide.sum(axis=1), axis=0) * 100).round(1)
        return wide, used
    if sort == "Result":
        out = out.sort_values(result, ascending=False)
    elif sort == "Number of rows":
        out = out.loc[size.sort_values(ascending=False).index]
    else:
        out = out.sort_index()
    if value == ROWS:
        out[free("% of rows")] = (out[result] / max(used, 1) * 100).round(1)
    return out.head(top).round(2), used
