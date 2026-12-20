from io import BytesIO
from threading import RLock
from zipfile import ZipFile
import streamlit as st
import numpy as np
import pandas as pd
from scipy.stats import linregress
from matplotlib.figure import Figure

st.set_page_config(page_title="Anant Analytics", layout="wide")
st.sidebar.title("Anant Analytics")
mode = st.sidebar.radio("Choose a task", [
    "Explore data", "Chart & analyse", "Maths lab", "Graph theory"])
st.sidebar.caption("School of Mathematical Sciences • IQAC")
st.caption("SRTM UNIVERSITY, NANDED   /   WORKSHOP DEMO")
st.title(mode)

@st.cache_resource
def chart_lock():
    return RLock()

def draw(fig):
    with chart_lock():
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    st.image(buf.getvalue(), width=800)
    st.download_button("Download PNG", buf.getvalue(),
                       "figure.png", "image/png")

def sample():
    rng = np.random.default_rng(22)
    x = rng.integers(45, 101, 500)
    y = np.clip(15 + .68*x + rng.normal(0, 9, 500), 0, 100)
    return pd.DataFrame({"Attendance (%)": x,
        "Final marks": y.round(1),
        "Study hours": rng.uniform(1, 6, 500).round(1),
        "Programme": rng.choice(["BA", "BSc", "BCom"], 500)})

def read_file(f):
    if f.size > 5_000_000:
        raise ValueError
    f.seek(0)
    if f.name.lower().endswith(".csv"):
        df = pd.read_csv(f, nrows=10001)
    else:
        with ZipFile(f) as z:
            if sum(i.file_size for i in z.infolist()) > 25000000:
                raise ValueError
        f.seek(0)
        with pd.ExcelFile(f, engine="openpyxl") as book:
            sheet = st.sidebar.selectbox("Sheet", book.sheet_names)
            df = book.parse(sheet, nrows=10001)
    if df.empty or len(df) > 10000 or len(df.columns) > 60:
        raise ValueError
    df.columns = df.columns.map(str)
    if not df.columns.is_unique:
        raise ValueError
    return df.replace([np.inf, -np.inf], np.nan)

st.sidebar.info("Use synthetic or approved anonymous data only.")
f = st.sidebar.file_uploader("CSV or XLSX • up to 5 MB",
                                 type=["xlsx", "csv"])

def data_lab():
    try:
        df = sample() if f is None else read_file(f)
    except Exception:
        st.error("Check file format, headings and size. Use UTF-8 CSV "
                 "or XLSX with up to 10,000 rows and 60 columns.")
        return
    if f is None:
        st.caption("Synthetic student records • no real students")
        st.sidebar.download_button("Get sample CSV",
            df.to_csv(index=False), "students.csv", "text/csv")
    ndup = int(df.duplicated().sum())
    if ndup and st.checkbox(f"Exclude {ndup} repeated rows"):
        df = df.drop_duplicates()
    nums = list(df.select_dtypes(include="number"))
    a, b, c = st.columns(3)
    a.metric("Rows", len(df))
    b.metric("Columns", len(df.columns))
    c.metric("Missing cells", int(df.isna().sum().sum()))
    if mode == "Explore data":
        st.subheader("First 20 rows")
        st.dataframe(df.head(20))
        if f is not None:
            clean = df.copy()
            def safe(value):
                if isinstance(value, str) and value.lstrip().startswith(
                        ("=", "+", "-", "@")):
                    return "'" + value
                return value
            clean.columns = clean.columns.map(safe)
            st.download_button("Download current rows",
                clean.map(safe).to_csv(index=False), "rows.csv", "text/csv")
        st.subheader("Column checks")
        st.dataframe(pd.DataFrame({"Type": df.dtypes.astype(str),
            "Missing": df.isna().sum(), "Distinct": df.nunique()}))
        if nums:
            s = df[nums].describe().T
            st.subheader("Numeric summary")
            st.dataframe(s.round(3))
            st.caption("Count excludes blanks. SD uses n − 1.")
            s.index = ["Field " + str(x) for x in s.index]
            st.download_button("Download summary", s.to_csv(),
                               "summary.csv", "text/csv")
        return
    if not nums:
        st.warning("Select a sheet containing numeric columns.")
        return
    kind = st.selectbox("Chart", ["Scatter & linear fit",
        "Histogram", "Box plot", "Group means", "Correlation map"])
    x = st.selectbox("Numeric variable", nums)
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    ax = fig.subplots()
    v = df[x].dropna()
    if v.empty:
        st.warning("No numeric observations for this variable.")
        return
    ax.set_xlabel(x)
    if kind == "Scatter & linear fit":
        opts = [k for k in nums if k != x]
        if not opts:
            st.info("Select Histogram for a single numeric column.")
            return
        y = st.selectbox("Outcome", opts)
        p = df[[x, y]].dropna()
        if len(p) < 3 or min(p.nunique()) < 2:
            st.warning("Need 3 complete pairs and variation on both axes.")
            return
        m = linregress(p[x], p[y])
        t = np.array([p[x].min(), p[x].max()])
        ax.scatter(p[x], p[y], alpha=.45, color="#007E88")
        ax.plot(t, m.slope*t + m.intercept, color="#BB4820", lw=2)
        ax.set_ylabel(y)
        st.write(f"Pairs = {len(p)} · Pearson r = {m.rvalue:.3f} · "
                 f"R² = {m.rvalue**2:.3f}")
        st.write(f"Fitted outcome = {m.intercept:.3f} "
                 f"{m.slope:+.3f} × predictor")
        st.caption("Complete pairs only. Association does not prove cause.")
    elif kind == "Histogram":
        ax.hist(v, bins=st.slider("Bins", 5, 50, 15), color="#087E83")
        ax.set_ylabel("Frequency")
    elif kind == "Box plot":
        ax.boxplot(v, orientation="horizontal")
    elif kind == "Group means":
        groups = [k for k in df if k != x and 1 <= df[k].nunique() <= 20]
        if not groups:
            st.info("Provide a grouping field with 1–20 categories.")
            return
        g = st.selectbox("Group", groups)
        out = df.groupby(g)[x].agg(["mean", "count"]).dropna()
        st.dataframe(out)
        ax.bar(out.index.map(str), out["mean"], color="#087E83")
        ax.tick_params(axis="x", labelrotation=45)
        ax.set(xlabel=g, ylabel="Mean of " + x)
    else:
        cols = st.multiselect("Select 2–8 measures", nums, nums[:5],
                              max_selections=8)
        if len(cols) < 2:
            return
        mat = df[cols].corr(min_periods=3)
        st.dataframe(mat.round(3))
        st.caption("Pearson r, pairwise complete. Blank = undefined.")
        im = ax.imshow(mat, vmin=-1, vmax=1, cmap="RdBu_r")
        fig.colorbar(im, ax=ax)
        ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right")
        ax.set_yticks(range(len(cols)), cols)
        ax.set_xlabel("")
    draw(fig)

def maths():
    shape = st.selectbox("View", ["3D surface", "Contour", "2D curve"])
    a = st.slider("Parameter a", .5, 4., 1., .5)
    t = np.linspace(-5, 5, 151)
    fig = Figure(figsize=(8, 5), layout="constrained")
    if shape == "2D curve":
        fn = st.selectbox("Curve", ["sin(a x)", "a x²", "exp(−a x²)"])
        v = [np.sin(a*t), a*t*t, np.exp(-a*t*t)]
        ax = fig.subplots()
        ax.plot(t, v[["sin(a x)", "a x²", "exp(−a x²)"].index(fn)])
        ax.grid(alpha=.3)
        ax.set(xlabel="x", ylabel="y", title=fn)
    else:
        fn = st.selectbox("Function", ["sin(a x) cos(y)", "a x² − y²"])
        x, y = np.meshgrid(t, t)
        z = np.sin(a*x)*np.cos(y) if fn.startswith("sin") else a*x*x-y*y
        if shape == "3D surface":
            ax = fig.add_subplot(111, projection="3d")
            ax.view_init(30, st.slider("Rotate (degrees)", -180, 180, -55))
            im = ax.plot_surface(x, y, z, cmap="viridis", rstride=2,
                                 cstride=2)
            ax.set_zlabel("z")
        else:
            ax = fig.subplots()
            im = ax.contourf(x, y, z, 24, cmap="viridis")
        fig.colorbar(im, ax=ax, shrink=.65)
        ax.set(xlabel="x", ylabel="y", title=fn)
    draw(fig)

def network():
    k = st.selectbox("Family", ["Cycle", "Path", "Complete",
                                "Complete bipartite"])
    n = st.slider("Vertices", 3, 16, 7)
    theta = 2*np.pi*np.arange(n)/n
    x, y = np.cos(theta), np.sin(theta)
    if k == "Complete bipartite":
        h = st.slider("Vertices in first part", 1, n-1, n//2)
        x = np.repeat([-1, 1], [h, n-h])
        y = np.r_[np.linspace(-1, 1, h), np.linspace(-1, 1, n-h)]
    fig = Figure(figsize=(7, 5))
    ax = fig.subplots()
    edges = 0
    for i in range(n):
        for j in range(i+1, n):
            link = k == "Complete" or (
                k in ["Cycle", "Path"] and j == i+1) or (
                k == "Cycle" and j-i == n-1) or (
                k == "Complete bipartite" and i < h <= j)
            if link:
                ax.plot(x[[i,j]], y[[i,j]], color="#93A5BC", lw=1)
                edges += 1
        ax.text(x[i], y[i], str(i+1), ha="center", va="center",
                color="white", bbox=dict(boxstyle="circle", fc="#075E70"))
    ax.set_aspect("equal")
    ax.margins(.15)
    ax.axis("off")
    st.write(f"{n} vertices · {edges} edges")
    draw(fig)

if mode == "Maths lab":
    maths()
elif mode == "Graph theory":
    network()
else:
    data_lab()
