"""
House Price Predictor for Pakistan  -  GUI and Testing (AI Lab project)

How to run:
    1. pip install streamlit pandas scikit-learn
    2. Keep this file and zameen_app_data.csv in the same folder
    3. streamlit run app.py

The app trains a Linear Regression model from zameen_app_data.csv when it starts
(it takes about a second), so no separate model file is needed.
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="Pakistan House Price Predictor", page_icon="🏠", layout="wide")

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
DATA_FILE = Path(__file__).with_name("zameen_app_data.csv")
UNITS = {"Marla": 272.25, "Kanal": 5445.0, "Sq ft": 1.0}   # 1 Marla = 272.25 sq ft
MIN_LISTINGS = 20          # areas with fewer listings are grouped as "Other areas"
MIN_PRICE = 2_500_000      # cheapest house kept in the cleaned data
NOT_IN_DATA = ["Quetta", "Multan"]
ACCENT = "#0f9d8a"
FEATURES = ["city", "area_key", "area_sqft", "bedrooms", "bathrooms"]

PAGE_DASH = "📊 Dashboard"
PAGE_EST = "💰 Price Estimator"
PAGE_SEARCH = "🔍 Search Areas"
PAGE_TEST = "🧪 Testing & Accuracy"
PAGE_ABOUT = "ℹ️ About"
PAGES = [PAGE_DASH, PAGE_EST, PAGE_SEARCH, PAGE_TEST, PAGE_ABOUT]

st.markdown(
    """
    <style>
    .hero {background: linear-gradient(120deg, #0f766e 0%, #1d4ed8 100%); padding: 28px 32px;
           border-radius: 18px; color: white; margin-bottom: 18px;}
    .hero h1 {color: white; margin: 0 0 6px 0; font-size: 2.1rem;}
    .hero p {color: rgba(255,255,255,0.92); margin: 0; font-size: 1.02rem;}
    [data-testid="stMetric"] {background: rgba(128,128,128,0.08); padding: 14px 16px;
           border-radius: 14px; border: 1px solid rgba(128,128,128,0.22);}
    .result-card {background: linear-gradient(120deg, rgba(15,157,138,0.16), rgba(29,78,216,0.14));
           border: 1px solid rgba(15,157,138,0.45); border-radius: 18px; padding: 22px 26px; margin-bottom: 12px;}
    .result-card .label {font-size: 0.95rem; opacity: 0.8; margin: 0;}
    .result-card .price {font-size: 2.5rem; font-weight: 700; margin: 4px 0 6px 0;}
    .result-card .range {font-size: 1rem; opacity: 0.9; margin: 0;}
    .chip {display: inline-block; padding: 4px 12px; margin: 3px 6px 3px 0; border-radius: 999px;
           font-size: 0.88rem; font-weight: 600;}
    .chip-ok {background: rgba(15,157,138,0.18); border: 1px solid rgba(15,157,138,0.55);}
    .chip-no {background: rgba(220,80,80,0.14); border: 1px solid rgba(220,80,80,0.5);}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------
def fmt_pkr(x: float) -> str:
    """Show a price the way people say it in Pakistan (Crore / Lakh)."""
    if x >= 1e7:
        return f"Rs {x / 1e7:.2f} Crore"
    if x >= 1e5:
        return f"Rs {x / 1e5:.1f} Lakh"
    return f"Rs {x:,.0f}"


def to_sqft(value: float, unit: str) -> float:
    return value * UNITS[unit]


def validate_inputs(sqft: float, bedrooms: int, bathrooms: int) -> list:
    """Return a list of problems with the user's input (empty list = input is fine)."""
    problems = []
    if sqft is None or not np.isfinite(sqft) or sqft <= 0:
        problems.append("Area must be greater than 0.")
    elif sqft < 200:
        problems.append("Area is too small for a house (minimum 200 sq ft).")
    elif sqft > 50000:
        problems.append("Area is too large (maximum 50,000 sq ft).")
    if not 1 <= bedrooms <= 10:
        problems.append("Bedrooms must be between 1 and 10.")
    if not 1 <= bathrooms <= 10:
        problems.append("Bathrooms must be between 1 and 10.")
    return problems


@st.cache_data
def load_data() -> pd.DataFrame:
    if not DATA_FILE.exists():
        st.error(f"Dataset file not found: {DATA_FILE.name}. Put it in the same folder as app.py.")
        st.stop()
    d = pd.read_csv(DATA_FILE)
    counts = d.groupby(["city", "location"])["location"].transform("size")
    d["area_name"] = np.where(counts >= MIN_LISTINGS, d["location"], "Other areas")
    d["area_key"] = d["city"] + " | " + d["area_name"]
    d["price_m"] = d["price"] / 1e6
    d["size_marla"] = d["area_sqft"] / UNITS["Marla"]
    return d


@st.cache_resource
def train_model():
    """Train Linear Regression (80% train / 20% test) and measure how good it is."""
    d = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        d[FEATURES], d["price"], test_size=0.2, random_state=42
    )
    model = Pipeline([
        ("prep", ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore"), ["city", "area_key"])],
            remainder="passthrough")),
        ("lr", LinearRegression()),
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "r2": r2_score(y_test, pred),
        "mae": mean_absolute_error(y_test, pred),
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }
    test_df = X_test.copy()
    test_df["actual"] = y_test
    test_df["predicted"] = pred
    test_df["area_name"] = d.loc[X_test.index, "area_name"]
    return model, metrics, test_df


def predict_price(model, city: str, area: str, sqft: float, bedrooms: int, bathrooms: int):
    """Return (price shown to the user, raw model output)."""
    row = pd.DataFrame({
        "city": [city], "area_key": [f"{city} | {area}"], "area_sqft": [sqft],
        "bedrooms": [bedrooms], "bathrooms": [bathrooms],
    })
    raw = float(model.predict(row)[0])
    return max(raw, MIN_PRICE), raw


def area_options(d: pd.DataFrame, city: str) -> list:
    sub = d[(d["city"] == city) & (d["area_name"] != "Other areas")]
    names = sub["area_name"].value_counts().index.tolist()
    return names + ["Other areas"]


@st.cache_data
def area_stats() -> pd.DataFrame:
    d = load_data()
    sub = d[d["area_name"] != "Other areas"]
    g = sub.groupby(["city", "area_name"]).agg(
        listings=("price", "size"), avg_m=("price_m", "mean"),
        median_m=("price_m", "median"), size_marla=("size_marla", "mean"),
    ).reset_index()
    return g


def go_estimate(city: str, area: str):
    """Button callback: jump to the estimator page with this city and area selected."""
    st.session_state["page"] = PAGE_EST
    st.session_state["est_city"] = city
    st.session_state["est_area"] = area


def hero(title: str, subtitle: str):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def coverage_chips(cities: list):
    html = "".join(f'<span class="chip chip-ok">✅ {c}</span>' for c in cities)
    html += "".join(f'<span class="chip chip-no">⏳ {c} (no data yet)</span>' for c in NOT_IN_DATA)
    st.markdown(html, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Load data and model
# ----------------------------------------------------------------------------
data = load_data()
model, metrics, test_df = train_model()
CITIES = data["city"].value_counts().index.tolist()

# ----------------------------------------------------------------------------
# Sidebar navigation
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🏠 House Price Predictor")
    st.caption("AI Lab Project  |  FUUAST Islamabad")
    page = st.radio("Go to", PAGES, key="page")
    st.divider()
    st.caption(f"Trained on **{len(data):,}** real Zameen.com house listings.")
    st.caption(f"Model: Linear Regression  |  R² = {metrics['r2']:.2f}")


# ----------------------------------------------------------------------------
# Page 1: Dashboard
# ----------------------------------------------------------------------------
def page_dashboard():
    hero("📊 Property Market Dashboard",
         f"A quick look at {len(data):,} house listings from {len(CITIES)} major cities of Pakistan.")
    choice = st.selectbox("Filter by city", ["All cities"] + CITIES, key="dash_city")
    view = data if choice == "All cities" else data[data["city"] == choice]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Houses listed", f"{len(view):,}")
    c2.metric("Average price", fmt_pkr(view["price"].mean()))
    c3.metric("Median price", fmt_pkr(view["price"].median()))
    c4.metric("Average size", f"{view['size_marla'].mean():.1f} Marla")

    left, right = st.columns(2)
    with left:
        st.subheader("Average price by city")
        by_city = data.groupby("city").agg(avg_m=("price_m", "mean"), listings=("price", "size")).reset_index()
        chart = alt.Chart(by_city).mark_bar(cornerRadiusEnd=6, color=ACCENT).encode(
            x=alt.X("avg_m:Q", title="Average price (Rs million)"),
            y=alt.Y("city:N", sort="-x", title=None),
            tooltip=[alt.Tooltip("city:N", title="City"),
                     alt.Tooltip("avg_m:Q", title="Avg price (M)", format=".1f"),
                     alt.Tooltip("listings:Q", title="Listings", format=",")],
        ).properties(height=280)
        st.altair_chart(chart)
    with right:
        st.subheader("How prices are spread")
        counts, edges = np.histogram(view["price_m"], bins=30)
        hist = pd.DataFrame({"start": edges[:-1], "end": edges[1:], "houses": counts})
        chart = alt.Chart(hist).mark_bar(color="#2563eb").encode(
            x=alt.X("start:Q", title="Price (Rs million)"),
            x2="end:Q",
            y=alt.Y("houses:Q", title="Number of houses"),
            tooltip=[alt.Tooltip("start:Q", title="From (M)", format=".1f"),
                     alt.Tooltip("end:Q", title="To (M)", format=".1f"),
                     alt.Tooltip("houses:Q", title="Houses", format=",")],
        ).properties(height=280)
        st.altair_chart(chart)

    left, right = st.columns(2)
    with left:
        st.subheader("Size vs price")
        sample = view.sample(min(2500, len(view)), random_state=1)
        chart = alt.Chart(sample).mark_circle(size=28, opacity=0.5).encode(
            x=alt.X("area_sqft:Q", title="Area (sq ft)"),
            y=alt.Y("price_m:Q", title="Price (Rs million)"),
            color=alt.Color("city:N", title="City"),
            tooltip=["city:N", "area_name:N",
                     alt.Tooltip("area_sqft:Q", title="Sq ft", format=",.0f"),
                     alt.Tooltip("price_m:Q", title="Price (M)", format=".1f")],
        ).properties(height=300)
        st.altair_chart(chart)
    with right:
        st.subheader("Most expensive areas" + ("" if choice == "All cities" else f" in {choice}"))
        stats = area_stats()
        stats = stats if choice == "All cities" else stats[stats["city"] == choice]
        top = stats[stats["listings"] >= 30].nlargest(10, "avg_m").copy()
        top["label"] = top["area_name"] + " (" + top["city"] + ")"
        chart = alt.Chart(top).mark_bar(cornerRadiusEnd=6, color="#f59e0b").encode(
            x=alt.X("avg_m:Q", title="Average price (Rs million)"),
            y=alt.Y("label:N", sort="-x", title=None),
            tooltip=[alt.Tooltip("label:N", title="Area"),
                     alt.Tooltip("avg_m:Q", title="Avg price (M)", format=".1f"),
                     alt.Tooltip("listings:Q", title="Listings", format=",")],
        ).properties(height=300)
        st.altair_chart(chart)

    st.subheader("City coverage")
    coverage_chips(CITIES)
    st.caption("Quetta and Multan are not in the Zameen.com dataset we use, so the model cannot estimate them yet.")


# ----------------------------------------------------------------------------
# Page 2: Price estimator
# ----------------------------------------------------------------------------
def page_estimator():
    hero("💰 House Price Estimator",
         "Choose a city and area, enter the house details, and get an instant price estimate.")
    st.session_state.setdefault("est_city", CITIES[0])
    left, right = st.columns([1, 1.15], gap="large")

    with left:
        st.subheader("House details")
        city = st.selectbox("City", CITIES, key="est_city")
        opts = area_options(data, city)
        if st.session_state.get("est_area") not in opts:
            st.session_state["est_area"] = opts[0]
        area = st.selectbox("Area / neighbourhood (type to search)", opts, key="est_area")
        u1, u2 = st.columns([1.3, 1])
        unit = u2.radio("Unit", list(UNITS), key="est_unit")
        default_size = {"Marla": 10.0, "Kanal": 1.0, "Sq ft": 2500.0}[unit]
        size = u1.number_input(f"House size ({unit})", min_value=0.0, value=default_size,
                               step=1.0 if unit != "Kanal" else 0.5, key=f"est_size_{unit}")
        bedrooms = st.slider("Bedrooms", 1, 10, 4, key="est_beds")
        bathrooms = st.slider("Bathrooms", 1, 10, 4, key="est_baths")
        st.caption("Quetta and Multan are not available yet because the dataset has no listings from them.")

    sqft = to_sqft(size, unit)
    problems = validate_inputs(sqft, bedrooms, bathrooms)

    with right:
        st.subheader("Estimated price")
        if problems:
            for p in problems:
                st.error(p)
            return
        price, raw = predict_price(model, city, area, sqft, bedrooms, bathrooms)
        low, high = max(price - metrics["mae"], MIN_PRICE), price + metrics["mae"]
        st.markdown(
            f'<div class="result-card"><p class="label">Estimated price for a {size:g} {unit} house in {area}, {city}</p>'
            f'<p class="price">{fmt_pkr(price)}</p>'
            f'<p class="range">Typical range: {fmt_pkr(low)} to {fmt_pkr(high)}</p></div>',
            unsafe_allow_html=True)
        m1, m2 = st.columns(2)
        m1.metric("Exact estimate", f"Rs {price:,.0f}")
        m2.metric("Price per sq ft", f"Rs {price / sqft:,.0f}")
        if raw < MIN_PRICE:
            st.warning("This house is smaller or simpler than almost all listings in the data, "
                       "so the estimate is shown as the lowest price in the dataset.")
        if not 540 <= sqft <= 10900:
            st.warning("This size is outside the range most houses in the data have (about 2 to 40 Marla), "
                       "so the estimate may be less reliable.")

        sim = data[(data["city"] == city) & (data["area_name"] == area) & (data["bedrooms"] == bedrooms)
                   & (data["area_sqft"].between(sqft * 0.75, sqft * 1.25))]
        st.markdown("**Reality check with real listings**")
        if len(sim) >= 5:
            st.info(f"{len(sim)} similar houses in {area} have a median asking price of "
                    f"**{fmt_pkr(sim['price'].median())}**.")
        else:
            st.info("Not enough similar houses in this area to compare with.")
        st.caption("The range is the estimate plus or minus the model's average error on test houses. "
                   "Prices are asking prices from Zameen.com, so it is a guide, not an official valuation.")


# ----------------------------------------------------------------------------
# Page 3: Search
# ----------------------------------------------------------------------------
def page_search():
    hero("🔍 Search Areas",
         "Type the name of an area or a city to see how many houses are listed and what they cost.")
    q = st.text_input("Search", placeholder="Try: DHA, Bahria Town, Gulberg, Johar Town, Clifton ...",
                      label_visibility="collapsed", key="search_q").strip()
    c1, c2 = st.columns(2)
    city_f = c1.selectbox("City", ["All cities"] + CITIES, key="search_city")
    sort_by = c2.selectbox("Sort by", ["Most listings", "Highest average price", "Lowest average price"],
                           key="search_sort")

    if q and any(q.lower() in c.lower() or c.lower() in q.lower() for c in NOT_IN_DATA):
        st.info("Quetta and Multan are not in the Zameen.com dataset used by this project, so there are no "
                "areas to show for them. Try Lahore, Karachi, Islamabad, Rawalpindi or Faisalabad.")
        return

    stats = area_stats()
    if city_f != "All cities":
        stats = stats[stats["city"] == city_f]
    if q:
        stats = stats[stats["area_name"].str.contains(q, case=False, regex=False)
                      | stats["city"].str.contains(q, case=False, regex=False)]
    order = {"Most listings": ("listings", False), "Highest average price": ("avg_m", False),
             "Lowest average price": ("avg_m", True)}[sort_by]
    stats = stats.sort_values(order[0], ascending=order[1]).reset_index(drop=True)

    if stats.empty:
        st.warning("No areas found. Check the spelling or try a shorter word.")
        return

    st.success(f"Found **{len(stats)}** area(s).")
    st.dataframe(
        stats.head(100).rename(columns={"city": "City", "area_name": "Area", "listings": "Listings",
                                        "avg_m": "Avg price (Rs M)", "median_m": "Median price (Rs M)",
                                        "size_marla": "Avg size (Marla)"}),
        hide_index=True,
        column_config={
            "Avg price (Rs M)": st.column_config.NumberColumn(format="%.1f"),
            "Median price (Rs M)": st.column_config.NumberColumn(format="%.1f"),
            "Avg size (Marla)": st.column_config.NumberColumn(format="%.1f"),
        },
    )

    top = stats.head(15).copy()
    top["label"] = top["area_name"] + " (" + top["city"] + ")"
    chart = alt.Chart(top).mark_bar(cornerRadiusEnd=6, color=ACCENT).encode(
        x=alt.X("avg_m:Q", title="Average price (Rs million)"),
        y=alt.Y("label:N", sort=None, title=None),
        tooltip=["label:N", alt.Tooltip("avg_m:Q", title="Avg price (M)", format=".1f"),
                 alt.Tooltip("listings:Q", title="Listings", format=",")],
    ).properties(height=max(180, 26 * len(top)))
    st.altair_chart(chart)

    st.markdown("**Want a price for one of these areas?**")
    labels = (stats["area_name"] + "  |  " + stats["city"]).head(100).tolist()
    pick = st.selectbox("Choose an area", labels, key="search_pick")
    pick_area, pick_city = [s.strip() for s in pick.split("|")]
    st.button("Estimate a price here →", on_click=go_estimate, args=(pick_city, pick_area))
    st.caption(f"Areas with fewer than {MIN_LISTINGS} listings are grouped as 'Other areas' and are not listed here.")


# ----------------------------------------------------------------------------
# Page 4: Testing and accuracy
# ----------------------------------------------------------------------------
def run_tests() -> pd.DataFrame:
    rows = []

    def add(name, ok, detail):
        rows.append({"Test": name, "Result": "✅ Pass" if ok else "❌ Fail", "Details": detail})

    city = CITIES[0]
    area = area_options(data, city)[0]
    base = dict(city=city, area=area, sqft=2722.5, bedrooms=4, bathrooms=4)

    p, _ = predict_price(model, **base)
    add("Model gives a valid price", np.isfinite(p) and p > 0, f"10 Marla, 4 bed, 4 bath in {area}, {city}: {fmt_pkr(p)}")

    small, _ = predict_price(model, **{**base, "sqft": 5 * 272.25})
    big, _ = predict_price(model, **{**base, "sqft": 20 * 272.25})
    add("Bigger house costs more", big > small, f"5 Marla: {fmt_pkr(small)}  |  20 Marla: {fmt_pkr(big)}")

    few, _ = predict_price(model, **{**base, "bathrooms": 2})
    many, _ = predict_price(model, **{**base, "bathrooms": 6})
    add("More bathrooms does not lower the price", many >= few, f"2 baths: {fmt_pkr(few)}  |  6 baths: {fmt_pkr(many)}")

    isl, _ = predict_price(model, "Islamabad", "Other areas", 2722.5, 4, 4)
    fsd, _ = predict_price(model, "Faisalabad", "Other areas", 2722.5, 4, 4)
    add("Islamabad costs more than Faisalabad (same house)", isl > fsd, f"Islamabad: {fmt_pkr(isl)}  |  Faisalabad: {fmt_pkr(fsd)}")

    again, _ = predict_price(model, **base)
    add("Same input always gives the same answer", p == again, f"Both runs: {fmt_pkr(p)}")

    unknown, _ = predict_price(model, city, "A Brand New Area", 2722.5, 4, 4)
    add("Unknown area does not crash the app", np.isfinite(unknown), f"Estimate: {fmt_pkr(unknown)}")

    tiny, raw = predict_price(model, city, area, 250, 1, 1)
    add("Very small house never gets a negative price", tiny >= MIN_PRICE, f"Raw model output: Rs {raw:,.0f}  ->  shown: {fmt_pkr(tiny)}")

    bad = validate_inputs(0, 4, 4)
    good = validate_inputs(2722.5, 4, 4)
    add("Wrong input is rejected, correct input is accepted", len(bad) > 0 and len(good) == 0,
        f"Area 0 gives: '{bad[0] if bad else 'nothing'}'")

    all_pred = model.predict(test_df[FEATURES])
    add("Every test-house prediction is a real number", bool(np.isfinite(all_pred).all()), f"{len(all_pred):,} predictions checked")

    ok = metrics["r2"] >= 0.75 and metrics["mae"] <= 8_000_000
    add("Accuracy target reached (R² ≥ 0.75, MAE ≤ Rs 8 million)", ok,
        f"R² = {metrics['r2']:.3f}  |  MAE = Rs {metrics['mae']:,.0f}")
    return pd.DataFrame(rows)


def page_testing():
    hero("🧪 Testing & Accuracy",
         "How well does the model work on houses it has never seen, and does the app behave correctly?")
    st.subheader("Model accuracy")
    st.caption(f"Trained on {metrics['n_train']:,} houses and tested on {metrics['n_test']:,} houses it had not seen.")
    c1, c2, c3 = st.columns(3)
    c1.metric("R² score", f"{metrics['r2']:.3f}", help="Closer to 1 is better.")
    c2.metric("Average error (MAE)", fmt_pkr(metrics["mae"]), help="Average gap between predicted and real price.")
    c3.metric("RMSE", fmt_pkr(metrics["rmse"]), help="Like MAE but punishes big mistakes more.")

    st.subheader("Actual price vs predicted price")
    sample = test_df.sample(min(3000, len(test_df)), random_state=3).copy()
    sample["actual_m"] = sample["actual"] / 1e6
    sample["pred_m"] = sample["predicted"] / 1e6
    top = float(max(sample["actual_m"].max(), sample["pred_m"].max()))
    pts = alt.Chart(sample).mark_circle(size=22, opacity=0.4, color="#2563eb").encode(
        x=alt.X("actual_m:Q", title="Actual price (Rs million)"),
        y=alt.Y("pred_m:Q", title="Predicted price (Rs million)"),
        tooltip=["city:N", "area_name:N", alt.Tooltip("actual_m:Q", format=".1f"), alt.Tooltip("pred_m:Q", format=".1f")])
    line = alt.Chart(pd.DataFrame({"x": [0, top], "y": [0, top]})).mark_line(color="red", strokeDash=[6, 4]).encode(x="x:Q", y="y:Q")
    st.altair_chart((pts + line).properties(height=380))
    st.caption("The closer the dots are to the red line, the better the prediction.")

    st.subheader("Spot check: real houses from the test set")
    spot = test_df.sample(8, random_state=7)
    show = pd.DataFrame({
        "City": spot["city"], "Area": spot["area_name"],
        "Size (Marla)": (spot["area_sqft"] / UNITS["Marla"]).round(1),
        "Beds": spot["bedrooms"], "Baths": spot["bathrooms"],
        "Real price": spot["actual"].map(fmt_pkr),
        "Predicted": spot["predicted"].map(fmt_pkr),
        "Difference": (spot["predicted"] - spot["actual"]).map(lambda v: ("+" if v >= 0 else "-") + fmt_pkr(abs(v))),
    })
    st.dataframe(show, hide_index=True)

    st.subheader("Automated tests")
    st.caption("These checks run the real prediction code and confirm the app behaves sensibly.")
    if st.button("▶ Run all tests", key="run_tests"):
        results = run_tests()
        passed = int((results["Result"] == "✅ Pass").sum())
        (st.success if passed == len(results) else st.warning)(f"{passed} of {len(results)} tests passed.")
        st.dataframe(results, hide_index=True)


# ----------------------------------------------------------------------------
# Page 5: About
# ----------------------------------------------------------------------------
def page_about():
    hero("ℹ️ About this project",
         "A beginner-friendly machine learning project that estimates house prices in Pakistan.")
    st.markdown(
        """
**Problem:** it is hard for ordinary families to know what a fair house price is, so buyers often overpay.

**Our solution:** a Linear Regression model learns from real Zameen.com listings. You give the city, area,
size, bedrooms and bathrooms, and it gives an estimated price.

**Data:** the Zameen.com property dataset from Kaggle. We kept houses for sale, converted sizes to square feet
(1 Marla = 272.25 sq ft), and removed unrealistic rows.

**Group members:** Muhammad Hafeez (Group Leader), Mauvia Zia, Muhammad Sami Ur Rehman, Muhammad Saif Ur Rehman.

**Submitted to:** Ms. Fatima Noor
        """
    )
    st.subheader("Cities covered")
    coverage_chips(CITIES)
    st.subheader("Limitations")
    st.markdown(
        "- Only cities in the dataset can be estimated. Quetta and Multan have no listings in it.\n"
        "- Prices are **asking prices** from listings, which can be higher than final sale prices.\n"
        "- The model does not know the age, condition, street or exact plot of a house.\n"
        "- Very expensive houses are often under-predicted by a straight-line model."
    )


{PAGE_DASH: page_dashboard, PAGE_EST: page_estimator, PAGE_SEARCH: page_search,
 PAGE_TEST: page_testing, PAGE_ABOUT: page_about}[page]()
