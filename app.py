from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# -----------------------------------------------------------------------------
# 1. Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="House Price Prediction System",
    page_icon="🏠",
    layout="wide",
)

st.title("🏠 House Price Prediction System")
st.write(
    "Predict residential house prices in **INR (₹)** using a "
    "**Random Forest Regressor** trained on synthetic housing data."
)


# -----------------------------------------------------------------------------
# 2. Helper Function: Format Currency in Indian Rupees (INR)
# -----------------------------------------------------------------------------
def format_inr(amount: float) -> str:
    """Format a numeric amount using the Indian numbering system (e.g., ₹64,35,000)."""
    value = int(round(amount))
    s = str(abs(value))
    if len(s) > 3:
        last_three = s[-3:]
        rest = s[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        formatted = ",".join(reversed(groups)) + "," + last_three
    else:
        formatted = s
    prefix = "-₹" if value < 0 else "₹"
    return f"{prefix}{formatted}"


# -----------------------------------------------------------------------------
# 3. Load Dataset
# -----------------------------------------------------------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    """Load the housing dataset from house_data.csv."""
    data_path = Path(__file__).parent / "house_data.csv"
    return pd.read_csv(data_path)


df = load_data()


# -----------------------------------------------------------------------------
# 4. Data Preprocessing & Model Training
# -----------------------------------------------------------------------------
@st.cache_resource
def train_model(data: pd.DataFrame):
    """Prepare features, split into train/test sets, and train RandomForestRegressor."""
    # Separate features (X) and target variable (y)
    X = data.drop(columns=["Price"])
    y = data["Price"]

    # Convert categorical 'Location' column into numeric columns (one-hot encoding)
    X_encoded = pd.get_dummies(X, columns=["Location"], dtype=int)
    feature_columns = X_encoded.columns.tolist()

    # Split dataset into 80% training data and 20% testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.2, random_state=42
    )

    # Initialize and train the Random Forest model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate the model on the unseen test set
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    return model, feature_columns, r2, mae


model, feature_columns, r2, mae = train_model(df)


# -----------------------------------------------------------------------------
# 5. Interactive User Inputs & Price Prediction
# -----------------------------------------------------------------------------
st.subheader("Enter House Details")

col1, col2, col3 = st.columns(3)

with col1:
    area_sqft = st.number_input(
        "Area (sq. ft.)",
        min_value=300,
        max_value=10000,
        value=1500,
        step=50,
    )
    bedrooms = st.slider("Bedrooms", min_value=1, max_value=6, value=3)

with col2:
    bathrooms = st.slider("Bathrooms", min_value=1, max_value=6, value=2)
    location = st.selectbox("Location", options=["Urban", "Suburban", "Rural"])

with col3:
    age_years = st.slider("Age of House (Years)", min_value=0, max_value=50, value=5)

if st.button("Predict Price", type="primary"):
    # Create a single-row DataFrame matching the training feature structure
    input_df = pd.DataFrame(
        [
            {
                "Area_sqft": area_sqft,
                "Bedrooms": bedrooms,
                "Bathrooms": bathrooms,
                "Location": location,
                "Age_Years": age_years,
            }
        ]
    )

    # Apply the same one-hot encoding and align columns with the training set
    input_encoded = pd.get_dummies(input_df, columns=["Location"], dtype=int)
    input_encoded = input_encoded.reindex(columns=feature_columns, fill_value=0)

    # Generate prediction
    predicted_price = model.predict(input_encoded)[0]
    lakhs = predicted_price / 100000

    st.success(
        f"**Estimated House Price:** {format_inr(predicted_price)} "
        f"(approx. ₹{lakhs:.2f} Lakhs)"
    )


# -----------------------------------------------------------------------------
# 6. Model Accuracy Metrics
# -----------------------------------------------------------------------------
st.divider()
st.subheader("Model Performance (Test Set)")

metric_col1, metric_col2, metric_col3 = st.columns(3)
metric_col1.metric("R² Score", f"{r2:.4f}")
metric_col2.metric("Mean Absolute Error (MAE)", format_inr(mae))
metric_col3.metric("Total Dataset Rows", len(df))


# -----------------------------------------------------------------------------
# 7. Data Visualizations
# -----------------------------------------------------------------------------
st.divider()
st.subheader("Data & Model Insights")

chart_col1, chart_col2 = st.columns(2)

# Chart 1: Area vs. Price Scatter Plot colored by Location
with chart_col1:
    fig1, ax1 = plt.subplots(figsize=(7, 4.5))
    sns.scatterplot(
        data=df,
        x="Area_sqft",
        y=df["Price"] / 100000,
        hue="Location",
        alpha=0.8,
        ax=ax1,
    )
    ax1.set_title("Area vs. House Price by Location")
    ax1.set_xlabel("Area (sq. ft.)")
    ax1.set_ylabel("Price (INR Lakhs)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    st.pyplot(fig1)
    plt.close(fig1)

# Chart 2: Feature Importance Bar Chart
with chart_col2:
    importance_df = pd.DataFrame(
        {
            "Feature": feature_columns,
            "Importance": model.feature_importances_,
        }
    ).sort_values(by="Importance", ascending=False)

    fig2, ax2 = plt.subplots(figsize=(7, 4.5))
    sns.barplot(
        data=importance_df,
        x="Importance",
        y="Feature",
        color="steelblue",
        ax=ax2,
    )
    ax2.set_title("Feature Importance (Random Forest)")
    ax2.set_xlabel("Importance Score")
    ax2.set_ylabel("Feature")
    ax2.grid(True, axis="x", linestyle="--", alpha=0.4)
    st.pyplot(fig2)
    plt.close(fig2)


# -----------------------------------------------------------------------------
# 8. Optional Dataset Preview
# -----------------------------------------------------------------------------
with st.expander("Preview Dataset (house_data.csv)"):
    st.dataframe(df.head(20))
