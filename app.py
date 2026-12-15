import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="King County House Price Predictor", page_icon="🏠")
st.title("Predicting King County House Sale Prices")
st.write(
    "Enter a home's details to get a predicted sale price and the range it is likely to fall in. "
    "Model: linear regression on log price, trained on 2014–15 King County sales."
)

@st.cache_resource
def train_model():
    df = pd.read_csv("data/kc_house_data.csv")
    df = df[["price", "sqft_living", "bedrooms", "bathrooms", "yr_built", "condition", "zipcode"]]
    df = df[(df["bedrooms"] > 0) & (df["bedrooms"] < 33) & (df["bathrooms"] > 0)]
    X = pd.get_dummies(df.drop(columns=["price"]), columns=["zipcode"])
    y = np.log(df["price"])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    err = y_test - model.predict(X_test)
    low, high = np.percentile(err, [10, 90])
    return df, model, X.columns, low, high


df, model, columns, low, high = train_model()


st.sidebar.header("House details")
sqft = st.sidebar.slider("Living area (sq ft)", 500, 6000, 2000, step=50)
bedrooms = st.sidebar.slider("Bedrooms", 1, 8, 3)
bathrooms = st.sidebar.slider("Bathrooms", 0.5, 5.0, 2.0, step=0.25)
yr_built = st.sidebar.slider("Year built", 1900, 2015, 1975)
condition = st.sidebar.slider("Condition (1 = poor, 5 = very good)", 1, 5, 3)
zipcode = st.sidebar.selectbox("Zip code", sorted(df["zipcode"].unique()))

house = pd.DataFrame({
    "sqft_living": [sqft], "bedrooms": [bedrooms], "bathrooms": [bathrooms],
    "yr_built": [yr_built], "condition": [condition], "zipcode": [zipcode],
})
house = pd.get_dummies(house, columns=["zipcode"]).reindex(columns=columns, fill_value=0)


pred_log = model.predict(house)[0]
pred = np.exp(pred_log)
lo_price = np.exp(pred_log + low)
hi_price = np.exp(pred_log + high)

st.subheader(f"Predicted sale price: ${pred:,.0f}")
st.markdown(f"**80% range: ${lo_price:,.0f} to ${hi_price:,.0f}**")
st.caption(
    f"80% of test homes sold between {abs(np.exp(low) - 1) * 100:.1f}% below and "
    f"{(np.exp(high) - 1) * 100:.1f}% above their predicted price. "
    "Use this as a starting range, not an asking price."
)


zip_prices = df.loc[df["zipcode"] == zipcode, "price"] / 1000
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.hist(zip_prices, bins=30, color="lightgray", edgecolor="white", label=f"Sales in {zipcode}")
ax.axvspan(lo_price / 1000, hi_price / 1000, color="tab:blue", alpha=0.2, label="80% range")
ax.axvline(pred / 1000, color="tab:blue", linewidth=2, label="Prediction")
ax.set_xlabel("Sale price ($ thousands)")
ax.set_ylabel("Number of homes")
ax.legend()
st.pyplot(fig)

st.markdown(
    "**Limitations:** The data covers 2014–15 sales only, so predictions will be too low for "
    "today's market. The model can't see renovations, views or lot size. Typical error on unseen "
    "homes is about 16% (about $91,000)."
)
