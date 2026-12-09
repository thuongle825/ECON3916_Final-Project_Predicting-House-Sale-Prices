import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.title("Predicting King County House Sale Prices")
st.write("ECON 3916 final project (work in progress).")

df = pd. read_csv("data/kc_house_data.csv")

fig, ax = plt.subplots()
ax.hist(df["price"] / 1e6, bins=50)
ax.set_xlabel("Sale price ($ millions)")
ax.set_ylabel("Number of houses")
st.pyplot(fig)
