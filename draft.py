import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

# 🎨 Page setup
st.markdown(
    "<h1 style='text-align: center; color: white; font-family: Optima; font-size: 60px;'>KNOW YOUR CUSTOMER</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<h2 style='text-align: center; color: white; font-family: Optima; font-size: 32px;'>THE AI WAY</h2>",
    unsafe_allow_html=True
)

st.write("")  # spacing
st.write("Upload customer data (CSV/XLSX) and explore clustering insights.")

# 📂 File upload
uploaded_file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])

if uploaded_file:
    # Read file
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.write("### Preview of Data")
    st.dataframe(df.head())

    # Allow user to select X and Y axes
    numeric_columns = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    if len(numeric_columns) < 2:
        st.error("Not enough numeric columns for clustering. Please upload valid data.")
    else:
        x_axis = st.selectbox("Select X-axis", numeric_columns, index=0)
        y_axis = st.selectbox("Select Y-axis", numeric_columns, index=1)

        # Choose number of clusters
        k = st.slider("Select number of clusters (k)", 2, 10, 3)

        # 🟢 Run KMeans
        X = df[[x_axis, y_axis]].dropna()
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        df["Cluster"] = kmeans.fit_predict(X)

        # 🎨 Plot
        plt.figure(figsize=(8, 6))
        sns.scatterplot(
            x=df[x_axis], y=df[y_axis],
            hue=df["Cluster"], palette="tab10", s=100
        )
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.xlabel(x_axis, fontsize=12)
        plt.ylabel(y_axis, fontsize=12)
        plt.title("Customer Clusters", fontsize=16)
        st.pyplot(plt)

        # 📊 Cluster descriptions
        st.subheader("Cluster Descriptions")
        cluster_summary = df.groupby("Cluster").agg({
            x_axis: "mean",
            y_axis: "mean"
        }).round(2)

        st.write("**Average values per cluster:**")
        st.dataframe(cluster_summary)

        # If categorical columns exist, show dominant fashion style/gender etc.
        cat_columns = df.select_dtypes(include=["object"]).columns.tolist()
        if cat_columns:
            st.write("**Most common categories in each cluster:**")
            cluster_cats = df.groupby("Cluster")[cat_columns].agg(lambda x: x.mode().iloc[0])
            st.dataframe(cluster_cats)

        # 📥 Allow user to download clustered data
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Clustered Data",
            data=csv,
            file_name="clustered_customers.csv",
            mime="text/csv",
        )
