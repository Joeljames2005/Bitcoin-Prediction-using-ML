import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn import metrics
from sklearn.metrics import ConfusionMatrixDisplay
import warnings
import io

warnings.filterwarnings('ignore')
st.set_page_config(page_title="Bitcoin Price Prediction", layout="wide")
st.title('💹 Bitcoin Price Prediction using Machine Learning')

try:
    df = pd.read_csv("bitcoin.csv")
    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head())

    if st.button("▶️ Run Analysis"):
        st.info("Running ML analysis... Please wait ⏳")

        buffer = io.StringIO()
        df.info(buf=buffer)
        s = buffer.getvalue()
        st.text(s)
        st.write(f"Dataset shape: {df.shape}")

        st.subheader("📈 Close Price Over Time")
        st.code("""
fig1, ax1 = plt.subplots(figsize=(15, 5))
ax1.plot(df['Close'])
ax1.set_title('Bitcoin Close price', fontsize=15)
ax1.set_ylabel('Price in dollars')
st.pyplot(fig1)
        """, language='python')
        fig1, ax1 = plt.subplots(figsize=(15, 5))
        ax1.plot(df['Close'])
        ax1.set_title('Bitcoin Close price', fontsize=15)
        ax1.set_ylabel('Price in dollars')
        st.pyplot(fig1)

        df = df.drop(['Adj Close'], axis=1, errors='ignore')

        st.subheader("📊 Distribution of Features")
        st.code("""
features = ['Open', 'High', 'Low', 'Close']
fig2, axs = plt.subplots(2, 2, figsize=(20, 10))
for i, col in enumerate(features):
    sns.histplot(df[col], ax=axs[i//2, i%2], kde=True)
st.pyplot(fig2)
        """, language='python')
        features = ['Open', 'High', 'Low', 'Close']
        fig2, axs = plt.subplots(2, 2, figsize=(20, 10))
        for i, col in enumerate(features):
            sns.histplot(df[col], ax=axs[i//2, i%2], kde=True)
        st.pyplot(fig2)

        st.subheader("📦 Boxplots of Features")
        st.code("""
fig3, axs = plt.subplots(2, 2, figsize=(20, 10))
for i, col in enumerate(features):
    sns.boxplot(x=df[col], orient='h', ax=axs[i//2, i%2])
st.pyplot(fig3)
        """, language='python')
        fig3, axs = plt.subplots(2, 2, figsize=(20, 10))
        for i, col in enumerate(features):
            sns.boxplot(x=df[col], orient='h', ax=axs[i//2, i%2])
        st.pyplot(fig3)

        splitted = df['Date'].str.split('-', expand=True)
        df['year'] = splitted[0].astype('int')
        df['month'] = splitted[1].astype('int')
        df['day'] = splitted[2].astype('int')
        df['Date'] = pd.to_datetime(df['Date'])

        st.subheader("📊 Average Yearly Trends")
        st.code("""
data_grouped = df.groupby('year').mean(numeric_only=True)
fig4, axs = plt.subplots(2, 2, figsize=(20, 10))
for i, col in enumerate(['Open', 'High', 'Low', 'Close']):
    data_grouped[col].plot.bar(ax=axs[i//2, i%2])
st.pyplot(fig4)
        """, language='python')
        data_grouped = df.groupby('year').mean(numeric_only=True)
        fig4, axs = plt.subplots(2, 2, figsize=(20, 10))
        for i, col in enumerate(['Open', 'High', 'Low', 'Close']):
            data_grouped[col].plot.bar(ax=axs[i//2, i%2])
        st.pyplot(fig4)

        df['is_quarter_end'] = np.where(df['month'] % 3 == 0, 1, 0)
        df['open-close'] = df['Open'] - df['Close']
        df['low-high'] = df['Low'] - df['High']
        df['target'] = np.where(df['Close'].shift(-1) > df['Close'], 1, 0)

        st.subheader("📉 Target Distribution")
        st.code("""
fig5, ax5 = plt.subplots()
ax5.pie(df['target'].value_counts().values,
        labels=[0, 1], autopct='%1.1f%%', startangle=90)
ax5.axis('equal')
st.pyplot(fig5)
        """, language='python')
        fig5, ax5 = plt.subplots()
        ax5.pie(df['target'].value_counts().values,
                labels=[0, 1], autopct='%1.1f%%', startangle=90)
        ax5.axis('equal')
        st.pyplot(fig5)

        st.subheader("🔥 Correlation Heatmap (>0.9)")
        st.code("""
fig6, ax6 = plt.subplots(figsize=(10, 10))
sns.heatmap(df.corr(numeric_only=True) > 0.9, annot=True, cbar=False, ax=ax6)
st.pyplot(fig6)
        """, language='python')
        fig6, ax6 = plt.subplots(figsize=(10, 10))
        sns.heatmap(df.corr(numeric_only=True) > 0.9, annot=True, cbar=False, ax=ax6)
        st.pyplot(fig6)

        features = df[['open-close', 'low-high', 'is_quarter_end']]
        target = df['target']
        scaler = StandardScaler()
        features = scaler.fit_transform(features)
        X_train, X_valid, Y_train, Y_valid = train_test_split(features, target, test_size=0.3, random_state=42)

        models = [LogisticRegression(), SVC(kernel='poly', probability=True), XGBClassifier()]

        st.subheader("🤖 Model Training & Evaluation")
        st.code("""
models = [LogisticRegression(), SVC(kernel='poly', probability=True), XGBClassifier()]
for model in models:
    model.fit(X_train, Y_train)
    train_auc = metrics.roc_auc_score(Y_train, model.predict_proba(X_train)[:, 1])
    val_auc = metrics.roc_auc_score(Y_valid, model.predict_proba(X_valid)[:, 1])
    st.write(f"**{model.__class__.__name__}**")
    st.write(f"Training AUC: `{train_auc:.4f}` | Validation AUC: `{val_auc:.4f}`")
        """, language='python')
        for model in models:
            model.fit(X_train, Y_train)
            train_auc = metrics.roc_auc_score(Y_train, model.predict_proba(X_train)[:, 1])
            val_auc = metrics.roc_auc_score(Y_valid, model.predict_proba(X_valid)[:, 1])
            st.write(f"**{model.__class__.__name__}**")
            st.write(f"Training AUC: `{train_auc:.4f}` | Validation AUC: `{val_auc:.4f}`")

        st.subheader("🧩 Confusion Matrix (Logistic Regression)")
        st.code("""
fig7, ax7 = plt.subplots()
ConfusionMatrixDisplay.from_estimator(models[0], X_valid, Y_valid, cmap='Blues', ax=ax7)
st.pyplot(fig7)
        """, language='python')
        fig7, ax7 = plt.subplots()
        ConfusionMatrixDisplay.from_estimator(models[0], X_valid, Y_valid, cmap='Blues', ax=ax7)
        st.pyplot(fig7)

        st.success("✅ Analysis Completed Successfully!")

except FileNotFoundError:
    st.error("❌ 'bitcoin.csv' not found in your project folder. Please add it and restart the app.")

