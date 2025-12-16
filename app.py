import streamlit as st
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score
from codecarbon import EmissionsTracker
import matplotlib.pyplot as plt
import seaborn as sns

st.title("Projet IA Responsable - Breast Cancer")
st.write("Comparaison des modèles et impact carbone")

# Charger le dataset
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

st.subheader("Aperçu du dataset")
st.dataframe(df.head())

st.subheader("Statistiques descriptives")
st.write(df.describe())

# Séparer features et target
X = df.drop('target', axis=1)
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardisation
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Définir les modèles
models = {
    "Logistic Regression": LogisticRegression(max_iter=500),
    "Random Forest": RandomForestClassifier(n_estimators=100),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    "MLP": MLPClassifier(max_iter=500)
}

results = {}
emissions = {}

# Entraîner et évaluer chaque modèle
for name, model in models.items():
    tracker = EmissionsTracker()
    tracker.start()
    
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    emissions[name] = tracker.stop()
    
    results[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "F1-score": f1_score(y_test, y_pred)
    }

# Afficher les résultats
st.subheader("Performance des modèles")
st.write(pd.DataFrame(results).T)

st.subheader("Impact carbone des modèles (en kgCO2eq)")
st.write(pd.DataFrame(emissions, index=["kgCO2eq"]).T)

# Feature importances Random Forest
st.subheader("Top 10 des features importantes - Random Forest")
feat_importances = pd.Series(models["Random Forest"].feature_importances_, index=data.feature_names)
top_features = feat_importances.nlargest(10)

plt.figure(figsize=(8,5))
sns.barplot(x=top_features.values, y=top_features.index)
plt.title("Importance des features")
st.pyplot(plt)

# --- Section interactive pour prédiction ---
st.subheader("Prédiction personnalisée")

st.write("Saisissez les valeurs pour chaque feature afin de prédire le cancer du sein.")

# Créer un formulaire pour les entrées
input_data = {}
with st.form(key='prediction_form'):
    for feature in data.feature_names:
        input_data[feature] = st.number_input(feature, value=float(df[feature].mean()))
    submit_button = st.form_submit_button(label='Prédire')

if submit_button:
    input_df = pd.DataFrame([input_data])
    input_scaled = scaler.transform(input_df)
    
    st.write("### Résultats des modèles :")
    for name, model in models.items():
        pred = model.predict(input_scaled)[0]
        proba = model.predict_proba(input_scaled)[0][pred]
        label = "Malin (1)" if pred == 1 else "Bénin (0)"
        st.write(f"{name}: {label} avec une probabilité de {proba:.2f}")

