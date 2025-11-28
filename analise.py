import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, r2_score, mean_absolute_error

print("Carregando dados...")
df = pd.read_csv('telehealth_challenge_data.csv')

corte_percentil = df['Pct_Telehealth'].quantile(0.75)
df['Target_Classe'] = (df['Pct_Telehealth'] > corte_percentil).astype(int)

print(f"Corte definido para Alta Adoção: > {corte_percentil:.2f}% de uso.")
print("Distribuição das Classes:\n", df['Target_Classe'].value_counts())

print("\n>>> Gerando Gráficos de EDA...")
plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
sns.histplot(df['Pct_Telehealth'], kde=True, color='skyblue')
plt.axvline(corte_percentil, color='red', linestyle='--', label=f'Corte Top 25% ({corte_percentil:.1f}%)')
plt.title('Distribuição da % de Uso de Telemedicina')
plt.legend()

plt.subplot(1, 2, 2)
cols_numericas = df.select_dtypes(include=[np.number])
sns.heatmap(cols_numericas.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Matriz de Correlação')

plt.tight_layout()
plt.show()

X = df.drop(columns=['Pct_Telehealth', 'Target_Classe'])
X = pd.get_dummies(X, drop_first=True)

y_classificacao = df['Target_Classe']
y_regressao = df['Pct_Telehealth']

X_train, X_test, y_train_c, y_test_c = train_test_split(X, y_classificacao, test_size=0.3, random_state=42)
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X, y_regressao, test_size=0.3, random_state=42)

print("\nMODELO 1: CLASSIFICAÇÃO (Alta vs Baixa Adoção)")

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train_c)
y_pred_c = clf.predict(X_test)

acuracia = accuracy_score(y_test_c, y_pred_c)
print(f"Acurácia do Modelo: {acuracia:.2%}")
print("\nRelatório de Classificação:\n", classification_report(y_test_c, y_pred_c))
print("Matriz de Confusão:\n", confusion_matrix(y_test_c, y_pred_c))

print("\nMODELO 2: REGRESSÃO (Prevendo a % exata)")

reg = LinearRegression()
reg.fit(X_train_r, y_train_r)
y_pred_r = reg.predict(X_test_r)

r2 = r2_score(y_test_r, y_pred_r)
mae = mean_absolute_error(y_test_r, y_pred_r)

print(f"R² (Poder Explicativo): {r2:.4f}")
print(f"Erro Médio Absoluto (MAE): {mae:.2f}%")
print("Interpretação: O modelo consegue explicar {:.1f}% da variação nos dados.".format(r2*100))

print("\nO QUE MAIS INFLUENCIA A TELEMEDICINA?")

importances = pd.Series(clf.feature_importances_, index=X.columns)
print(importances.sort_values(ascending=False).head(5))

print("\nConclusão:")
top_feature = importances.idxmax()
print(f"A variável mais importante para definir alta adoção foi: {top_feature}.")