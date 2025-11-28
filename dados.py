import pandas as pd
import numpy as np

np.random.seed(42)

print("Gerando dataset ...")

n_samples = 2500

estados = ['SP', 'RJ', 'MG', 'RS', 'PR', 'BA', 'AM', 'GO']
dados = {
    'Estado': np.random.choice(estados, n_samples),
    'Trimestre': np.random.choice(['2024-Q1', '2024-Q2', '2024-Q3', '2024-Q4'], n_samples),
    'Idade_Media': np.random.randint(18, 85, n_samples),
    'Renda_Media': np.random.normal(4500, 1500, n_samples).round(2),
    'Densidade_Medicos': np.random.uniform(0.5, 6.0, n_samples).round(2), # Médicos por 1000 hab
    'Acesso_Internet_Pct': np.random.uniform(40, 99, n_samples).round(2)
}

df = pd.DataFrame(dados)

df['Renda_Media'] = df['Renda_Media'].apply(lambda x: max(x, 1320))

base = 10
efeito_internet = (df['Acesso_Internet_Pct'] / 100) * 50
efeito_medicos = (6 - df['Densidade_Medicos']) * 4
efeito_renda = (df['Renda_Media'] / 10000) * 10
ruido = np.random.normal(0, 5, n_samples)

df['Pct_Telehealth'] = base + efeito_internet + efeito_medicos + efeito_renda + ruido

df['Pct_Telehealth'] = df['Pct_Telehealth'].clip(0, 100).round(2)

df.to_csv('telehealth_challenge_data.csv', index=False)
print(" Arquivo 'telehealth_challenge_data.csv' criado.")