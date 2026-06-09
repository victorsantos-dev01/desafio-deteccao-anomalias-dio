import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest

# 1. Geração de Dados Simulados de Transações
np.random.seed(42)
transacoes_normais = np.random.normal(loc=150, scale=30, size=1000)   # Compras normais (Média R$150)
transacoes_anomalas = np.random.normal(loc=3500, scale=500, size=15)  # Possíveis fraudes (Média R$3500)

valores = np.concatenate([transacoes_normais, transacoes_anomalas])
df = pd.DataFrame({'Valor_Transacao': valores})

# 2. Implementação do Modelo (Isolation Forest)
modelo = IsolationForest(contamination=0.015, random_state=42)
df['Predict'] = modelo.fit_predict(df[['Valor_Transacao']])
df['Status'] = df['Predict'].map({1: 'Normal', -1: 'Anomalia'})

# 3. Exibição dos Resultados no Terminal
anomalias = df[df['Status'] == 'Anomalia']
print(f"Total de transações analisadas: {len(df)}")
print(f"Total de anomalias detectadas: {len(anomalias)}")

# 4. Geração do Relatório Visual (Gráfico)
plt.figure(figsize=(12, 6))
sns.scatterplot(
    data=df, 
    x=df.index, 
    y='Valor_Transacao', 
    hue='Status', 
    palette={'Normal': '#2ecc71', 'Anomalia': '#e74c3c'},
    alpha=0.8
)
plt.title('Análise de Risco: Detecção de Anomalias em Transações', fontsize=14, fontweight='bold')
plt.xlabel('ID da Transação')
plt.ylabel('Valor da Transação (R$)')
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()

# Salva a imagem do gráfico na sua pasta
plt.savefig('resultado_deteccao.png') 
print("Gráfico gerado com sucesso e salvo como 'resultado_deteccao.png'!")
plt.show()