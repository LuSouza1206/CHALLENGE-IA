Challenge Care Plus - AI & Machine Learning

Integrantes:
- Kaio Vinicius Meireles Alves - RM553282
- Lucas Alves de Souza -  RM553956
- Lucas de Freitas Pagung -  RM553242
- Guilherme Fernandes de Freitas - RM554323
- João Pedro Chizzolini de Freitas - RM553172

Este repositório contém a solução do módulo de Inteligência Artificial para o Challenge da Care Plus. O projeto consiste em uma análise preditiva para identificar regiões e perfis demográficos com alta propensão à adoção de serviços de telemedicina.

Objetivo
Desenvolver um modelo de Machine Learning capaz de prever a taxa de adoção de telemedicina com base em variáveis demográficas e de infraestrutura (como acesso à internet, renda média e densidade de médicos).

O projeto visa responder à pergunta: "Quais características definem uma região de Alta Adoção de saúde digital?"

Estrutura do Projeto
 `gerar_dados.py`: Script responsável por criar o dataset sintético (`telehealth_challenge_data.csv`).
 `analise_ia.py`: Script principal que executa toda a inteligência do projeto:
    EDA (Análise Exploratória): Gera gráficos de distribuição e correlação (Heatmap).
    Classificação (Random Forest): Prevê se uma região terá "Alta Adoção" (Top 25% de uso).
    Regressão Linear: Estima a porcentagem exata de uso.
    Feature Importance: Exibe quais variáveis mais impactam o negócio.
 `telehealth_challenge_data.csv`: Arquivo de dados gerado pelo script.

 Conclusão
A análise concluiu que a Infraestrutura de Internet é o fator mais determinante para a adoção da telemedicina, superando a renda ou a idade média.
O modelo atingiu uma Acurácia de ~89%.
Foi identificado um paradoxo: regiões com menor densidade de médicos (que mais precisam de telemedicina) são as que possuem pior infraestrutura para acessá-la.
