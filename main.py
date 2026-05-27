import numpy as np

# ====================================================
# ATIVIDADE 02 — Rede Perceptron
# Implementação utilizando aprendizado supervisionado
# ====================================================

# ------------------------------------------------------------
# Dados de treinamento

X_treino = np.array([
    [-0.6508,  0.1097,  4.0009],
    [-1.4492,  0.8896,  4.4005],
    [ 2.0850,  0.6876, 12.0710],
    [ 0.2626,  1.1476,  7.7985],
    [ 0.6418,  1.0234,  7.0427],
    [ 0.2569,  0.8730,  8.3265],
    [ 1.1155,  0.6043,  7.4446],
    [ 0.0914,  0.3399,  7.0677],
    [ 0.0121,  0.5256,  4.6316],
    [-0.0429,  0.4660,  5.4323],
    [ 0.4340,  0.6870,  8.2287],
    [ 0.2735,  1.0287,  7.1934],
    [ 0.4839,  0.4851,  7.4850],
    [ 0.4089, -0.1267,  5.5019],
    [ 1.4391,  0.1614,  8.5843],
    [-0.9115, -0.1973,  2.1962],
    [ 0.3654,  1.0475,  7.4858],
    [ 0.2144,  0.7515,  7.1699],
    [ 0.2013,  1.0014,  6.5489],
    [ 0.6483,  0.2183,  5.8991],
    [-0.1147,  0.2242,  7.2435],
    [-0.7970,  0.8795,  3.8762],
    [-1.0625,  0.6366,  2.4707],
    [ 0.5307,  0.1285,  5.6883],
    [-1.2200,  0.7777,  1.7252],
    [ 0.3957,  0.1076,  5.6623],
    [-0.1013,  0.5989,  7.1812],
    [ 2.4482,  0.9455, 11.2095],
    [ 2.0149,  0.6192, 10.9263],
    [ 0.2012,  0.2611,  5.4631]
])

# Saídas desejadas
d_treino = np.array([
    -1, -1, -1,  1,  1, -1,  1, -1,  1, -1,
    -1,  1, -1, -1,  1, -1,  1,  1,  1,  1,
     1,  1,  1,  1,  1, -1, -1,  1, -1,  1
])



# Dados para validação

X_validacao = np.array([
    [-0.3665,  0.0620, 5.9891],
    [-0.7842,  1.1267, 5.5912],
    [ 0.3012,  0.5611, 5.8234],
    [ 0.7757,  1.0648, 8.0677],
    [ 0.1570,  0.8028, 6.3040],
    [-0.7014,  1.0316, 3.6005],
    [ 0.3748,  0.1536, 6.1537],
    [-0.6920,  0.9404, 4.4058],
    [ 1.3970,  0.7141, 4.9263],
    [-1.8842, -0.2805, 1.2548]
])



# Função degrau bipolar

def ativacao(valor):
    if valor >= 0:
        return 1
    return -1



# Treinamento do perceptron

def perceptron(X, d, taxa=0.01, seed=None, limite=10000):

    np.random.seed(seed)

    qtd_entradas = X.shape[1]

    # pesos iniciais aleatórios
    pesos = np.random.rand(qtd_entradas + 1)

    pesos_iniciais = pesos.copy()

    total_epocas = 0

    while True:

        erro = False
        total_epocas += 1

        for i in range(len(X)):

            entrada = np.concatenate(([-1], X[i]))

            u = np.dot(pesos, entrada)

            y = ativacao(u)

            if y != d[i]:

                pesos = pesos + taxa * d[i] * entrada

                erro = True

        if not erro or total_epocas >= limite:
            break

    return pesos_iniciais, pesos, total_epocas




# Operação da rede treinada

def classificar(pesos, X):

    resultados = []

    for amostra in X:

        entrada = np.concatenate(([-1], amostra))

        u = np.dot(pesos, entrada)

        resultados.append(ativacao(u))

    return resultados



# Execução dos treinamentos

sementes = [10, 25, 50, 75, 100]

dados_resultados = []

print("=" * 70)
print("RESULTADOS DOS TREINAMENTOS DO PERCEPTRON")
print("=" * 70)

for indice, semente in enumerate(sementes):

    w_inicial, w_final, epocas = perceptron(
        X_treino,
        d_treino,
        taxa=0.01,
        seed=semente
    )

    classificacoes = classificar(w_final, X_validacao)

    dados_resultados.append(
        (w_inicial, w_final, epocas, classificacoes)
    )

    print(f"\nTreinamento T{indice + 1}")

    print(
        f"Pesos iniciais -> "
        f"{w_inicial}"
    )

    print(
        f"Pesos finais   -> "
        f"{w_final}"
    )

    print(f"Quantidade de épocas: {epocas}")



# Resumo dos treinamentos

print("\n")
print("=" * 70)
print("TABELA RESUMO DOS TREINAMENTOS")
print("=" * 70)

print(
    f"{'Treino':<8}"
    f"{'Épocas':>10}"
)

print("-" * 25)

for i, resultado in enumerate(dados_resultados):

    _, _, epocas, _ = resultado

    print(
        f"T{i+1:<7}"
        f"{epocas:>10}"
    )



# Classificação das amostras de validação

print("\n")
print("=" * 70)
print("CLASSIFICAÇÃO DAS AMOSTRAS")
print("=" * 70)

print(
    f"{'Amostra':<10}"
    f"{'T1':>5}"
    f"{'T2':>5}"
    f"{'T3':>5}"
    f"{'T4':>5}"
    f"{'T5':>5}"
)

print("-" * 40)

for i in range(len(X_validacao)):

    saidas = [
        dados_resultados[j][3][i]
        for j in range(5)
    ]

    print(
        f"{i+1:<10}"
        f"{saidas[0]:>5}"
        f"{saidas[1]:>5}"
        f"{saidas[2]:>5}"
        f"{saidas[3]:>5}"
        f"{saidas[4]:>5}"
    )