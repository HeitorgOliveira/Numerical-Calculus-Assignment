# Biblioteca de métodos numéricos para resolução de sistemas lineares Ax = b.
# Cada método de resolução retorna uma tupla (x, métricas), onde:
#   x : np.array com a solução
#   métricas: dict com "tempo" (s), "iteracoes" e, nos métodos iterativos, "convergiu" (bool)

import numpy as np
import time


# Critérios de verificação

def solucao_unica(A):
    """
    Verifica se o sistema Ax = b admite solução única.
    Condição: det(A) ≠ 0  E  posto(A) = n.
    Retorna True se a solução for única, False caso contrário.
    """
    return (np.linalg.det(A) != 0) and (np.linalg.matrix_rank(A) == A.shape[0])


def criterio_das_linhas(A):
    """
    Critério de convergência para métodos iterativos (Jacobi / Gauss-Seidel).
    A matriz A satisfaz o critério das linhas se, em TODA linha i, o valor
    absoluto do elemento diagonal for ESTRITAMENTE maior que a soma dos
    valores absolutos dos demais elementos dessa linha:

        |a_ii| > Σ_{j≠i} |a_ij|

    Retorna True se o critério for satisfeito (convergência garantida).
    Nota: é condição suficiente, não necessária — a falta não implica divergência.
    """
    n = A.shape[0]
    for i in range(n):
        soma = sum(abs(A[i, j]) for j in range(n) if j != i)
        if abs(A[i, i]) <= soma:
            return False
    return True


def criterio_de_sassenfeld(A):
    """
    Critério de Sassenfeld — condição suficiente de convergência para Gauss-Seidel.
    Mais preciso que o critério das linhas porque leva em conta a ordem das equações.

    Calcula os coeficientes β_i recursivamente:
        β_i = ( Σ_{j<i} |a_ij|·β_j  +  Σ_{j>i} |a_ij| ) / |a_ii|

    Se max(β_i) < 1 para todo i, Gauss-Seidel converge.
    Retorna True se o critério for satisfeito.
    """
    n = A.shape[0]
    beta = np.zeros(n)
    for i in range(n):
        # Parte já calculada (j < i): usa os β_j anteriores como peso
        soma = sum(abs(A[i, j]) * beta[j] for j in range(i))
        # Parte ainda não calculada (j > i): sem peso
        soma += sum(abs(A[i, j]) for j in range(i + 1, n))
        beta[i] = soma / abs(A[i, i])
        if beta[i] >= 1:
            return False
    return True


# 
# Substituições (auxiliares)
# 

def substituicao_regressiva(U, b):
    """
    Resolve o sistema triangular SUPERIOR  Ux = b  por substituição regressiva.
    Percorre as linhas de baixo para cima:
        x_i = (b_i - Σ_{j>i} u_ij · x_j) / u_ii
    Recebe listas Python (não arrays NumPy) para eficiência no loop interno.
    Retorna lista x com a solução.
    """
    n = len(U)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):          # de n-1 até 0
        soma = sum(U[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (b[i] - soma) / U[i][i]
    return x


def substituicao_progresiva(L, b):
    """
    Resolve o sistema triangular INFERIOR  Ly = b  por substituição progressiva.
    Percorre as linhas de cima para baixo:
        y_i = (b_i - Σ_{j<i} l_ij · y_j) / l_ii
    Recebe listas Python. Retorna lista y com a solução.
    """
    n = len(L)
    y = [0.0] * n
    for i in range(n):                       # de 0 até n-1
        soma = sum(L[i][j] * y[j] for j in range(i))
        y[i] = (b[i] - soma) / L[i][i]
    return y


# 
# Métodos diretos
# 

def eliminacao_gaussiana(A, b):
    """
    Resolve Ax = b pelo método de Eliminação de Gauss SEM pivoteamento.

    Algoritmo:
      Para cada coluna-pivô k (da esquerda para a direita):
        1. Calcula o multiplicador  m = a_ik / a_kk  para cada linha i > k.
        2. Subtrai m vezes a linha k da linha i, zerando a_ik.
        3. Aplica a mesma operação em b.
      Ao final, A é triangular superior → resolve por substituição regressiva.

    Complexidade: O(n³) operações de ponto flutuante.

    Retorna: (x, {"tempo": float, "iteracoes": int})
      - iteracoes aqui representa o número de passos de eliminação (= n).
    """
    A = np.array(A, dtype=float).tolist()   # cópia como lista para não alterar o original
    b = np.array(b, dtype=float).tolist()
    n = len(A)
    start = time.perf_counter()

    for k in range(n - 1):                  # para cada coluna-pivô
        if A[k][k] == 0:
            return None, {}                 # pivô nulo — seria necessário pivoteamento
        for i in range(k + 1, n):           # linhas abaixo do pivô
            m = A[i][k] / A[k][k]          # multiplicador
            A[i][k] = 0                    # zera explicitamente (evita erro numérico)
            for j in range(k + 1, n):
                A[i][j] -= m * A[k][j]     # atualiza o restante da linha i
            b[i] -= m * b[k]               # aplica a mesma operação no vetor b

    x = substituicao_regressiva(A, b)
    elapsed = time.perf_counter() - start
    return np.array(x), {"tempo": elapsed, "iteracoes": 1}


def fatorar_LU(A):
    """
    Fatora A = LxU e retorna (L, U).
    Chame uma vez só para uma dada matriz A, depois reutilize
    L e U para múltiplos vetores b via decomposicao_LU.
    """
    A = np.array(A, dtype=float)
    n = A.shape[0]
    U = A.copy()
    L = np.eye(n)

    for k in range(n - 1):
        if U[k, k] == 0:
            return None, None # pivô nulo - precisaria de pivoteamento
        for i in range(k + 1, n):
            m = U[i, k] / U[k, k]
            L[i, k] = m
            for j in range(k, n):
                U[i, j] -= m * U[k, j]

    return L, U


def decomposicao_LU(A, b, L=None, U=None):
    """
    Resolve Ax = b via fatoração LU (sem pivoteamento).

    Se L e U já foram calculados por fatorar_LU(A), passe-os diretamente
    para evitar refazer a fatoração O(n³) - só as substituições O(n²) rodam.

    Se L e U não forem fornecidos, a fatoração é feita internamente.

    Retorna: (x, {"tempo": float, "iteracoes": int})
      - "iteracoes" = n (passos de eliminação, só relevante quando fatoração ocorre)
    """
    b = np.array(b, dtype=float).tolist()
    start = time.perf_counter()

    if L is None or U is None: # fatoração não foi pré-computada
        L, U = fatorar_LU(A)
        if L is None:
            return None, {}

    y = substituicao_progresiva(L.tolist(), b) # resolve Ly = b - O(n²)
    x = substituicao_regressiva(U.tolist(), y) # resolve Ux = y  - O(n²)

    elapsed = time.perf_counter() - start
    return np.array(x), {"tempo": elapsed, "iteracoes": 1}


def jacobi(A, b, tol_rel=1e-8, max_iter=10000):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)

    if np.any(np.diag(A) == 0):
        zeros = np.where(np.diag(A) == 0)[0].tolist()
        return None, {"erro": f"Diagonal com zero(s) na(s) linha(s): {zeros}"}

    x = np.zeros(n)
    start = time.perf_counter()

    for it in range(1, max_iter + 1):
        x_new = np.zeros(n)
        for i in range(n):
            soma = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x_new[i] = (b[i] - soma) / A[i, i]

        norma_atual = np.linalg.norm(x_new, np.inf)
        erro_rel = np.linalg.norm(x_new - x, np.inf) / norma_atual if norma_atual != 0 else np.linalg.norm(x_new - x, np.inf)

        if erro_rel < tol_rel:
            elapsed = time.perf_counter() - start
            return x_new, {"tempo": elapsed, "iteracoes": it, "convergiu": True}

        x = x_new

    elapsed = time.perf_counter() - start
    return x, {"tempo": elapsed, "iteracoes": max_iter, "convergiu": False}

def gauss_seidel(A, b, tol_rel=1e-8, max_iter=10000):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)

    if np.any(np.diag(A) == 0):
        zeros = np.where(np.diag(A) == 0)[0].tolist()
        return None, {"erro": f"Diagonal com zero(s) na(s) linha(s): {zeros}"}

    x = np.zeros(n)
    start = time.perf_counter()

    for it in range(1, max_iter + 1):
        x_old = x.copy()

        for i in range(n):
            soma = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x[i] = (b[i] - soma) / A[i, i]

        norma_atual = np.linalg.norm(x, np.inf)
        erro_rel = np.linalg.norm(x - x_old, np.inf) / norma_atual if norma_atual != 0 else np.linalg.norm(x - x_old, np.inf)

        if erro_rel < tol_rel:
            elapsed = time.perf_counter() - start
            return x, {"tempo": elapsed, "iteracoes": it, "convergiu": True}

    elapsed = time.perf_counter() - start
    return x, {"tempo": elapsed, "iteracoes": max_iter, "convergiu": False}