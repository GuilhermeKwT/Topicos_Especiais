import re
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.metrics.pairwise import cosine_similarity

documentos = [
    "O gato preto subiu no telhado para caçar aves.",
    "Cachorros grandes precisam de muito espaço para correr.",
    "O gato e o cachorro são animais domésticos populares.",
    "Aviões grandes decolam rapidamente do aeroporto.",
    "O cachorro preto correu atrás do gato pelo jardim."
]

query = "gato preto"

stopwords = {
    "a",
    "o",
    "as",
    "os",
    "de",
    "do",
    "da",
    "dos",
    "das",
    "e",
    "em",
    "no",
    "na",
    "por",
    "com",
    "para",
    "após",
}

def preprocessar_texto(texto: str) -> str:
    texto = texto.lower()
    texto = re.sub(r"[^\w\s]", " ", texto)
    tokens = texto.split()
    tokens_filtrados = [token for token in tokens if token not in stopwords]
    return " ".join(tokens_filtrados)


def imprimir_matriz_formatada(titulo: str, matriz, linhas, colunas, casas_decimais: int = 3) -> None:
    print(f"\n=== {titulo} ===")

    largura_linha = max(len(str(rotulo)) for rotulo in linhas + ["Termo"])
    largura_colunas = [max(len(str(rotulo)), casas_decimais + 4) for rotulo in colunas]

    cabecalho = "Termo".ljust(largura_linha) + " | " + " | ".join(
        str(rotulo).ljust(largura_colunas[indice]) for indice, rotulo in enumerate(colunas)
    )
    separador = "-" * len(cabecalho)

    print(cabecalho)
    print(separador)

    for indice_linha, rotulo_linha in enumerate(linhas):
        valores = [f"{matriz[indice_linha][indice_coluna]:.{casas_decimais}f}" for indice_coluna in range(len(colunas))]
        linha_formatada = str(rotulo_linha).ljust(largura_linha) + " | " + " | ".join(
            valores[indice_coluna].rjust(largura_colunas[indice_coluna]) for indice_coluna in range(len(colunas))
        )
        print(linha_formatada)

documentos_processados = [preprocessar_texto(doc) for doc in documentos]
query_processada = preprocessar_texto(query)

print("=== Documentos processados ===")
for i, doc in enumerate(documentos_processados, start=1):
    print(f"Doc {i}: {doc}")
print(f"\nConsulta processada: {query_processada}\n")

vetorizador_tf = CountVectorizer()
matriz_tf = vetorizador_tf.fit_transform(documentos_processados)
vocabulario = vetorizador_tf.get_feature_names_out()
rotulos_documentos = [f"Doc {i}" for i in range(1, len(documentos) + 1)]

matriz_termo_documento = matriz_tf.toarray().T
imprimir_matriz_formatada(
    "Matriz Termo-Documento (TF bruto)",
    matriz_termo_documento,
    list(vocabulario),
    rotulos_documentos,
    casas_decimais=0,
)

transformador_tfidf = TfidfTransformer()
matriz_tfidf = transformador_tfidf.fit_transform(matriz_tf)
matriz_tfidf_termo_documento = matriz_tfidf.toarray().T

imprimir_matriz_formatada(
    "Matriz TF-IDF",
    matriz_tfidf_termo_documento,
    list(vocabulario),
    rotulos_documentos,
    casas_decimais=3,
)

vetor_consulta_tf = vetorizador_tf.transform([query_processada])
vetor_consulta_tfidf = transformador_tfidf.transform(vetor_consulta_tf)

print("\n=== Vetor de termos da consulta (TF bruto) ===")
print(vetor_consulta_tf.toarray())

similaridades = cosine_similarity(vetor_consulta_tfidf, matriz_tfidf).flatten()

indices_ordenados = similaridades.argsort()[::-1]

print("\n=== Ranking dos documentos por similaridade (TF-IDF + cosseno) ===")
for posicao, indice_doc in enumerate(indices_ordenados, start=1):
    score = similaridades[indice_doc]
    print(f"{posicao} lugar | Doc {indice_doc + 1} | Score: {score:.4f}")
    print(f"Texto: {documentos[indice_doc]}")
    print("-")
