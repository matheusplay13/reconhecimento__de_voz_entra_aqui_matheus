import os
import librosa
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Função para extrair a "impressão digital" do áudio
def extrair_caracteristicas(caminho_do_audio):
    try:
        # Carrega o áudio
        y, sr = librosa.load(caminho_do_audio, res_type='kaiser_fast')
        # Extrai os MFCCs (frequências que definem o timbre da voz)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        # Tira a média para transformar os dados em um formato fixo
        mfccs_processado = np.mean(mfccs.T, axis=0)
        return mfccs_processado
    except Exception as e:
        print(f"Erro ao processar {caminho_do_audio}: {e}")
        return None

# 2. Mapeando as pastas de dados
DIRETORIO_DADOS = "dados"  # Nome da sua pasta principal
classes = os.listdir(DIRETORIO_DADOS) # Pega o nome das pastas (seu nome e da sua amiga)

X = [] # Guarda as características dos áudios
y = [] # Guarda de quem é a voz (0 para você, 1 para ela, etc.)

print("Extraindo características dos áudios...")

# Loop para ler os arquivos de cada pessoa
for label_id, nome_pessoa in enumerate(classes):
    caminho_pasta = os.path.join(DIRETORIO_DADOS, nome_pessoa)
    
    if os.path.isdir(caminho_pasta):
        for arquivo in os.listdir(caminho_pasta):
            # Aceita arquivos .wav, .mp3 ou .m4a
            if arquivo.lower().endswith(('.wav', '.mp3', '.m4a')):
                caminho_audio = os.path.join(caminho_pasta, arquivo)
                
                # Extrai as características do áudio
                features = extrair_caracteristicas(caminho_audio)
                
                if features is not None:
                    X.append(features)
                    y.append(label_id)

X = np.array(X)
y = np.array(y)

# Como temos poucos dados (5 de cada), vamos usar 80% para treino e 20% para teste
X_treino, X_teste, y_treino, y_teste = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Criando e treinando o modelo de Machine Learning
print("Treinando a Inteligência Artificial...")
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_treino, y_treino)

# 4. Avaliando o modelo
previsoes = modelo.predict(X_teste)
acuracia = accuracy_score(y_teste, previsoes)

print("\n--- Treinamento Concluído! ---")
print(f"Pessoas identificadas: {classes}")
print(f"Precisão do modelo nos testes: {acuracia * 100:.2f}%")