# Detecção de Capacetes com YOLOv11

Projeto de detecção de pessoas com e sem capacete de segurança utilizando a arquitetura **YOLOv11n** (`yolo11n.pt`). O treinamento utiliza 250 imagens divididas em treino, validação e teste, e a inferência compara os limiares de confiança `0.50` e `0.80` sobre um vídeo de teste.

## Sobre o Dataset

As imagens utilizadas neste estudo foram obtidas a partir da base pública **Hard Hat Detection** (`andrewmvd/hard-hat-detection`), porém o conjunto não foi empregado em seu formato original. Todas as anotações passaram por curadoria, revisão e ajuste no software **AnyLabeling**, onde as caixas delimitadoras (*bounding boxes*) e os rótulos das classes foram refinados para garantir a precisão das marcações.

O dataset final totalizou **250 imagens** — sendo 220 contendo objetos anotados (`com_capacete` e `sem_capacete`) e 30 imagens de fundo (*background*, correspondentes a 12% da amostra) —, as quais foram exportadas via *Data Split* do AnyLabeling nas proporções de:

- **Treinamento (`train`):** 70% (175 imagens)
- **Validação (`val`):** 20% (50 imagens)
- **Teste (`test`):** 10% (25 imagens)

## Como Executar

O diretório `dataset/` já contém as imagens e as anotações finais no formato YOLO (`.txt`), pronto para uso direto no treinamento.

1. Abra o PowerShell na raiz do projeto, crie e ative o ambiente virtual, e instale a biblioteca necessária:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install ultralytics
```

2. Verifique se o campo `path` no arquivo `data.yaml` aponta para o diretório local da pasta `dataset/` e execute o script de treinamento e inferência:

```powershell
python treinar_e_testar.py
```

### Detalhes da Execução
- **Treinamento:** 50 épocas, resolução de entrada de `640x640` pixels e `batch=16` (tempo médio aproximado de 4.000 segundos em CPU local).
- **Inferência em Vídeo:** Aplica os melhores pesos obtidos (`runs/detect/train/weights/best.pt`) sobre o arquivo `video.mp4` utilizando dois limiares de confiança distintos (`conf=0.50` e `conf=0.80`), salvando os resultados em `runs/detect/predict_conf50/` e `runs/detect/predict_conf80/` (tempo médio adicional de aproximadamente 10 minutos).

> **Nota:** Caso clone o repositório em outro diretório ou máquina, atualize os caminhos absolutos presentes em `data.yaml` e `treinar_e_testar.py` antes de executar.

## Estrutura do Projeto

```text
.
├── data.yaml                 # Configuração dos caminhos do dataset e das classes
├── treinar_e_testar.py       # Script de treinamento (YOLOv11n) e inferência nos vídeos
├── yolo11n.pt                # Pesos pré-treinados base do YOLOv11n
├── video.mp4                 # Vídeo utilizado na avaliação de inferência
├── dataset/                  # Dataset revisado e exportado via AnyLabeling
│   ├── train/                # 175 imagens e labels (70%)
│   ├── val/                  # 50 imagens e labels (20%)
│   └── test/                 # 25 imagens e labels (10%)
└── runs/detect/              # Artefatos gerados (pesos best.pt, métricas, gráficos e vídeos)
```

## Classes do Modelo

- `0`: `com_capacete`
- `1`: `sem_capacete`