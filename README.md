# Detector de EPIs

Sistema de monitoramento de Equipamentos de Proteção Individual (EPIs) em tempo real, feito em Python com visão computacional.

O programa usa a câmera (webcam ou câmera do celular) e um modelo YOLO para detectar se a pessoa está usando os EPIs obrigatórios. Na tela, ele mostra caixas ao redor dos EPIs detectados e avisa quais estão faltando.

## EPIs monitorados

- Capacete
- Luvas
- Óculos de proteção
- Máscara (incluindo respirador)

Se faltar algum, a tela mostra **"FALTANDO: ..."** em vermelho. Se todos forem detectados, mostra **"STATUS: Todos os EPIs Detectados!"** em verde.

## Tecnologias

- Python
- OpenCV (`cv2`) para captura e exibição do vídeo
- Ultralytics YOLO para detecção dos EPIs
- Thread separada para leitura contínua da câmera, sem travar a detecção

Cada EPI tem um limite mínimo de confiança próprio (por exemplo, capacete 0.40 e luvas 0.30), para equilibrar detecções falsas e EPIs não reconhecidos.

## Como rodar

1. Instale as dependências:

```bash
pip install -r requirements.txt
```

2. Crie um arquivo `config.json` a partir do exemplo `config.example.json`, apontando para o seu modelo treinado (`best.pt`) e escolhendo a câmera:

```json
{
  "model_path": "best.pt",
  "confidence_threshold": 0.30,
  "use_phone_camera": false,
  "webcam_index": 0,
  "phone_cam_url": ""
}
```

3. Rode o programa:

```bash
python detector_epis.py
```

4. Para fechar a janela de monitoramento, aperte a tecla `q`.

> Observação: o arquivo do modelo treinado (`best.pt`) não está neste repositório. É necessário usar um modelo YOLO treinado para reconhecer capacete, luvas, óculos e máscara.

## Limitações

- O detector depende do modelo treinado (`best.pt`): sem ele, o programa não roda, e a qualidade da detecção depende de quão bem o modelo foi treinado.
- Este é um projeto de estudo, ainda em desenvolvimento. Ele não substitui a fiscalização de segurança do trabalho nem garante que todos os EPIs serão detectados em qualquer condição de luz, distância ou ângulo de câmera.

## Sobre o autor

Projeto de Allysson, estudante de Engenharia de Software, buscando estágio em tecnologia / engenharia de software.
