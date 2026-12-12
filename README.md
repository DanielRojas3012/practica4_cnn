# Práctica 4: redes convolucionales en CPU

Práctica 4 de Inteligencia Artificial (ESCOM-IPN). Entreno una CNN pequeña con PyTorch para clasificar las 10 clases de ropa de Fashion-MNIST, todo en CPU. La comparo contra un MLP, hago una ablación cambiando un solo factor a la vez, y al final pruebo el modelo elegido una sola vez y reviso qué aprendió.

El reporte completo está en `Practica4_CNN.pdf` (y editable en `Practica4_CNN.docx`).

## Qué hay aquí

```
practica4_cnn/
├── cnn_lab.py            # todo el laboratorio; los 6 bloques están marcados con ">>> BLOQUE n"
├── figura_ablaciones.py  # junta las 5 ablaciones en una sola gráfica
├── outputs/              # resultados de cada parte: JSON, figuras y la bitácora de cada corrida
├── requirements.txt
└── ai_log.md             # declaración de uso de IA
```

## Instalación

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # PyTorch solo para CPU (más ligero)
pip install numpy matplotlib
```

La primera vez que corre, el script descarga Fashion-MNIST solo (unos 30 MB) en la carpeta `data/`.

## Cómo correrlo

```bash
python cnn_lab.py --part data --fake                 # prueba rápida sin descargar nada
python cnn_lab.py --part data                        # Parte 1: datos
python cnn_lab.py --part baselines --epochs 3        # Parte 2: MLP contra CNN (usé --seed 0 y --seed 1)
python cnn_lab.py --part ablation --ablation width --epochs 4 --seeds 0 1   # Parte 3
#   lo mismo con --ablation kernel, bn, dropout y augment
python figura_ablaciones.py                          # gráfica que junta las 5 ablaciones
python cnn_lab.py --part interpret --epochs 5        # Parte 4: modelo final, prueba e interpretación
```

Si tu compu es lenta puedes agregar `--subset 10000` para entrenar con menos imágenes, o `--threads N` para usar más hilos.

## Resultados principales

Corrido en una laptop con AMD Ryzen 7 3700U (4 núcleos, 8 hilos), 8 GB de RAM, Windows 11, Python 3.13.3 y PyTorch 2.15.0 para CPU (4 hilos, sin `--subset`).

| | Exactitud |
|---|---|
| MLP (3 épocas, validación, promedio de 2 semillas) | 0.862 |
| CNN base (3 épocas, validación, promedio de 2 semillas) | 0.892 |
| Modelo final, (32, 64) con BatchNorm (5 épocas, validación) | 0.920 |
| Modelo final en **prueba** (evaluado una sola vez) | **0.915** |
