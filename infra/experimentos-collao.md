# Experimentos con GPU para quechua Collao

El kit corre en una máquina Linux o Windows con una GPU NVIDIA y acceso al Hub. El notebook `infra/collao_gpu_experiments.ipynb` permite usar el mismo código desde Jupyter o Colab y descargar los resultados en ZIP. El corpus golden es privado. Autentícate con un token de lectura con acceso a `LosQuechuas/quechua-spanish-parallel-golden` y a los modelos privados que uses. El programa puede leer una copia local del corpus con `--dataset RUTA`.

## Preparación por terminal

Abre la raíz del kit. En Linux, estos comandos crean un entorno Python 3.11 y comprueban que PyTorch puede ejecutar una operación CUDA.

```bash
uv venv --python 3.11
uv pip install --torch-backend auto 'torch>=2.6'
uv pip install -r evaluation/pyproject.toml
uvx --from huggingface_hub hf auth login
.venv/bin/python -c 'import torch; print(torch.cuda.get_device_name(0)); print(torch.zeros(1, device="cuda"))'
```

En Windows usa `.\.venv\Scripts\python.exe` en cada comando Python. Si el controlador y la versión de CUDA no encajan, instala la versión apropiada con el [selector de PyTorch](https://pytorch.org/get-started/locally/). XLS-R usa pesos `.bin` y el evaluador requiere PyTorch 2.6 o superior para cargar ese checkpoint. Cada ejecución descarga varios checkpoints una sola vez por caché. Conviene conservar la caché entre corridas.

## Ejecución

Empieza con tres frases por reconocedor.

```bash
.venv/bin/python evaluation/run_collao_experiments.py --experiments stt --limit 3 --output-dir downloads/collao-smoke
```

Corre toda la batería sobre las 27 filas de `validation`.

```bash
.venv/bin/python evaluation/run_collao_experiments.py --output-dir downloads/collao-validation
```

Para correr solo las etapas de voz que necesitan revisión humana o acústica, indica `--experiments tts embeddings`. Para usar los Parquet que ya descargaste, añade `--dataset ./downloads/quechua-spanish-parallel-golden`. Usa `--dry-run` para imprimir el plan o `--allow-cpu` para permitir un equipo sin CUDA. Los procesos se ejecutan uno a la vez y el manifiesto conserva las etapas que terminan aunque alguna falle.

| Opción | Qué mide | Qué devuelve |
| --- | --- | --- |
| `stt` | Whisper del proyecto frente a MMS con el adaptador `quz`, con WER y CER por hablante y una variante que conserva los apóstrofos | `stt-whisper/`, `stt-mms/` |
| `robustness` | Ambos STT sobre el mismo audio limpio y con ruido blanco a 15 y 5 dB de SNR. Puedes cambiar estos niveles con `--snr-db` | Carpetas `stt-*-noise-*` más las referencias limpias |
| `tts` | Comparación de cada grabación humana con una síntesis de MMS-TTS del mismo texto, usando MMS ASR como juez de inteligibilidad aproximada | `tts/metrics.json`, `tts/predictions.csv`, pares WAV en `tts/listening/` y `ratings.csv` |
| `embeddings` | Cercanía entre grabaciones usando representaciones XLS-R. Agrega duración, nivel, recorte y CER individual de MMS cuando se corre el STT en la misma batería | `embeddings/embeddings.npy`, `embeddings/neighbors.csv` |
| `cascade` | Traducción al Collao con texto español de referencia frente al texto que produjo Whisper desde el audio español. Mide WER español y diferencia de chrF++ | `cascade/metrics.json`, `cascade/predictions.csv` |

Las filas de `neighbors.csv` corresponden en orden a las filas de `embeddings.npy`. Las similitudes ayudan a elegir audios para escuchar. Con dos hablantes también pueden reflejar diferencias de frase, micrófono o sesión.

Para la escucha ciega, comparte con el evaluador únicamente `tts/listening/`. Puede puntuar inteligibilidad y naturalidad por separado, de 1 (muy baja) a 5 (muy alta). Abre `tts/listening_key.csv` después de recoger las puntuaciones. En automático, interpreta la diferencia entre audio humano y sintético teniendo en cuenta el error del reconocedor sobre las grabaciones humanas.

Con la configuración ya fijada, puedes comprobar las 22 filas reservadas en una ruta separada.

```bash
.venv/bin/python evaluation/run_collao_experiments.py --split test --experiments stt tts --output-dir downloads/collao-test
```

Regresa con `run_manifest.json`, los `metrics.json` y los CSV de las etapas que quieras analizar. El notebook crea un ZIP del directorio de resultados. Ese ZIP incluye grabaciones si ejecutaste TTS, por lo que debe mantenerse en el espacio autorizado para el corpus.

## Entrenamiento opcional con un corpus separado

Estos comandos requieren otro corpus Collao, con audio y texto en `audio_quz` y `text_quz`, y particiones propias `train` y `validation`. Prepara las particiones por hablante o sesión cuando haya suficientes datos y usa el golden para evaluar. Los dos entrenamientos son pruebas de funcionamiento. Ajusta pasos, lotes y épocas después de comprobar datos, memoria y métricas.

```bash
export COLLAO_TRAIN_DATASET='tu-organizacion/collao-voz-entrenamiento'
uv pip install -r preprocessing/pyproject.toml -r stt/pyproject.toml
.venv/bin/python preprocessing/main.py --dataset "$COLLAO_TRAIN_DATASET" --output-dir downloads/collao-whisper-ready --num-proc 1
.venv/bin/python stt/main.py --dataset downloads/collao-whisper-ready --output-dir downloads/collao-whisper-lora --max-steps 100 --warmup-steps 5 --per-device-train-batch-size 2 --per-device-eval-batch-size 2 --save-steps 50 --eval-steps 50
```

La salida de Whisper que termina en `-adapter` es un adaptador LoRA. Evalúa el modelo base con ese adaptador cargado o fusiona los pesos para obtener un checkpoint de inferencia independiente.

Para sintetizar con VITS, el proyecto compila una extensión Cython durante la primera ejecución. En Linux necesitas un compilador de C y los encabezados de Python 3.11. Usa el entorno anterior de Python 3.11 o uno separado de la misma versión.

```bash
uv pip install -r tts/pyproject.toml
.venv/bin/python tts/main.py --dataset "$COLLAO_TRAIN_DATASET" --output-dir downloads/collao-vits-smoke --limit 8 --eval-samples 4 --batch-size 2 --eval-batch-size 2 --epochs 1 --eval-steps 2
```

Repite la comparación de síntesis con el checkpoint propio después del entrenamiento. Usa la misma partición, semilla y modelo juez que en el baseline.

```bash
.venv/bin/python evaluation/eval_collao_voices.py --dataset downloads/quechua-spanish-parallel-golden --split validation --output-dir downloads/collao-tts-finetuned tts --tts-model downloads/collao-vits-smoke
```
