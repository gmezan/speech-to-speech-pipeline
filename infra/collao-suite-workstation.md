# Experimentos STT y TTS para quechua Collao

## Lanzar en Ubuntu WSL

Copia `collao-workstation-suite-v5.zip` al home de Ubuntu. El paquete contiene código y usa el entorno principal `.venv`, la sesión de Hugging Face y el QuEsT preparado de la workstation. Omnilingual y VITS crean sus propios entornos. La primera corrida descarga los pesos y necesita conexión a Hugging Face, PyPI y los servidores de Meta. Reserva unos 45 GB libres para entornos, modelos y resultados. La compilación de VITS requiere un compilador C (por ejemplo, `build-essential` en Ubuntu).

```bash
cd ~/collao-gpu-kit
python3 -m zipfile -e ~/collao-workstation-suite-v5.zip .
mkdir -p downloads
nvidia-smi
ls downloads/quest-collao-preparado/prepare_report.json
nohup .venv/bin/python -u evaluation/run_collao_suite.py \
  --output-dir downloads/collao-smoke-suite --smoke \
  > downloads/collao-smoke-suite.log 2>&1 &
tail -f downloads/collao-smoke-suite.log
```

Si el piloto v2 llegó al final y falló al generar el informe, usa `--output-dir downloads/collao-smoke-v2 --report-only` para empaquetar los resultados guardados. El log de instalación de Omnilingual queda en `downloads/collao-smoke-v2/logs/setup-omni.attempt-1.log`.

Si solo falta Omnilingual, ejecuta un piloto separado con `--output-dir downloads/collao-omni-smoke-v5 --tracks omni --smoke`. El instalador usa CUDA 12.8 para los paquetes de PyTorch y fija NumPy 1.26.4 y PyArrow 25.0.1 para mantener compatibilidad con fairseq2 y Datasets.

El piloto corre un paso de entrenamiento por tarea y evalúa hasta dos clips de validación Golden por condición. MMS también recorre QuEsT validation para comprobar selección de checkpoint. Cada etapa muestra la ruta de su log. Comprueba que el piloto termine y revisa `run_manifest.json`. Puedes salir de `tail` con Ctrl+C y la corrida seguirá en segundo plano.

```bash
nohup .venv/bin/python -u evaluation/run_collao_suite.py \
  --output-dir downloads/collao-suite \
  > downloads/collao-suite.log 2>&1 &
tail -f downloads/collao-suite.log
```

Agrega `--resume` al mismo comando y conserva el mismo directorio y opciones para reintentar etapas fallidas o interrumpidas. Las etapas previas que terminaron se reutilizan. Los logs de intentos conservan el número de intento. `--stt-epochs 10` recorta el entrenamiento MMS a diez épocas. `--tracks stt tts` ejecuta solo esas dos ramas. `--dry-run` imprime el plan sin descargar ni entrenar.

## Matriz

| Tarea | Variante | Entrenamiento | Evaluación |
| --- | --- | --- | --- |
| STT | MMS original `quz` y Whisper del proyecto | Inferencia | Golden test limpio, 15 dB y 5 dB de ruido blanco reproducible |
| STT | MMS adaptado con etiquetas QuEsT corregidas | Hasta 15 épocas, LR 1e-4 con semillas 42 y 123, LR 3e-5 con semilla 42 | Se elige por CER estricto en QuEsT validation hasta la época 10 y hasta la 15. Ambos presupuestos se evalúan en QuEsT test y Golden test |
| STT | Omnilingual CTC 1B v2 y LLM 1B/3B v2 | Inferencia | Mismos clips y ruido; LLM condicionado con `quz_Latn` |
| TTS | MMS-VITS quz original, VITS adaptado 10 y 15 épocas y audio humano | Dos ajustes desde la misma base con semilla 42 y LR 2e-5 | Los mismos textos de Golden validation, CER/WER con MMS como juez automático y evaluación humana ciega |
| Embeddings | XLS-R 300M | Extracción | Golden validation, vectores normalizados y vecinos por coseno |
| Ruido real | MMS, Whisper y Omni LLM 1B | Inferencia opcional a partir de WAVs nuevos | Comparación pareada, mismo hablante y frase en ambiente tranquilo y ruidoso |

VITS usa la voz con más ejemplos elegibles en QuEsT train y excluye coincidencias textuales normalizadas con Golden validation. El entrenador aplica su filtro de duración y de longitud de etiquetas. Si el Hub confirma que falta el discriminador original de `quz`, el script inicializa uno con semilla 42 para ambos ajustes y lo registra. Golden validation sirve para decidir entre las voces. Una evaluación TTS final sobre Golden test se puede correr con `evaluation/eval_collao_voices.py` y `--tts-model` apuntando al único checkpoint elegido tras la escucha. Golden test ya se usó en la comparación MMS anterior y se usa aquí como benchmark fijo. Los clips de campo aportan una prueba nueva. El registro etiqueta Whisper como referencia del proyecto con exposición previa sin verificar.

## Devolver los resultados

Copia `downloads/collao-suite-reports.tar.gz` a tu PC. Incluye `run_manifest.json`, `metrics-summary.csv`, predicciones por clip, resultados por voz y condición, diferencias pareadas de CER, logs, configuraciones, eventos de TensorBoard y embeddings. Los pesos entrenados quedan en las carpetas de cada corrida. El archivo de informes contiene referencias, predicciones y la clave privada de escucha.

`downloads/collao-suite-listening.tar.gz` contiene exclusivamente el panel para oyentes. El panel usa una muestra por frase y omite `ak-00188`, cuya referencia incluye «hermana» aunque el audio no lo dice. Los informes automáticos conservan el split original. Entrega a cada oyente una lista de transcripción diferente, que debe completar antes de ver el formulario de preferencia. Usa `[inaudible]` para indicar un clip que escuchó y del cual no entendió palabras. Luego debe elegir la opción más y menos natural de cada grupo. Cada lista y cada formulario completados se guardan con un nombre distinto por oyente.

```bash
.venv/bin/python evaluation/score_collao_listening.py \
  --key downloads/collao-suite/tts-listening/clave-privada.csv \
  --transcriptions evaluadores/*-transcripcion.csv \
  --preferences evaluadores/*-preferencia.csv \
  --output downloads/collao-suite/tts-evaluacion-humana.json
```

## Grabaciones de ruido real

En una nueva carpeta registra la misma frase con la misma persona en ambos ambientes. Usa estas columnas en el CSV UTF-8 y guarda las rutas WAV relativas a la carpeta del CSV.

```csv
id,speaker_quz,text_quz,quiet_wav,noise_wav
campo-001,voz-01,Rimaykullayki,voz01/001-tranquilo.wav,voz01/001-ruido.wav
```

```bash
.venv/bin/python -u evaluation/run_collao_suite.py \
  --tracks omni --field-manifest downloads/campo/pares.csv \
  --output-dir downloads/collao-campo
```

También puedes pasar el CSV en la corrida completa. Para evaluar un adaptador MMS ya elegido, usa `evaluation/eval_collao_field.py --model mms --adapter RUTA --manifest downloads/campo/pares.csv --output-dir downloads/campo-mms-adaptado`.

## Referencias

- [MMS y sus modelos multilingües de ASR y TTS](https://arxiv.org/abs/2305.13516)
- [Omnilingual ASR, modelos e inferencia condicionada por idioma](https://github.com/facebookresearch/omnilingual-asr)
- [Receta de ajuste de MMS-VITS](https://github.com/ylacombe/finetune-hf-vits)
- [SGILE y evaluación comparativa de voces para lenguas con pocos recursos](https://www.isca-archive.org/interspeech_2026/pine26_interspeech.pdf)
