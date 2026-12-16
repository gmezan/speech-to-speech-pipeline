# Registro experimental de voz para quechua Cusco-Collao

Estado al **16 de diciembre de 2026**. El proyecto evalúa el reconocimiento de voz en Collao (`quz`), la síntesis en la misma variedad y el efecto de los errores de reconocimiento sobre la traducción. Este registro reúne las pruebas de voz realizadas en la workstation, la evidencia disponible y los experimentos preparados para continuar. El historial de los modelos de traducción está en [Resultados de traducción](translation-results.md).

## Estado de los experimentos

| Experimento | Estado | Resultado o alcance |
| --- | --- | --- |
| Whisper del proyecto y MMS-`quz` | Evaluados en Golden validation | MMS obtuvo menor WER y CER globales en limpio y con ruido blanco. |
| Adaptación MMS-`quz` con QuEsT | Entrenada y evaluada | La época 7 de una corrida de 10 épocas bajó el CER estricto de 15,59 % a 11,70 % en QuEsT test. |
| Transferencia del adaptador a Golden | Evaluada en validation y test | En Golden test limpio el CER quedó en 10,92 % y el WER subió de 39,77 % a 44,32 %. Con ruido blanco a 5 dB el CER bajó a 18,21 % desde 20,31 %. |
| TTS MMS-VITS original | Evaluado en Golden validation | Comparación pareada con grabaciones humanas usando MMS ASR como juez. Quedan pendientes las valoraciones de oyentes. |
| Ajuste de VITS | Piloto de un paso en la RTX 3090 | El piloto v2 completó las etapas de síntesis base, ajuste corto, evaluación y panel ciego según el registro recuperado en la workstation. Los planes de 10 y 15 épocas siguen pendientes. |
| XLS-R 300M | Evaluado en Golden validation | Se extrajeron 27 vectores de 1 024 dimensiones y se inspeccionaron sus vecinos. |
| Cascada español → Collao | Evaluada mediante A/B | El chrF++ pasó de 29,11 con texto español de referencia a 27,19 con español transcrito desde audio. |
| Omnilingual ASR CTC/LLM v2 | Piloto de instalación, inferencia pendiente | La versión v5 corrige la incompatibilidad de PyArrow observada en v4. Sus dependencias resolvieron para Ubuntu y CUDA 12.8. Aún falta el resultado de inferencia en la RTX 3090. |
| Ruido ambiental y evaluación perceptual | Protocolo y scripts preparados | Faltan grabaciones pareadas de campo y respuestas de oyentes. |

## Datos, variantes y condiciones

### Golden médico y QuEsT

- **Golden** usa `LosQuechuas/quechua-spanish-parallel-golden@22f1b6fb4c89a25d838cf4e0cf3b79231b9b10fa`. Son 284 pares con texto y audio en Collao y español. En la rama de voz se usó como evaluación externa. El split `train` del repositorio aloja 235 filas que quedaron fuera del entrenamiento QuEsT. La validación tiene 27 filas, 69,92 segundos de Collao y 10/17 clips de B01/B02. El test tiene 22 filas, cerca de un minuto, 20 textos únicos tras normalización y 9/13 clips de B01/B02. Las mismas dos voces aparecen en ambos splits. Golden test mide transferencia de corpus y dominio con dos voces representadas. La estimación de generalización a nuevos hablantes requiere más voces.
- **QuEsT** usa `VoiceProfiler/QuEsT@5601b5ffd9b4e244db60bee4129d6d3c745da7fa`. La auditoría encontró 495 WAV en la sección quechua, de los cuales 484 se emparejaron con texto. Había 138 grupos de frases compartidos entre voces. Se reservaron simultáneamente hablantes y grupos de frases por split. Salieron 336 WAV y quedaron fuera 148 ejemplos emparejados para evitar cruces, además de los 11 WAV sin emparejar. La preparación verificó archivos, duraciones, frecuencias y huellas PCM duplicadas entre splits. [Auditoría](../preprocessing/scripts/audit_quest_collao.py) · [Preparación](../preprocessing/scripts/prepare_quest_audio.py)
- **Códigos de idioma**. `quz` identifica el Collao en MMS STT y TTS. Omnilingual LLM usa `quz_Latn`. En NLLB el proyecto emplea `quy_Latn`, código de Ayacucho/Chanka, como aproximación técnica para traducir textos Collao. Whisper usa el anclaje de decodificación español con el que se ajustó el checkpoint del proyecto. [Idiomas de Omnilingual](https://github.com/facebookresearch/omnilingual-asr/blob/main/src/omnilingual_asr/models/wav2vec2_llama/lang_ids.py) · [Historial NLLB](translation-results.md)

| QuEsT | Clips | Duración | Voces | Uso |
| --- | ---: | ---: | --- | --- |
| Train | 259 | 21,229 min | 4 | Ajuste de MMS y preparación de una voz para VITS |
| Validation | 39 | 2,768 min | 1, s03 | Selección del adaptador MMS |
| Test | 38 | 4,425 min | 1, s05 | Evaluación del adaptador congelado |

Los WAV QuEsT preparados conservan los 48 kHz originales. La evaluación STT decodifica a mono y 16 kHz. Las 38 frases de QuEsT test provienen de una sola voz reservada, por lo que la mejora en ese split es evidencia de transferencia a esa voz y a esos textos.

### Métricas y reproducibilidad

- **WER/CER estrictos** conservan el apóstrofo de las consonantes glotalizadas. Se normaliza Unicode, caja, variantes tipográficas del apóstrofo, puntuación restante y espacios. Los scripts también exportan la variante convencional que elimina puntuación. Las tablas de voz de este documento usan WER/CER estrictos en porcentaje, salvo que se indique lo contrario. WER puede exceder 100 % si hay suficientes inserciones.
- **Ruido sintético**. En cada condición se añade ruido blanco con semilla 42, a 15 o 5 dB SNR, sobre los mismos clips y en el mismo orden. La escala del audio mezclado preserva el SNR y evita saturación. El ruido de calle, sala o micrófono queda para un conjunto independiente.
- **Diferencias pareadas**. Se comparan las hipótesis de ambos modelos sobre cada ID con la misma referencia. El intervalo de CER se estima con 2 000 remuestreos de clips, semilla 2026. La unidad del remuestreo es el clip, incluso cuando dos clips comparten frase. Los intervalos describen variación dentro de esta muestra y deben leerse con cautela por el número de voces.
- **Entorno de la primera batería**. Ubuntu 22.04 bajo WSL, RTX 3090, PyTorch `2.14.1+cu130`, Transformers `5.27.1`, Datasets `5.2.0`, jiwer `4.0.0` y SacreBLEU `2.6.0`. Hugging Face aportó acceso a los datos y pesos. La inferencia y el ajuste se ejecutaron en la workstation.

## 1. STT base y ruido blanco

Se comprobó la descarga, CUDA y la generación de métricas con tres clips de Golden validation por modelo. Ese piloto dio WER/CER convencional de 100,00/34,55 para Whisper y 185,71/58,18 para MMS. El tamaño de la muestra lo vuelve útil como verificación operativa. La comparación que sigue usa los 27 clips completos.

| Condición | Whisper WER / CER | MMS-`quz` WER / CER |
| --- | ---: | ---: |
| Limpio | 83,87 / 20,15 | 49,46 / 13,02 |
| Ruido blanco 15 dB | 90,32 / 22,40 | 51,61 / 14,39 |
| Ruido blanco 5 dB | 98,92 / 31,41 | 66,67 / 20,15 |

En limpio MMS puntuó 109,68/37,66 en B01 frente a 19,35/2,50 en B02. Whisper obtuvo 93,55/34,31 en B01 y 79,03/14,11 en B02. MMS ganó en el agregado, con una fuerte diferencia entre voces y una desventaja frente a Whisper en B01. No se verificó la exposición previa de Whisper a textos o grabaciones de Golden. [Evaluador STT](../evaluation/eval_stt.py) · [Batería de validación](../evaluation/run_collao_experiments.py)

## 2. Auditoría acústica, de referencias y embeddings

XLS-R 300M produjo un vector por clip mediante media temporal de su última capa y normalización por norma. La búsqueda por coseno recuperó un vecino de la misma voz en 20/27 casos, 5/10 para B01 y 15/17 para B02. Las medianas de nivel RMS fueron 0,0591 y 0,0606, respectivamente. En esta muestra el porcentaje de muestras cerca de saturación fue 0 en los 27 clips. Estos resultados sirven para orientar la escucha y el muestreo. Con dos voces y frases repetidas hay poca base para atribuir los vecinos a identidad de hablante, pronunciación o micrófono.

La revisión manual confirmó que dos IDs iniciales corresponden a la misma frase, que la referencia del clip terminado en `265` era válida y que la del clip terminado en `188` contenía una glosa de parentesco que no se pronunciaba. Al retirar la glosa en una comprobación local, el WER agregado se mantuvo y bajó el CER. Las tablas automáticas conservan las referencias originales de la revisión fijada. El panel nuevo deduplica frases y excluye ese ítem anotado, y registra los descartes. [Evaluación de voz y embeddings](../evaluation/eval_collao_voices.py) · [Constructor del panel](../evaluation/build_collao_listening.py)

## 3. Adaptación de MMS con QuEsT

El ajuste parte de MMS-`quz` y entrena los 2 202 408 parámetros del adaptador de idioma y la cabeza CTC, de 964 699 816 parámetros totales. La RTX 3090 usó autocast BF16, semilla 42, AdamW, lotes de 2 y LR de `1e-4` en la corrida principal. Golden quedó fuera del ajuste y de la selección del checkpoint.

### Etiquetas y presupuesto igualado

El primer piloto conservó las transcripciones originales. El vocabulario CTC admitió 204 de los 259 clips y completó 102 actualizaciones en una época. En QuEsT validation el WER estricto pasó de 57,51 a 58,03 y el CER de 11,92 a 11,80. El piloto mostró que los caracteres fuera de vocabulario estaban reduciendo el corpus utilizable.

La política `quest` cambió `ń` a `ñ` y el acento suelto `´` por un apóstrofo en las etiquetas de entrenamiento de ese corpus. Se modificaron 55 transcripciones y quedaron 258 clips utilizables. El clip restante contenía un numeral incompatible con la etiqueta CTC. Se mantuvieron las referencias de evaluación y se compararon tres configuraciones con el mismo presupuesto de 102 actualizaciones y 204 clips vistos.

| Configuración | Clips elegibles | LR | WER / CER validation | Δ CER vs. MMS base, IC 95 % |
| --- | ---: | ---: | ---: | --- |
| Etiquetas originales | 204 | `1e-4` | 55,96 / 11,74 | −0,19 pp [−1,25; +0,89] |
| Ortografía corregida | 258 | `1e-4` | 57,51 / 11,30 | −0,62 pp [−1,47; +0,12] |
| Ortografía corregida, LR menor | 258 | `3e-5` | 63,21 / 12,23 | +0,31 pp [−0,54; +1,11] |

El piloto inicial y la ablación son corridas distintas. La corrección amplió la cobertura y dio el menor CER de la ablación, mientras que las etiquetas originales dieron el menor WER. La comparación pareada de CER entre corregidas y originales dio −0,44 pp [−1,32; +0,37]. Ambas configuraciones ven clips distintos bajo el mismo presupuesto y los intervalos incluyen cero. [Entrenador](../evaluation/train_mms_collao.py) · [Ablación](../evaluation/run_mms_ablation.py)

### Curva de 10 épocas y QuEsT test

Con la política corregida se recorrieron los 258 clips por época en 129 actualizaciones. La selección se hizo por CER estricto en los 39 clips de QuEsT validation.

| Época | Actualizaciones acumuladas | WER | CER |
| ---: | ---: | ---: | ---: |
| 0, MMS original | 0 | 57,51 | 11,92 |
| 1 | 129 | 56,99 | 11,74 |
| 2 | 258 | 53,37 | 11,17 |
| 3 | 387 | 50,26 | 10,61 |
| 4 | 516 | 50,26 | 10,30 |
| 5 | 645 | 50,26 | 10,55 |
| 6 | 774 | 50,26 | 10,36 |
| **7, elegida** | **903** | **47,67** | **10,17** |
| 8 | 1 032 | 48,19 | 10,24 |
| 9 | 1 161 | 49,22 | 10,49 |
| 10 | 1 290 | 49,22 | 10,24 |

La pérdida media de entrenamiento bajó de 1,0854 en la época 1 a 0,1155 en la 10. La mejora en validación se estabilizó desde la época 7. Sobre los 38 clips de QuEsT test, el adaptador seleccionado redujo WER **81,82 → 65,55 %** y CER **15,59 → 11,70 %**, diferencias de −16,27 y −3,89 pp. El CER de test es sustancialmente menor con el ajuste, aunque el WER residual sigue siendo alto.

## 4. Transferencia a Golden

La revisión de solapamiento normalizado encontró cero coincidencias textuales exactas entre QuEsT train y Golden validation/test para esta corrida. El adaptador evaluado corresponde a la época 7 y tiene SHA-256 `cb66f1549ec3c35068736f4fb55415cb90c049f9bda8ca1ae6c3ced186609b87`. [Evaluación de transferencia](../evaluation/eval_mms_transfer.py) · [Corrida final](../infra/run_stt_final.sh)

### Golden validation, 27 clips

| Voz | n | MMS original WER / CER | Adaptador WER / CER |
| --- | ---: | ---: | ---: |
| Total | 27 | 49,46 / 13,02 | 40,86 / 11,39 |
| B01 | 10 | 109,68 / 37,66 | 87,10 / 31,80 |
| B02 | 17 | 19,35 / 2,50 | 17,74 / 2,68 |

El cambio global pareado de CER fue −1,63 pp, IC 95 % [−4,07; +0,35]. B01 concentró la mejora de CER. En B02 se observó una reducción de WER y un pequeño aumento de CER.

### Golden test, 22 clips

| Condición | MMS original WER / CER | Adaptador WER / CER | Δ CER pareado, IC 95 % |
| --- | ---: | ---: | --- |
| Limpio | 39,77 / 10,92 | 44,32 / 10,92 | 0,00 pp [−1,81; +1,62] |
| Ruido blanco 15 dB | 45,45 / 12,89 | 44,32 / 11,90 | −0,98 pp [−3,02; +0,99] |
| Ruido blanco 5 dB | 73,86 / 20,31 | 70,45 / 18,21 | −2,10 pp [−4,26; 0,00] |

El cambio pareado se calcula antes de redondear, de ahí la diferencia de 0,01 pp al restar los CER mostrados a 15 dB. En limpio, B01 mantuvo WER en 73,53 % y bajó CER de 23,26 a 20,93 %. B02 subió en WER de 18,52 a 25,93 % y en CER de 3,95 a 5,26 %. En conjunto el WER limpio pasó de 35 a 39 ediciones sobre 88 palabras y el CER se mantuvo en 78 ediciones. El MMS original queda como referencia para habla limpia. El adaptador merece validación adicional para ruido, con más voces y audio real antes de tomar una decisión de despliegue.

## 5. TTS y escucha humana

Para cada uno de los 27 textos de Golden validation se comparó la grabación humana con la síntesis de `facebook/mms-tts-quz` usando semilla 42. Se transcribieron ambos WAV con el mismo MMS-`quz` original y se usó la misma referencia textual para el WER y CER. El juez automático aproxima la inteligibilidad respecto a su propio vocabulario, entrenamiento y errores. La naturalidad, prosodia, pronunciación y preferencia requieren oyentes de Collao.

| Voz de la referencia | n | Grabación humana WER / CER | Síntesis WER / CER |
| --- | ---: | ---: | ---: |
| Total | 27 | 49,46 / 13,02 | 48,39 / 8,01 |
| B01 | 10 | 109,68 / 37,66 | 74,19 / 13,39 |
| B02 | 17 | 19,35 / 2,50 | 35,48 / 5,71 |

El juez entendió mejor los sintéticos de las frases de B01 y entendió peor los de B02. B01 y B02 identifican la voz de la grabación original asociada a cada texto. La síntesis original usa una sola voz propia del modelo. La aparente mejora agregada del sistema automático puede depender de las condiciones de grabación y del sesgo del juez.

El entrenamiento VITS preparado usa la voz con más ejemplos elegibles de QuEsT train, excluye coincidencias textuales con Golden validation y aplica los filtros de duración y longitud del entrenador. El plan ajusta dos modelos desde la misma base a **10 y 15 épocas**, semilla 42, LR `2e-5` y lote 2. El corpus corto y de una voz justifica un piloto, con comparación de ambas épocas y escucha antes de decidir si seguir entrenando. Si el Hub confirma que falta el discriminador original, ambos ajustes parten del mismo discriminador inicializado con semilla 42 y el manifiesto deja constancia.

El panel ciego da a cada oyente una sola versión por frase durante la transcripción. Después muestra distintas versiones del mismo texto para que elija la más y la menos natural. La clave queda con quien analiza los resultados. El script de puntuación calcula WER/CER humanos y la frecuencia de mejores y peores elecciones. El test de Golden puede usarse con el checkpoint VITS elegido después de recibir votos de validación. [Entrenamiento VITS](../evaluation/train_collao_vits.py) · [Puntuación de oyentes](../evaluation/score_collao_listening.py) · [SGILE e Interspeech](https://www.isca-archive.org/interspeech_2026/pine26_interspeech.pdf)

## 6. Cascada español → Collao y contexto de traducción

Se comparó el mismo NLLB 1.3B ajustado, cargado en Transformers FP16 en la RTX 3090, con dos entradas: texto español de referencia y la transcripción de ese audio por `openai/whisper-small`. La salida fue texto Collao y la métrica de traducción, chrF++. El resultado mide la propagación del error del reconocimiento español a la traducción.

| Golden validation | n | WER / CER español | chrF++ desde texto | chrF++ desde ASR | Δ audio − texto |
| --- | ---: | ---: | ---: | ---: | ---: |
| Total | 27 | 6,06 / 2,12 | 29,11 | 27,19 | −1,92 |
| B01 | 10 | 15,38 / 6,67 | 21,36 | 18,36 | −3,00 |
| B02 | 17 | 2,15 / 0,39 | 32,30 | 30,81 | −1,49 |

El historial de MT cubre el paso de 136 589 pares JW300 a 182 275 con textos generales de Cusco, el ajuste de NLLB 600M y 1.3B, el piloto de memoria en Colab/Kaggle, y la exportación FP16 e INT8. Por ejemplo, en la evaluación agregada de **284 filas** publicada en ese historial, NLLB 1.3B ajustado en época 2 obtuvo chrF++ 31,80 para español → quechua, frente a 28,94 de la base 1.3B. FP16 marcó 31,79 e INT8 31,53. Los tamaños y particiones difieren de la prueba de cascada de 27 clips y de la versión histórica Golden de 199 filas. [Evaluador de cascada](../evaluation/eval_audio_translation.py) · [Resultados y condiciones de MT](translation-results.md)

## 7. Pilotos de la suite y trabajo pendiente

1. El piloto de la suite identificó dos fallos de configuración. `--output-dir` se pasaba después del subcomando TTS/embeddings. Omnilingual heredaba Transformers, que pedía una versión de `huggingface-hub` incompatible con fairseq2. En v2 se corrigieron los argumentos y se aisló Omnilingual.
2. El piloto v2 llegó al panel y al final de las etapas de TTS y embeddings, pero el consolidado interpretó la lista de condiciones del panel como un mapa de condiciones STT. La opción `--report-only` de v3 permitió recuperar los informes y el paquete de escucha sin repetir entrenamiento. El manifiesto indicó que el fallo restante era `setup-omni` y que el modelo quedó bloqueado.
3. En v4 se dedicó el índice CUDA a los paquetes PyTorch. Eso permitió resolver `requests` desde PyPI y completar la instalación de Omnilingual. Falló luego la importación de PyArrow 26 con NumPy 1.26. El v5 fijó Arrow 25.0.1, NumPy 1.26.4, Datasets 4.5.0 y fairseq2 0.6. La resolución para Linux/CUDA y la lectura local de los 27 clips con esas versiones se comprobaron. Queda pendiente el pilotaje efectivo de `omniASR_LLM_1B_v2` en CUDA. [Guía de la suite](../infra/collao-suite-workstation.md) · [Compatibilidad de PyArrow](https://arrow.apache.org/docs/25.0/python/install.html)
4. Tras el piloto, la matriz prevista compara MMS hasta los presupuestos de 10 y 15 épocas con dos semillas para `1e-4` y un contraste a `3e-5` con semilla 42. También evalúa Omnilingual CTC 1B v2 y LLM 1B/3B v2 por inferencia, con los mismos clips y ruido sintético, y compara MMS-TTS base con VITS a 10 y 15 épocas mediante juez automático y escucha.
5. Una prueba de campo requiere nuevos pares de WAV de la misma persona y frase en ambiente tranquilo y con ruido ambiental. El evaluador registra métricas por condición y diferencias pareadas. La ampliación a más voces, sesiones y frases permitirá estimar hasta dónde se sostiene la mejora de MMS adaptado. [Evaluación de campo](../evaluation/eval_collao_field.py)

## Reproducción y evidencia

Desde la raíz del proyecto en WSL, con la sesión de Hugging Face activa y la [configuración del kit](../infra/experimentos-collao.md).

```bash
.venv/bin/python evaluation/run_collao_experiments.py \
  --split validation --output-dir downloads/collao-validation-replica

.venv/bin/python preprocessing/scripts/audit_quest_collao.py \
  --output-dir downloads/quest-collao-audit
.venv/bin/python preprocessing/scripts/prepare_quest_audio.py \
  --audit-dir downloads/quest-collao-audit --output-dir downloads/quest-collao-preparado

.venv/bin/python evaluation/run_mms_ablation.py \
  --dataset downloads/quest-collao-preparado --steps 102 \
  --output-dir downloads/quest-mms-ablation-replica

.venv/bin/python evaluation/train_mms_collao.py \
  --dataset downloads/quest-collao-preparado --epochs 10 --label-policy quest \
  --learning-rate 1e-4 --batch-size 2 --seed 42 \
  --output-dir downloads/quest-mms-corrected-10ep
bash infra/run_stt_final.sh downloads/stt-collao-final-replica
```

Las revisiones completas de los modelos se fijan en [el plan de la batería](../evaluation/run_collao_experiments.py). Para reproducir el informe de QuEsT test, usa `train_mms_collao.py --eval-adapter` con el archivo seleccionado. La ejecución completa deja su `run_manifest.json`, el resumen tabular, los resultados pareados, los logs y los archivos de escucha. [Suite de workstation](../infra/collao-suite-workstation.md)

| Evidencia local | Contenido |
| --- | --- |
| `collao-metricas.tar.gz` | Nueve etapas completadas de Golden validation, versiones del entorno y métricas por voz. |
| `collao-auditoria.tar.gz` | Predicciones por clip de STT y vecinos XLS-R usados para la revisión. |
| `metrics.json`, `comparison.csv`, `paired_cer.json` | Primer piloto de MMS, ablación de ortografía/LR e intervalos pareados. |
| `metrics-10ep.json`, `metricsep7.json`, `metrics-golden-transfer.json` | Curva QuEsT, evaluación de la época 7 en QuEsT test y transferencia a Golden validation. |
| `stt-collao-final.tar.gz` | Golden test emparejado con tres niveles de ruido, métricas por voz, predicciones e identificación del adaptador. |
| `collao-smoke-v2-reports.tar.gz` y `collao-smoke-v2-listening.tar.gz` | Paquetes recuperados en la workstation. El primero conserva los estados y métricas del piloto. El segundo contiene el material de escucha ciega. |

La rama conserva los scripts, las instrucciones y resultados agregados. Los archivos completos quedan en el espacio de trabajo autorizado. Las predicciones incluyen referencias del corpus privado, y el panel incluye audios humanos. Los identificadores de exclusión en algunos JSON de QuEsT también contienen nombres en el origen. El manifiesto, los participantes, los registros y el audio requieren el mismo control de acceso que sus fuentes.
