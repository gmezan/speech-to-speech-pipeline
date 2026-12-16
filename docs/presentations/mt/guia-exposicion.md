# Guía de exposición: traducción automática español ↔ quechua

16 de diciembre de 2026

## Resumen

Una exposición de unos 6 minutos sobre el módulo de traducción, con 2–3 minutos de preguntas. Mensaje central: **un solo modelo NLLB-200 de 1.3B, ajustado con LoRA, traduce en ambas direcciones; elegimos la época 2 y la servimos comprimida a 8 bits sin perder calidad.**

| Diapositiva | Tiempo | Qué debe quedar claro |
| --- | --- | --- |
| 1. Portada | 0:45 | Hoy solo hablamos de la traducción, una pieza del pipeline speech-to-speech |
| 2. Arquitectura | 2:00 | Cuatro etapas: datos, modelo, evaluación, despliegue; LoRA entrena solo 9.4M parámetros |
| 3. Resultados | 2:00 | La época 2 es la mejor en español → quechua (+2.9 chrF++) |
| 4. Despliegue | 1:30 | El modelo de 8 bits ocupa 4× menos, rinde igual y corre en CPU |
| Preguntas | 2:00–3:00 | Ver la última sección |

Términos técnicos en inglés (fine-tuning, LoRA, golden set, chrF++) se dicen tal cual; si el público no es técnico, defínelos en una frase la primera vez.

## Diapositiva 1 · Portada (0:45)

**Mensaje clave:** el módulo de traducción es un solo modelo que traduce en ambas direcciones, y es la pieza central del pipeline.

**Guion sugerido:**

> “Nuestro sistema convierte voz en español en voz en quechua, y viceversa. Tiene tres etapas: speech-to-text, traducción y text-to-speech. Hoy nos enfocamos solo en la del medio, la traducción. La resolvemos con un único modelo, NLLB-200, ajustado para español y quechua, que traduce en las dos direcciones.”

**Señala en la diapositiva:** la cadena de tres píldoras abajo; la del centro, resaltada, es la de hoy.

**Transición:** “Veamos cómo está construido, de los datos al despliegue.”

## Diapositiva 2 · Arquitectura (2:00)

**Mensaje clave:** cuatro etapas, de izquierda a derecha; con LoRA entrenamos solo 9.4M de los 1.3B parámetros.

**Guion sugerido, tarjeta por tarjeta (unos 30 s cada una):**

1. **Datos.** “Partimos de 182 275 pares de oraciones español–quechua. Tres cuartas partes son texto religioso de JW300, y un cuarto es texto general de Cusco que añadimos para diversificar el registro. Limpiamos y deduplicamos, y el test split está fijado por un hash del contenido, así que no cambia aunque el corpus crezca.”
2. **Modelo.** “Usamos NLLB-200 distilled de 1.3B parámetros. En vez de reentrenarlo entero, usamos LoRA: entrenamos solo 9.4 millones de parámetros, el 0.68% del modelo, en las proyecciones q y v de la atención, y al final los fusionamos en los pesos. NLLB no tiene código para el quechua cusqueño, así que usamos quy_Latn, la variedad más cercana. Entrenamos 3 épocas, cada una en una sesión de Kaggle con una GPU T4.”
3. **Evaluación.** “Medimos sobre un golden set clínico de 284 pares, grabado por dos hablantes y que nunca usamos para entrenar. Calculamos BLEU y chrF++ en cada dirección.”
4. **Despliegue.** “El modelo elegido se comprime a 8 bits, 1.38 GB, corre en CPU y se sirve en un playground de Gradio, encadenado con speech-to-text y text-to-speech.”

**Datos a mano:**

- LoRA: rango r=32, alpha 64, sobre q_proj y v_proj en 144 capas de atención: exactamente 9 437 184 parámetros entrenables.
- Entrenamiento: learning rate 1e-4, batch 12, longitud máxima 128 tokens, una sola GPU T4 (con dos GPU se quedó sin memoria).
- Cada época se publica como un tag en Hugging Face: gmezan/nllb-1.3b-quechua-spanish.

**Transición:** “¿Y cómo rinde? Comparamos el modelo base con las tres épocas.”

## Diapositiva 3 · Resultados (2:00)

**Mensaje clave:** la época 2 es la mejor en español → quechua, +2.9 puntos de chrF++ sobre el modelo base; en quechua → español el base queda apenas por delante.

**Cómo leer la tabla (dilo antes de los números):**

- Cada fila es un modelo; cada par de columnas, una dirección de traducción.
- **chrF++ es la métrica principal.** Compara caracteres, así que da crédito parcial a palabras quechuas largas con sufijos que están casi bien. BLEU compara palabras completas y es muy bajo en quechua (alrededor de 4), donde las diferencias pequeñas son ruido.
- Negrita = mejor valor de cada columna; la fila resaltada es la elegida.

**Guion sugerido:**

> “En español → quechua, el fine-tuning sí ayuda: la época 2 sube de 28.9 a 31.8 de chrF++, casi 3 puntos sobre el modelo base. En quechua → español, el modelo base ya escribe bien en español, y el fine-tuning le cuesta alrededor de un punto. La época 3 no mejora a la época 2, así que el entrenamiento ya se estancó y nos quedamos con la época 2.”

**Datos a mano:**

- Golden set: 284 pares, juntando sus splits train, validation y test; nadie entrena con él.
- Con 284 oraciones, diferencias menores a ~1 punto pueden ser ruido. Los +2.9 en español → quechua sí son confiables.
- Corrida en Kaggle con una T4, el 15 de diciembre de 2026, con sacrebleu.

**Transición:** “Elegido el modelo, faltaba que fuera práctico de servir.”

## Diapositiva 4 · Despliegue (1:30)

**Mensaje clave:** el modelo de 8 bits ocupa 4× menos (5.48 → 1.38 GB), mantiene los mismos scores y corre en CPU; es el que usa el playground.

**Guion sugerido:**

> “Comprimimos la época 2 de dos formas. Media precisión, float16, lo reduce a la mitad. Y 8 bits con CTranslate2 lo reduce a un cuarto: 1.38 GB. Volvimos a evaluar ambas en el golden set y todos los scores quedan a menos de 0.4 puntos del original, que es ruido: no hay pérdida de calidad medible. El modelo de 8 bits, solo en CPU, es casi tan rápido como el original en la GPU del Mac, así que podemos servirlo sin GPU. Hoy el playground lo usa por defecto y traduce una oración en medio segundo a poco más de un segundo.”

**Datos a mano:**

- Velocidad, 64 oraciones en un Mac serie M: original 7.5 frases/s (GPU), media precisión 11.4 frases/s (GPU), 8 bits 6.8 frases/s (solo CPU).
- En un Mac con GPU la opción más rápida es media precisión; 8 bits gana cuando falta memoria o no hay GPU.
- Cada variante es un tag propio en Hugging Face: `1.3b-diversified-epoch-2-fp16` y `1.3b-diversified-epoch-2-ct2-int8`.

**Cierre (siguientes pasos):**

> “La brecha real son los datos: no existen datos de entrenamiento en quechua del dominio clínico, así que cerrarla requiere recolectarlos. Un experimento barato es usar el modelo base para quechua → español, donde puntuó un poco más alto.”

**Transición:** “Con eso cerramos la parte de traducción. ¿Preguntas?”

## Preguntas probables

- **¿Por qué NLLB-200 y no un LLM general?** Es abierto, se ajusta con nuestros datos, ya trae un código de quechua (quy_Latn) y corre localmente en hardware modesto: importa para datos clínicos. No lo comparamos contra LLMs; si preguntan por eso, es trabajo pendiente.
- **¿Por qué quy_Latn si el quechua es cusqueño?** NLLB no tiene código para el quechua de Cusco–Collao; quy_Latn (Ayacucho–Chanka) es la variedad preentrenada más cercana. El fine-tuning con texto de Cusco acerca el modelo a la variedad real.
- **¿Por qué LoRA y no entrenar todo el modelo?** Entrena solo el 0.68% de los parámetros, así cabe en una GPU T4 de Kaggle; y como se fusiona al final, no agrega costo en inferencia.
- **¿Por qué no entrenan con el golden set?** Son solo 284 pares y es el único texto clínico que tenemos; si lo usáramos para entrenar, no quedaría una medida honesta fuera de dominio.
- **Un BLEU de 4, ¿no es muy bajo?** El quechua es aglutinante y BLEU castiga palabras casi correctas; además, el golden set es clínico y el entrenamiento es mayormente religioso. chrF++, alrededor de 32, refleja mejor la calidad.
- **¿Por qué no usar el modelo base para todo?** En español → quechua, la dirección médico → paciente, el base rinde 2.9 puntos de chrF++ menos. Usarlo solo para quechua → español es un experimento pendiente.
- **¿El modelo de 8 bits pierde calidad?** No de forma medible: los scores quedan a ±0.4 del original, que es ruido con 284 oraciones.
- **¿Por qué tanto texto religioso?** JW300 es el corpus paralelo español–quechua más grande disponible. Por eso añadimos un 25% de texto general de Cusco, que mejoró los resultados frente al entrenamiento solo con JW300.
- **¿Corre sin internet o en un celular?** El modelo de 8 bits corre en CPU y no necesita internet una vez descargado; en celular no está probado.
