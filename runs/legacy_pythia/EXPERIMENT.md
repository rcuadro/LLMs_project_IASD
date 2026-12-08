# Estudio nocturno de speculative decoding

## Qué se revisó

El backend implementa el algoritmo 1 de Leviathan et al., incluyendo aceptación
`min(1,p(x)/q(x))`, corrección residual normalizada `max(0,p-q)`, token extra,
alineación causal y descarte de cachés de los sufijos rechazados. La baseline
usa caché KV. El fallo anterior greedy estaba relacionado con redondeo FP16;
se mantiene FP32 y el runner desactiva TF32. Eso reduce diferencias numéricas,
pero la garantía matemática es en aritmética exacta: no se promete igualdad
bit a bit para cualquier checkpoint y hardware.

La revisión incorpora tests de secuencias condicionales estocásticas (no solo
frecuencias de un token), rechazo, aceptación completa, EOS y límites de longitud.
Los tests con modelos pequeños ejercitan el mismo bucle y las mismas cachés del
backend. Antes de cada ejecución se validan también los modelos reales.

Los resultados antiguos usan 3 prompts y 3 repeticiones. Son un piloto; las
repeticiones no convierten esos 3 prompts en 9 muestras independientes. La nueva
inferencia usa artículos como unidades, intervalos de confianza y corrección
por comparaciones múltiples. No se mezclan los resultados antiguos con los nuevos.

## Pregunta y diseño fijado antes de medir

¿En qué medida γ reduce la latencia real y las llamadas secuenciales al modelo
objetivo, y cambia ese efecto con la longitud del contexto?

- Objetivo Pythia-410M y borrador Pythia-70M, revisiones locales fijadas.
- Dos dimensiones: γ en {1,2,4,8} y contexto inicial de 64 o 256 tokens.
- Baseline AR para cada artículo, contexto y repetición.
- Temperatura 1, 256 tokens nuevos, batch 1, FP32, sin entrenamiento.
- EOS se ignora en tiempos para igualar el presupuesto; su tratamiento normal
  sí se prueba en los tests.
- Una pareja de prefijos anidados por artículo de WikiText-2 raw, split train,
  de [Salesforce](https://huggingface.co/datasets/Salesforce/wikitext).
  Se usa ese split por su número de artículos distintos; no se entrena ni se
  evalúa calidad de lenguaje. Corpus, revisión, títulos e IDs quedan guardados.
- Se excluyen artículos de menos de 512 tokens y se muestrean sin reemplazo con
  semilla fija. No se extraen múltiples ventanas tratándolas como independientes.
- 6 artículos de piloto, excluidos del estudio principal; 3 repeticiones con
  semillas distintas por artículo. Cada repetición vuelve a precalcular el
  contexto (sin compartir cachés entre métodos).
- Orden aleatorio de condiciones dentro de cada bloque artículo/repetición y
  de artículos en cada repetición. Las medidas emparejadas no suponen textos
  estocásticos idénticos aunque compartan etiqueta de semilla.
- Calentamiento para ambas longitudes y todos los métodos.
- Tiempo de pared sincronizado CUDA, incluyendo prefill, muestreo y cachés;
  excluyendo carga, tokenización, decodificación a texto y escritura de métricas.
- Los prompts se pasan como IDs para garantizar longitudes exactas, evitando
  diferencias por decodificar y volver a tokenizar.

No se introduce una tercera dimensión (temperatura/precisión/modelos), en línea
con la guía: estudio pequeño, una o dos dimensiones y una o dos figuras.

## Inferencia estadística

**Estimando principal:** para cada contexto y γ, media por artículo de
`log(t_AR/t_SD)` entre repeticiones; se promedia entre artículos y se exponencia.
Es una aceleración geométrica de latencia emparejada, no un cociente de TPS
agregados. Los 3 resultados de un mismo artículo no se tratan como muestras
independientes.

**Familia confirmatoria de 12 contrastes bilaterales:** 8 aceleraciones frente a
1 y 4 interacciones de contexto (diferencia de log-aceleración 256 menos 64).
La interacción exponenciada es el cociente de aceleraciones largo/corto; mayor
que 1 favorece el contexto largo. Se usa t de una muestra sobre los contrastes
por artículo y Holm para controlar FWER a 0.05 bajo sus supuestos. No se escoge
el mejor γ a posteriori para presentarlo como una hipótesis prefijada.

**Incertidumbre:** bootstrap por artículo con 20 000 remuestreos, conservando
juntas todas las condiciones y repeticiones de cada artículo; IC percentiles con
Bonferroni para la familia completa. Se proporcionan también IC t simultáneos
para contrastar sensibilidad. Estos procedimientos dan cobertura aproximada;
la t necesita independencia entre artículos y una distribución de medias
razonablemente regular. El remuestreo no transforma este corpus en una muestra
representativa de todas las aplicaciones de LLMs.

La figura de tokens/llamada tiene IC bootstrap simultáneos para sus 8 medias;
es una métrica mecanística descriptiva, no otra familia de tests confirmatorios.
Las tasas accepted/verified y accepted/proposed son diagnósticos. No se identifican
con α del paper ni se superponen curvas teóricas no medidas.

**Potencia:** con la desviación entre artículos del piloto (cota superior unilateral
90%, supuesto normal), se estima N para detectar 5% de aceleración con potencia
80% y umbral Bonferroni conservador para 12 contrastes. El piloto tiene pocas
muestras: esta cuenta es orientativa, no certifica potencia. Las interacciones no
tienen potencia objetivo prefijada. `plan.json` guarda N requerido, N elegido y
MDE para cada aceleración. Si 8 horas no bastan, el runner lo advierte; no convierte
un resultado no significativo en prueba de ausencia de efecto. Para declarar una
mejora práctica de al menos 5%, el límite inferior del IC también debe superar 1.05.

**No se garantiza un p<0.05.** La significación depende del efecto y de la variación.
El tamaño muestral se congela después del piloto independiente según el presupuesto
de tiempo; no se mira el p-valor para detener ni ampliar el estudio. Un resultado
nulo o una ralentización son respuestas válidas a la pregunta del proyecto.

## Lanzar esta noche

Desde la raíz del proyecto, con los modelos ya descargados:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest -v test_experiment
.venv/bin/python -u run_experiment.py --output runs/overnight --hours 8
```

El piloto de `runs/overnight` ya puede estar preparado por Codex. El runner lo
reutiliza, lee su plan fijo y ejecuta solamente las mediciones pendientes. Para
calibrar otra carpeta sin iniciar el estudio principal:

```bash
.venv/bin/python -u run_experiment.py --output runs/otra_noche --hours 8 --calibrate-only
```

Para dejarlo separado de la terminal:

```bash
mkdir -p runs/overnight
nohup .venv/bin/python -u run_experiment.py --output runs/overnight --hours 8 > runs/overnight/console.log 2>&1 &
tail -f runs/overnight/console.log
```

No ejecutar el notebook ni otras cargas GPU durante las mediciones. Desactivar
la suspensión automática del equipo durante la noche. El presupuesto de 8 horas
es una estimación, no un temporizador de corte: el número de artículos queda fijo
y se completa aunque haya deriva de rendimiento. Se reserva aproximadamente 8%
del presupuesto para variabilidad y tareas auxiliares. `plan.json` indica la ETA.
Si se agota el corpus o el máximo de artículos, también puede terminar antes.

SIGINT/SIGTERM termina la generación actual y guarda el progreso. Para reanudar,
repetir exactamente el mismo comando, entorno y código. Un bloqueo exclusivo
impide dos runners sobre la misma carpeta. Los hashes de código, revisiones y
configuración se comprueban al reanudar. Usar otra carpeta si se cambia el diseño.

El análisis inferencial automático solo se ejecuta al completar el plan. Si se
pide manualmente sobre un run parcial, se etiqueta PROVISIONAL_INCOMPLETE y usa
solo artículos completos, con posible sesgo de selección por interrupción. No
interpretarlo como resultado confirmatorio final.

## Archivos y métricas

- `speculative_backend.py`: carga de modelos, AR, speculative decoding y checks.
- `experiment_data.py`: corpus fijado y muestreo sin reemplazo.
- `run_experiment.py`: piloto, planificación, bloques aleatorios, reanudación.
- `analyze_experiment.py`: inferencia y dos figuras, sin cargar modelos en GPU.
- `test_experiment.py`: tests de corrección y del análisis.

Dentro de cada carpeta de ejecución:

- `corpus.json`: prefijos tokenizados, IDs, títulos y revisión del dataset.
- `provenance.json`: entorno, hashes de scripts y configuración solicitada.
- `validation.json`: validaciones de distribuciones y modelos reales.
- `pilot.jsonl`: calibración excluida del estudio principal.
- `plan.json`: lista prefijada de artículos, duración y potencia estimadas.
- `metrics.jsonl`: un JSON por generación, guardado con flush/fsync. Tiempo,
  tokens, IDs de salida, llamadas target/draft, propuestas, verificadas,
  aceptadas, bloques rechazados, memoria GPU máxima, semilla y timestamp.
- `progress.jsonl`: avance y telemetría GPU (temperatura, memoria, uso y potencia).
- `status.json`: estado final/interrumpido.
- `summary.csv` y `summary.json`: efectos, IC y p-valores corregidos.
- `speedup.png` y `tokens.png`: las dos figuras para el informe.

Para regenerar el análisis sin GPU:

```bash
.venv/bin/python analyze_experiment.py runs/overnight
```

El notebook y `results.json` anteriores quedan como histórico: la nueva ejecución
no depende de ellos ni los sobrescribe. Los directorios `runs/` y `models/` están
excluidos de Git; conservar sus resultados para trazabilidad.

Para el informe de hasta seis páginas y la presentación de diez minutos, bastan
las dos figuras y una tabla de contrastes con IC, N y configuración. Incluir
limitaciones de hardware, corpus y motor Python, y la declaración obligatoria del
uso de Codex. No extrapolar mejoras de esta implementación a servidores optimizados.

## Plan calibrado para esta noche

El piloto real de seis artículos quedó guardado en `runs/overnight/`. Con los
tiempos medidos se fijaron **259 artículos principales**, 3 repeticiones,
**7 770 generaciones**, 256 tokens nuevos por generación y una duración total
estimada de **7.35 horas**, incluyendo el piloto ya realizado. El trabajo nocturno
pendiente será algo menor porque ese piloto se reutiliza.

El cálculo conservador del piloto requirió entre 9 y 126 artículos para detectar
una mejora del 5% en cada una de las ocho aceleraciones; se han planificado 259.
Los MDE orientativos están entre **0.89% y 3.45%** para potencia 80%. Esto depende
de que la variabilidad nocturna sea comparable a la del piloto y de los supuestos
normales usados para planificar; no es una garantía de significación. Los tests
de interacción de contexto se analizarán igualmente con corrección múltiple,
pero no se ha afirmado una potencia específica para ellos.

La ejecución principal todavía no se ha iniciado. El comando de la sección de
lanzamiento reutiliza este plan y empieza las mediciones principales. No cambiar
los scripts ni las opciones al reanudar en esta carpeta, porque la comprobación
de procedencia detectará el cambio; para otro diseño, usar otra carpeta.
