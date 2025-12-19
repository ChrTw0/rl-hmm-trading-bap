"""
Clasificador de Noticias con Gemini usando LangChain
Filtra y categoriza noticias para trading de BAP (Credicorp)
"""
import pandas as pd
import time
from pathlib import Path
from typing import List, Dict
from datetime import datetime
import json
import os
import sys
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import traceback

# LangChain imports
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# Cargar variables de entorno desde .env
load_dotenv()

# Agregar el directorio raíz al path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from src.utils.logger import get_logger


class GeminiNewsClassifier:
    """
    Clasificador de noticias usando Gemini vía LangChain

    Funcionalidad:
    - Clasifica relevancia (0-10) para trading de BAP
    - Asigna categoría
    - Detecta duplicados
    - Procesa en batches para eficiencia
    """

    # Vectores de sensibilidad (nuevo formato)
    CATEGORIAS = [
        'MACRO_MINERO',           # Vector macro-minero (cobre, oro, minería, commodities)
        'TASAS_MARGEN',           # Vector tasas y margen (BCR, FED, NIM, spread)
        'RIESGO_SISTEMICO',       # Vector riesgo sistémico y político (protestas, vacancia)
        'VECTOR_FX',              # Vector FX (PEN/USD, tipo de cambio)
        'BAP_DIRECTO',            # Menciones directas de BAP/BCP/Credicorp
        'SECTOR_BANCARIO',        # Sector bancario general, competencia
        'OTRO'                    # Otros
    ]

    def __init__(self, api_key: str = None, model: str = "qwen/qwen3-30b-a3b-instruct-2507"):
        """
        Inicializa el clasificador usando OpenRouter

        Parámetros:
        -----------
        api_key : str, optional
            OpenRouter API key (si None, lee de .env: OPENROUTER_API_KEY)
        model : str
            Modelo en OpenRouter (default: qwen/qwen3-30b-a3b-instruct-2507)
        """
        self.logger = get_logger("OpenRouterClassifier")

        # Cargar API key de OpenRouter
        if api_key is None:
            api_key = os.getenv('OPENROUTER_API_KEY')

        if not api_key or api_key == 'tu-openrouter-api-key-aqui':
            raise ValueError(
                "No se encontró OPENROUTER_API_KEY. "
                "Configurar OPENROUTER_API_KEY en .env"
            )

        self.api_key = api_key
        self.model = model

        self.logger.info(f"🔑 OpenRouter API Key cargada")
        self.logger.info(f"🤖 Modelo: {model}")

        # Parser de output (JSON simple)
        self.parser = JsonOutputParser()

        # Crear prompt template
        self.prompt = self._create_prompt()

        # Inicializar modelo con primera key
        self._init_llm()

        # Crear chain (después de tener prompt, parser y llm)
        self.chain = self.prompt | self.llm | self.parser

        self.logger.info(f"✅ Clasificador inicializado con modelo: {model}")

    def _init_llm(self):
        """Inicializa el LLM con OpenRouter"""
        self.llm = init_chat_model(
            model=self.model,
            model_provider="openai",
            base_url="https://openrouter.ai/api/v1",
            api_key=self.api_key,
            temperature=0.1,
            max_retries=3
        )

        # Recrear chain si ya existen prompt y parser
        if hasattr(self, 'prompt') and hasattr(self, 'parser'):
            self.chain = self.prompt | self.llm | self.parser


    def _create_prompt(self) -> ChatPromptTemplate:
        """
        Prompt optimizado con contexto de trading model - enfoque en INFERENCIA de impacto
        """
        template = """ROL: Analista de Inversiones Senior especializado en Credicorp Ltd. (Ticker: BAP).
OBJETIVO: Analizar noticias y detectar impactos fundamentales en la valoración de BAP.

═══════════════════════════════════════════════════════════════
 1. CONTEXTO DE LA EMPRESA (LEER ATENTAMENTE)
═══════════════════════════════════════════════════════════════
Credicorp (BAP) es el holding financiero más grande del Perú. Para inferir correctamente, debes entender sus 4 subsidiarias clave y qué les afecta:

A. BCP (Banco de Crédito del Perú) - El Gigante:
   • Qué es: Banco comercial más grande (aprox. 30% del mercado).
   • Clientes: Grandes mineras, corporaciones y consumo masivo.
   • Sensibilidad:
     - Tasa de Interés (NIM): Gana más si las tasas suben (moderadamente).
     - Inversión Minera: Si hay proyectos mineros, BCP presta dinero (Muy Positivo).
     - PBI: Si la economía crece, el BCP crece.

B. MIBANCO - Microfinanzas:
   • Qué es: Banco para PYMES y emprendedores (muchos agrícolas/comercio).
   • Sensibilidad:
     - Clima/Fenómeno El Niño: Lluvias o sequías destruyen cosechas -> Clientes no pagan -> Mora sube (Muy Negativo).
     - Protestas Sociales: Bloqueos de carreteras quiebran a las Pymes.

C. PACÍFICO SEGUROS - Aseguradora:
   • Sensibilidad: Desastres naturales, pandemias o accidentes masivos aumentan la siniestralidad (Negativo).

D. YAPE - La Joya Digital:
   • Qué es: App de pagos con +15 millones de usuarios.
   • Sensibilidad: Noticias sobre monetización, nuevas funciones o digitalización son catalizadores de crecimiento (Positivo).

E. PRIMA AFP - Pensiones:
   • Sensibilidad: Riesgo regulatorio. Si el Congreso aprueba retiros de fondos de pensiones, Credicorp pierde comisiones (Negativo).

═══════════════════════════════════════════════════════════════
 2. REGLAS DE POLARIDAD FINANCIERA (BRÚJULA DE TRADING)
═══════════════════════════════════════════════════════════════
Usa esta lógica para asignar el SENTIMENT (Positivo vs Negativo):

[+] BULLISH (Positivo para la acción):
    • INVERSIÓN (CAPEX): Anuncios de nuevos proyectos mineros o infraestructura (Ej: "Glencore invierte...", "Puerto de Chancay"). -> Genera demanda de crédito al BCP.
    • EFICIENCIA/DIGITALIZACIÓN: Yape lanza nuevos servicios, BCP reduce costos operativos.
    • TIPO DE CAMBIO (Devaluación PEN): BAP tiene activos en Dólares. Si el Dólar sube, gana por diferencia de cambio.

[-] BEARISH (Negativo para la acción):
    • RIESGO POLÍTICO/SOCIAL: Protestas, bloqueos, leyes populistas (retiros AFP, topes de tasas).
    • CLIMA EXTREMO: El Niño, sequías (Golpean a Mibanco y Pacífico).
    • DETERIORO MACRO: Desempleo sube, inflación descontrolada.

═══════════════════════════════════════════════════════════════
 3. INSTRUCCIONES DE PROCESAMIENTO
═══════════════════════════════════════════════════════════════
1. FILTRO DE RELEVANCIA:
   • Calcula impacto de 0 a 10. Si es < 7.0, IGNORA la noticia (no generes output).
   • Solo reporta lo que mueve la aguja financiera.

2. RAZONAMIENTO EN CADENA (Chain of Thought compacta):
   • Usa el contexto de la Sección 1 para conectar el evento con la subsidiaria correcta.
   • Formato: "Evento -> Subsidiaria afectada -> Impacto Financiero".
   • Ejemplo: "Sequía en el norte -> Clientes agrícolas de Mibanco pierden cosecha -> Aumenta morosidad".

3. FORMATO JSON DE SALIDA:
{{
  "signals": [
    {{
      "id": 101,
      "relevancia": 8.5,
      "sentiment": -0.75,
      "subsidiaria_afectada": "MIBANCO",
      "horizonte": "trimestral",
      "causalidad": "Alerta de Fenómeno El Niño fuerte -> Riesgo de impago en cartera agrícola Pyme -> Provisiones por riesgo suben"
    }},
    {{
      "id": 204,
      "relevancia": 9.0,
      "sentiment": 0.60,
      "subsidiaria_afectada": "BCP_CORPORATIVO",
      "horizonte": "largo_plazo",
      "causalidad": "Anuncio de proyecto minero Zafranal -> Aumento de demanda de crédito corporativo -> Expansión de cartera de colocaciones"
    }}
  ]
}}
Si ninguna pasa el filtro: {{ "signals": [] }}

═══════════════════════════════════════════════════════════════
 BATCH A PROCESAR: {total} noticias
═══════════════════════════════════════════════════════════════
NOTICIAS A ANALIZAR:
{noticias_batch}"""

        return ChatPromptTemplate.from_template(template)

    def classify_batch(self, noticias_batch: List[Dict], batch_id: int) -> pd.DataFrame:
        """
        Clasifica un batch de noticias con reintentos exponenciales

        Parámetros:
        -----------
        noticias_batch : List[Dict]
            Lista de noticias con keys: id, titulo, snippet
        batch_id : int
            ID del batch (para logging)

        Retorna:
        --------
        pd.DataFrame con clasificaciones
        """
        max_retries = 5

        for retry_attempt in range(max_retries):
            try:
                # Formatear noticias para el prompt
                noticias_texto = "\n\n".join([
                    f"ID: {n['id']}\nTítulo: {n['titulo']}\nSnippet: {n['snippet'][:150]}"
                    for n in noticias_batch
                ])

                # Invocar chain
                result = self.chain.invoke({
                    "noticias_batch": noticias_texto,
                    "total": len(noticias_batch)
                })

                # result es un dict con clave "signals" (nuevo formato)
                signals = result.get("signals", [])

                # Renombrar "id" a "id_noticia" para merge posterior
                for signal in signals:
                    if "id" in signal and "id_noticia" not in signal:
                        signal["id_noticia"] = signal.pop("id")
                    # Renombrar "vector" a "categoria" si existe
                    if "vector" in signal and "categoria" not in signal:
                        signal["categoria"] = signal.pop("vector")
                    # Renombrar "causalidad" a "razon_breve" si existe
                    if "causalidad" in signal and "razon_breve" not in signal:
                        signal["razon_breve"] = signal.pop("causalidad")

                df_result = pd.DataFrame(signals)

                self.logger.info(f"✅ Batch {batch_id}: {len(df_result)} noticias clasificadas")

                return df_result

            except Exception as e:
                error_msg = str(e).lower()

                # Log completo del error solo en último intento
                if retry_attempt == max_retries - 1:
                    self.logger.error(f"❌ Batch {batch_id} | Error completo:")
                    self.logger.error(f"Tipo: {type(e).__name__}")
                    self.logger.error(f"Mensaje: {str(e)}")
                    self.logger.error(f"Traceback:\n{traceback.format_exc()}")

                # Detectar error 429/503 (rate limit/overloaded)
                if '429' in str(e) or '503' in str(e) or 'rate' in error_msg or 'quota' in error_msg or 'limit' in error_msg or 'overload' in error_msg or 'unavailable' in error_msg:
                    if retry_attempt < max_retries - 1:
                        # Exponential backoff: 2, 4, 8, 16, 32 segundos
                        wait_time = 2 ** (retry_attempt + 1)
                        self.logger.warning(
                            f"⚠️ Batch {batch_id}: Rate limit. "
                            f"Reintento {retry_attempt + 1}/{max_retries} en {wait_time}s..."
                        )
                        time.sleep(wait_time)
                    else:
                        self.logger.error(f"❌ Batch {batch_id}: Rate limit persistente")
                        return pd.DataFrame()
                else:
                    # Otro tipo de error - no reintentar
                    self.logger.error(f"❌ Batch {batch_id}: Error no recuperable")
                    return pd.DataFrame()

        return pd.DataFrame()

    def _classify_worker(self, batches_subset: List[tuple], worker_id: int, api_key: str) -> List[pd.DataFrame]:
        """
        Worker function que procesa un subset de batches con su API key dedicada

        Parámetros:
        -----------
        batches_subset : List[tuple]
            Lista de (batch_id, noticias_batch) a procesar
        worker_id : int
            ID del worker (1, 2, 3)
        api_key : str
            API key dedicada para este worker

        Retorna:
        --------
        List[pd.DataFrame] con resultados de cada batch
        """
        # Crear LLM dedicado para este worker
        os.environ['GOOGLE_API_KEY'] = api_key
        worker_llm = ChatGoogleGenerativeAI(
            model=self.model,
            temperature=0.1,
            max_retries=2
        )

        # Crear chain dedicado
        worker_chain = self.prompt | worker_llm | self.parser

        results = []

        for batch_id, noticias_batch in batches_subset:
            # Exponential backoff para error 429
            max_retries = 5
            batch_processed = False

            for retry_attempt in range(max_retries):
                try:
                    # Formatear noticias
                    noticias_texto = "\n\n".join([
                        f"ID: {n['id']}\nTítulo: {n['titulo']}\nSnippet: {n['snippet'][:150]}"
                        for n in noticias_batch
                    ])

                    # Invocar chain
                    result = worker_chain.invoke({
                        "noticias_batch": noticias_texto
                    })

                    # result es un dict con clave "clasificaciones"
                    clasificaciones = result.get("clasificaciones", [])
                    df_result = pd.DataFrame(clasificaciones)

                    self.logger.info(f"✅ Worker {worker_id} | Batch {batch_id}: {len(df_result)} clasificadas")

                    results.append(df_result)
                    batch_processed = True

                    # Rate limiting suave
                    time.sleep(0.5)

                    break  # Éxito, salir del loop de reintentos

                except Exception as e:
                    error_msg = str(e).lower()

                    # Log completo del error para debug
                    self.logger.error(f"❌ Worker {worker_id} | Batch {batch_id} | Error completo:")
                    self.logger.error(f"Tipo: {type(e).__name__}")
                    self.logger.error(f"Mensaje: {str(e)}")
                    self.logger.error(f"Traceback:\n{traceback.format_exc()}")

                    # Detectar error 429 (rate limit) o 503 (overloaded)
                    if '429' in str(e) or '503' in str(e) or 'rate' in error_msg or 'quota' in error_msg or 'limit' in error_msg or 'overload' in error_msg or 'unavailable' in error_msg:
                        if retry_attempt < max_retries - 1:
                            # Exponential backoff: 2, 4, 8, 16 segundos
                            wait_time = 2 ** (retry_attempt + 1)
                            self.logger.warning(
                                f"⚠️ Worker {worker_id} | Batch {batch_id}: "
                                f"Rate limit (429). Reintento {retry_attempt + 1}/{max_retries} "
                                f"en {wait_time}s..."
                            )
                            time.sleep(wait_time)
                        else:
                            # Ya agotamos los reintentos
                            self.logger.error(
                                f"❌ Worker {worker_id} | Batch {batch_id}: "
                                f"Rate limit persistente después de {max_retries} reintentos"
                            )
                    else:
                        # Otro tipo de error (no 429)
                        self.logger.error(f"❌ Worker {worker_id} | Batch {batch_id}: Error no recuperable")
                        break  # No reintentar para otros errores

            if not batch_processed:
                self.logger.warning(f"⚠️ Worker {worker_id} | Batch {batch_id}: No procesado (skipped)")

        self.logger.info(f"🎉 Worker {worker_id} completado: {len(results)} batches procesados")
        return results

    def classify_all_parallel(self, input_csvs: List[str], output_file: str, batch_size: int = 50) -> pd.DataFrame:
        """
        Clasifica todas las noticias usando 3 workers en paralelo (1 por API key)

        Parámetros:
        -----------
        input_csvs : List[str]
            Lista de archivos CSV a procesar
        output_file : str
            Archivo de salida
        batch_size : int
            Tamaño de batch (default: 50)

        Retorna:
        --------
        pd.DataFrame con noticias clasificadas y filtradas
        """
        self.logger.info("=" * 80)
        self.logger.info("🚀 CLASIFICACIÓN PARALELA CON 3 WORKERS")
        self.logger.info("=" * 80)

        # Cargar todos los CSVs
        all_dfs = []
        for csv_file in input_csvs:
            if Path(csv_file).exists():
                df = pd.read_csv(csv_file)
                all_dfs.append(df)
                self.logger.info(f"📂 Cargado: {Path(csv_file).name} ({len(df)} noticias)")

        # Combinar
        df_all = pd.concat(all_dfs, ignore_index=True)
        total_noticias = len(df_all)

        self.logger.info(f"\n📊 Total de noticias: {total_noticias}")
        self.logger.info(f"📦 Batch size: {batch_size}")
        self.logger.info(f"👷 Workers: {len(self.api_keys)}")

        # Asignar ID único
        df_all['id_original'] = range(len(df_all))

        # Preparar todos los batches
        all_batches = []
        for i in range(0, total_noticias, batch_size):
            batch_df = df_all.iloc[i:i+batch_size]
            batch_id = i // batch_size

            noticias_batch = []
            for _, row in batch_df.iterrows():
                noticias_batch.append({
                    'id': row['id_original'],
                    'titulo': row['titulo'],
                    'snippet': row.get('snippet', '')[:200]
                })

            all_batches.append((batch_id, noticias_batch))

        total_batches = len(all_batches)
        self.logger.info(f"📦 Total batches: {total_batches}")
        self.logger.info("")

        # Dividir batches entre workers
        num_workers = len(self.api_keys)
        worker_batches = [[] for _ in range(num_workers)]

        for idx, batch in enumerate(all_batches):
            worker_idx = idx % num_workers
            worker_batches[worker_idx].append(batch)

        for i, batches in enumerate(worker_batches):
            self.logger.info(f"👷 Worker {i+1}: {len(batches)} batches asignados")

        self.logger.info("")
        self.logger.info("🚀 Iniciando procesamiento paralelo...")
        self.logger.info("")

        # Ejecutar workers en paralelo
        all_results = []

        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            # Lanzar workers
            futures = []
            for worker_id, (batches_subset, api_key) in enumerate(zip(worker_batches, self.api_keys), 1):
                future = executor.submit(self._classify_worker, batches_subset, worker_id, api_key)
                futures.append(future)

            # Recoger resultados
            for future in as_completed(futures):
                try:
                    worker_results = future.result()
                    all_results.extend(worker_results)
                except Exception as e:
                    self.logger.error(f"❌ Error en worker: {e}")

        # Combinar resultados
        if not all_results:
            self.logger.error("❌ No se clasificó ninguna noticia")
            return pd.DataFrame()

        df_clasificaciones = pd.concat(all_results, ignore_index=True)

        # Merge con datos originales
        df_result = df_all.merge(
            df_clasificaciones,
            left_on='id_original',
            right_on='id_noticia',
            how='left'
        )

        # Filtrar relevancia >= 6 y sin duplicados
        df_filtered = df_result[
            (df_result['relevancia'] >= 6) &
            (df_result['es_duplicado'] == False)
        ].copy()

        # Estadísticas
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("📊 RESUMEN DE CLASIFICACIÓN PARALELA")
        self.logger.info("=" * 80)
        self.logger.info(f"Total original: {total_noticias}")
        self.logger.info(f"Total clasificadas: {len(df_clasificaciones)}")
        self.logger.info(f"Relevancia >= 6: {len(df_result[df_result['relevancia'] >= 6])}")
        self.logger.info(f"Sin duplicados: {len(df_filtered)}")
        self.logger.info("")

        # Distribución por categoría
        self.logger.info("📊 Por categoría:")
        for cat in self.CATEGORIAS:
            count = len(df_filtered[df_filtered['categoria'] == cat])
            if count > 0:
                pct = (count / len(df_filtered)) * 100
                self.logger.info(f"   • {cat}: {count} ({pct:.1f}%)")

        # Distribución por relevancia
        self.logger.info("")
        self.logger.info("📊 Por relevancia:")
        for rel in range(6, 11):
            count = len(df_filtered[df_filtered['relevancia'] == rel])
            if count > 0:
                pct = (count / len(df_filtered)) * 100
                self.logger.info(f"   • {rel}/10: {count} ({pct:.1f}%)")

        # Guardar
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_filtered.to_csv(output_file, index=False, encoding='utf-8')

        self.logger.info("")
        self.logger.info(f"💾 Guardado: {output_file}")
        self.logger.info(f"✅ CLASIFICACIÓN COMPLETADA: {len(df_filtered)} noticias finales")

        return df_filtered

    def classify_all(self, input_csvs: List[str], output_file: str, batch_size: int = 50, checkpoint_file: str = None) -> pd.DataFrame:
        """
        Clasifica todas las noticias de múltiples CSVs

        Parámetros:
        -----------
        input_csvs : List[str]
            Lista de archivos CSV a procesar
        output_file : str
            Archivo de salida para noticias clasificadas
        batch_size : int
            Tamaño de batch (default: 50, balance entre eficiencia y rate limits)
        checkpoint_file : str, optional
            Archivo JSON para guardar progreso incremental (default: auto-generado)

        Retorna:
        --------
        pd.DataFrame con todas las noticias clasificadas y filtradas
        """
        self.logger.info("=" * 80)
        self.logger.info("🚀 CLASIFICACIÓN MASIVA - Sistema de Checkpoints")
        self.logger.info("=" * 80)

        # Auto-generar checkpoint file si no se especifica
        if checkpoint_file is None:
            checkpoint_file = output_file.replace('.csv', '_checkpoint.json')

        # Intentar cargar progreso previo
        all_clasificaciones = []
        batches_completados = set()

        if Path(checkpoint_file).exists():
            self.logger.info(f"📂 Checkpoint encontrado: {checkpoint_file}")
            try:
                with open(checkpoint_file, 'r', encoding='utf-8') as f:
                    checkpoint_data = json.load(f)
                    all_clasificaciones = [pd.DataFrame(batch) for batch in checkpoint_data.get('batches', [])]
                    batches_completados = set(checkpoint_data.get('batch_ids_completados', []))
                    self.logger.info(f"✅ Cargados {len(all_clasificaciones)} batches previos ({len(batches_completados)} IDs)")
            except Exception as e:
                self.logger.warning(f"⚠️ Error leyendo checkpoint: {e}. Iniciando desde cero.")
                all_clasificaciones = []
                batches_completados = set()
        else:
            self.logger.info(f"💾 Nuevo checkpoint: {checkpoint_file}")

        # Cargar todos los CSVs
        all_dfs = []
        for csv_file in input_csvs:
            if Path(csv_file).exists():
                df = pd.read_csv(csv_file)
                all_dfs.append(df)
                self.logger.info(f"📂 Cargado: {Path(csv_file).name} ({len(df)} noticias)")
            else:
                self.logger.warning(f"⚠️ No encontrado: {csv_file}")

        # Combinar todos
        df_all = pd.concat(all_dfs, ignore_index=True)
        total_noticias = len(df_all)

        self.logger.info(f"\n📊 Total de noticias a clasificar: {total_noticias}")
        self.logger.info(f"📦 Tamaño de batch: {batch_size}")
        total_batches = (total_noticias // batch_size) + (1 if total_noticias % batch_size else 0)
        self.logger.info(f"📦 Total de batches: {total_batches}")
        self.logger.info("")

        # Asignar ID único a cada noticia
        df_all['id_original'] = range(len(df_all))

        # Procesar en batches (continuar desde checkpoint si existe)
        # all_clasificaciones ya tiene los batches cargados del checkpoint
        batch_count = 0

        for i in range(0, total_noticias, batch_size):
            batch_count += 1

            # SKIP: Si este batch ya fue procesado
            if batch_count in batches_completados:
                self.logger.info(f"⏭️  Batch {batch_count}/{total_batches} - YA PROCESADO (skip)")
                continue

            batch_df = df_all.iloc[i:i+batch_size]

            # Preparar batch
            noticias_batch = []
            for _, row in batch_df.iterrows():
                noticias_batch.append({
                    'id': row['id_original'],
                    'titulo': row['titulo'],
                    'snippet': row.get('snippet', '')[:200]  # Limitar snippet
                })

            # Clasificar
            self.logger.info(f"🔄 Procesando batch {batch_count}/{total_batches} ({i+1}-{min(i+batch_size, total_noticias)})")

            df_clasificaciones = self.classify_batch(noticias_batch, batch_count)

            # SOLO marcar como completado si fue exitoso
            if not df_clasificaciones.empty:
                all_clasificaciones.append(df_clasificaciones)
                batches_completados.add(batch_count)

                # GUARDAR CHECKPOINT solo después de batch EXITOSO
                try:
                    checkpoint_data = {
                        'batch_ids_completados': list(batches_completados),
                        'batches': [df.to_dict('records') for df in all_clasificaciones],
                        'timestamp': datetime.now().isoformat(),
                        'total_batches': total_batches,
                        'batches_procesados': len(batches_completados)
                    }
                    with open(checkpoint_file, 'w', encoding='utf-8') as f:
                        json.dump(checkpoint_data, f, ensure_ascii=False, indent=2)
                    self.logger.info(f"💾 Checkpoint guardado: {len(batches_completados)}/{total_batches} batches")
                except Exception as e:
                    self.logger.warning(f"⚠️ Error guardando checkpoint: {e}")
            else:
                # Batch falló - NO guardar checkpoint, NO marcar como completado
                self.logger.error(f"❌ Batch {batch_count} FALLÓ - NO guardado en checkpoint (se reintentará)")
                # Opcional: Esperar más tiempo antes del siguiente batch
                time.sleep(5)

            # Rate limiting entre batches
            if batch_count < total_batches:
                time.sleep(1)  # 1 segundo entre batches

            # Progreso cada 10 batches
            if batch_count % 10 == 0:
                progress = (len(batches_completados) / total_batches) * 100
                self.logger.info(f"📊 Progreso: {progress:.1f}% ({len(batches_completados)}/{total_batches} batches completados)")

        # Combinar todas las clasificaciones
        if not all_clasificaciones:
            self.logger.error("❌ No se pudo clasificar ninguna noticia")
            return pd.DataFrame()

        df_clasificaciones = pd.concat(all_clasificaciones, ignore_index=True)

        # Merge con datos originales (solo las que pasaron el filtro del LLM)
        df_filtered = df_all.merge(
            df_clasificaciones,
            left_on='id_original',
            right_on='id_noticia',
            how='inner'  # Solo las que tienen clasificación (relevancia >= 6)
        )

        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("📊 RESUMEN DE CLASIFICACIÓN")
        self.logger.info("=" * 80)
        self.logger.info(f"Total noticias procesadas: {total_noticias}")
        self.logger.info(f"Noticias relevantes (>= 6): {len(df_filtered)}")
        self.logger.info(f"Tasa de filtrado: {(len(df_filtered)/total_noticias)*100:.1f}%")
        self.logger.info("")

        # Distribución por categoría
        self.logger.info("📊 Distribución por categoría:")
        for cat in self.CATEGORIAS:
            count = len(df_filtered[df_filtered['categoria'] == cat])
            if count > 0:
                pct = (count / len(df_filtered)) * 100
                self.logger.info(f"   • {cat}: {count} ({pct:.1f}%)")

        # Distribución por relevancia
        self.logger.info("")
        self.logger.info("📊 Distribución por relevancia:")
        for relevancia in range(6, 11):
            count = len(df_filtered[df_filtered['relevancia'] == relevancia])
            if count > 0:
                pct = (count / len(df_filtered)) * 100
                self.logger.info(f"   • Relevancia {relevancia}: {count} ({pct:.1f}%)")

        # Guardar resultado final
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_filtered.to_csv(output_file, index=False, encoding='utf-8')

        self.logger.info("")
        self.logger.info(f"💾 Guardado: {output_file}")
        self.logger.info(f"✅ CLASIFICACIÓN COMPLETADA: {len(df_filtered)} noticias finales")

        # Eliminar checkpoint al completar exitosamente
        if Path(checkpoint_file).exists():
            try:
                Path(checkpoint_file).unlink()
                self.logger.info(f"🗑️  Checkpoint eliminado (tarea completada)")
            except Exception as e:
                self.logger.warning(f"⚠️ No se pudo eliminar checkpoint: {e}")

        return df_filtered


def main():
    """
    Función principal - Clasificación con OpenRouter 
    Uso: python processing/gemini_news_classifier.py
    """
    print("=" * 80)
    print("🚀 CLASIFICADOR DE NOTICIAS - OPENROUTER ")
    print("=" * 80)
    print("")

    # Archivos a procesar: solo 2022-2025 (Opción B)
    input_dir = Path("data/raw/gestion")
    input_csvs = [
        str(input_dir / "metadata_2022.csv"),
        str(input_dir / "metadata_2023.csv"),
        str(input_dir / "metadata_2024_2025.csv")
    ]

    # Archivo de salida
    output_file = "data/processed/gestion_filtered_2022_2025.csv"

    print(f"📂 Archivos a procesar (2022-2025):")
    for f in input_csvs:
        print(f"   • {Path(f).name}")
    print(f"💾 Salida: {output_file}")
    print("")

    # Crear clasificador
    try:
        classifier = GeminiNewsClassifier()
    except ValueError as e:
        print(f"❌ Error: {e}")
        print("\n💡 Asegúrate de configurar OPENROUTER_API_KEY en .env")
        return

    # Clasificar
    print(f"🚀 Iniciando clasificación...")
    print(f"📊 Modelo: qwen")
    print(f"📦 Batch size: 90 noticias/request (optimizado)")
    print(f"⏱️ Límite: 1000 requests/día (con $10 cargados)")
    print(f"⏱️ Tiempo estimado: 1.3 días para ~55k noticias")
    print(f"💡 Optimización: LLM solo devuelve relevantes (ahorra ~90% tokens output)")
    print("")

    df_result = classifier.classify_all(input_csvs, output_file, batch_size=90)

    if not df_result.empty:
        print("\n✅ CLASIFICACIÓN EXITOSA")
        print(f"📊 Total de noticias filtradas: {len(df_result)}")
        print(f"📁 Archivo generado: {output_file}")
    else:
        print("\n❌ ERROR EN CLASIFICACIÓN")


if __name__ == "__main__":
    main()
