"""
Analizador de tickets con Ollama
Detecta qué tickets de soporte podría haber resuelto un chatbot
entrenado con los manuales de la empresa, sin intervención humana.
"""

import pandas as pd
import ollama
import json
import argparse
import sys
from pathlib import Path

# ── Configuración ────────────────────────────────────────────────────────────

MODEL = "llama3"          # Cambia al modelo Ollama que tengas descargado
BATCH_SIZE = 10           # Tickets procesados antes de guardar progreso
MAX_CONV_CHARS = 2000     # Recorta conversaciones muy largas para no saturar el contexto

SYSTEM_PROMPT = """Eres un evaluador experto en soporte técnico especializado en los productos de RD Sistemas,
empresa española fundada en 1995 que desarrolla software exclusivamente para entidades financieras:
gestoras de fondos de inversión (SGIIC), gestoras de fondos de pensiones, EPSV, compañías de seguros,
depositarias, sociedades de valores y agencias de valores.

Sus productos principales son:
- GOLF: motor central de gestión y valoración de carteras de inversión, fondos, pensiones y seguros.
  Gestiona partícipes, carteras de activos, movimientos de efectivo, contabilidad de operaciones y
  se integra con Bloomberg, Thomson Reuters, AllFunds Bank, SERFIEX, CECA e INVERSIS.
- GPP (Gestión de Carteras Patrimoniales): extensión de GOLF para carteras de personas físicas y jurídicas.
- CHEC (Control Interno de SGIIC): control interno y cumplimiento normativo para gestoras de IIC y pensiones.
- FRONTON (Gestión de Órdenes On Line): gestión y enrutamiento de órdenes a mercado, control de coeficientes
  y límites en tiempo real, adaptado a MiFID II.
- CID (Control Interno de Depositarias): control de límites individuales (prospecto e internos) para depositarias.
- RHIO (Rentabilidades de Carteras): análisis detallado de rentabilidad, desglosando cotización, divisa, resultados y rendimientos.
- EAGLE (portal web HTML5): acceso web interactivo a información de fondos, carteras y posiciones de clientes.
  Submódulos: EAGLE FONDOS, EAGLE CARTERAS, EAGLE CLIENTES, EAGLE RHIO.
- TRAC (Control del Riesgo de Carteras): VaR paramétrico e histórico, CVaR, stress testing, back testing y ratios de riesgo/rentabilidad.

Tu tarea es analizar tickets de soporte de RD Sistemas y decidir si un chatbot entrenado con los
manuales de usuario, guías funcionales y FAQs de estos productos hubiera podido resolver la
conversación SIN necesitar intervención humana de un agente de soporte.

Criterios para considerar que el chatbot SÍ PODRÍA haberlo resuelto:
- Preguntas sobre cómo usar funcionalidades de GOLF, FRONTON, EAGLE, TRAC, RHIO, GPP, CHEC o CID
- Dudas sobre conceptos financieros o de negocio que el manual explica (valoración, VaR, partícipes, coeficientes...)
- Consultas sobre procedimientos documentados: importar/exportar datos, generar informes, configurar parámetros
- Preguntas sobre integración con Bloomberg, Reuters, AllFunds u otras plataformas según lo documentado
- Explicaciones de mensajes de error estándar, iconos o campos de la interfaz
- Dudas sobre permisos, roles o configuraciones típicas descritas en la documentación
- Preguntas normativas/regulatorias (MiFID II, Ley 22/2014, CNMV) cuya respuesta está en las guías del producto
- Consultas sobre el significado de campos, códigos o estados dentro de los módulos

Criterios para considerar que el chatbot NO podría haberlo resuelto:
- Errores técnicos que requieren diagnóstico en servidor, revisión de logs o acceso a base de datos
- Fallos de rendimiento, caídas del sistema o problemas de infraestructura
- Bugs o comportamientos inesperados que requieren desarrollo o parche
- Solicitudes de nuevas funcionalidades o desarrollos a medida
- Gestión de licencias, altas/bajas de usuarios o configuraciones de entorno que requieren acción del equipo técnico
- Incidencias que requieren acceso a los datos reales del cliente para ser diagnosticadas
- Problemas de integración no documentados o con plataformas externas con fallos en su lado

Responde SIEMPRE en formato JSON válido con exactamente esta estructura:
{
  "chatbot_resoluble": true/false,
  "confianza": "alta"/"media"/"baja",
  "razon": "explicación breve en español de máximo 2 frases"
}"""


def construir_prompt(row: pd.Series) -> str:
    conversacion = str(row.get("conversacion", ""))
    if len(conversacion) > MAX_CONV_CHARS:
        conversacion = conversacion[:MAX_CONV_CHARS] + "... [conversación truncada]"

    return f"""Analiza el siguiente ticket de soporte:

Título: {row.get('titulo', 'N/A')}
Producto: {row.get('producto', 'N/A')}
Componente: {row.get('componente', 'N/A')}
Tipo de incidencia: {row.get('tipo_incidencia', 'N/A')}
Prioridad: {row.get('prioridad', 'N/A')}

Conversación:
{conversacion}

¿Podría un chatbot entrenado con los manuales de la empresa haber resuelto este ticket sin intervención humana?"""


def analizar_ticket(row: pd.Series) -> dict:
    prompt = construir_prompt(row)
    try:
        response = ollama.chat(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.1},   # baja temperatura → respuestas más consistentes
        )
        texto = response["message"]["content"].strip()

        # Extraer JSON de la respuesta (puede venir con texto extra)
        inicio = texto.find("{")
        fin = texto.rfind("}") + 1
        if inicio == -1 or fin == 0:
            raise ValueError("No se encontró JSON en la respuesta")
        return json.loads(texto[inicio:fin])

    except json.JSONDecodeError as e:
        print(f"  ⚠ JSON inválido en ticket {row.get('ticket_id', '?')}: {e}")
        return {"chatbot_resoluble": None, "confianza": "baja", "razon": "Error al parsear respuesta del modelo"}
    except Exception as e:
        print(f"  ✗ Error en ticket {row.get('ticket_id', '?')}: {e}")
        return {"chatbot_resoluble": None, "confianza": "baja", "razon": str(e)}


def procesar_csv(csv_path: str, output_path: str, solo_resolubles: bool) -> None:
    print(f"\n📂 Cargando: {csv_path}")
    df = pd.read_csv(csv_path, encoding="utf-8-sig", sep=None, engine="python")
    print(f"   {len(df)} tickets encontrados")
    print(f"   Columnas: {list(df.columns)}\n")

    resultados = []

    for i, (_, row) in enumerate(df.iterrows(), 1):
        ticket_id = row.get("ticket_id", i)
        print(f"[{i:>4}/{len(df)}] Ticket {ticket_id} — {str(row.get('titulo', ''))[:60]}")

        analisis = analizar_ticket(row)
        resoluble = analisis.get("chatbot_resoluble")

        emoji = "✅" if resoluble else ("❓" if resoluble is None else "🔧")
        print(f"         {emoji} Resoluble: {resoluble} | Confianza: {analisis.get('confianza')} | {analisis.get('razon', '')[:80]}")

        resultados.append({
            **row.to_dict(),
            "chatbot_resoluble": resoluble,
            "confianza_analisis": analisis.get("confianza"),
            "razon_analisis": analisis.get("razon"),
        })

        # Guardado intermedio cada BATCH_SIZE tickets
        if i % BATCH_SIZE == 0:
            _guardar_parcial(resultados, output_path, solo_resolubles, parcial=True)

    _guardar_parcial(resultados, output_path, solo_resolubles, parcial=False)

    # ── Resumen ──────────────────────────────────────────────────────────────
    total_analizados: int = len(resultados)
    resolubles: int = sum(1 for r in resultados if r.get("chatbot_resoluble") is True)
    pct: float = (resolubles / total_analizados * 100) if total_analizados else 0.0
    print(f"\n{'─'*60}")
    print(f"  Total tickets analizados : {total_analizados}")
    print(f"  Resolubles por chatbot   : {resolubles} ({pct:.1f}%)")
    print(f"  Requieren agente humano  : {total_analizados - resolubles}")
    print(f"  Resultado guardado en    : {output_path}")
    print(f"{'─'*60}\n")


def _guardar_parcial(resultados: list, output_path: str, solo_resolubles: bool, parcial: bool) -> None:
    df_out = pd.DataFrame(resultados)
    if solo_resolubles:
        df_out = df_out[df_out["chatbot_resoluble"] == True]
    label = " (parcial)" if parcial else ""
    df_out.to_csv(output_path, index=False, encoding="utf-8-sig")
    if not parcial:
        print(f"\n💾 Guardado{label}: {output_path} ({len(df_out)} filas)")


def main():
    parser = argparse.ArgumentParser(
        description="Analiza tickets de soporte con Ollama y detecta cuáles podría resolver un chatbot."
    )
    parser.add_argument("csv", help="Ruta al CSV de tickets de entrada")
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Ruta del CSV de salida (por defecto: <nombre>_analizado.csv)",
    )
    parser.add_argument(
        "--modelo", "-m",
        default=MODEL,
        help=f"Modelo Ollama a usar (por defecto: {MODEL})",
    )
    parser.add_argument(
        "--solo-resolubles",
        action="store_true",
        help="Si se activa, el CSV de salida solo contiene los tickets resolubles por chatbot",
    )
    args = parser.parse_args()

    # Validar entrada
    input_path = Path(args.csv)
    if not input_path.exists():
        print(f"✗ No se encuentra el archivo: {input_path}")
        sys.exit(1)

    # Ruta de salida por defecto
    output_path = args.output or str(input_path.parent / f"{input_path.stem}_analizado.csv")

    # Override del modelo si se pasa por argumento
    global MODEL
    MODEL = args.modelo

    # Comprobar que Ollama está disponible
    try:
        ollama.list()
    except Exception:
        print("✗ No se puede conectar con Ollama. Asegúrate de que está ejecutándose (ollama serve).")
        sys.exit(1)

    procesar_csv(str(input_path), output_path, args.solo_resolubles)


if __name__ == "__main__":
    main()
