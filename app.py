"""
Web local para análisis de tickets con Ollama — RD Sistemas
Datos persistidos en: proyectos/<nombre>/main.csv, resultados.csv, info.json
"""
import json
import math
import re
import threading
from datetime import datetime
from pathlib import Path

import ollama
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file

app = Flask(__name__)

PROJECTS_DIR = Path("proyectos")
PROJECTS_DIR.mkdir(exist_ok=True)

DEFAULT_MODEL = "llama3"
MAX_CONV_CHARS = 3000

# sessions[project_name] = {"status": "processing|done", "total": N, "done": M, "model": ...}
sessions: dict = {}
_csv_locks: dict[str, threading.Lock] = {}


# ── Helpers generales ─────────────────────────────────────────────────────────

def _norm_id(v) -> str:
    try:
        return str(int(float(str(v))))
    except (TypeError, ValueError):
        return str(v)


def clean_val(v):
    if v is None:
        return None
    try:
        f = float(v)
        if math.isnan(f):
            return None
        if isinstance(v, float) and f == int(f):
            return int(f)
    except (TypeError, ValueError):
        pass
    return v


def _sanitize_name(name: str) -> str:
    name = Path(name).stem
    name = re.sub(r"[^\w\-]", "_", name)
    name = re.sub(r"_+", "_", name)
    return name.strip("_") or "proyecto"


# ── Rutas de proyecto ─────────────────────────────────────────────────────────

def _pdir(name: str) -> Path:       return PROJECTS_DIR / name
def _main_csv(name: str) -> Path:   return _pdir(name) / "main.csv"
def _results_csv(name: str) -> Path: return _pdir(name) / "resultados.csv"
def _info_json(name: str) -> Path:  return _pdir(name) / "info.json"

def _lock(name: str) -> threading.Lock:
    if name not in _csv_locks:
        _csv_locks[name] = threading.Lock()
    return _csv_locks[name]


# ── IO de CSVs ────────────────────────────────────────────────────────────────

def _read_csv(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, sep=None, engine="python")
        except UnicodeDecodeError:
            continue
        except Exception:
            break
    return pd.DataFrame()


def _clean_nan(obj):
    """Convierte recursivamente float NaN → None para que JSON no explote."""
    if isinstance(obj, dict):
        return {k: _clean_nan(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_nan(v) for v in obj]
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def _parse_bool(v):
    if v is None:
        return None
    s = str(v).lower().strip()
    if s in ("true", "1"):    return True
    if s in ("false", "0"):   return False
    if s in ("none", "null", "nan", ""): return None
    return v


def _parse_record(row: dict) -> dict:
    """Convierte una fila del CSV a tipos Python correctos."""
    row["mensajes"] = json.loads(row["mensajes_json"]) if isinstance(row.get("mensajes_json"), str) and row["mensajes_json"] else []
    row.pop("mensajes_json", None)
    row["chatbot_resoluble"] = _parse_bool(row.get("chatbot_resoluble"))
    row["marcado_manual"]    = _parse_bool(row.get("marcado_manual"))
    return _clean_nan(row)


def read_results(project: str, from_idx: int = 0) -> list[dict]:
    path = _results_csv(project)
    if not path.exists():
        return []
    try:
        df      = _read_csv(path)
        df      = df.where(pd.notnull(df), None)
        records: list[dict] = [_parse_record(r) for r in df.to_dict("records")]
        return records[from_idx:]  # type: ignore[index]
    except Exception:
        return []


def get_ticket(project: str, ticket_id: str) -> dict | None:
    path = _results_csv(project)
    if not path.exists():
        return None
    try:
        df   = _read_csv(path)
        df   = df.where(pd.notnull(df), None)
        mask = df["ticket_id"].astype(str).apply(_norm_id) == _norm_id(ticket_id)  # type: ignore[union-attr]
        if not mask.any():  # type: ignore[union-attr]
            return None
        return _parse_record(df[mask].iloc[0].to_dict())  # type: ignore[index]
    except Exception:
        return None


def append_result(project: str, record: dict) -> None:
    path = _results_csv(project)
    row  = dict(record)
    row["mensajes_json"] = json.dumps(record.get("mensajes") or [], ensure_ascii=False)
    row.pop("mensajes", None)
    df = pd.DataFrame([row])
    with _lock(project):
        if path.exists():
            df.to_csv(path, mode="a", header=False, index=False, encoding="utf-8-sig")
        else:
            df.to_csv(path, mode="w", header=True,  index=False, encoding="utf-8-sig")


def _update_csv_field(project: str, ticket_id: str, field: str, value) -> None:
    """Actualiza un campo concreto de un ticket en resultados.csv."""
    path = _results_csv(project)
    if not path.exists():
        return
    with _lock(project):
        df = _read_csv(path)
        mask = df["ticket_id"].astype(str).apply(_norm_id) == _norm_id(ticket_id)  # type: ignore[union-attr]
        if mask.any():  # type: ignore[union-attr]
            if field not in df.columns:
                df[field] = None
            df.loc[mask, field] = value
            df.to_csv(path, index=False, encoding="utf-8-sig")


def update_mark_csv(project: str, ticket_id: str, value) -> None:
    _update_csv_field(project, ticket_id, "marcado_manual", value)


def update_comment_csv(project: str, ticket_id: str, comentario: str) -> None:
    _update_csv_field(project, ticket_id, "comentario", comentario)


def count_results(project: str) -> int:
    path = _results_csv(project)
    if not path.exists():
        return 0
    try:
        with open(path, "rb") as f:
            return max(0, sum(1 for _ in f) - 1)
    except Exception:
        return 0


def list_projects() -> list[dict]:
    projects = []
    if not PROJECTS_DIR.exists():
        return projects
    for folder in sorted(PROJECTS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not folder.is_dir() or not _main_csv(folder.name).exists():
            continue
        info: dict = {}
        if _info_json(folder.name).exists():
            try:
                with open(_info_json(folder.name), encoding="utf-8") as f:
                    info = json.load(f)
            except Exception:
                pass
        done  = count_results(folder.name)
        total = info.get("total", done)
        projects.append({
            "name":    folder.name,
            "done":    done,
            "total":   total,
            "model":   info.get("model", DEFAULT_MODEL),
            "created": info.get("created", ""),
            "pending": max(0, total - done),
        })
    return projects


def _load_or_init_session(project: str) -> bool:
    if project in sessions:
        return True
    if not _pdir(project).exists():
        return False
    info: dict = {}
    if _info_json(project).exists():
        try:
            with open(_info_json(project), encoding="utf-8") as f:
                info = json.load(f)
        except Exception:
            pass
    done = count_results(project)
    sessions[project] = {
        "status": "done",
        "total":  info.get("total", done),
        "done":   done,
        "model":  info.get("model", DEFAULT_MODEL),
    }
    return True


# ── Prompt y análisis ─────────────────────────────────────────────────────────

SYSTEM_PROMPT = """Eres un evaluador experto en soporte técnico especializado en los productos de RD Sistemas,
empresa española fundada en 1995 que desarrolla software exclusivamente para entidades financieras:
gestoras de fondos de inversión (SGIIC), gestoras de fondos de pensiones, EPSV, compañías de seguros,
depositarias, sociedades de valores y agencias de valores.

Sus productos principales son:
- GOLF: motor central de gestión y valoración de carteras de inversión, fondos, pensiones y seguros.
- GPP (Gestión de Carteras Patrimoniales): extensión de GOLF para carteras de personas físicas y jurídicas.
- CHEC (Control Interno de SGIIC): control interno y cumplimiento normativo para gestoras de IIC y pensiones.
- FRONTON (Gestión de Órdenes On Line): gestión y enrutamiento de órdenes a mercado, control de coeficientes.
- CID (Control Interno de Depositarias): control de límites individuales para depositarias.
- RHIO (Rentabilidades de Carteras): análisis detallado de rentabilidad.
- EAGLE (portal web HTML5): acceso web a fondos, carteras y posiciones.
- TRAC (Control del Riesgo de Carteras): VaR, CVaR, stress testing, back testing.

Criterios SÍ resoluble por chatbot: preguntas funcionales, dudas sobre uso del programa,
consultas documentadas en manuales, mensajes de error estándar, conceptos financieros explicados
en la documentación, procedimientos de configuración o exportación.

Criterios NO resoluble: errores técnicos que requieren diagnóstico, bugs, nuevos desarrollos,
incidencias que necesitan acceso a datos reales del cliente, problemas de infraestructura.

Responde SIEMPRE en formato JSON válido con exactamente esta estructura:
{
  "mensajes": [
    {"speaker": "NOMBRE COMPLETO", "role": "cliente|agente|consultor", "hora": "HH:MM o null", "text": "contenido"}
  ],
  "chatbot_resoluble": true/false,
  "confianza": "alta|media|baja",
  "razon": "explicación breve en español de máximo 2 frases"
}"""


def _ollama_chat(model: str, messages: list, temperature: float = 0.1) -> str:
    response = ollama.chat(
        model=model,
        messages=messages,
        options={"temperature": temperature},
    )
    return response["message"]["content"].strip()


def separar_conversacion(row: dict, model: str) -> list:
    """Paso 1: separa la conversación en mensajes individuales con roles."""
    conv: str = str(row.get("conversacion") or "")[:MAX_CONV_CHARS]  # type: ignore[index]
    prompt = (
        f"Título: {row.get('titulo','')}\n"
        f"Cliente conocido: {row.get('cliente','')} | Agente conocido: {row.get('agente_asignado','')}\n\n"
        f"Conversación:\n{conv}\n\n"
        "Divide la conversación en mensajes individuales.\n"
        "Formato de etiqueta posible: [NOMBRE - Rol] o [NOMBRE - Rol - HH:MM]. Separadores: | o salto de línea.\n"
        "Para cada mensaje devuelve:\n"
        '  "speaker": nombre, "role": "cliente"|"agente"|"consultor" (Otro→consultor), '
        '"hora": "HH:MM" o null, "text": contenido.\n\n'
        "Responde SOLO con array JSON válido:\n"
        '[{"speaker":"NOMBRE","role":"rol","hora":"HH:MM o null","text":"mensaje"},...]'
    )
    try:
        raw   = _ollama_chat(model, [{"role": "user", "content": prompt}], 0)
        start = raw.find("[")
        end   = raw.rfind("]") + 1
        if start == -1:
            return []
        return json.loads(raw[start:end])  # type: ignore[index]
    except Exception:
        return []


def analizar_resolucion(row: dict, mensajes: list, model: str) -> dict:
    """Paso 2: decide si el chatbot podría haber resuelto el ticket."""
    chat_txt = "\n".join(
        f"[{m.get('speaker','')} - {m.get('role','')}]: {m.get('text','')}"
        for m in mensajes
    ) or str(row.get("conversacion") or "")[:MAX_CONV_CHARS]  # type: ignore[index]

    prompt = (
        f"Título: {row.get('titulo','N/A')}\n"
        f"Producto: {row.get('producto','N/A')} | Componente: {row.get('componente','N/A')}\n"
        f"Tipo: {row.get('tipo_incidencia','N/A')} | Prioridad: {row.get('prioridad','N/A')}\n\n"
        f"Conversación (ya separada):\n{chat_txt}\n\n"
        "¿Podría un chatbot entrenado con los manuales de RD Sistemas haber resuelto este ticket "
        "sin intervención humana?\n\n"
        "Responde SOLO con JSON:\n"
        '{"chatbot_resoluble":true,"confianza":"alta|media|baja","razon":"explicacion breve"}'
    )
    try:
        texto = _ollama_chat(
            model,
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        )
        start = texto.find("{")
        end   = texto.rfind("}") + 1
        if start == -1:
            raise ValueError("Sin JSON")
        return json.loads(texto[start:end])  # type: ignore[index]
    except Exception as e:
        return {"chatbot_resoluble": None, "confianza": "baja", "razon": f"Error: {e}"}


def run_analysis(project: str, new_records: list, model: str) -> None:
    session    = sessions[project]
    start_done = session["done"]
    session["status"]     = "processing"
    session["split_done"] = start_done   # contador separación

    for i, record in enumerate(new_records):
        # ── Paso 1: separar conversación ──────────────────────────────────────
        mensajes = separar_conversacion(record, model)
        record["mensajes"] = mensajes
        session["split_done"] = start_done + i + 1

        # ── Paso 2: analizar resolubilidad ────────────────────────────────────
        analisis = analizar_resolucion(record, mensajes, model)
        record["chatbot_resoluble"]  = analisis.get("chatbot_resoluble")
        record["confianza_analisis"] = analisis.get("confianza")
        record["razon_analisis"]     = analisis.get("razon")
        record["marcado_manual"]     = None
        record["fecha_analisis"]     = datetime.now().isoformat()
        append_result(project, record)
        session["done"] = start_done + i + 1

    session["status"] = "done"
    # Actualizar info.json
    if _info_json(project).exists():
        try:
            with open(_info_json(project), encoding="utf-8") as f:
                info = json.load(f)
            info["status"] = "done"
            with open(_info_json(project), "w", encoding="utf-8") as f:
                json.dump(info, f, ensure_ascii=False)
        except Exception:
            pass


# ── Rutas Flask ───────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat/<project>/<ticket_id>")
def chat_view(project: str, ticket_id: str):
    ticket = get_ticket(project, ticket_id)
    if ticket is None:
        return "Ticket no encontrado", 404
    return render_template(
        "chat.html",
        ticket=ticket,
        ticket_json=json.dumps(ticket, ensure_ascii=False, default=str),
    )


@app.route("/api/models")
def api_models():
    try:
        models = ollama.list()
        names  = [m.model for m in models.models]
        return jsonify(names)
    except Exception:
        return jsonify([])


@app.route("/api/projects")
def api_projects():
    return jsonify(list_projects())


@app.route("/api/project/import", methods=["POST"])
def api_project_import():
    """Importa una carpeta de proyecto existente copiando sus ficheros a proyectos/<name>/."""
    import shutil
    src_path = Path((request.json or {}).get("path", "").strip())
    if not src_path.exists() or not src_path.is_dir():
        return jsonify({"error": f"Carpeta no encontrada: {src_path}"}), 404
    if not (src_path / "main.csv").exists():
        return jsonify({"error": "La carpeta no contiene main.csv"}), 400

    name = _sanitize_name(src_path.name)
    dest = _pdir(name)

    # Si ya existe y es la misma carpeta, no copiar
    if dest.resolve() != src_path.resolve():
        dest.mkdir(exist_ok=True)
        for fname in ("main.csv", "resultados.csv", "info.json"):
            src_file = src_path / fname
            if src_file.exists():
                shutil.copy2(src_file, dest / fname)

    # Inicializar info.json si no existe
    if not (dest / "info.json").exists():
        done  = count_results(name)
        try:
            df    = _read_csv(dest / "main.csv")
            total = len(df)
        except Exception:
            total = done
        info = {"model": DEFAULT_MODEL, "created": datetime.now().isoformat(), "total": total, "status": "done" if done >= total else "pending"}
        with open(dest / "info.json", "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False)

    return jsonify({"name": name})


def _resume_bg(project: str, model: str) -> None:
    """Lee main.csv en background, detecta pendientes y reanuda el análisis."""
    sessions[project]["status"] = "processing"
    df_main = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            df_main = pd.read_csv(_main_csv(project), encoding=enc, sep=None, engine="python")
            break
        except UnicodeDecodeError:
            continue
    if df_main is None:
        sessions[project]["status"] = "done"
        return

    done_ids: set = set()
    if _results_csv(project).exists():
        try:
            rdf      = _read_csv(_results_csv(project))
            done_ids = set(rdf["ticket_id"].astype(str).apply(_norm_id))  # type: ignore[union-attr]
        except Exception:
            pass

    assert df_main is not None
    raw     = df_main.where(pd.notnull(df_main), None).to_dict("records")
    pending = [
        {col: clean_val(v) for col, v in rec.items()}
        for rec in raw
        if _norm_id(rec.get("ticket_id")) not in done_ids
    ]
    sessions[project]["total"] = len(raw)

    if not pending:
        sessions[project]["status"] = "done"
        return

    run_analysis(project, pending, model)


@app.route("/api/project/open", methods=["POST"])
def api_project_open():
    name = (request.json or {}).get("name", "")
    if not name or not _pdir(name).exists():
        return jsonify({"error": "Proyecto no encontrado"}), 404

    # Si ya hay un hilo corriendo para este proyecto, no lanzar otro
    if name in sessions and sessions[name].get("status") == "processing":
        s = sessions[name]
        return jsonify({"session_id": name, "total": s["total"], "done": s["done"], "pending": 0})

    info: dict = {}
    if _info_json(name).exists():
        try:
            with open(_info_json(name), encoding="utf-8") as f:
                info = json.load(f)
        except Exception:
            pass

    done  = count_results(name)
    total = info.get("total", done)
    model = info.get("model", DEFAULT_MODEL)

    sessions[name] = {
        "status":     "done" if done >= total else "starting",
        "total":      total,
        "done":       done,
        "split_done": done,
        "model":      model,
    }

    # Si faltan tickets: lanzar hilo que lee el CSV en background (no bloquea el endpoint)
    if done < total and _main_csv(name).exists():
        threading.Thread(
            target=_resume_bg,
            args=(name, model),
            daemon=True,
        ).start()

    return jsonify({"session_id": name, "total": total, "done": done, "pending": max(0, total - done)})


@app.route("/api/upload", methods=["POST"])
def api_upload():
    file  = request.files.get("csv")
    name  = request.form.get("name", "").strip()
    model = request.form.get("model", DEFAULT_MODEL)

    if not file:
        return jsonify({"error": "No se proporcionó archivo"}), 400

    # Leer CSV probando encodings
    df = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            file.seek(0)
            df = pd.read_csv(file, encoding=enc, sep=None, engine="python")
            break
        except UnicodeDecodeError:
            continue
        except Exception as e:
            return jsonify({"error": f"Error leyendo CSV: {e}"}), 400
    if df is None:
        return jsonify({"error": "No se pudo leer el CSV: encoding no reconocido"}), 400

    # Nombre del proyecto
    project = _sanitize_name(name or getattr(file, "filename", None) or "proyecto")
    _pdir(project).mkdir(exist_ok=True)

    # Copiar main.csv
    file.seek(0)
    with open(_main_csv(project), "wb") as f:
        f.write(file.read())

    # Preparar registros
    assert df is not None
    raw = df.where(pd.notnull(df), None).to_dict("records")
    all_records = [{col: clean_val(v) for col, v in rec.items()} for rec in raw]

    # Tickets ya analizados en resultados.csv
    done_ids: set = set()
    if _results_csv(project).exists():
        try:
            rdf      = _read_csv(_results_csv(project))
            done_ids = set(rdf["ticket_id"].astype(str).apply(_norm_id))
        except Exception:
            pass

    new_records = [r for r in all_records if _norm_id(r.get("ticket_id")) not in done_ids]
    already     = len(all_records) - len(new_records)

    # Guardar info.json
    info = {
        "model":   model,
        "created": datetime.now().isoformat(),
        "total":   len(all_records),
        "status":  "processing" if new_records else "done",
    }
    with open(_info_json(project), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False)

    # Sesión en memoria
    sessions[project] = {
        "status": "done" if not new_records else "starting",
        "total":  len(all_records),
        "done":   already,
        "model":  model,
    }

    if new_records:
        threading.Thread(
            target=run_analysis,
            args=(project, new_records, model),
            daemon=True,
        ).start()

    return jsonify({
        "session_id":       project,
        "total":            len(all_records),
        "already_analyzed": already,
        "new_to_analyze":   len(new_records),
    })


@app.route("/api/status/<session_id>")
def api_status(session_id: str):
    _load_or_init_session(session_id)
    if session_id not in sessions:
        return jsonify({"error": "Sesión no encontrada"}), 404
    s = sessions[session_id]
    return jsonify({
        "status":     s["status"],
        "total":      s["total"],
        "done":       s["done"],
        "split_done": s.get("split_done", s["done"]),  # paso 1: separados
    })


@app.route("/api/results/<session_id>")
def api_results(session_id: str):
    if not _pdir(session_id).exists():
        return jsonify({"error": "Proyecto no encontrado"}), 404
    from_idx = request.args.get("from", 0, type=int)
    return jsonify(read_results(session_id, from_idx=from_idx))


@app.route("/api/mark/<session_id>/<ticket_id>", methods=["POST"])
def api_mark(session_id: str, ticket_id: str):
    if not _pdir(session_id).exists():
        return jsonify({"error": "Proyecto no encontrado"}), 404
    value = (request.json or {}).get("value")
    update_mark_csv(session_id, ticket_id, value)
    return jsonify({"ok": True})


@app.route("/api/comment/<session_id>/<ticket_id>", methods=["POST"])
def api_comment(session_id: str, ticket_id: str):
    if not _pdir(session_id).exists():
        return jsonify({"error": "Proyecto no encontrado"}), 404
    comentario = (request.json or {}).get("comentario", "")
    update_comment_csv(session_id, ticket_id, comentario)
    return jsonify({"ok": True})


@app.route("/api/export/modelo/<session_id>")
def export_modelo(session_id: str):
    results = read_results(session_id)
    rows = [{
        "ticket_id":         r.get("ticket_id"),
        "titulo":            r.get("titulo"),
        "producto":          r.get("producto"),
        "componente":        r.get("componente"),
        "tipo_incidencia":   r.get("tipo_incidencia"),
        "prioridad":         r.get("prioridad"),
        "cliente":           r.get("cliente"),
        "agente_asignado":   r.get("agente_asignado"),
        "chatbot_resoluble": r.get("chatbot_resoluble"),
        "confianza":         r.get("confianza_analisis"),
        "razon":             r.get("razon_analisis"),
        "num_mensajes":      len(r.get("mensajes") or []),
        "fecha_analisis":    r.get("fecha_analisis"),
    } for r in results]
    out = _pdir(session_id) / "export_modelo.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    return send_file(str(out.resolve()), as_attachment=True,
                     download_name="resultados_modelo.csv", mimetype="text/csv")


@app.route("/api/export/manual/<session_id>")
def export_manual(session_id: str):
    results = [r for r in read_results(session_id) if r.get("marcado_manual") is not None]
    if not results:
        return jsonify({"error": "No hay tickets revisados manualmente todavía"}), 400
    rows = [{
        "ticket_id":        r.get("ticket_id"),
        "titulo":           r.get("titulo"),
        "producto":         r.get("producto"),
        "componente":       r.get("componente"),
        "tipo_incidencia":  r.get("tipo_incidencia"),
        "ollama_resuelve":  r.get("chatbot_resoluble"),
        "ollama_confianza": r.get("confianza_analisis"),
        "ollama_razon":     r.get("razon_analisis"),
        "revision_humana":  r.get("marcado_manual"),
        "coinciden":        r.get("chatbot_resoluble") == r.get("marcado_manual"),
        "comentario":       r.get("comentario", ""),
        "mensajes_json":    json.dumps(r.get("mensajes") or [], ensure_ascii=False),
    } for r in results]
    out = _pdir(session_id) / "export_manual.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    return send_file(str(out.resolve()), as_attachment=True,
                     download_name="revisiones_manuales.csv", mimetype="text/csv")


# ── Ollama auxiliares ─────────────────────────────────────────────────────────

@app.route("/api/split-conversation", methods=["POST"])
def api_split_conversation():
    data    = request.json or {}
    text    = data.get("text", "")
    context = data.get("context", "")
    model   = data.get("model", DEFAULT_MODEL)
    if not text:
        return jsonify([])

    text_preview: str = str(text)[:4000]  # type: ignore[index]
    prompt = (
        f"Contexto del ticket:\n{context}\n\n"
        f"Conversacion:\n{text_preview}\n\n"
        "Divide en mensajes individuales. Para cada uno:\n"
        '- "speaker": nombre completo\n'
        '- "role": "cliente" | "agente" | "consultor" (Otro → consultor)\n'
        '- "hora": HH:MM si aparece en la etiqueta, sino null\n'
        '- "text": contenido del mensaje\n\n'
        "Responde SOLO con un array JSON valido:\n"
        '[{"speaker":"NOMBRE","role":"rol","hora":"HH:MM o null","text":"mensaje"},...]'
    )
    try:
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0},
        )
        raw   = response["message"]["content"].strip()
        start = raw.find("[")
        end   = raw.rfind("]") + 1
        if start == -1:
            return jsonify([])
        return jsonify(json.loads(raw[start:end]))
    except Exception:
        return jsonify([])


@app.route("/api/classify-speakers", methods=["POST"])
def api_classify_speakers():
    data     = request.json or {}
    speakers = data.get("speakers", [])
    context  = data.get("context", "")
    model    = data.get("model", DEFAULT_MODEL)
    if not speakers:
        return jsonify({})

    lista   = "\n".join(f"- {s}" for s in speakers)
    prompt  = (
        f"Contexto de ticket de soporte RD Sistemas:\n{context}\n\n"
        f"Clasifica el rol de cada participante:\n{lista}\n\n"
        'Roles: "cliente" | "agente" | "consultor"\n'
        'Responde SOLO en JSON: {"NOMBRE": "rol", ...}'
    )
    try:
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0},
        )
        texto = response["message"]["content"].strip()
        start = texto.find("{")
        end   = texto.rfind("}") + 1
        if start == -1:
            return jsonify({})
        return jsonify(json.loads(texto[start:end]))
    except Exception:
        return jsonify({})


# ── Arranque ──────────────────────────────────────────────────────────────────

def check_ollama() -> None:
    print("\n  RD Sistemas · Analizador de Tickets")
    print("  " + "-" * 42)
    try:
        models = ollama.list()
        names  = [m.model for m in models.models]
        if names:
            print(f"  [OK] Ollama conectado  ({len(names)} modelos disponibles)")
            for n in names:
                print(f"       · {n}")
        else:
            print("  [!]  Ollama sin modelos — ejecuta: ollama pull llama3")
    except Exception as e:
        print(f"  [X]  Ollama NO disponible — ejecuta: ollama serve\n       {e}")
    print("  " + "-" * 42)
    print("  Abre http://localhost:5000 en tu navegador\n")


if __name__ == "__main__":
    check_ollama()
    app.run(debug=True, port=5000, threaded=True)
