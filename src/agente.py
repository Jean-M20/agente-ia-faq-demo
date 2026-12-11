"""
Agente de atención para preguntas frecuentes (FAQ) con recuperación de contexto (RAG ligero)
y enrutamiento a un asesor humano.

    python src/agente.py "¿Cuánto vale el semestre?"
    python src/agente.py --chat

Modos:
- Sin clave de API: modo DEMO offline. Responde con el fragmento más relevante de la base.
- Con ANTHROPIC_API_KEY: redacta la respuesta con un modelo de lenguaje, usando SOLO el contexto recuperado.
"""
from __future__ import annotations

import argparse
import math
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
KB_PATH = BASE / "conocimiento" / "base_conocimiento.md"
PROMPT_PATH = BASE / "src" / "prompt_sistema.md"
MODELO = os.getenv("AGENTE_MODELO", "claude-haiku-4-5")
UMBRAL_CONFIANZA = 1.5  # por debajo de este puntaje no se responde: se escala

STOPWORDS = set("""a al algo como con cual cuales cuando cuanto de del donde el ella en es esa ese esta este
hay la las lo los me mi mis o para pero por puedo que se si sin son su sus te tengo tiene un una uno y ya yo
quiero necesito saber hola buenas buenos dias tardes gracias favor""".split())

# Sinónimos frecuentes en el chat -> término de la base (se agregan a la consulta)
SINONIMOS = {
    "vale": "valor", "cuesta": "valor", "precio": "valor", "costo": "valor", "cobran": "valor", "mensualidad": "cuota",
    "ofrecen": "oferta", "carreras": "programa", "cursos": "programa",
    "retirarme": "retiro", "retirar": "retiro", "salirme": "retiro",
    "graduarme": "grado", "graduacion": "grado", "aplazar": "aplazamiento",
    "inscribirme": "inscribirte", "matricularme": "inscribirte", "horario": "jornada",
}

# Intenciones que SIEMPRE pasan a un humano, sin importar lo que diga la base
ESCALAR = {
    "queja": ["queja", "reclamo", "denuncia", "pesimo", "inaceptable", "abogado", "demanda"],
    "pago_personal": ["mi saldo", "mi pago", "me cobraron", "devolucion de mi", "reembolso", "mi factura"],
    "datos_personales": ["mi nota", "mis notas de", "mi certificado", "mi documento", "cambiar mi"],
    "humano": ["asesor", "persona", "humano", "llamenme", "llamar"],
}


def normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFD", texto.lower())
    return "".join(c for c in texto if unicodedata.category(c) != "Mn")


def tokens(texto: str) -> list[str]:
    palabras = re.findall(r"[a-z0-9]+", normalizar(texto))
    # raíz muy simple: quita plurales y terminaciones frecuentes
    out = []
    for p in palabras:
        if p in SINONIMOS:
            out.append(SINONIMOS[p])
        if p in STOPWORDS or len(p) < 3:
            continue
        for suf in ("ciones", "cion", "es", "s"):
            if p.endswith(suf) and len(p) - len(suf) >= 4:
                p = p[: -len(suf)]
                break
        out.append(p)
    return out


@dataclass
class Fragmento:
    id: str
    texto: str


def cargar_base(ruta: Path = KB_PATH) -> list[Fragmento]:
    partes = re.split(r"^## ", ruta.read_text(encoding="utf-8"), flags=re.M)[1:]
    return [Fragmento(p.split("\n", 1)[0].strip(), p.split("\n", 1)[1].strip()) for p in partes]


class BM25:
    """Recuperación léxica BM25: rápida, explicable y sin dependencias."""

    def __init__(self, docs: list[Fragmento], k1: float = 1.4, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        # el id del fragmento también aporta términos (p. ej. "costos-becas")
        self.tf = [Counter(tokens(d.id.replace("-", " ") + " " + d.texto)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def buscar(self, consulta: str, k: int = 3) -> list[tuple[Fragmento, float]]:
        q = tokens(consulta)
        puntajes = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            for w in q:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            puntajes.append((self.docs[i], s))
        return sorted(puntajes, key=lambda x: x[1], reverse=True)[:k]


def detectar_escalamiento(pregunta: str) -> str | None:
    t = normalizar(pregunta)
    for motivo, claves in ESCALAR.items():
        if any(c in t for c in claves):
            return motivo
    return None


@dataclass
class Respuesta:
    texto: str
    accion: str            # "responder" | "escalar"
    motivo: str = ""
    fuentes: tuple[str, ...] = ()


MENSAJE_ESCALAR = ("Te voy a comunicar con un asesor para revisar tu caso. "
                   "Mientras tanto, ¿me compartes tu nombre y el programa que cursas o te interesa?")


def responder(pregunta: str, motor: BM25, usar_llm: bool | None = None) -> Respuesta:
    motivo = detectar_escalamiento(pregunta)
    if motivo:
        return Respuesta(MENSAJE_ESCALAR, "escalar", motivo)

    resultados = motor.buscar(pregunta, k=3)
    if not resultados or resultados[0][1] < UMBRAL_CONFIANZA:
        return Respuesta(MENSAJE_ESCALAR, "escalar", "sin_informacion")

    contexto = [f for f, s in resultados if s >= UMBRAL_CONFIANZA * 0.6]
    fuentes = tuple(f.id for f in contexto)
    usar_llm = bool(os.getenv("ANTHROPIC_API_KEY")) if usar_llm is None else usar_llm
    if not usar_llm:
        return Respuesta(contexto[0].texto, "responder", fuentes=fuentes)

    import anthropic  # solo se necesita en modo LLM

    cliente = anthropic.Anthropic()
    bloque = "\n\n".join(f"[{f.id}]\n{f.texto}" for f in contexto)
    msg = cliente.messages.create(
        model=MODELO, max_tokens=400,
        system=PROMPT_PATH.read_text(encoding="utf-8"),
        messages=[{"role": "user", "content": f"<contexto>\n{bloque}\n</contexto>\n\nPregunta: {pregunta}"}],
    )
    texto = msg.content[0].text.strip()
    if texto.startswith("ESCALAR"):
        return Respuesta(MENSAJE_ESCALAR, "escalar", "modelo_sin_informacion")
    return Respuesta(texto, "responder", fuentes=fuentes)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pregunta", nargs="?")
    ap.add_argument("--chat", action="store_true", help="conversación interactiva")
    args = ap.parse_args()
    motor = BM25(cargar_base())
    modo = "LLM" if os.getenv("ANTHROPIC_API_KEY") else "DEMO offline"
    preguntas = [args.pregunta] if args.pregunta and not args.chat else None
    print(f"Agente Horizonte · modo {modo}\n")
    while True:
        p = preguntas.pop(0) if preguntas else (input("Tú: ").strip() if args.chat else None)
        if not p or p.lower() in {"salir", "exit"}:
            break
        r = responder(p, motor)
        print(f"Agente: {r.texto}")
        print(f"   ↳ {r.accion}{' · ' + r.motivo if r.motivo else ''}{' · fuentes: ' + ', '.join(r.fuentes) if r.fuentes else ''}\n")
        if not args.chat:
            break


if __name__ == "__main__":
    main()
