"""
Evalúa el agente con un conjunto de preguntas etiquetadas (modo DEMO offline, sin costo).

    python evaluacion/evaluar.py

Mide:
- Exactitud de la acción (responder vs. escalar).
- Recuperación: % de preguntas respondibles cuyo fragmento esperado queda en el top 3.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agente import BM25, cargar_base, responder  # noqa: E402

CASOS = Path(__file__).with_name("preguntas.csv")


def main() -> int:
    motor = BM25(cargar_base())
    filas = list(csv.DictReader(CASOS.open(encoding="utf-8")))
    ok_accion = ok_recup = respondibles = 0
    fallos = []
    for f in filas:
        r = responder(f["pregunta"], motor, usar_llm=False)
        if r.accion == f["accion_esperada"]:
            ok_accion += 1
        else:
            fallos.append(f"acción  | {f['pregunta']} -> {r.accion} ({r.motivo})")
        if f["accion_esperada"] == "responder":
            respondibles += 1
            top = [d.id for d, _ in motor.buscar(f["pregunta"], k=3)]
            if f["fragmento_esperado"] in top:
                ok_recup += 1
            else:
                fallos.append(f"recup.  | {f['pregunta']} -> {top}")
    print(f"Casos evaluados: {len(filas)}")
    print(f"Exactitud de la acción (responder/escalar): {ok_accion / len(filas):.0%}")
    print(f"Recuperación top-3 en preguntas respondibles: {ok_recup / respondibles:.0%}")
    if fallos:
        print("\nFallos:")
        print("\n".join("  " + x for x in fallos))
    return 0 if ok_accion / len(filas) >= 0.85 and ok_recup / respondibles >= 0.85 else 1


if __name__ == "__main__":
    raise SystemExit(main())
