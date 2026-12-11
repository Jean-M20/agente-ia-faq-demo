# 💬 Agente IA de atención (FAQ) con escalamiento a humano

Agente para responder preguntas frecuentes de aspirantes y estudiantes (requisitos, costos, jornadas, trámites) **usando solo una base de conocimiento controlada**, y que **pasa a un asesor humano** cuando la consulta es personal, sensible o no está en la base.

> Demo de portafolio con una institución ficticia ("Instituto Técnico Horizonte"). Reproduce el diseño de un agente que implementé para atención por chat, sin datos ni código de ninguna institución real.

```
$ python src/agente.py "¿Puedo pagar en cuotas?"
Agente: Puedes pagar el semestre de contado o en hasta cinco cuotas mensuales sin intereses. También hay descuento del 10 % por pronto pago antes del inicio de clases.
   ↳ responder · fuentes: costos-financiacion, grados-requisitos

$ python src/agente.py "Me cobraron dos veces la cuota"
Agente: Te voy a comunicar con un asesor para revisar tu caso. Mientras tanto, ¿me compartes tu nombre y el programa que cursas o te interesa?
   ↳ escalar · pago_personal
```

## Cómo funciona

```mermaid
flowchart TD
    P[Pregunta del usuario] --> G{¿Queja, pago personal,<br/>datos personales o pide humano?}
    G -->|sí| H[👤 Escalar a asesor]
    G -->|no| R[Recuperar fragmentos<br/>BM25 + sinónimos]
    R --> C{¿Puntaje ≥ umbral?}
    C -->|no| H
    C -->|sí| M{¿Hay API key?}
    M -->|no · modo demo| D[Responder con el fragmento]
    M -->|sí| L[LLM redacta usando SOLO el contexto]
    L -->|"responde ESCALAR"| H
    L --> A[Respuesta + fuentes]
```

- **Guardarraíles antes del modelo**: quejas, cobros, notas o datos de un estudiante específico nunca los responde el bot.
- **Base de conocimiento como única fuente**: el *prompt* del sistema ([`src/prompt_sistema.md`](src/prompt_sistema.md)) prohíbe inventar precios o fechas y obliga a responder `ESCALAR` si falta información.
- **Umbral de confianza**: si la recuperación no encuentra un fragmento suficientemente relevante, escala en vez de adivinar.
- **Trazabilidad**: cada respuesta indica qué fragmentos la sustentan.

## Pruébalo

```bash
python src/agente.py "¿Tienen jornada nocturna?"     # modo demo, sin dependencias
python src/agente.py --chat                          # conversación

pip install -r requirements.txt                      # modo LLM (opcional)
export ANTHROPIC_API_KEY=...                         # tu propia clave
python src/agente.py "¿Qué necesito para graduarme?"
```

Para adaptarlo a otra institución basta con editar [`conocimiento/base_conocimiento.md`](conocimiento/base_conocimiento.md): cada `## id` es un fragmento.

## Evaluación

```bash
python evaluacion/evaluar.py
```

30 preguntas etiquetadas ([`evaluacion/preguntas.csv`](evaluacion/preguntas.csv)): 23 que deben responderse y 7 que deben escalarse (quejas, cobros, notas personales y temas fuera de la base).

| Métrica | Resultado (modo demo) |
|---|---|
| Acción correcta (responder / escalar) | 100 % |
| Fragmento correcto en el top 3 | 100 % |

> El conjunto se usó también para ajustar los sinónimos y el umbral, así que estos números son optimistas: en producción conviene un conjunto de prueba separado con preguntas reales anonimizadas.

---

**English summary** — FAQ support agent for an education institute: dependency-free BM25 retrieval over a controlled knowledge base, hard guardrails that hand off complaints, personal billing and personal-record questions to a human, a confidence threshold, and an optional LLM mode (Anthropic API) that must answer only from retrieved context or reply `ESCALAR`. Ships with a labelled evaluation set.

**Stack:** Python · RAG (BM25) · Prompt engineering · Anthropic API (opcional) · **Autor:** [Jean Manotas](https://www.linkedin.com/in/jean-manotas) · Licencia MIT
