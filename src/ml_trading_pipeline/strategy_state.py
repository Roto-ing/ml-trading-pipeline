# Este archivo: los estados de la estrategia: VALIDATED, RESEARCH_ONLY y ABSTAIN.
"""Estados de activación financiera de una estrategia (sin dependencias pesadas).

* ``VALIDATED``     – evidencia OOS neta de costes suficiente: puede abrir posiciones paper.
* ``RESEARCH_ONLY`` – genera señales/diagnóstico pero **no abre operaciones**.
* ``ABSTAIN``       – umbral ``+inf``: no opera y la razón queda explícita.

La regla de seguridad vive aquí y la usan el artefacto, el servicio live y el dashboard:
solo ``VALIDATED`` con umbral finito puede operar.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

VALIDATED = "VALIDATED"
RESEARCH_ONLY = "RESEARCH_ONLY"
ABSTAIN = "ABSTAIN"
STATES = (VALIDATED, RESEARCH_ONLY, ABSTAIN)


def resolve_state(activation: Mapping[str, Any] | None, threshold: float) -> tuple[str, str]:
    """Devuelve ``(estado, razón)`` efectivos de un artefacto.

    * Umbral ``+inf`` → ``ABSTAIN`` siempre, aunque la metadata diga otra cosa.
    * Sin metadata de validación (artefacto legado) → ``RESEARCH_ONLY``: nunca se
      asume un edge que no se demostró.
    """
    if math.isinf(threshold) and threshold > 0:
        reason = (activation or {}).get("reason") or "threshold=+inf: la validación no encontró un umbral con expectativa neta positiva"
        return ABSTAIN, str(reason)
    if not activation:
        return RESEARCH_ONLY, "legacy_artifact_without_oos_validation"
    state = str(activation.get("state", RESEARCH_ONLY)).upper()
    if state not in STATES:
        return RESEARCH_ONLY, f"estado_desconocido:{state}"
    return state, str(activation.get("reason", ""))


def may_open_positions(state: str, threshold: float) -> bool:
    return state == VALIDATED and math.isfinite(threshold)
