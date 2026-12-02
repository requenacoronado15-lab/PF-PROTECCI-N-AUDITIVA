"""Reglas de decision del sistema de verificacion de EPP (sin dependencias de YOLO, facil de probar)."""
CASCO, CASCO_PA, CHALECO, PA = "Casco", "Casco con proteccion auditiva", "Chaleco", "Proteccion auditiva"
UMBRAL_RUIDO_DB = 85.0   # zona ruidosa si ruido >= umbral (criterio NIOSH 85 dB(A)); configurable


def evaluar(conteos: dict, ruido_db: float, umbral_db: float = UMBRAL_RUIDO_DB) -> dict:
    """conteos = {nombre_clase: n_detecciones_estables}. Devuelve el evento (nivel, mensajes, faltantes)."""
    n = lambda c: int(conteos.get(c, 0))
    zona_ruidosa = ruido_db >= umbral_db
    pa_sola = n(PA)                                   # orejeras sin casco asociado
    cascos = n(CASCO) + n(CASCO_PA)
    trabajadores = max(cascos + pa_sola, n(CHALECO))
    con_pa = n(CASCO_PA) + pa_sola
    mensajes, faltantes, nivel = [], [[] for _ in range(trabajadores)], "OK"

    if trabajadores == 0:
        return dict(nivel="OK", ruido_db=ruido_db, zona_ruidosa=zona_ruidosa, trabajadores=0,
                    faltantes=[], mensajes=["Sin trabajadores en escena."])
    if zona_ruidosa and con_pa < trabajadores:
        nivel = "CRITICA"
        mensajes.append(f"CRITICA: {trabajadores - con_pa} trabajador(es) sin proteccion auditiva en zona ruidosa ({ruido_db:.0f} dB).")
        for i in range(con_pa, trabajadores):
            faltantes[i].append("Proteccion auditiva")
    for i in range(pa_sola):                          # orejeras detectadas sin casco
        mensajes.append(f"ADVERTENCIA: trabajador {i + 1} con orejeras pero sin casco.")
        faltantes[i].append("Casco")
        nivel = nivel if nivel == "CRITICA" else "ADVERTENCIA"
    if n(CHALECO) < trabajadores:
        mensajes.append(f"ADVERTENCIA: {trabajadores} trabajador(es) y solo {n(CHALECO)} chaleco(s) detectado(s).")
        nivel = nivel if nivel == "CRITICA" else "ADVERTENCIA"
    return dict(nivel=nivel, ruido_db=ruido_db, zona_ruidosa=zona_ruidosa, trabajadores=trabajadores,
                faltantes=faltantes, mensajes=mensajes or ["Cumple: EPP completo."])
