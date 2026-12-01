"""Genera las tablas en LaTeX (para el reporte) y en Markdown (para revisar rápido) a partir de las métricas."""
import math

NOMBRES = {
    "mediapipe": "MediaPipe sin cambios",
    "completo": "Sistema completo",
    "sin_iluminacion": "Sin gamma/CLAHE",
    "sin_filtros": "Sin filtros (bilateral/realce)",
    "sin_roi": "Sin recorte ampliado (ROI)",
    "sin_piel": "Sin segmentación de piel",
    "sin_flujo": "Sin relleno con flujo óptico",
    "sin_kalman": "Sin Kalman+RTS",
    "sin_correccion": "Sin corrección aprendida",
    "sencillo": "Detector sencillo (se detiene junto al objeto)",
    "difuso": "Lógica difusa (nuestro)",
    "svm": "SVM (nuestro)",
}


def f(x, d=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{x:.{d}f}"


def delta(x, ref, d=1, menor_mejor=False):
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in (x, ref)):
        return ""
    dv = x - ref
    signo = "+" if dv >= 0 else ""
    return f" ({signo}{dv:.{d}f})"


def tabla_objetivo1(m, titulo="DexYCB subject-01, secuencias de prueba"):
    b, o = m["mediapipe"], m["completo"]
    filas = [
        ("Tasa de detección (\\%) $\\uparrow$", "deteccion", 1, False),
        ("PCK@10\\,px (\\%) $\\uparrow$", "pck10", 1, False),
        ("PCK@10\\,px solo cuadros detectados (\\%)", "pck10_detectados", 1, False),
        ("Error medio (px) $\\downarrow$", "error_px", 2, True),
        ("Temblor (px/cuadro$^2$) $\\downarrow$", "temblor", 2, True),
    ]
    s = ["\\begin{table}[t]", "\\centering", f"\\caption{{Objetivo 1 contra MediaPipe ({titulo}).}}",
         "\\label{tab:obj1}", "\\resizebox{\\columnwidth}{!}{", "\\begin{tabular}{lccc}", "\\toprule",
         "Métrica & MediaPipe & Nuestro & Cambio \\\\", "\\midrule"]
    for nom, k, d, _ in filas:
        cambio = "--" if math.isnan(b[k]) or math.isnan(o[k]) else f"{o[k]-b[k]:+.{d}f}"
        s.append(f"{nom} & {f(b[k], d)} & {f(o[k], d)} & {cambio} \\\\")
    s += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(s)


def tabla_ablacion(m):
    ref = m["completo"]
    s = ["\\begin{table}[t]", "\\centering", "\\caption{Ablación: el sistema completo y el sistema sin cada etapa "
         "(entre paréntesis, cambio respecto al completo).}", "\\label{tab:ablacion}", "\\resizebox{\\columnwidth}{!}{",
         "\\begin{tabular}{lcccc}", "\\toprule",
         "Configuración & Det. (\\%) & PCK@10 (\\%) & Temblor & F1 (\\%) \\\\", "\\midrule"]
    orden = ["mediapipe", "completo"] + sorted(k for k in m if k.startswith("sin_"))
    for k in orden:
        if k not in m:
            continue
        r = m[k]
        if k in ("mediapipe", "completo"):
            s.append(f"{NOMBRES.get(k, k)} & {f(r['deteccion'])} & {f(r['pck10'])} & {f(r['temblor'], 2)} & {f(r['f1'])} \\\\")
            if k == "completo":
                s.append("\\midrule")
        else:
            s.append(f"{NOMBRES.get(k, k)} & {f(r['deteccion'])}{delta(r['deteccion'], ref['deteccion'])} & "
                     f"{f(r['pck10'])}{delta(r['pck10'], ref['pck10'])} & "
                     f"{f(r['temblor'], 2)}{delta(r['temblor'], ref['temblor'], 2)} & "
                     f"{f(r['f1'])}{delta(r['f1'], ref['f1'])} \\\\")
    s += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(s)


def tabla_agarre(ev, titulo="DexYCB, agarres"):
    s = ["\\begin{table}[t]", "\\centering", f"\\caption{{Objetivo 2: detección de eventos a $\\pm$5 cuadros ({titulo}).}}",
         "\\label{tab:agarre}", "\\resizebox{\\columnwidth}{!}{", "\\begin{tabular}{lcccc}", "\\toprule",
         "Detector & F1 (\\%) & Precisión (\\%) & Recall (\\%) & $|\\Delta t|$ medio \\\\", "\\midrule"]
    for k in ["sencillo", "difuso", "svm"]:
        if k in ev:
            r = ev[k]
            s.append(f"{NOMBRES.get(k, k)} & {f(r['f1'])} & {f(r['precision'])} & {f(r['recall'])} & {f(r.get('dt_medio'), 1)} \\\\")
    s += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(s)


def tabla_degradaciones(md):
    """md: {condicion: {"mediapipe": resumen, "completo": resumen}}"""
    nom = {"ninguna": "Original", "oscuro": "Poca luz (sintética)", "desenfoque": "Desenfoque por movimiento",
           "ruido": "Ruido"}
    s = ["\\begin{table}[t]", "\\centering", "\\caption{Robustez en DexYCB con degradaciones sintéticas "
         "(MediaPipe / nuestro).}", "\\label{tab:degradaciones}", "\\resizebox{\\columnwidth}{!}{",
         "\\begin{tabular}{lccc}", "\\toprule", "Condición & Det. (\\%) & PCK@10 (\\%) & Temblor \\\\", "\\midrule"]
    for c in ["ninguna", "oscuro", "desenfoque", "ruido"]:
        if c not in md:
            continue
        b, o = md[c]["mediapipe"], md[c]["completo"]
        s.append(f"{nom[c]} & {f(b['deteccion'])} / {f(o['deteccion'])} & {f(b['pck10'])} / {f(o['pck10'])} & "
                 f"{f(b['temblor'], 2)} / {f(o['temblor'], 2)} \\\\")
    s += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(s)


def markdown(m):
    cols = ["deteccion", "pck10", "pck10_detectados", "error_px", "temblor", "f1", "precision", "recall"]
    s = ["| config | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for k, r in m.items():
        s.append(f"| {k} | " + " | ".join(f(r.get(c), 2) for c in cols) + " |")
    return "\n".join(s)


ETAPAS = {
    "sin_iluminacion": "la corrección de iluminación",
    "sin_filtros": "los filtros bilateral y de realce",
    "sin_roi": "el recorte ampliado",
    "sin_piel": "la segmentación de piel",
    "sin_flujo": "el relleno con flujo óptico",
    "sin_kalman": "el filtro de Kalman con RTS",
    "sin_correccion": "la corrección aprendida",
}


def _ok(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


RESCATE = {"sin_iluminacion", "sin_filtros", "sin_roi", "sin_piel"}


def _lista(cosas, conj="y"):
    cosas = list(cosas)
    if len(cosas) <= 1:
        return "".join(cosas)
    return ", ".join(cosas[:-1]) + f" {conj} " + cosas[-1]


def texto_ablacion(ab):
    """Frases sobre la ablación: qué etapa pesa más en cada métrica y cuáles no aportaron o estorbaron."""
    if not ab or "completo" not in ab:
        return "??"
    ref = ab["completo"]
    etapas = [k for k in ab if k in ETAPAS]
    if not etapas:
        return "??"
    frases = []
    # daño al quitar: positivo = la etapa ayudaba
    metricas = [("deteccion", "la detección", "puntos", 1, False), ("pck10", "el PCK@10", "puntos", 1, False),
                ("temblor", "el temblor", "px/cuadro$^2$", 2, True)]
    por_etapa = {}
    for k, nom, unidad, d, menor in metricas:
        danos = [((ab[e][k] - ref[k]) if menor else (ref[k] - ab[e][k]), e) for e in etapas
                 if _ok(ab[e].get(k)) and _ok(ref.get(k))]
        if not danos:
            continue
        dmax, e = max(danos)
        if dmax > (0.005 if menor else 0.05):
            verbo = "sube" if menor else "baja"
            por_etapa.setdefault(e, []).append(f"{nom} {verbo} {dmax:.{d}f} {unidad}")
    for e, cambios in por_etapa.items():
        frases.append(f"sin {ETAPAS[e]}, {_lista(cambios)}")
    texto = ""
    if frases:
        texto = "Las etapas que más pesan son estas: " + "; ".join(frases) + ". "
    # etapas que no cambian nada o que estorban
    nulas, estorban = [], []
    for e in etapas:
        r = ab[e]
        dd = [ref[k] - r[k] for k in ("deteccion", "pck10") if _ok(r.get(k)) and _ok(ref.get(k))]
        dt = (r["temblor"] - ref["temblor"]) if _ok(r.get("temblor")) and _ok(ref.get("temblor")) else 0.0
        df = (ref["f1"] - r["f1"]) if _ok(r.get("f1")) and _ok(ref.get("f1")) else 0.0
        if all(abs(x) < 0.1 for x in dd) and abs(dt) < 0.01 and abs(df) < 0.5:
            nulas.append(e)
        elif any(x < -0.1 for x in dd) and not any(x > 0.1 for x in dd) and dt <= 0.01:
            estorban.append(e)
    if nulas:
        texto += "Quitar " + _lista([ETAPAS[e] for e in nulas], "o") + " no cambia ninguna métrica en más de una décima"
        if all(e in RESCATE for e in nulas):
            texto += (": son etapas de rescate y en estas secuencias MediaPipe casi nunca falla de la forma en que "
                      "ellas lo ayudan, así que su aporte no se pudo medir aquí. ")
        else:
            texto += ", así que en DexYCB no pudimos medir su aporte. "
    if estorban:
        texto += ("Sin " + _lista([ETAPAS[e] for e in estorban], "o") + " la detección o el PCK salen un poco "
                  "mejor; lo dejamos registrado como algo que no funcionó en DexYCB. ")
    return texto.strip() or "??"


def texto_degradaciones(dg):
    if not dg or "ninguna" not in dg:
        return "??"
    base = dg["ninguna"]
    frases = []
    for c in ("oscuro", "desenfoque"):
        if c not in dg:
            continue
        b, o = dg[c]["mediapipe"], dg[c]["completo"]
        pb = base["mediapipe"]["deteccion"] - b["deteccion"]
        po = base["completo"]["deteccion"] - o["deteccion"]
        nom = "poca luz" if c == "oscuro" else "desenfoque"
        if not frases:
            frases.append(f"Con {nom}, MediaPipe pierde {pb:.1f} puntos de detección respecto a la imagen original "
                          f"y nuestro sistema {po:.1f}, así que quedamos en {o['deteccion']:.1f}\\,\\% contra "
                          f"{b['deteccion']:.1f}\\,\\%.")
        else:
            frases.append(f"Con {nom} las pérdidas son de {pb:.1f} y {po:.1f} puntos "
                          f"({o['deteccion']:.1f}\\,\\% contra {b['deteccion']:.1f}\\,\\%).")
    return " ".join(frases) if frases else "??"


def texto_obj1(m, ab=None):
    """Qué métrica mejora más (en términos relativos) y qué etapa la explica según la ablación."""
    b, o = (m or {}).get("mediapipe"), (m or {}).get("completo")
    if not b or not o or not all(_ok(b.get(k)) and _ok(o.get(k)) for k in ("deteccion", "pck10", "temblor")):
        return "??"
    rel = {"temblor": (b["temblor"] - o["temblor"]) / max(b["temblor"], 1e-6),
           "pck10": (o["pck10"] - b["pck10"]) / max(b["pck10"], 1e-6),
           "deteccion": (o["deteccion"] - b["deteccion"]) / max(b["deteccion"], 1e-6)}
    k = max(rel, key=rel.get)
    nom = {"temblor": "el temblor", "pck10": "el PCK@10\\,px", "deteccion": "la detección"}[k]
    if rel[k] <= 0:
        return "Ninguna de las tres métricas mejora en estas secuencias."
    t = f"En términos relativos el cambio más grande es en {nom} ({100 * rel[k]:.0f}\\,\\%)"
    if ab and "completo" in ab:
        ref = ab["completo"]
        menor = k == "temblor"
        danos = [((ab[e][k] - ref[k]) if menor else (ref[k] - ab[e][k]), e) for e in ab
                 if e in ETAPAS and _ok(ab[e].get(k)) and _ok(ref.get(k))]
        if danos and max(danos)[0] > 0:
            t += f", y según la ablación lo explica sobre todo {ETAPAS[max(danos)[1]]}"
    return t + "."


def texto_tiempo(iv):
    if not iv or not _ok(iv.get("ms_nuestro")):
        return "??"
    fps = 1000.0 / max(iv["ms_nuestro"], 1e-6)
    cpu = str(iv.get("procesador", "?"))
    for c in "\\&%$#_{}":
        cpu = cpu.replace(c, " " if c == "\\" else "\\" + c)
    cpu = cpu.replace("(R)", "").replace("(TM)", "").replace("  ", " ").split(" with ")[0].strip()
    return (f"En la computadora donde corrimos la evaluación ({cpu}, "
            f"{iv.get('nucleos', '?')} hilos) MediaPipe sin cambios tarda {iv['ms_mediapipe']:.0f}\\,ms por cuadro en "
            f"nuestros videos de 1280$\\times$720 y el sistema completo {iv['ms_nuestro']:.0f}\\,ms, unos "
            f"{fps:.0f} cuadros por segundo, contando la lectura del video y el posproceso.")


def numeros_tex(m=None, ev=None, videos=None, info=None, ablacion=None, degr=None, info_videos=None):
    """Macros con los números principales (y unas frases armadas con ellos) para el texto del reporte."""
    nan = float("nan")
    m = m or {}
    ev = ev or {}
    b, o = m.get("mediapipe", {}), m.get("completo", {})
    g = lambda d, k, n=1: f(d.get(k, nan), n) if d else "??"
    lineas = [
        "% Generado por ejecutar_todo.py: no editar a mano",
        f"\\newcommand{{\\DetMP}}{{{g(b, 'deteccion')}}}",
        f"\\newcommand{{\\DetNos}}{{{g(o, 'deteccion')}}}",
        f"\\newcommand{{\\PckMP}}{{{g(b, 'pck10')}}}",
        f"\\newcommand{{\\PckNos}}{{{g(o, 'pck10')}}}",
        f"\\newcommand{{\\ErrMP}}{{{g(b, 'error_px', 2)}}}",
        f"\\newcommand{{\\ErrNos}}{{{g(o, 'error_px', 2)}}}",
        f"\\newcommand{{\\TemMP}}{{{g(b, 'temblor', 2)}}}",
        f"\\newcommand{{\\TemNos}}{{{g(o, 'temblor', 2)}}}",
        f"\\newcommand{{\\FSencillo}}{{{g(ev.get('sencillo', {}), 'f1')}}}",
        f"\\newcommand{{\\FDifuso}}{{{g(ev.get('difuso', {}), 'f1')}}}",
        f"\\newcommand{{\\FSVM}}{{{g(ev.get('svm', {}), 'f1')}}}",
        f"\\newcommand{{\\NVideosEval}}{{{(info or {}).get('videos', '??')}}}",
        f"\\newcommand{{\\TextoObjUno}}{{{texto_obj1(m, ablacion)}}}",
        f"\\newcommand{{\\TextoAblacion}}{{{texto_ablacion(ablacion)}}}",
        f"\\newcommand{{\\TextoDegradaciones}}{{{texto_degradaciones(degr)}}}",
        f"\\newcommand{{\\TextoTiempo}}{{{texto_tiempo(info_videos)}}}",
    ]
    claves = {"buena": "Buena", "poca": "Oscuro", "rapido": "Rapido"}
    if videos:
        dm = [v["mediapipe"]["deteccion"] for v in videos.values()]
        dn = [v["nuestro"]["deteccion"] for v in videos.values()]
        fm = [v["mediapipe"]["f1"] for v in videos.values()]
        fn = [v["nuestro"]["f1"] for v in videos.values()]
        tm = [v["mediapipe"]["temblor"] for v in videos.values()]
        tn = [v["nuestro"]["temblor"] for v in videos.values()]
        lineas += [f"\\newcommand{{\\VidDetMP}}{{{sum(dm) / len(dm):.1f}}}",
                   f"\\newcommand{{\\VidDetNos}}{{{sum(dn) / len(dn):.1f}}}",
                   f"\\newcommand{{\\VidFMP}}{{{sum(fm) / len(fm):.1f}}}",
                   f"\\newcommand{{\\VidFNos}}{{{sum(fn) / len(fn):.1f}}}",
                   f"\\newcommand{{\\VidTemMP}}{{{sum(tm) / len(tm):.2f}}}",
                   f"\\newcommand{{\\VidTemNos}}{{{sum(tn) / len(tn):.2f}}}"]
        for clave, macro in (("entrenados", "VidFEnt"), ("svm", "VidFSVM")):
            xs = [v[clave]["f1"] for v in videos.values() if clave in v]
            lineas.append(f"\\newcommand{{\\{macro}}}{{{sum(xs) / len(xs):.1f}}}" if xs
                          else f"\\newcommand{{\\{macro}}}{{??}}")
        for nombre, v in videos.items():
            for pista, cm in claves.items():
                if pista in nombre.lower():
                    lineas += [f"\\newcommand{{\\Vid{cm}DetMP}}{{{v['mediapipe']['deteccion']:.1f}}}",
                               f"\\newcommand{{\\Vid{cm}DetNos}}{{{v['nuestro']['deteccion']:.1f}}}",
                               f"\\newcommand{{\\Vid{cm}TemMP}}{{{v['mediapipe']['temblor']:.2f}}}",
                               f"\\newcommand{{\\Vid{cm}TemNos}}{{{v['nuestro']['temblor']:.2f}}}",
                               f"\\newcommand{{\\Vid{cm}F}}{{{v['nuestro']['f1']:.1f}}}"]
    else:
        lineas += ["\\newcommand{\\VidDetMP}{??}", "\\newcommand{\\VidDetNos}{??}",
                   "\\newcommand{\\VidFMP}{??}", "\\newcommand{\\VidFNos}{??}",
                   "\\newcommand{\\VidTemMP}{??}", "\\newcommand{\\VidTemNos}{??}",
                   "\\newcommand{\\VidFEnt}{??}", "\\newcommand{\\VidFSVM}{??}"]
    # las que falten quedan en ?? para que el reporte compile igual
    for cm in claves.values():
        for suf in ("DetMP", "DetNos", "TemMP", "TemNos", "F"):
            nombre = f"\\Vid{cm}{suf}"
            if not any(l.startswith(f"\\newcommand{{{nombre}}}") for l in lineas):
                lineas.append(f"\\newcommand{{{nombre}}}{{??}}")
    return "\n".join(lineas) + "\n"


def vacias():
    """Tablas con '--' para que el reporte compile antes de tener resultados."""
    nan = float("nan")
    r = {k: nan for k in ["deteccion", "pck10", "pck10_detectados", "error_px", "temblor", "f1", "precision",
                          "recall", "dt_medio"]}
    m = {"mediapipe": r, "completo": r, **{k: r for k in NOMBRES if k.startswith("sin_")}}
    ev = {"sencillo": r, "difuso": r, "svm": r}
    md = {"ninguna": {"mediapipe": r, "completo": r}, "oscuro": {"mediapipe": r, "completo": r},
          "desenfoque": {"mediapipe": r, "completo": r}}
    return {
        "objetivo1.tex": tabla_objetivo1(m),
        "agarre_dexycb.tex": tabla_agarre(ev),
        "ablacion.tex": tabla_ablacion(m),
        "degradaciones.tex": tabla_degradaciones(md),
    }
