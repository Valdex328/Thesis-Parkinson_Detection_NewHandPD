# %% [markdown]
# # 11. Documentación de las correcciones de los CSV clínicos
# Compara los CSV originales de NewHandPD con los `_fixed` que usa `02_caracteristicas_clinicas`
# (y por tanto la tabla 3.3 de la tesis) y genera:
# - `correcciones_resumen.csv`: registros cambiados por variable y tarea.
# - `correcciones_detalle.csv`: cada cambio (imagen, variable, valor original, valor corregido).
# - Comprobaciones de consistencia por sujeto (misma edad, género y mano en todas sus imágenes).
# Ajustar las rutas `CSV_CLINICOS_ORIGINALES` en config.py si los originales están en otra carpeta.
# Si falta cualquiera de los cuatro archivos de entrada (originales y corregidos, de las dos tareas) termina con
# error y no escribe nada. Sus resultados están versionados: solo hace falta repetirlo si cambian los CSV clínicos.

# %%
import sys, os; _dir_scripts = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(); sys.path.insert(0, os.path.join(_dir_scripts, '..', 'src') if os.path.isdir(os.path.join(_dir_scripts, '..', 'src')) else os.path.join(_dir_scripts, 'src'))  # noqa
import pandas as pd

import config as C
from comun import log

TAREAS = ('spiral', 'meander')
faltan = [str(ruta) for t in TAREAS for ruta in (C.CSV_CLINICOS_ORIGINALES[t], C.CSV_CLINICOS_FIXED[t])
          if not ruta.exists()]
if faltan:
    sys.exit('ERROR: faltan archivos de entrada; no se escribió nada. Ajustar CSV_CLINICOS_ORIGINALES en '
             'src/config.py o colocarlos:\n  ' + '\n  '.join(faltan))
out = C.DIR_RES / '09_csv_clinicos'
VARS = ['GENDER', 'RIGH/LEFT-HANDED', 'AGE', 'CLASS_TYPE', 'ID_PATIENT']
COLS_DETALLE = ['tarea', 'IMAGE_NAME', 'variable', 'original', 'corregido']


def leer(ruta):
    df = pd.read_csv(ruta, sep=None, engine='python')
    df.columns = [c.strip() for c in df.columns]
    return df


resumen, detalle, consist = [], [], []
for t in TAREAS:
    orig_p, fix_p = C.CSV_CLINICOS_ORIGINALES[t], C.CSV_CLINICOS_FIXED[t]
    o, f = leer(orig_p), leer(fix_p)
    clave = 'IMAGE_NAME' if 'IMAGE_NAME' in o.columns and 'IMAGE_NAME' in f.columns else o.columns[0]
    # Los nombres de imagen pueden escribirse distinto en el original y en el corregido (mayúsculas,
    # separadores, ceros a la izquierda): se empareja por sujeto y número de repetición.
    import re

    def normalizar(n):
        n = str(n)
        s = re.search(r'([HPhp])\s*0*(\d+)', n.split('-')[-1] if '-' in n else n)
        r = re.search(r'(?:sp|mea|me)\D*(\d+)', n, re.I)
        return f'{s.group(1).upper()}{int(s.group(2))}-{int(r.group(1))}' if s and r else n
    sin_emparejar = set(o[clave].astype(str)) ^ set(f[clave].astype(str))
    if sin_emparejar:
        log(f'{t}: {len(sin_emparejar)} nombres no coinciden literalmente; ejemplos:', sorted(sin_emparejar)[:6])
        o['_clave'] = o[clave].map(normalizar)
        f['_clave'] = f[clave].map(normalizar)
        assert o['_clave'].is_unique and f['_clave'].is_unique, 'la clave normalizada no es única; revisar nombres'
        o = o.rename(columns={clave: f'{clave}_orig_nombre'})
        clave_m = '_clave'
    else:
        clave_m = clave
    m = o.merge(f, on=clave_m, how='outer', suffixes=('_original', '_corregido'), indicator=True)
    clave = clave_m if clave_m != '_clave' else clave
    resumen.append({'tarea': t, 'variable': '(registros)', 'registros_original': len(o), 'registros_corregido': len(f),
                    'solo_en_original': int((m._merge == 'left_only').sum()),
                    'solo_en_corregido': int((m._merge == 'right_only').sum())})
    for v in VARS:
        if f'{v}_original' not in m.columns:
            continue
        a, b = m[f'{v}_original'].astype(str).str.strip(), m[f'{v}_corregido'].astype(str).str.strip()
        dif = m[(m._merge == 'both') & (a != b)]
        resumen.append({'tarea': t, 'variable': v, 'registros_cambiados': len(dif),
                        'sujetos_afectados': dif.get('_ID_EXAM_corregido', dif.get('ID_PATIENT_corregido', pd.Series())).nunique()})
        for _, r in dif.iterrows():
            detalle.append({'tarea': t, 'IMAGE_NAME': r[clave], 'variable': v, 'original': r[f'{v}_original'],
                            'corregido': r[f'{v}_corregido']})
    # consistencia por sujeto en el archivo corregido
    suj = '_ID_EXAM' if '_ID_EXAM' in f.columns else 'ID_PATIENT'
    for v in ('GENDER', 'RIGH/LEFT-HANDED', 'AGE'):
        if v in f.columns:
            n = f.groupby(suj)[v].nunique()
            consist.append({'tarea': t, 'variable': v, 'sujetos_con_valores_distintos_corregido': int((n > 1).sum())})
    if suj in o.columns:
        for v in ('GENDER', 'RIGH/LEFT-HANDED', 'AGE'):
            if v in o.columns:
                n = o.groupby(suj)[v].nunique()
                consist.append({'tarea': t, 'variable': v, 'sujetos_con_valores_distintos_original': int((n > 1).sum())})

out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(resumen).to_csv(out / 'correcciones_resumen.csv', index=False)
pd.DataFrame(detalle, columns=COLS_DETALLE).to_csv(out / 'correcciones_detalle.csv', index=False)
pd.DataFrame(consist).to_csv(out / 'consistencia_por_sujeto.csv', index=False)
print(pd.DataFrame(resumen).to_string(index=False))
print(pd.DataFrame(consist).to_string(index=False))
log('La tabla 3.3 (demografía) se calculó con los archivos _fixed (el notebook 02 los lee), es decir, después de la corrección.')
