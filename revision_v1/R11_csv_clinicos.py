# %% [markdown]
# # R11. Documentación de las correcciones de los CSV clínicos (obs. 12 del director)
# Compara los CSV originales de NewHandPD con los `_fixed` que usa `02c_caracteristicas_clinicas`
# (y por tanto la tabla 3.3 de la tesis) y genera:
# - `correcciones_resumen.csv`: registros cambiados por variable y tarea.
# - `correcciones_detalle.csv`: cada cambio (imagen, variable, valor original, valor corregido).
# - Comprobaciones de consistencia por sujeto (misma edad, género y mano en todas sus imágenes).
# Ajustar las rutas `CSV_CLINICOS_ORIGINALES` en config.py si los originales están en otra carpeta.

# %%
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else (os.path.join(os.getcwd(), 'revision_v1') if os.path.isdir('revision_v1') else os.getcwd()))  # noqa
import pandas as pd

import config as C
from comun import log

out = C.DIR_RES / '09_csv_clinicos'
out.mkdir(parents=True, exist_ok=True)
VARS = ['GENDER', 'RIGH/LEFT-HANDED', 'AGE', 'CLASS_TYPE', 'ID_PATIENT']


def leer(ruta):
    df = pd.read_csv(ruta, sep=None, engine='python')
    df.columns = [c.strip() for c in df.columns]
    return df


resumen, detalle, consist = [], [], []
for t in ('spiral', 'meander'):
    orig_p, fix_p = C.CSV_CLINICOS_ORIGINALES[t], C.CSV_CLINICOS_FIXED[t]
    if not orig_p.exists() or not fix_p.exists():
        log(f'AVISO: falta {orig_p if not orig_p.exists() else fix_p}; se omite {t}')
        continue
    o, f = leer(orig_p), leer(fix_p)
    clave = 'IMAGE_NAME' if 'IMAGE_NAME' in o.columns and 'IMAGE_NAME' in f.columns else o.columns[0]
    m = o.merge(f, on=clave, how='outer', suffixes=('_original', '_corregido'), indicator=True)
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
            detalle.append({'tarea': t, clave: r[clave], 'variable': v, 'original': r[f'{v}_original'],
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

pd.DataFrame(resumen).to_csv(out / 'correcciones_resumen.csv', index=False)
pd.DataFrame(detalle).to_csv(out / 'correcciones_detalle.csv', index=False)
pd.DataFrame(consist).to_csv(out / 'consistencia_por_sujeto.csv', index=False)
print(pd.DataFrame(resumen).to_string(index=False))
print(pd.DataFrame(consist).to_string(index=False))
log('La tabla 3.3 (demografía) se calculó con los archivos _fixed (02c los lee), es decir, después de la corrección.')
