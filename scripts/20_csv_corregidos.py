# %% [markdown]
# # 20. Construcción de los CSV clínicos corregidos
# Genera `NewSpiral_fixed.csv` y `NewMeander_fixed.csv` (los que lee el notebook 02_caracteristicas_clinicas) a
# partir de los CSV originales de NewHandPD (`NewSpiral.csv` y `NewMeander.csv`, de la descarga oficial) y de
# `resultados/09_csv_clinicos/correcciones_detalle.csv` (cada cambio: imagen, variable, valor original y corregido).
# Todo se lee y se escribe como texto, para conservar los valores tal como están (p. ej. ID_PATIENT = 059).
# Uso:
#   python scripts/20_csv_corregidos.py                      originales en CSV_CLINICOS_ORIGINALES (config.py),
#                                                            salida en CSV_CLINICOS_FIXED
#   python scripts/20_csv_corregidos.py ORIG_DIR SALIDA_DIR  originales en ORIG_DIR, salida en SALIDA_DIR
#   ... --comparar REF_DIR                                   compara la salida con otros *_fixed.csv (celda a celda)
# Termina con error si una corrección no encuentra su imagen o si el valor original no coincide.

# %%
import sys, os; _dir_scripts = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(); sys.path.insert(0, os.path.join(_dir_scripts, '..', 'src') if os.path.isdir(os.path.join(_dir_scripts, '..', 'src')) else os.path.join(_dir_scripts, 'src'))  # noqa
import io
from pathlib import Path

import pandas as pd

import config as C
from comun import log

ARCHIVOS = {'spiral': ('NewSpiral.csv', 'NewSpiral_fixed.csv'), 'meander': ('NewMeander.csv', 'NewMeander_fixed.csv')}
args = [a for a in sys.argv[1:] if not a.startswith('--')]
ref_dir = Path(sys.argv[sys.argv.index('--comparar') + 1]) if '--comparar' in sys.argv else None
if ref_dir is not None:
    args.remove(str(ref_dir)) if str(ref_dir) in args else None
if len(args) >= 2:
    entradas = {t: Path(args[0]) / o for t, (o, _) in ARCHIVOS.items()}
    salidas = {t: Path(args[1]) / f for t, (_, f) in ARCHIVOS.items()}
else:
    entradas, salidas = C.CSV_CLINICOS_ORIGINALES, C.CSV_CLINICOS_FIXED

det = pd.read_csv(C.DIR_RES / '09_csv_clinicos' / 'correcciones_detalle.csv', dtype=str)


def leer(ruta):
    # los originales de NewHandPD terminan las líneas con CR; se leen como texto
    texto = open(ruta, newline="", encoding="utf-8").read().replace("\r\n", "\n").replace("\r", "\n")
    df = pd.read_csv(io.StringIO(texto), dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    return df


errores = 0
for t in ARCHIVOS:
    df = leer(entradas[t])
    if t == 'spiral':
        # en el NewSpiral.csv original, las 124 filas de pacientes nombran la imagen como meandro (mea1-P1.jpg);
        # el archivo de imágenes es sp1-P1.jpg
        mal = df.IMAGE_NAME.str.match(r'^mea\d')
        df.loc[mal, 'IMAGE_NAME'] = df.loc[mal, 'IMAGE_NAME'].str.replace(r'^mea(\d)', r'sp\1', regex=True)
        log(f'spiral: {int(mal.sum())} nombres de imagen corregidos (mea -> sp)')
    d = det[det.tarea == t]
    for _, r in d.iterrows():
        fila = df.index[df.IMAGE_NAME == r.IMAGE_NAME]
        if len(fila) != 1:
            log(f'ERROR {t}: la imagen {r.IMAGE_NAME} aparece {len(fila)} veces'); errores += 1; continue
        actual = df.at[fila[0], r.variable]
        if actual.strip() != str(r.original).strip():
            log(f'ERROR {t}: {r.IMAGE_NAME} {r.variable} vale {actual}, se esperaba {r.original}'); errores += 1; continue
        df.at[fila[0], r.variable] = str(r.corregido)
    if errores:
        sys.exit(f'{errores} correcciones no se pudieron aplicar; no se escribió nada')
    salidas[t].parent.mkdir(parents=True, exist_ok=True)
    # mismo formato que los *_fixed.csv del laboratorio: CRLF y sin salto de línea final
    salidas[t].write_bytes(df.to_csv(index=False, lineterminator='\r\n').rstrip('\r\n').encode('utf-8'))
    log(f'{t}: {len(d)} correcciones aplicadas -> {salidas[t]}')
    if ref_dir is not None:
        ref = leer(ref_dir / ARCHIVOS[t][1])
        igual = list(ref.columns) == list(df.columns) and ref.shape == df.shape and (ref.values == df.values).all()
        if not igual and ref.shape == df.shape:
            dif = (ref.values != df.values)
            log(f'{t}: {int(dif.sum())} celdas distintas; ejemplos:',
                [(df.IMAGE_NAME.iloc[i], df.columns[j], df.iat[i, j], ref.iat[i, j]) for i, j in zip(*dif.nonzero())][:5])
        log(f'{t}: idéntico a {ref_dir / ARCHIVOS[t][1]}' if igual else f'{t}: DISTINTO de la referencia')
