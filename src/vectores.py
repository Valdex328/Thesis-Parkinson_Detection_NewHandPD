"""Definición de los vectores multimodales (ajustados dentro de cada partición)."""
import config as C
from comun import bloque_fijo, leer_json


def componentes_descriptor(nombre_descriptor):
    """Componentes del grupo descriptor dentro de un vector multimodal: BoVW con power
    normalization; HOG y Sobel-Hist 4x4 con PCA a 200 por bloque; Sobel-Hist Global sin PCA."""
    bovw = leer_json(C.DIR_RES / '01_bovw' / 'bovw_eleccion.json')
    comps = []
    for parte in nombre_descriptor.split(' + '):
        if parte in C.DESCRIPTORES_BOVW:
            d = parte.split('-')[0]
            comps.append({'tipo': 'bovw', 'desc': d, 'k': bovw[d]['k'], 'puntos': bovw[d]['puntos'],
                          'pnorm': True, 'grupo': 'descriptor'})
        else:
            comps.append({'tipo': 'fijo', 'nombre': parte, 'pca': parte != 'Sobel-Hist Global',
                          'grupo': 'descriptor'})
    return comps


def componentes_vector(descriptor, cuello, con_descriptor=True, con_cuello=True, con_clinico=True):
    comps = []
    if con_descriptor:
        comps += componentes_descriptor(descriptor)
    if con_cuello:
        comps.append({'tipo': 'cuello', 'clave': cuello, 'grupo': 'cuello'})
    if con_clinico:
        comps.append({'tipo': 'clinico', 'grupo': 'clinico'})
    return comps


def dimension_vector(descriptor, cuello):
    """Dimensión nominal del vector completo (criterio de simplicidad del desempate): BoVW = k;
    descriptor con PCA = PCA_COMPONENTES; descriptor sin PCA, su ancho; cuello de botella = 256 y 3 clínicas."""
    d = 0
    for c in componentes_descriptor(descriptor):
        if c['tipo'] == 'bovw':
            d += c['k']
        else:
            d += C.PCA_COMPONENTES if c['pca'] else bloque_fijo(c['nombre']).shape[1]
    return d + 256 + len(C.COLUMNAS_CLINICAS)


def nombre_vector(descriptor, cuello):
    return f'{cuello} + {descriptor}'


def vectores_seleccionados():
    """{nombre: (descriptor, cuello)} para los 3 descriptores del script 03 y los 4 cuellos de botella."""
    desc = leer_json(C.DIR_RES / '02_descriptores' / 'descriptores_seleccion.json')['seleccionados']
    return {nombre_vector(d, k): (d, k) for d in desc for k in C.CUELLOS}


def seleccion_sistema():
    return leer_json(C.DIR_RES / '04_vectores' / 'seleccion_sistema.json')
