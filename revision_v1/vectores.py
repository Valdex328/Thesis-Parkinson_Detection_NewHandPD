"""Definición de los vectores multimodales (misma construcción que 02h, pero ajustada por partición)."""
import config as C
from comun import leer_json


def componentes_descriptor(nombre_descriptor):
    """Componentes del grupo descriptor dentro de un vector multimodal (como 02h): BoVW con power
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


def nombre_vector(descriptor, cuello):
    return f'{cuello} + {descriptor}'


def vectores_seleccionados():
    """{nombre: (descriptor, cuello)} para los 3 descriptores de R03 y los 4 cuellos de botella."""
    desc = leer_json(C.DIR_RES / '02_descriptores' / 'descriptores_seleccion.json')['seleccionados']
    return {nombre_vector(d, k): (d, k) for d in desc for k in C.CUELLOS}


def seleccion_sistema():
    return leer_json(C.DIR_RES / '04_vectores' / 'seleccion_sistema.json')
