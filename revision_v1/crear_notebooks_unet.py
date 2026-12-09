"""Genera R04_unet_{efficientnet,resnet}_colab.ipynb a partir de 02d y 02e (obs. 2 y 11 del director).

Cambios respecto a la V1:
- Validación interna: 8 sujetos del entrenamiento (4 sanos y 4 con EP, semilla 42, mismos que
  R00_particiones). La U-Net entrena con los 38 restantes (originales y aumentadas).
- ReduceLROnPlateau, punto de control (época de menor pérdida) y elección de la tasa de aprendizaje
  con la pérdida de la validación interna. El conjunto de prueba ya no interviene en el entrenamiento.
- Dice e IoU en prueba se calculan una sola vez, con el punto de control ya fijado.
- Los cuellos de botella se extraen para las 4048 imágenes de entrenamiento y las 160 de prueba.
Uso: python revision_v1/crear_notebooks_unet.py  (desde la raíz del repositorio)
"""
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
NB = RAIZ / 'notebooks'


def fuente(celda):
    return ''.join(celda['source'])


def poner(celda, texto):
    celda['source'] = texto.splitlines(keepends=True)
    if celda['cell_type'] == 'code':
        celda['outputs'] = []
        celda['execution_count'] = None


def codigo(texto):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
            'source': texto.splitlines(keepends=True)}


def md(texto):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': texto.splitlines(keepends=True)}


def reemplazar(celda, viejo, nuevo):
    s = fuente(celda)
    assert s.count(viejo) == 1, (viejo[:60], s.count(viejo))
    poner(celda, s.replace(viejo, nuevo))


CABECERA = """# REVISIÓN V1 (diciembre de 2026): U-Net {nombre} sin usar el conjunto de prueba

**Qué cambia frente a la V1 (observaciones 2 y 11 del director):**
- Validación interna con 8 sujetos del entrenamiento (los mismos de `revision_v1/R00_particiones.py`).
  La U-Net entrena con los otros 38 sujetos (originales y aumentadas).
- La tasa de aprendizaje, el `ReduceLROnPlateau` y el punto de control se eligen con la pérdida de la
  validación interna. **El conjunto de prueba no se usa durante el entrenamiento.**
- Dice e IoU en prueba se calculan una sola vez, al final, con el punto de control ya fijado.

**Cómo usarlo (plan acordado):**
1. Variante de búsqueda (máscara HSV, `MASCARA = 'gray_dual_rgb'`): `LR_CANDIDATAS = [1e-3, 3e-4, 1e-4]`.
2. Otra variante del mismo backbone (Otsu, `MASCARA = 'gray_single'`): `LR_CANDIDATAS = [<la elegida en 1>]`.
3. Descargar de Drive `bottleneck_features.npz` y `metricas_prueba.json` de cada variante a
   `revision_v1_datos/unet/{carpeta}_<MASCARA>/` en el equipo del laboratorio.

Cada tasa se guarda en Drive al terminar: si Colab se desconecta, al volver a ejecutar se salta lo ya hecho.
"""

CONFIG_REVISION = """# ============================================================
#  REVISIÓN V1 — CONFIGURAR AQUÍ
# ============================================================
BACKBONE = '{clave}'
MASCARA = 'gray_dual_rgb'          # 'gray_dual_rgb' (HSV) | 'gray_single' (Otsu)
LR_CANDIDATAS = [1e-3, 3e-4, 1e-4]  # búsqueda; para la otra máscara: [tasa elegida]
N_VAL_SUJETOS = 8                   # validación interna (4 sanos + 4 con EP)
SEMILLA = 42
# Si R00_particiones.py imprimió otra lista de sujetos de validación, pégala aquí para usar
# exactamente la misma (si se deja vacía, se calcula igual que en R00).
VAL_SUJETOS_MANUAL = []

# Carpeta de Drive con train_images.npz y test_images.npz de cada máscara
GDRIVE_URLS = {{
    'gray_single': 'https://drive.google.com/drive/folders/1zljf3ab9KEdMFiIK58pi-DS_ucAakhd8?usp=drive_link',
    'gray_dual_rgb': 'PEGAR_AQUI_EL_ENLACE_DE_LA_CARPETA_HSV',
}}
assert not GDRIVE_URLS[MASCARA].startswith('PEGAR'), 'Falta el enlace de Drive de la máscara ' + MASCARA
"""

LOADERS = """IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
import re
from torch.utils.data import Subset
from sklearn.model_selection import train_test_split


class ParkinsonsNPZDataset(Dataset):
    \"\"\"Pares (imagen, mascara) desde un .npz (igual que la V1).\"\"\"
    def __init__(self, npz_path: Path):
        data = np.load(npz_path, allow_pickle=True)
        self.images = data['images']
        self.rgb    = self.images.ndim == 4
        self.masks  = data['masks'].astype(np.float32)
        self.labels = data['labels'].astype(np.int64)
        self.tasks  = data['tasks']  if 'tasks'  in data.files else np.array([''] * len(self.labels))
        self.groups = data['groups'] if 'groups' in data.files else np.array([''] * len(self.labels))
        self.filenames = data['filenames'] if 'filenames' in data.files else np.array([''] * len(self.labels))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img  = torch.from_numpy(self.images[idx])
        mask = torch.from_numpy(self.masks[idx])
        if self.rgb:
            img = img.permute(2, 0, 1).clone()
        else:
            img = img.unsqueeze(0).expand(3, -1, -1).clone()
        img  = (img - IMAGENET_MEAN) / IMAGENET_STD
        return img.float(), mask.unsqueeze(0).float(), self.labels[idx]


def sujeto(nombre):
    return re.search(r'-([HP]\\d+)', str(nombre)).group(1)


def es_original(nombre):
    return re.match(r'^[A-Za-z]+\\d+-[HP]\\d+\\.[A-Za-z0-9]+$', str(nombre)) is not None


def build_loaders(cfg):
    train_ds = ParkinsonsNPZDataset(cfg['train_npz'])   # 4048 imágenes (se usa completo para extraer)
    test_ds  = ParkinsonsNPZDataset(cfg['test_npz'])
    suj = np.array([sujeto(n) for n in train_ds.filenames])
    # validación interna: misma regla que R00_particiones (sujetos ordenados, estratificado, semilla 42)
    tabla = sorted({(s, int(l)) for s, l in zip(suj, train_ds.labels)})
    sujetos, etiquetas = [t[0] for t in tabla], [t[1] for t in tabla]
    if VAL_SUJETOS_MANUAL:
        val = set(VAL_SUJETOS_MANUAL)
    else:
        _, v = train_test_split(np.array(sujetos), test_size=N_VAL_SUJETOS, stratify=etiquetas, random_state=SEMILLA)
        val = set(v.tolist())
    idx_ent = [i for i, s in enumerate(suj) if s not in val]
    idx_val = [i for i, (s, n) in enumerate(zip(suj, train_ds.filenames)) if s in val and es_original(n)]
    print(f'Validación interna ({len(val)} sujetos): {sorted(val)}')
    print(f'  entrenamiento: {len(idx_ent)} imágenes | validación: {len(idx_val)} originales')
    pin = DEVICE.type == 'cuda'
    kw = dict(batch_size=cfg['batch_size'], num_workers=cfg['num_workers'], pin_memory=pin,
              persistent_workers=cfg['num_workers'] > 0)
    train_loader = DataLoader(Subset(train_ds, idx_ent), shuffle=True, **kw)
    val_loader   = DataLoader(Subset(train_ds, idx_val), shuffle=False, **kw)
    test_loader  = DataLoader(test_ds, shuffle=False, **kw)
    return train_loader, val_loader, test_loader, train_ds, test_ds, sorted(val)


train_loader, val_loader, test_loader, train_ds, test_ds, VAL_SUJETOS = build_loaders(CFG)
imgs_b, masks_b, labels_b = next(iter(train_loader))
print(f'Batch imagen : {tuple(imgs_b.shape)}  dtype={imgs_b.dtype}')
"""

ENTRENAMIENTO = """import copy, json, shutil


def _congelar_encoder(flag):
    mods = [model.enc] if hasattr(model, 'enc') else [model.enc_conv1, model.enc_pool, model.enc_l1,
                                                        model.enc_l2, model.enc_l3]
    for m in mods:
        for p in m.parameters():
            p.requires_grad = not flag


def entrenar_con_lr(lr):
    \"\"\"Entrena desde los mismos pesos iniciales con la tasa `lr`. Punto de control, scheduler y
    criterio con la pérdida de la VALIDACIÓN INTERNA (no se usa el conjunto de prueba).\"\"\"
    carpeta = CFG['output_dir'] / f'lr_{lr:g}'
    carpeta.mkdir(parents=True, exist_ok=True)
    hecho = carpeta / 'resumen.json'
    if hecho.exists():
        print(f'lr={lr:g}: ya entrenada, se salta ({hecho})')
        return json.load(open(hecho))
    model.load_state_dict(ESTADO_INICIAL)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=CFG['lr_factor'],
                                                           patience=CFG['lr_patience'])
    if CFG['freeze_encoder']:
        _congelar_encoder(True)
    hist = {'train': [], 'val': []}
    mejor, mejor_epoca = float('inf'), 0
    for epoch in range(1, CFG['num_epochs'] + 1):
        if CFG['freeze_encoder'] and epoch == CFG['freeze_epochs'] + 1:
            _congelar_encoder(False)
        tr = run_epoch(model, train_loader, optimizer, CFG, training=True)
        vl = run_epoch(model, val_loader, optimizer, CFG, training=False)
        scheduler.step(vl['loss'])
        hist['train'].append(tr); hist['val'].append(vl)
        marca = ''
        if vl['loss'] < mejor:
            mejor, mejor_epoca = vl['loss'], epoch
            torch.save(model.state_dict(), carpeta / 'best_model.pt')
            marca = ' *'
        print(f'lr={lr:g} epoch {epoch:3d}/{CFG["num_epochs"]} tr_loss={tr["loss"]:.4f} '
              f'val_loss={vl["loss"]:.4f} val_dice={vl["dice"]:.4f} '
              f'lr_actual={optimizer.param_groups[0]["lr"]:.1e}{marca}')
    res = {'lr': lr, 'mejor_val_loss': mejor, 'mejor_epoca': mejor_epoca,
           'val_dice_mejor': hist['val'][mejor_epoca - 1]['dice'], 'historia': hist}
    json.dump(res, open(hecho, 'w'))
    return res


resultados_lr = {lr: entrenar_con_lr(lr) for lr in LR_CANDIDATAS}
LR_ELEGIDA = min(resultados_lr, key=lambda lr: resultados_lr[lr]['mejor_val_loss'])
history = resultados_lr[LR_ELEGIDA]['historia']
ckpt_path = CFG['output_dir'] / 'best_model.pt'
shutil.copy(CFG['output_dir'] / f'lr_{LR_ELEGIDA:g}' / 'best_model.pt', ckpt_path)
seleccion = {'backbone': BACKBONE, 'mascara': MASCARA, 'lr_elegida': LR_ELEGIDA,
             'val_sujetos': VAL_SUJETOS,
             'candidatas': {f'{lr:g}': {k: v for k, v in r.items() if k != 'historia'}
                            for lr, r in resultados_lr.items()}}
json.dump(seleccion, open(CFG['output_dir'] / 'seleccion_lr.json', 'w'), indent=2)
print(json.dumps(seleccion, indent=2))
print(f'\\nTasa elegida (menor pérdida de validación interna): {LR_ELEGIDA:g}')
"""

EVAL_PRUEBA = """# Dice e IoU en el conjunto de prueba: UNA sola vez, con el punto de control ya fijado
import json
model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
model.eval()
test_metrics = run_epoch(model, test_loader, None, CFG, training=False)
print('\\n=== Resultados en prueba (punto de control elegido con la validación interna) ===')
for k, v in test_metrics.items():
    print(f'  {k:12s}: {v:.4f}')
json.dump({'backbone': BACKBONE, 'mascara': MASCARA, 'lr_elegida': LR_ELEGIDA,
           'mejor_epoca': resultados_lr[LR_ELEGIDA]['mejor_epoca'],
           'val_sujetos': VAL_SUJETOS, 'n_parametros': int(sum(p.numel() for p in model.parameters())),
           **{f'prueba_{k}': float(v) for k, v in test_metrics.items()}},
          open(CFG['output_dir'] / 'metricas_prueba.json', 'w'), indent=2)
print('Guardado:', CFG['output_dir'] / 'metricas_prueba.json')
"""


def transformar(origen, destino, nombre, clave, carpeta_drive):
    nb = json.load(open(NB / origen, encoding='utf-8'))
    celdas = nb['cells']

    def buscar(texto):
        hits = [i for i, c in enumerate(celdas) if texto in fuente(c)]
        assert len(hits) == 1, (texto, hits)
        return hits[0]

    # cabecera
    celdas.insert(0, md(CABECERA.format(nombre=nombre, carpeta=clave)))
    # configuración de la revisión antes de la descarga
    i = buscar("GDRIVE_FOLDER_URL = '")
    celdas.insert(i, codigo(CONFIG_REVISION.format(clave=clave)))
    i = buscar("GDRIVE_FOLDER_URL = '")
    s = fuente(celdas[i])
    linea = [l for l in s.splitlines() if l.startswith('GDRIVE_FOLDER_URL = ')][0]
    reemplazar(celdas[i], linea, 'GDRIVE_FOLDER_URL = GDRIVE_URLS[MASCARA]')
    # carpeta de Drive por backbone, máscara y revisión
    i = buscar('DRIVE_OUTPUT = Path(')
    s = fuente(celdas[i])
    linea = [l for l in s.splitlines() if 'DRIVE_OUTPUT = Path(' in l][0]
    reemplazar(celdas[i], linea.strip(),
               f"DRIVE_OUTPUT = Path(f'/content/drive/MyDrive/Tesis_Parkinson/revision_v1/{carpeta_drive}_{{MASCARA}}')")
    # CFG: sin lr fija (la fija la búsqueda)
    i = buscar("'lr'          : 1e-4,")
    reemplazar(celdas[i], "'lr'          : 1e-4,", "'lr'          : None,   # se elige con la validación interna")
    # loaders con validación interna
    i = buscar('def build_loaders(cfg):')
    poner(celdas[i], LOADERS)
    # estado inicial del modelo para que todas las tasas partan de los mismos pesos
    i = buscar('n_params = sum(p.numel() for p in model.parameters())')
    celdas.insert(i + 1, codigo("import copy\nESTADO_INICIAL = copy.deepcopy(model.state_dict())\n"
                                "print('Pesos iniciales guardados para reiniciar cada tasa de aprendizaje.')\n"))
    # bucle de entrenamiento
    i = buscar('best_val_loss = float(\'inf\')')
    poner(celdas[i], ENTRENAMIENTO)
    # evaluación en prueba
    i = buscar('test_metrics = run_epoch(model, test_loader, None, CFG, training=False)')
    poner(celdas[i], EVAL_PRUEBA)
    # metadatos: limpiar salidas
    for c in celdas:
        if c['cell_type'] == 'code':
            c['outputs'] = []
            c['execution_count'] = None
    json.dump(nb, open(NB / destino, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('creado', NB / destino)


transformar('02d_unet_efficientnet_colab.ipynb', 'R04_unet_efficientnet_colab.ipynb', 'EfficientNet-B1',
            'efficientnet', 'unet_efficientnet')
transformar('02e_unet_resnet_colab.ipynb', 'R04_unet_resnet_colab.ipynb', 'ResNet-18', 'resnet', 'unet_resnet')
