# Resultados

Todas as avaliações usam **StratifiedGroupKFold (5 folds)** agrupando pelo id da
foto original, então variantes aumentadas (`_aug_*`) da mesma foto nunca caem em
folds diferentes. Os números são, por isso, diretamente comparáveis e não estão
inflados pelo augmentation. São 10 classes e 122 fotos originais.

## Evolução

| Etapa | Dataset | Landmarks | CNN | Fusão |
|-------|:-------:|:---------:|:---:|:-----:|
| Baseline (features de landmark simples) | 605 | 0.878 | — | — |
| + features geométricas (v2) | 605 | 0.899 | — | — |
| + abordagem CNN nos recortes | 605 | 0.899 | 0.879 | 0.936 |
| **+ espelhamento horizontal** | **1211** | **0.950** | 0.882 | **0.963** |

**Melhor configuração: fusão sobre o dataset espelhado — 0.963** (média ponderada
das probabilidades, w_lm = 0.50). Isso é **+8.5 pontos** sobre o baseline original.

## Dois aprendizados centrais

### 1. As abordagens são complementares (por isso a fusão vence)

| Classe | Landmarks (recall) | CNN (recall) | Fusão (recall) |
|--------|:------------------:|:------------:|:--------------:|
| Dhyana | 0.86 | 0.92 | 0.94 |
| Uttarabodhi | 0.95 | 0.94 | 0.97 |
| Abhaya | 0.93 | 0.72 ❌ | 0.93 |
| Karana | 1.00 | 0.83 ❌ | 1.00 |
| Hakini | 0.95 | 0.80 ❌ | 0.96 |
| Vitarka | 0.89 | 0.72 ❌ | 0.90 |

- **Landmarks** são ótimos com a geometria 3D limpa das poses (mãos abertas, dedos
  bem definidos). Originalmente falhavam onde os dedos se ocluem (Dhyana,
  Uttarabodhi), mas o espelhamento + mais dados corrigiu bastante isso.
- A **CNN** vê a forma global da mão recortada — robusta à oclusão, porém mais
  fraca nas distinções finas de ângulo de dedo das mãos abertas.
- A **fusão** deixa cada modelo dominar onde é forte. O peso ótimo (busca em
  `fusion_cv.py`) foi **w_lm = 0.50** — com os landmarks já fortes, os dois
  contribuem igualmente.

### 2. O espelhamento horizontal foi o maior ganho isolado

Espelhar cada foto (e suas rotações) ensina o modelo que um mudra é o mesmo
**independente da mão usada (esquerda/direita) e de onde aparece no quadro**, em
vez de decorar a pose/região fixa das fotos originais. Efeito:

| | antes (605) | depois (1211, espelhado) |
|---|:---:|:---:|
| Landmarks | 0.899 | **0.950** |
| Vitarka (recall) | 0.73 | **0.90** |
| Uttarabodhi (recall) | 0.79 | **0.95** |
| Fusão | 0.936 | **0.963** |

Note que a **CNN quase não mudou** (0.879 → 0.882): ela já aplicava
`RandomHorizontalFlip` durante o treino, ou seja, já "via" espelhamentos online.
O ganho veio todo da abordagem de landmarks, que usa features fixas extraídas do
disco e não tinha essa invariância.

## Matriz de confusão — Fusão (linhas = verdadeiro, colunas = predito)

```
              Abha  Dhar  Dhya  Haki  Kara  Nama  Utta  Vajr  Vajr  Vita
      Abhaya   111     0     0     0     8     1     0     0     0     0
Dharmachakra     0   110     4     0     1     0     0     0     0     2
      Dhyana     0     2   111     0     0     0     5     0     0     0
      Hakini     0     0     0   115     0     4     0     1     0     0
      Karana     0     0     0     0   120     0     0     0     0     0
    Namaskar     0     0     0     0     0   129     0     0     0     0
 Uttarabodhi     0     0     4     0     0     0   123     0     0     0
       Vajra     0     0     0     0     0     0     0   120     0     0
Vajrapradama     0     0     0     0     0     1     0     0   119     0
     Vitarka    10     0     0     0     0     2     0     0     0   108
```

Todas as 10 classes têm recall ≥ 0.90. Recall perfeito (1.00): Karana, Namaskar,
Vajra. O resíduo de erro mais visível é Abhaya↔Karana e Vitarka→Abhaya (poses de
mão aberta com silhueta parecida).

## Reproduzir

```bash
# augmentation (rode uma vez; já aplicado ao dataset versionado)
cd landmarks && python augment_all.py && python mirror_augment.py

# Abordagem A — Landmarks
python cache_landmarks.py && python train_v2.py          # 0.950

# Abordagem B — CNN
cd ../cnn && python make_crops.py && python train_cnn.py  # 0.882

# Abordagem C — Fusão (recomendada)
cd ../ensemble && python fusion_cv.py                     # 0.963
```
