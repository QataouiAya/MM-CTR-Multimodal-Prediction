# 🎬 MM-CTR — Prédiction multimodale du taux de clic

Projet réalisé pour le **MM-CTR Challenge** (WebConf 2025, plateforme Codabench). À partir de l'historique de visionnage d'un utilisateur et du contenu d'une vidéo candidate (titre, couverture, tags), le modèle prédit la **probabilité de clic** sur cette vidéo. La mesure de performance est l'**AUC**.

Le pipeline comporte deux parties :

- **Task 1 — Embeddings multimodaux** : fusion du texte (BERT) et de l'image (CLIP) en un vecteur de 128 dimensions par vidéo.
- **Task 2 — Modèle CTR** : un **DIN** (*Deep Interest Network*) entraîné de bout en bout, avec une attention de la vidéo candidate sur l'historique.

![Score Codabench](https://img.shields.io/badge/Codabench-0.7765-1E88E5)
![AUC validation](https://img.shields.io/badge/AUC%20validation-0.7761-2E8B57)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-DIN-EE4C2C?logo=pytorch&logoColor=white)

---

## 🏗️ Pipeline de bout en bout (graphical abstract)

![Graphical abstract du pipeline MM-CTR](images/graphical_abstract.png)

## 📦 Données

Jeu de données **MicroLens_1M_x2** fourni par les organisateurs (non redistribué dans ce dépôt) :

| Fichier | Lignes | Contenu |
|---|---|---|
| `train.parquet` | 6 155 540 | historique (50 vidéos), vidéo candidate, niveaux de likes et de vues, label |
| `valid.parquet` | 340 220 | même format, pour la validation |
| `test_unlabeled.parquet` | 343 025 | même format, sans label |
| `item_info.parquet` | 91 718 | tags, embedding 128-d fourni (ligne 0 = padding) |
| `item_raw_feature.parquet` | 91 717 | titre, embedding BERT (768-d), embedding CLIP-RN50 (1024-d) |

Le taux de clic est d'environ **20 %**. Aucun utilisateur du test n'apparaît dans le train.

## 🧠 Approche

### Task 1 — Embeddings multimodaux (BERT + CLIP → 128-d)

1. Standardisation (z-score) de chaque dimension, séparément pour le texte (768-d) et l'image (1024-d).
2. Pondération de chaque bloc par `1/√dimension`, pour que le texte et l'image pèsent autant dans la fusion.
3. Concaténation (1792-d), puis **PCA non supervisée** vers 128 dimensions, ajustée sur les items uniquement.
4. Remise à l'échelle des embeddings fournis ; la ligne 0 (padding) reste à zéro.

Un contrôle de bon sens affiche, pour quelques vidéos, les 3 voisins les plus proches (similarité cosinus) afin de vérifier que les titres proches ont des thèmes proches.

### Task 2 — Modèle CTR : DIN

| Composant | Détail |
|---|---|
| Représentation d'une vidéo (96-d) | embedding d'identifiant (32-d) + moyenne des 5 tags (32-d) + projection linéaire de l'embedding 128-d (32-d) |
| Attention sur l'historique | entrée `[q, k, q−k, q·k]` (384-d), MLP 384 → 512 → 256 → 1, softmax masqué (le padding est ignoré), somme pondérée des 50 vidéos de l'historique |
| Vecteur final (256-d) | candidat (96-d) + intérêt de l'utilisateur (96-d) + embedding de likes (32-d) + embedding de vues (32-d) |
| MLP de prédiction | 256 → 1024 → 512 → 256 → 1 (BatchNorm, ReLU, dropout 0,2) |
| Entraînement | BCE avec logits, Adam (lr = 1e-3, batch 8192), arrêt anticipé sur l'AUC de validation (patience 3) |
| Régularisation | *weight decay* sélectif sur les tables d'embeddings uniquement (`emb_wd`) |
| Taille | environ 4,57 M de paramètres (d = 32) |

Règles du challenge respectées : un seul réseau de neurones, pas d'ensemble de modèles, pas d'augmentation de données, et seul l'embedding 128-d des items est remplacé.

## 📊 Résultats

### Score Codabench

![Classement Codabench](images/codabench_submission.jpeg)

Classement Codabench : **17ᵉ**, score **0.7765**.

### Essais sur l'ensemble de validation (AUC)

| Essai | Embeddings | `emb_wd` | AUC validation |
|---|---|---|---|
| DIN de départ | fournis | 0 | 0.7324 |
| régularisation | fournis | 1e-6 | 0.7448 |
| régularisation | fournis | 1e-5 | 0.7602 |
| régularisation | fournis | 1e-4 | 0.7748 |
| régularisation | fournis | 2e-4 | 0.7737 |
| régularisation | fournis | 5e-4 | 0.7611 |
| **`t1_pca` (meilleur)** | **BERT + CLIP + PCA (maison)** | **1e-4** | **0.7761** |

Autres constats :

- La régularisation des embeddings est le levier le plus efficace : l'AUC passe de 0.7324 à 0.7748 avec les embeddings fournis.
- Les embeddings maison (BERT + CLIP + PCA) apportent un gain supplémentaire, faible mais mesuré à réglages identiques (0.7761 contre 0.7748).
- `d = 64` plafonne autour de 0.770 : on garde `d = 32`.
- Pour le meilleur modèle : accuracy de 0.8127 (contre 0.800 en prédisant toujours « pas de clic »), moyenne des prédictions sur le test de 0.2006, proche du taux de clic réel.

> Un écart d'environ 0.001 entre deux essais identiques est du bruit : seuls les gains plus grands comptent.

---

## 🚀 Reproduire les résultats

Les notebooks sont écrits pour **Google Colab avec GPU** et un dossier de travail `MyDrive/MMCTR_Reproduction` sur Google Drive.

1. Télécharger `MicroLens_1M_x2.zip` depuis la page du challenge et le déposer dans `MMCTR_Reproduction/data/raw/`.
2. Exécuter `notebooks/01_Task1_embeddings_multimodaux.ipynb` en entier : il prépare `data/processed/`, crée `src/`, fabrique `item_emb128_pca.npy` et entraîne le modèle `t1_pca`.
3. Exécuter `notebooks/02_Task2_modele_CTR_DIN.ipynb` : entraînement (cellule `CFG` à modifier d'un essai à l'autre), puis génération du fichier de soumission.
4. Déposer le zip généré (`prediction.csv` avec les colonnes `ID` et `Task1&2`, 343 025 lignes) sur Codabench.

```bash
pip install -r requirements.txt
```

> ⚠️ Le notebook Task 1 doit être exécuté **avant** le Task 2. Pour éviter les crashs de mémoire, les historiques sont convertis en fichiers `.npy` compacts (`int32`) plutôt que lus en entier depuis les parquet.
