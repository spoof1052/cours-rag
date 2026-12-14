# Construire un RAG de zéro

Un cours pratique en 8 notebooks Jupyter. Tu y construis, pièce par pièce, un système qui répond à des questions sur le **rapport annuel d'une entreprise du CAC 40**, en citant ses pages et en refusant de répondre quand l'information n'y est pas.

Tout est codé à la main (numpy et quelques bibliothèques simples) pour comprendre chaque étape, sans framework magique. Le cours a été testé de bout en bout sur le document d'enregistrement universel (DEU) 2025 de **Bouygues** : les questions et les résultats de référence ci-dessous viennent de ce parcours.

**Niveau :** savoir lire du Python simple. **Durée :** environ 6 heures. **Coût :** quelques euros d'API Claude (étapes 5 et 6), le reste est gratuit.

---

## 1. Le parcours

1. Ouvre d'abord la **simulation interactive** (page web fournie avec le cours) : elle montre, avec des curseurs, ce qui se passe à chaque étape.
2. Fais ensuite les notebooks **dans l'ordre**. Chacun se termine par un récapitulatif et des exercices « À toi de jouer ». Les étapes 1 à 6 construisent le RAG. L'étape 7 est un approfondissement : ce qui change quand la base passe de milliers à des millions de chunks. Elle n'utilise pas Claude et peut se faire juste après l'étape 3. L'étape 8 réunit les méthodes de travail d'un ingénieur qui met en place un RAG sur les **documents internes d'une grande entreprise**.

Le fil « entreprise » commence dès le début : les encadrés **🏢 En entreprise** des étapes 1, 3, 4, 5, 6 et 7 montrent, au moment où la notion apparaît, ce qui change sur des documents internes :

| Étape | Encadré 🏢 |
|---|---|
| 1 | les métadonnées à prévoir dès le découpage (droits, version, propriétaire), repérage des données personnelles |
| 3 et 4 | filtrer la recherche selon les droits de l'utilisateur |
| 5 | l'injection de consignes cachées dans un document, et les parades |
| 6 | un jeu d'évaluation écrit avec les métiers, qui grandit avec l'usage et sert de test de non-régression |
| 7 | droits très sélectifs et documents périmés à grande échelle |
| 8 | la synthèse exécutable, avec la check-list de l'ingénieur |

| Notebook | Ce que tu construis | Durée |
|---|---|---|
| `01_charger_et_decouper` | PDF → texte page par page → réparation et nettoyage → chunks | 40 min |
| `02_embeddings` | TF-IDF fait main, puis un vrai modèle d'embeddings multilingue | 35 min |
| `03_base_vectorielle` | une base vectorielle en 30 lignes de numpy | 25 min |
| `04_recherche` | recherche sémantique, BM25 et hybride (RRF) | 40 min |
| `05_generation` | réponses rédigées par Claude, avec citations, abstention et reformulation | 35 min |
| `06_evaluation` | 58 questions, bulletin, analyse d'erreurs, améliorations mesurées | 60 min |
| `07_passage_a_l_echelle` | bases vectorielles à grande échelle : index IVF et graphe (HNSW), compression int8 et PQ, filtres, mises à jour, FAISS / pgvector / Qdrant | 60 min |
| `08_rag_en_entreprise` | RAG sur des documents internes : synchronisation des sources, droits d'accès et test de non-fuite, données personnelles, injection de consignes, conformité, exploitation, méthode projet | 60 min |

Les fichiers à garder **dans le même dossier que les notebooks** :
- `rag_outils.py` : les fonctions construites au fil du cours (chaque notebook importe ce qui a été vu avant) ;
- `jeu_bouygues.py` : les questions vérifiées pour le DEU Bouygues 2025.

---

## 2. Installation

Ouvre un terminal **dans le dossier `cours-rag`**.

### Windows (PowerShell)

Astuce : dans l'Explorateur, ouvre le dossier `cours-rag`, clique dans la barre d'adresse, tape `powershell`, puis appuie sur Entrée.

```
py --version
py -m pip install jupyter pypdf numpy matplotlib sentence-transformers anthropic
py -m pip install faiss-cpu         # optionnel, pour la fin de l'étape 7
py -m jupyter lab
```

- `py --version` doit afficher Python 3.10 ou plus. Sinon, installe Python depuis python.org en cochant « Add python.exe to PATH ».
- Sous Windows, on écrit `py` (et non `python3`), et on lance Jupyter avec `py -m jupyter lab` : la commande `jupyter` seule n'est souvent pas trouvée.
- `source .venv/bin/activate` ne fonctionne pas sous Windows. Ce n'est pas grave : l'installation ci-dessus n'en a pas besoin.
- Les avertissements « not on PATH » pendant l'installation sont sans gravité.

### Mac / Linux

```
python3 -m venv .venv
source .venv/bin/activate
pip install jupyter pypdf numpy matplotlib sentence-transformers anthropic
pip install faiss-cpu              # optionnel, pour la fin de l'étape 7
jupyter lab
```

### Dans Jupyter

Ouvre le dossier `cours-rag` dans le panneau de gauche, puis double-clique sur `01_charger_et_decouper.ipynb`. Exécute les cellules **une par une, de haut en bas**, avec **Maj + Entrée**.

---

## 3. Le document

Télécharge le **document d'enregistrement universel** le plus récent d'une entreprise du CAC 40 : site de l'entreprise, rubrique Investisseurs ou Finance, ou base BDIF de l'AMF. Place le **PDF** dans `cours-rag/data/` (crée le dossier s'il n'existe pas).

- **Conseillé : le DEU 2025 de Bouygues.** Si le nom du fichier contient « bouygues », les notebooks chargent automatiquement des questions vérifiées. Tu n'as rien à écrire, et tu peux comparer tes résultats à ceux de la section 7.
- **Autre entreprise :** tout fonctionne, mais tu écriras tes propres questions de test (étapes 4 à 6). Inspire-toi de `jeu_bouygues.py`.
- **Sans PDF :** tout tourne sur un extrait fictif de 8 pages (« Exemple SA », chiffres inventés). C'est pratique pour découvrir le cours, mais trop petit pour que les réglages fassent une différence.

À quoi t'attendre avec un vrai rapport (environ 570 pages) :
- environ 4 300 chunks ;
- 5 à 10 minutes pour l'encodage à l'étape 2, une seule fois (les vecteurs sont mis en cache dans `data/cache_vecteurs/`) ;
- 10 à 20 minutes pour la grille de l'étape 6.

---

## 4. Accès à Claude (étapes 5 et 6)

L'API Claude est facturée séparément de l'abonnement claude.ai.

1. Sur **platform.claude.com**, crée un compte, ajoute un peu de crédit (*Billing*), puis va dans **API keys → Create key**. Donne-lui un nom, par exemple `cours-rag`.
2. Enregistre la clé sur ton ordinateur :
   - **Windows (PowerShell)** : `setx ANTHROPIC_API_KEY "ta-clé"`, puis **ferme et rouvre** PowerShell **et** Jupyter. La clé n'est visible que dans les fenêtres ouvertes après la commande.
   - **Mac / Linux** : `export ANTHROPIC_API_KEY="ta-clé"` avant de lancer Jupyter.
3. **Ne colle jamais ta clé** dans un notebook, un fichier partagé ou une conversation.

Combien ça coûte ? L'étape 5 fait une dizaine d'appels, l'étape 8 une quinzaine. L'évaluation complète de l'étape 6 en fait 58, plus 6 pour la reformulation. Relancer l'évaluation, c'est repayer ces 58 appels : la section 6 explique comment recalculer un score sans rappeler Claude.

Sans clé, les étapes 5 et 6 tournent en **mode hors ligne** : à la place du LLM, une réponse extractive (la phrase la plus proche de la question). Toute la mécanique reste visible.

---

## 5. Messages normaux, à ne pas confondre avec des erreurs

- `You are sending unauthenticated requests to the HF Hub` : le modèle d'embeddings se télécharge sans compte Hugging Face. Sans effet.
- `cache-system uses symlinks…` (Windows) : le cache du modèle prend un peu plus de place. Sans effet.
- `Loading weights: 100%` : le modèle d'embeddings se charge. Normal à chaque notebook.
- `[*]` à gauche d'une cellule : elle travaille encore. Patiente.
- `Vecteurs réutilisés depuis le cache` : les embeddings ont déjà été calculés. Rien n'est recalculé.

---

## 6. Problèmes fréquents et solutions

| Symptôme | Cause | Solution |
|---|---|---|
| `'python3'` ou `'jupyter'` n'est pas reconnu (Windows) | commandes Mac/Linux | `py` et `py -m jupyter lab` |
| texte bizarre : « acƟonnaires », « /two.lf/zero.lf » | police du PDF | déjà réparé par `nettoyer()` à l'étape 1. Relance l'étape 1 si tes chunks datent d'avant |
| `ImportError` ou `AttributeError` sur une fonction de `rag_outils` | Python garde l'ancienne version en mémoire | *Kernel → Restart Kernel*, puis relance les cellules depuis le haut |
| impossible de supprimer ou remplacer le dossier (« en cours d'utilisation ») | un lecteur PDF ou Jupyter garde un fichier ouvert | ferme le lecteur PDF et Jupyter. Si ça bloque encore : *Moniteur de ressources → Processeur → Handles associés*, cherche le nom du dossier |
| réponses « [hors ligne] » à l'étape 5 | clé API absente ou non vue par Jupyter | `setx`, puis ferme et rouvre PowerShell **et** Jupyter |
| un chiffre juste compté ❌ à l'étape 6 | le test est trop strict (autre écriture du chiffre) | ajoute l'écriture à `"attendus"`, puis recalcule sans rappeler Claude (voir ci-dessous) |

**Recalculer le score sans rappeler Claude**, après avoir corrigé `jeu_bouygues.py` ou `rag_outils.py` (ne redémarre pas le noyau, sinon les réponses sont perdues) :

```python
import importlib, rag_outils, jeu_bouygues
importlib.reload(rag_outils); importlib.reload(jeu_bouygues)
nouveaux = {q["question"]: q["attendus"] for q in jeu_bouygues.JEU_BOUYGUES}
for l in lignes:
    l["attendus"] = nouveaux.get(l["question"], l["attendus"])
    l["exact"] = (rag_outils.est_abstention(l["reponse"]) if l["attendus"] is None
                  else rag_outils.contient_nombre(l["reponse"], l["attendus"]))
print(sum(l["exact"] for l in lignes), "/", len(lignes))
```

---

## 7. Résultats de référence (DEU Bouygues 2025)

Obtenus avec les réglages du cours : chunks de 800 caractères, modèle `paraphrase-multilingual-MiniLM-L12-v2`, recherche hybride et Claude. Tes chiffres peuvent varier de quelques questions.

**Score de bout en bout (58 questions) :**

| Version | Score | Ce qui a changé |
|---|---|---|
| premier essai | 38/58 | k = 4 extraits, et un test qui comptait mal certaines bonnes réponses |
| k = 10 | 47/58 | un seul réglage, avec un gain prédit à l'avance par le rang des bons chunks |
| test corrigé | **49/58 (84 %)** | « (655) » accepté pour 655 M€, abstentions formulées autrement reconnues |

Le cours utilise maintenant k = 10 et le test corrigé dès le départ : tu devrais obtenir directement un score proche de 49/58.

**Par type de question :** métiers 100 %, abstentions 100 %, chiffres clés 93 %, gouvernance 83 %, RH/ESG 80 %, paraphrases 67 %, tableaux 50 %, calculs 50 %.

**Ce qu'il faut en retenir :**
1. **Le test se trompe autant que le RAG.** Avant de corriger le RAG, vérifie la mesure : une autre écriture du chiffre (« 8,1 milliards » / « 8 098 ») ou un chiffre pris dans le mauvais tableau (CA « clients externes » au lieu du CA publié).
2. **Toutes les erreurs restantes viennent de la recherche.** Claude ne s'est jamais trompé sur un chiffre qu'il avait sous les yeux, et il n'a jamais inventé de réponse absente du document.
3. **Les tableaux et les paraphrases sont les points faibles.** Les chunks contextualisés et la reformulation (étape 6, sections 4 ter et 4 quater) les attaquent, avec des gains réels, mais aussi des pertes ailleurs.
4. **Avec 10 questions, on se trompe de conclusion.** Sur 10 questions, BM25 semblait meilleur que l'hybride. Sur 54, l'hybride est meilleur à toutes les tailles de chunk.

---

## 8. Résultats de référence de l'étape 7 (100 000 vecteurs synthétiques)

| Index | Ce qu'il lit ou garde | Rappel@10 |
|---|---|---|
| exhaustif | 100 % de la base | 1,00 |
| IVF, `nprobe` = 8 / 16 / 32 | 3 % / 6 % / 12 % de la base | 0,85 / 0,92 / 0,97 |
| graphe (HNSW simplifié), `ef` = 80 | 4,5 % de la base | 0,92 |
| int8 | 4 fois moins de mémoire | 0,99 |
| PQ seul / PQ + re-classement de 100 candidats | 32 fois moins de mémoire | 0,67 / 1,00 |
| post-filtrage sur une source rare (0,2 % de la base) | 100 candidats | 0,02 |

Avec FAISS sur la même machine : IVF 10 fois et HNSW 40 fois plus rapides que l'exhaustif, avec les mêmes rappels que les versions faites main.

---

## 9. Modes dégradés (pour que tout tourne partout)

- **Pas de modèle d'embeddings** (pas d'internet, `sentence-transformers` absent) : le cours bascule sur le TF-IDF maison de l'étape 2.
- **Pas d'accès à l'API Claude** : les étapes 5 et 6 renvoient une réponse « hors ligne » extractive, et la reformulation laisse la question inchangée.
- **FAISS absent** : la dernière comparaison de l'étape 7 est simplement ignorée.
- **Étape 8 sans Claude** : tout fonctionne (synchronisation, droits, test de non-fuite, journal), sauf la démonstration de l'injection de consignes, qui demande un vrai LLM.
