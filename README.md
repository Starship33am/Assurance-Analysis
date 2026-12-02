# Test technique — Consultant IA | Periclès Group

Ce dépôt présente une preuve de concept appliquée à l'assurance, organisée en trois parties : prédiction du churn, recherche documentaire augmentée par IA générative (RAG) et mise à disposition du modèle de churn via une API REST. Les choix méthodologiques, les résultats et les limites sont détaillés dans les notebooks.

## 1. Structure du projet

| Emplacement | Contenu |
|---|---|
| `data/dataset_assurance_churn.csv` | Données clients et variable cible `churned`. |
| `data/fiches_produits/` | Les 20 fiches PDF d'assurance. |
| `partie1_ml/` | Notebook d'analyse et de modélisation, `feature_eng.py` et `model.joblib`. |
| `partie2_rag/` | Notebook RAG et export `results.json`. |
| `partie3_mlops/` | API FastAPI, Dockerfile, exemple de requête JSON et tests. |
| `requirements.txt` | Dépendances de l'environnement de travail. |
| `requirements-api.txt` | Dépendances nécessaires à l'inférence et à l'API. |

## 2. Installation et reproduction

Depuis la racine du dépôt, avec Python 3.12 (version de base utilisée pour l'image Docker) :

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
jupyter lab
```

Exécuter les notebooks dans l'ordre de leurs cellules, depuis leurs dossiers respectifs afin de conserver les chemins relatifs. La partie RAG est indépendante des parties ML et MLOps. Le premier lancement du notebook RAG nécessite un accès à Hugging Face pour télécharger le modèle d'embeddings s'il n'est pas déjà en cache. Aucun accès à une API de génération payante n'est nécessaire dans la configuration simulée.

## 3. Partie 1 — Prédiction du churn

L'objectif est d'identifier les clients susceptibles de résilier leur contrat dans les trois prochains mois afin de soutenir une campagne de rétention proactive.

L'exploration analyse les distributions, les valeurs manquantes, les valeurs extrêmes et les différences entre clients résiliés et non résiliés. Le feature engineering intègre des indicateurs métier, notamment les ratios de sinistralité, le coût moyen des sinistres, la rentabilité estimée du contrat, la récence de la dernière interaction et un score de risque composite. L'imputation et le traitement des valeurs extrêmes sont intégrés au preprocessing afin de rendre les transformations réutilisables à l'inférence.

Plusieurs configurations sont comparées par validation croisée stratifiée, notamment la régression logistique et les approches de gestion du déséquilibre par pondération des classes et suréchantillonnage. Le modèle finalement retenu est une **régression logistique avec `class_weight="balanced"`**, privilégiant la qualité du classement des risques, la simplicité et l'interprétabilité. Le seuil de décision est déterminé à partir des prédictions hors-fold de l'ensemble d'entraînement, avant évaluation sur le jeu de test réservé.

Résultats de validation croisée de la configuration retenue :

| Métrique | Score |
|---|---:|
| ROC-AUC | 0,6725 |
| Average Precision | 0,4169 |
| F1-score | 0,4527 |
| Recall | 0,6531 |

Résultats sur le jeu de test holdout (modèle retenu, seuil optimisé sur les prédictions hors-fold) :

| Métrique | Score |
|---|---:|
| ROC-AUC | 0,714 |
| Precision | 0,351 |
| Recall | 0,755 |
| F1-score | 0,479 |
| Seuil de décision | 0,489 |

Le modèle présente une capacité discriminante modérée et identifie 75,5 % des clients résiliants du jeu de test. La précision de 35,1 % implique cependant un nombre important de faux positifs, dont le coût doit être pris en compte dans une campagne de rétention. Le seuil optimisé sur l'entraînement favorise ici le rappel sur le holdout, au prix d'une baisse de la précision et du F1-score par rapport au seuil de 0,5. La matrice de confusion et l'analyse d'interprétabilité sont présentées dans le notebook ML. Les résultats de validation croisée ne doivent pas être confondus avec ceux du test holdout.

Le modèle et son preprocessing sont sérialisés dans `partie1_ml/model.joblib`. La version de l'artefact est identifiée dans l'API à partir de son empreinte SHA-256.

**Limites :** volume de données limité, capacité discriminante modérée et absence de validation sur une période future indépendante. Le seuil devrait être réévalué en fonction du coût des campagnes de rétention, de la valeur client et de la capacité opérationnelle des équipes. Une validation temporelle et une analyse de calibration seraient également pertinentes avant un déploiement métier.

## 4. Partie 2 — Recherche documentaire augmentée (RAG)

Le pipeline est construit avec LlamaIndex et PyMuPDF. Les 20 fiches produit sont extraites puis découpées à l'aide de `SemanticSplitterNodeParser`. Le découpage sémantique privilégie la cohérence du contenu plutôt qu'une taille fixe ; il utilise un tampon d'une phrase et un seuil de rupture au 90e percentile. Les 193 chunks obtenus sont enrichis de métadonnées (source, produit, formule, type de document et identifiant).

Le modèle multilingue `intfloat/multilingual-e5-small`, exécuté sur CPU, est retenu pour traiter le corpus francophone avec des ressources limitées. Les embeddings sont stockés dans ChromaDB avec une recherche vectorielle fondée sur la distance cosinus. Pour chaque question, les cinq premiers chunks, leurs scores et le prompt sont conservés.

### Évaluation et amélioration

La pertinence des chunks est annotée manuellement à partir des fiches produit. Le baseline est comparé à une recherche avec filtrage dynamique par métadonnées, qui limite les résultats au produit et à la formule demandés tout en conservant les FAQ correspondantes. Le modèle d'embeddings, le découpage et le nombre de résultats sont inchangés.

| Métrique | Baseline | Filtrage par métadonnées |
|---|---:|---:|
| Precision@5 | 0,320 | Non réévaluée |
| Context Precision | 0,817 | Non réévaluée |
| MRR | 0,800 | 0,900 |
| Conformité au périmètre métier | 68 % | 100 % |

Le filtrage élimine les huit chunks hors périmètre sur les 25 résultats étudiés. Pour la question portant sur la franchise Auto Premium, le chunk contenant la réponse attendue passe du deuxième au premier rang. Les annotations initiales suffisent au calcul comparatif du MRR, car aucun nouveau chunk n'apparaît avant le premier résultat déjà identifié comme pertinent. En revanche, la Precision@5 et la Context Precision n'ont pas été recalculées après filtrage, faute d'annotation complémentaire.

### Périmètre réalisé et limites

La génération a été simulée avec `MockLLM` en raison des contraintes de mémoire et d'accès à un modèle de génération. Le retrieval, l'indexation et la construction du prompt ont été exécutés ; **la génération effective des réponses n'a pas été validée avec un LLM réel**. Le champ de réponse générée est donc laissé à `null` dans l'export, et les métriques Faithfulness et Answer Relevancy ne sont pas évaluées. Le système est une preuve de concept de recherche documentaire et de préparation du contexte, et non un assistant conversationnel entièrement opérationnel.

Le filtrage ne garantit ni la pertinence ni l'exhaustivité du contexte. Les perspectives comprennent un parsing et un chunking sensibles à la structure des tableaux et des FAQ, une recherche hybride dense/BM25, un reranking multilingue et un agent d'évaluation LLM-as-a-Judge fondé sur une grille technique et métier, calibrée sur des annotations humaines. Ces évolutions n'ont pas été implémentées ni mesurées.

## 5. Partie 3 — MLOps et mise en production

L'API FastAPI expose le modèle de la partie 1 et réutilise son preprocessing afin d'assurer la cohérence entre entraînement et inférence.

| Endpoint | Fonction |
|---|---|
| `GET /health` | Statut du service et version du modèle. |
| `POST /predict` | Validation des données d'entrée et restitution de l'identifiant client, de la probabilité de churn, de la prédiction et du niveau de risque. |
| `GET /docs` | Documentation interactive OpenAPI. |

### Comment lancer l'API

**Avec Docker (depuis la racine du dépôt)**

```bash
docker build -t churn-api -f partie3_mlops/Dockerfile .
docker run --rm --name churn-api-test -p 127.0.0.1:8001:8000 churn-api
```

Le port 8001 est utilisé côté hôte pour éviter un conflit éventuel avec un service local sur le port 8000. Le service écoute sur le port 8000 dans le conteneur. Le contexte de build doit rester la racine du dépôt, car l'image embarque le modèle et le module de feature engineering de la partie 1.

Dans un second terminal, toujours depuis la racine :

```bash
curl -fsS http://127.0.0.1:8001/health
curl -fsS http://127.0.0.1:8001/predict \
  -H 'Content-Type: application/json' \
  --data-binary @partie3_mlops/example.json
```

Consulter les logs et arrêter le service :

```bash
docker logs churn-api-test
docker stop churn-api-test
```

**Sans Docker (depuis la racine du dépôt)**

```bash
python -m pip install -r requirements-api.txt
PYTHONPATH=partie1_ml python -m uvicorn partie3_mlops.app:app \
  --host 127.0.0.1 --port 8000
```

Les mêmes requêtes peuvent être envoyées sur `http://127.0.0.1:8000`. La documentation interactive est disponible à l'adresse `http://127.0.0.1:8000/docs`.

### Logging et stratégie de monitoring

Chaque prédiction journalise un événement structuré `churn_prediction` contenant l'horodatage, la version du modèle, les variables d'entrée et les résultats de l'inférence. Les appels à `/health` et `/predict` ainsi que l'émission d'un événement de prédiction ont été vérifiés lors des essais locaux. Le journal de validation du modèle `cc36454df108` contient notamment des réponses HTTP 200 pour les deux endpoints.

Les distributions des variables observées en production pourraient être comparées régulièrement à une population de référence issue de l'entraînement. Par exemple, après une catastrophe naturelle, la distribution de `montant_sinistres_eur` pourrait évoluer fortement. Une telle dérive doit être analysée par région et par produit afin de distinguer un changement réel du portefeuille d'un problème de données ou de collecte.

Deux indicateurs seraient suivis en priorité :

- **Population Stability Index (PSI)** sur les variables influentes et le score de churn : détecter les changements de distribution des entrées ou des prédictions avant que les labels réels soient disponibles. Les seuils d'alerte seraient calibrés sur des données historiques.
- **Recall de la classe churn** au seuil opérationnel : mesurer, lorsque les résiliations à trois mois sont observables, la proportion des futurs résiliants effectivement détectés. Une baisse du recall peut réduire l'efficacité des campagnes de rétention. La précision et le volume de clients ciblés compléteraient le suivi pour maîtriser le coût opérationnel.

Les erreurs HTTP et la latence constitueraient des indicateurs complémentaires de disponibilité. Le suivi du drift et les alertes sont proposés comme stratégie de production ; ils ne constituent pas un dispositif de monitoring automatisé déjà déployé. En production, la journalisation devrait également respecter les principes de minimisation, de contrôle d'accès et de durée de conservation des données personnelles.

### Tests automatisés

Après installation des dépendances de développement :

```bash
PYTHONPATH=partie1_ml python -m pytest -q partie3_mlops/tests
```

La suite couvre la validation des entrées (champs manquants et valeurs invalides), le preprocessing et le feature engineering, la gestion des valeurs manquantes, les endpoints `/predict` et `/health`, le versionnement du modèle et la journalisation des prédictions.

**Résultat de la dernière exécution locale : 10 tests réussis sur 10, en 1,82 seconde**, avec Python 3.12.7 et pytest 9.2.0. Les tests doivent être relancés après toute modification du modèle sérialisé ou des dépendances.

## 6. Utilisation de l'IA et travaux restant à réaliser

ChatGPT a été utilisé comme outil d'assistance pour la structuration de la démarche, la rédaction et la revue du code, l'analyse des résultats et la documentation. Les choix techniques et méthodologiques sont détaillés dans les notebooks et peuvent être discutés lors du débriefing.

La principale fonctionnalité non finalisée est la génération de réponses par un LLM réel dans la partie 2. Les évaluations de la qualité des réponses, la réannotation exhaustive des nouveaux chunks, les améliorations de retrieval autres que le filtrage par métadonnées et le dispositif automatisé d'évaluation restent des perspectives. Le monitoring MLOps est proposé mais non industrialisé. Ces limites sont distinguées des fonctionnalités exécutées et des résultats effectivement observés.
