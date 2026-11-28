# Démo : contrôle de transaction par IA

Choisissez un client, saisissez un montant : l'IA répond **validée**, **vérification demandée** ou **bloquée**.
Clients et données 100 % fictifs.

## Lancer sur votre ordinateur
```bash
pip install -r requirements.txt
streamlit run app.py
```
Le navigateur s'ouvre sur http://localhost:8501.

## Publier sur GitHub sans ligne de commande
1. Sur github.com : **New repository**, nom `demo-fraude`, **Create**.
2. **Add file > Upload files** : glissez `app.py`, `donnees_clients.csv`, `requirements.txt`, `README.md`, puis **Commit**.

## Obtenir un lien public pour la présentation (gratuit)
1. Allez sur share.streamlit.io et connectez-vous avec GitHub.
2. **Create app**, choisissez le dépôt `demo-fraude`, fichier principal `app.py`, **Deploy**.

## Pour la démonstration
Utilisez les 4 boutons d'exemples (achat courant, à vérifier, suspect, étranger), puis changez le client ou le montant.
Les seuils de décision (50 % et 90 %) sont des suggestions, modifiables en haut de `app.py`.
