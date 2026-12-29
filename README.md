# Données de pollens et de qualité de l'air

Chaque jour, `lire.py` télécharge les prévisions de Copernicus (CAMS), les découpe en petits fichiers et les publie avec GitHub Pages.

- `europe/LAT_LON.gz` : 7 pollens, poussière, PM2,5, ozone et indice européen, heure par heure sur 4 jours, à 10 km près. De 30 à 72° N et de 25° O à 45° E.
- `monde/LAT_LON.gz` : les mêmes sans les pollens, toutes les 3 heures sur 5 jours, à 40 km près.
- `etat.json` : date de la prévision et données manquantes.

Le format des fichiers est décrit au début de `lire.py`.

## Mise en route

1. Settings > Pages > Source : **GitHub Actions**.
2. Créer un compte sur <https://ads.atmosphere.copernicus.eu> et accepter la licence CC-BY en bas du formulaire de
   <https://ads.atmosphere.copernicus.eu/datasets/cams-europe-air-quality-forecasts?tab=download>.
3. Settings > Secrets and variables > Actions : créer le secret `ADS_KEY` avec la clé d'accès personnelle du compte.
4. Actions > Prévision du jour > Run workflow. Ensuite, tout est automatique.

Si Copernicus ne répond pas, la dernière version publiée reste en ligne.

## Sources

Generated using Copernicus Atmosphere Monitoring Service information, licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Données modifiées.
