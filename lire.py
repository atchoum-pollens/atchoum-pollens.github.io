"""Lit chaque jour les prévisions de Copernicus (CAMS) et les découpe en petits fichiers pour l'application.

Usage : python lire.py DOSSIER [URL_DEJA_PUBLIEE]
Clé d'accès : variables d'environnement CDSAPI_URL et CDSAPI_KEY, jamais dans ce dépôt.

Un fichier = une ligne JSON (run, step, hours, lat, lon, vars), puis un octet par valeur, rangé [variable][lat][lon][heure].
Octet b : valeur = exp(b / 27) - 1, 255 = pas de donnée. Le tout est compressé en gzip.
"""
import datetime as dt
import gzip
import json
import math
import pathlib
import shutil
import sys
import tempfile
import urllib.request
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor

import netCDF4
import numpy as np

EUROPE, WORLD = "cams-europe-air-quality-forecasts", "cams-global-atmospheric-composition-forecasts"
POLLENS = [p + "_pollen" for p in ("alder", "birch", "grass", "hazel", "mugwort", "olive", "ragweed")]
AIR = {"particulate_matter_2.5um": "pm2_5", "particulate_matter_10um": "pm10", "ozone": "ozone",
       "nitrogen_dioxide": "no2", "sulphur_dioxide": "so2"}
DUSTS = [f"dust_aerosol_{s}um_mixing_ratio" for s in ("0.03-0.55", "0.55-0.9", "0.9-20")]
PUBLISHED = POLLENS + ["dust", "pm2_5", "ozone", "european_aqi"]
# Bandes de l'indice européen de qualité de l'air (µg/m³, valeur horaire). Vérifiées le 26/12/2026 contre l'indice d'Open-Meteo :
# 0,3 point d'écart moyen à Milan, au Caire, à Tunis et à Sydney.
BANDS = {"pm2_5": (5, 15, 50, 90, 140), "pm10": (15, 45, 120, 195, 270), "no2": (10, 25, 60, 100, 150),
         "ozone": (60, 100, 120, 160, 180), "so2": (20, 40, 125, 190, 275)}
VERSION = 6  # à augmenter quand le calcul ou les pages changent, pour republier une journée déjà en ligne


def warn(*words):
    """Visible sur la page d'exécution de GitHub, sans ouvrir le journal."""
    print("::warning::" + " ".join(map(str, words))[:900].replace("\n", " "), flush=True)


def request(dataset, variable, day):
    r = {"variable": [variable], "date": [f"{day}/{day}"], "time": ["00:00"], "type": ["forecast"], "data_format": "netcdf_zip"}
    if dataset == EUROPE:
        return r | {"model": ["ensemble"], "level": ["0"], "leadtime_hour": [str(h) for h in range(97)]}
    if variable in DUSTS or variable in ("ozone", "nitrogen_dioxide", "sulphur_dioxide"):
        r["model_level"] = ["137"]  # le niveau le plus proche du sol
    return r | {"leadtime_hour": [str(h) for h in range(0, 121, 3)]}


def read(path, steps):
    """Rend (valeurs [heure, lat, lon], lat, lon) avec les latitudes et longitudes croissantes, de -180 à 180."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith(".nc"))
            path = pathlib.Path(z.extract(name, f"{path}_nc"))
    with netCDF4.Dataset(path) as d:
        lat = np.asarray(next(d[n][:] for n in ("latitude", "lat") if n in d.variables), float)
        lon = np.asarray(next(d[n][:] for n in ("longitude", "lon") if n in d.variables), float)
        size = steps * len(lat) * len(lon)
        found = [v for v in d.variables.values() if v.size == size and v.ndim >= 3]
        if len(found) != 1:
            raise ValueError(f"{len(found)} variables de la taille attendue, reçu {[(v.name, v.dimensions, v.shape) for v in d.variables.values()]}")
        values = np.ma.filled(found[0][:].astype("float32"), np.nan).reshape(steps, len(lat), len(lon))
    lon = np.round((lon + 180) % 360 - 180, 3)
    i, j = np.argsort(lat), np.argsort(lon)
    return values[:, i][:, :, j], np.round(lat[i], 3), lon[j]


def aqi(air):
    """Indice européen : le plus mauvais des polluants. Au-delà de 100, l'air est « extrêmement mauvais »."""
    worst = None
    for name, bounds in BANDS.items():
        index = np.interp(air[name], (0, *bounds, 2 * bounds[-1]), (0, 20, 40, 60, 80, 100, 200)).astype("float32")
        index[np.isnan(air[name])] = np.nan
        worst = index if worst is None else np.maximum(worst, index)
    return worst


def encode(v):
    b = np.round(27 * np.log1p(np.clip(np.nan_to_num(v), 0, None)))
    return np.where(np.isnan(v), 255, np.minimum(b, 254)).astype("uint8")


def decode(b):
    return np.where(b == 255, np.nan, np.exp(b.astype(float) / 27) - 1)


def write(folder, data, lat, lon, degrees, step, run):
    """[data] : nom -> octets [heure, lat, lon]. Un fichier par carré de [degrees] degrés, nommé d'après son coin sud-ouest."""
    folder.mkdir(parents=True, exist_ok=True)
    rows, cols = np.floor(lat / degrees + 1e-6).astype(int), np.floor(lon / degrees + 1e-6).astype(int)
    hours = len(next(iter(data.values())))

    def tile(key):
        r, c = key
        i, j = np.flatnonzero(rows == r), np.flatnonzero(cols == c)
        names, parts = [], []
        for name, b in data.items():
            block = b[:, i[0]:i[-1] + 1, j[0]:j[-1] + 1]
            if (block != 255).any():
                names.append(name)
                parts.append(np.moveaxis(block, 0, 2).tobytes())
        if names:
            head = {"run": run, "step": step, "hours": hours, "lat": lat[i].tolist(), "lon": lon[j].tolist(), "vars": names}
            body = json.dumps(head, separators=(",", ":")).encode() + b"\n" + b"".join(parts)
            (folder / f"{r}_{c}.gz").write_bytes(gzip.compress(body, 6, mtime=0))
        return bool(names)

    with ThreadPoolExecutor(4) as pool:
        return sum(pool.map(tile, [(r, c) for r in np.unique(rows) for c in np.unique(cols)]))


def maps(folder, zone, data, lat, lon, step, run):
    """La carte : un fichier par variable, une valeur par jour (UTC) et par carré de 2 x 2 mailles, même format que les autres."""
    folder.mkdir(parents=True, exist_ok=True)
    per_day, r, c = 24 // step, len(lat) // 2, len(lon) // 2
    pairs = lambda axis, n: np.round(axis[:2 * n].reshape(n, 2).mean(1), 3).tolist()
    for name, b in data.items():
        days = len(b) // per_day
        v = decode(b[:days * per_day, :2 * r, :2 * c]).astype("float32").reshape(days, per_day, r, 2, c, 2)
        # Pic du jour pour l'ozone et l'indice, moyenne du jour pour le reste, comme dans l'application.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # carrés sans aucune donnée
            day = np.nanmean(v, axis=(3, 5))
            day = np.nanmax(day, 1) if name in ("ozone", "european_aqi") else np.nanmean(day, 1)
        head = {"run": run, "step": 24, "hours": days, "lat": pairs(lat, r), "lon": pairs(lon, c), "vars": [name]}
        body = json.dumps(head, separators=(",", ":")).encode() + b"\n" + np.moveaxis(encode(day), 0, 2).tobytes()
        (folder / f"{zone}_{name}.gz").write_bytes(gzip.compress(body, 9, mtime=0))


def build(fetch, out, day):
    """[fetch](dataset, variable) rend le chemin du fichier reçu. Rend la liste de ce qui manque."""
    jobs = [(EUROPE, v) for v in [*POLLENS, "dust", *AIR]]
    jobs += [(WORLD, v) for v in [*DUSTS, *AIR, "2m_temperature", "surface_pressure"]]
    missing = []

    def get(job):
        for attempt in (1, 2):
            try:
                return fetch(*job)
            except Exception as e:  # une variable absente ne doit pas priver des autres
                warn("échec", attempt, *job, type(e).__name__, e)

    with ThreadPoolExecutor(4) as pool:
        paths = dict(zip(jobs, pool.map(get, jobs)))

    def load(dataset, variable):
        path, steps = paths[dataset, variable], 97 if dataset == EUROPE else 41
        try:
            if path:
                return read(path, steps)
        except Exception as e:
            warn("illisible", dataset, variable, type(e).__name__, e)
        finally:
            if path:  # décompressés, ces fichiers pèsent plus de 100 Mo chacun
                pathlib.Path(path).unlink(missing_ok=True)
                shutil.rmtree(f"{path}_nc", ignore_errors=True)
        missing.append(f"{dataset}/{variable}")

    run = f"{day}T00:00Z"
    for dataset, folder, degrees, step in ((EUROPE, "europe", 1, 1), (WORLD, "monde", 4, 3)):
        data, air, lat, lon = {}, {}, None, None
        rho = 1.0
        if dataset == EUROPE:
            for name in [*POLLENS, "dust"]:
                if got := load(dataset, name):
                    v, lat, lon = got
                    data[name] = encode(v)
        else:
            t, p = load(dataset, "2m_temperature"), load(dataset, "surface_pressure")
            rho = p[0] / (287.05 * t[0]) if t and p else None
            sizes = [load(dataset, v) for v in DUSTS]
            if rho is not None and all(sizes):
                _, lat, lon = sizes[0]
                data["dust"] = encode(sum(s[0] for s in sizes) * rho * 1e9)
        for variable, name in AIR.items():
            if got := load(dataset, variable):
                v, lat, lon = got
                if dataset == WORLD:  # kg/m³ pour les particules, kg/kg pour les gaz
                    if name.startswith("pm"):
                        v = v * 1e9
                    elif rho is None:
                        continue
                    else:
                        v = v * rho * 1e9
                air[name] = v
                if name in PUBLISHED:
                    data[name] = encode(v)
        if len(air) == len(AIR):
            data["european_aqi"] = encode(aqi(air))
        if data:
            print(folder, write(out / folder, data, lat, lon, degrees, step, run), "fichiers", list(data), flush=True)
            try:
                maps(out / "carte", folder, data, lat, lon, step, run)
            except Exception as e:  # la carte ne doit jamais priver de la prévision
                warn("carte", folder, type(e).__name__, e)
    return missing


def main():
    out, base = pathlib.Path(sys.argv[1]), sys.argv[2].rstrip("/") if len(sys.argv) > 2 else None
    day = dt.datetime.now(dt.timezone.utc).date().isoformat()
    before = {}
    if base:
        try:
            with urllib.request.urlopen(f"{base}/etat.json", timeout=30) as r:
                before = json.load(r)
        except Exception as e:
            print("pas encore d'état publié :", e)
    same = before.get("run") == day and before.get("version") == VERSION
    if same and not before["missing"]:
        print("déjà à jour")
        return

    import cdsapi
    with tempfile.TemporaryDirectory() as tmp:
        def fetch(dataset, variable):
            target = str(pathlib.Path(tmp) / f"{dataset[5:8]}_{variable}.zip")
            cdsapi.Client(quiet=True, progress=False).retrieve(dataset, request(dataset, variable, day), target)
            return target
        missing = build(fetch, out, day)

    lost = [p for p in POLLENS if f"{EUROPE}/{p}" in missing]
    if len(lost) == len(POLLENS) or (same and len(missing) >= len(before["missing"])):
        sys.exit("Rien de mieux à publier : la version en ligne est conservée.")
    (out / "etat.json").write_text(json.dumps({"run": day, "version": VERSION, "missing": missing}), encoding="utf8")
    for nom in [f"{page}{langue}.html" for page in ("confidentialite", "conditions") for langue in ("", "-en", "-ar")]:
        (out / nom).write_bytes(pathlib.Path(__file__).with_name(nom).read_bytes())
    page = pathlib.Path(__file__).with_name("accueil.html").read_text(encoding="utf8")
    (out / "index.html").write_text(page.replace("{jour}", day).replace("{annee}", day[:4]), encoding="utf8")


if __name__ == "__main__":
    main()
