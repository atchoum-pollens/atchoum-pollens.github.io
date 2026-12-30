"""Vérifie tout le chemin avec de faux fichiers NetCDF, sans compte Copernicus."""
import gzip
import json
import pathlib
import tempfile
import threading
import unittest
import zipfile

import netCDF4
import numpy as np

import lire


# La bibliothèque NetCDF ne supporte pas l'écriture depuis plusieurs fils à la fois.
ALONE = threading.Lock()


def fake(tmp, dataset, variable, value):
    """Même forme que CAMS : latitude décroissante, longitude de 0 à 360, dimensions de taille 1 en plus."""
    europe = dataset == lire.EUROPE
    lat = np.arange(71.95, 30, -0.1) if europe else np.arange(90, -90.1, -0.4)
    lon = np.arange(-24.95, 45, 0.1) % 360 if europe else np.arange(0, 360, 0.4)
    steps = 97 if europe else 41
    nc = pathlib.Path(tmp) / f"{dataset[5:8]}{variable}.nc"
    with ALONE, netCDF4.Dataset(nc, "w") as d:
        for n, s in (("time", steps), ("level", 1), ("latitude", len(lat)), ("longitude", len(lon))):
            d.createDimension(n, s)
        d.createVariable("latitude", "f4", ("latitude",))[:] = lat
        d.createVariable("longitude", "f4", ("longitude",))[:] = lon
        d.createVariable("time", "f4", ("time",))[:] = np.arange(steps)
        x = d.createVariable("x_conc", "f4", ("time", "level", "latitude", "longitude"), fill_value=-999.0, compression="zlib", complevel=1)
        x[:] = value(steps, lat, (lon + 180) % 360 - 180)[:, None]
    z = nc.with_suffix(".zip")
    with zipfile.ZipFile(z, "w") as f:
        f.write(nc, nc.name)
    nc.unlink()
    return str(z)


def cell(path, name, lat, lon):
    head, body = gzip.decompress(path.read_bytes()).split(b"\n", 1)
    h = json.loads(head)
    shape = (len(h["vars"]), len(h["lat"]), len(h["lon"]), h["hours"])
    a = lire.decode(np.frombuffer(body, "uint8").reshape(shape))
    i, j = np.abs(np.array(h["lat"]) - lat).argmin(), np.abs(np.array(h["lon"]) - lon).argmin()
    return h, a[h["vars"].index(name), i, j]


class Tests(unittest.TestCase):
    def test_bout_en_bout(self):
        flat = lambda x: lambda s, la, lo: np.full((s, len(la), len(lo)), x, "f4")
        # Une valeur qui dépend de l'heure et du lieu : une erreur d'axe se verrait.
        place = lambda s, la, lo: (np.arange(s)[:, None, None] + 10 * la[None, :, None] + 3 * (lo[None, None, :] + 30)).astype("f4")
        world = {"2m_temperature": 288.15, "surface_pressure": 101325, "ozone": 5e-8, "nitrogen_dioxide": 1e-8,
                 "sulphur_dioxide": 1e-9, "particulate_matter_2.5um": 1.5e-8, "particulate_matter_10um": 3e-8}

        def fetch(dataset, variable):
            if variable == "hazel_pollen":
                raise RuntimeError("indisponible")
            if dataset == lire.EUROPE:
                return fake(tmp, dataset, variable, place if variable == "olive_pollen" else flat(-999 if variable == "birch_pollen" else 12))
            return fake(tmp, dataset, variable, flat(world.get(variable, 1e-8)))

        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "out"
            missing = lire.build(fetch, out, "2026-04-10")
            self.assertEqual(missing, [f"{lire.EUROPE}/hazel_pollen"])
            self.assertEqual(len(list((out / "europe").glob("*.gz"))), 42 * 70)
            self.assertEqual(len(list((out / "monde").glob("*.gz"))), 46 * 90)
            for la, lo in ((36.85, 10.15), (51.45, -0.15), (38.65, -9.15)):  # Tunis, Londres, Lisbonne
                h, v = cell(out / "europe" / f"{int(np.floor(la))}_{int(np.floor(lo))}.gz", "olive_pollen", la, lo)
                np.testing.assert_allclose(v, np.arange(97) + 10 * la + 3 * (lo + 30), rtol=0.022)
                self.assertNotIn("birch_pollen", h["vars"])
                self.assertNotIn("hazel_pollen", h["vars"])
            # La carte : moyenne du jour, pic pour l'ozone, et un trou reste un trou.
            h, v = cell(out / "carte" / "europe_olive_pollen.gz", "olive_pollen", 36.9, 10.2)
            self.assertEqual((h["step"], h["hours"], len(h["lat"]), len(h["lon"])), (24, 4, 210, 350))
            la, lo = min(h["lat"], key=lambda x: abs(x - 36.9)), min(h["lon"], key=lambda x: abs(x - 10.2))
            np.testing.assert_allclose(v, 11.5 + 24 * np.arange(4) + 10 * la + 3 * (lo + 30), rtol=0.03)
            self.assertTrue(np.isnan(cell(out / "carte" / "europe_birch_pollen.gz", "birch_pollen", 50, 10)[1]).all())
            h, v = cell(out / "carte" / "monde_ozone.gz", "ozone", 40, -74)
            self.assertEqual((h["step"], h["hours"], len(h["lat"]), len(h["lon"])), (24, 5, 225, 450))
            np.testing.assert_allclose(v, 61.25, rtol=0.022)
            # Tokyo, Sydney, New York : densité de l'air 1,225 kg/m³ à 15 °C au niveau de la mer.
            for la, lo in ((35.68, 139.69), (-33.87, 151.2), (40.7, -74.0)):
                f = out / "monde" / f"{int(np.floor(la / 4))}_{int(np.floor(lo / 4))}.gz"
                h, v = cell(f, "dust", la, lo)
                self.assertEqual((h["step"], h["hours"], h["run"]), (3, 41, "2026-04-10T00:00Z"))
                self.assertLess(min(abs(x - lo) for x in h["lon"]), 0.41)
                np.testing.assert_allclose(v, 3 * 12.25, rtol=0.022)
                np.testing.assert_allclose(cell(f, "ozone", la, lo)[1], 61.25, rtol=0.022)
                np.testing.assert_allclose(cell(f, "pm2_5", la, lo)[1], 15, rtol=0.022)
                np.testing.assert_allclose(cell(f, "european_aqi", la, lo)[1], 40, rtol=0.022)

    def test_indice(self):
        clean = {n: np.zeros((1, 1, 1), "f4") for n in lire.BANDS}
        for name, value, expected in (("pm2_5", 70, 70), ("ozone", 110, 50), ("no2", 25, 40), ("pm10", 270, 100), ("pm2_5", 280, 200)):
            self.assertAlmostEqual(float(lire.aqi(clean | {name: clean[name] + value})[0, 0, 0]), expected, places=3)
        self.assertTrue(np.isnan(lire.aqi(clean | {"so2": clean["so2"] + np.nan})).all())

    def test_octets(self):
        v = np.array([0, 1, 50, 400, 9000, 1e9, np.nan], "f4")
        b = lire.encode(v)
        self.assertEqual((b[0], b[5], b[6]), (0, 254, 255))
        np.testing.assert_allclose(lire.decode(b)[:5], v[:5], rtol=0.022)


if __name__ == "__main__":
    unittest.main()
