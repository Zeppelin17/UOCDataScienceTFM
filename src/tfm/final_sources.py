"""Originales y cobertura de la evaluación final, separados del desarrollo."""

import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import ssl
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import certifi
import numpy as np
import pandas as pd

from tfm.diagnostics import END, HISTORY_START, SOURCE_URLS, parse_fred_yield, parse_industry_returns
from tfm.evaluation_period import FINAL_BREAK, FINAL_END, FINAL_START
from tfm.features import build_monthly_features
from tfm.preparation.french import normalize_french_rf
from tfm.preparation.shiller import normalize_shiller
from tfm.sources import french, shiller


ORIGINALS = Path("data/raw/evaluacion_final")
MANIFEST = "fuentes.json"
URLS = {
    "shiller.xls": "https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/downloads/0d0587e6-7cac-4f90-aca1-314aab25f4ae/ie_data.xls?ver=1796408277969",
    "french_factors.zip": french.SOURCE_URL,
    "12_industries.zip": SOURCE_URLS["industries"],
    "baa.html": "https://fred.stlouisfed.org/data/BAA.txt",
    "aaa.html": "https://fred.stlouisfed.org/data/AAA.txt",
}


def _download_original(name: str, url: str) -> tuple[bytes, dict]:
    if name == "shiller.xls":
        return shiller.fetch_shiller(url=url)
    if name == "french_factors.zip":
        return french.fetch_french(url=url)
    stamp = datetime.now(timezone.utc).isoformat()
    request = Request(url, headers={"User-Agent": "UOCDataScienceTFM/0.1 (academic research)"})
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    with urlopen(request, timeout=30, context=context) as response:
        resolved = urlsplit(response.geturl())
        if resolved.scheme != "https" or resolved.hostname != urlsplit(url).hostname:
            raise ValueError(f"Redirección inesperada en {name}")
        return response.read(10 * 1024 * 1024 + 1), {
            "url": url, "resolved_url": response.geturl(), "requested_at_utc": stamp, "method": "https_download",
        }


def _read_originals(root: Path) -> tuple[dict[str, bytes], dict]:
    folder = root / ORIGINALS
    metadata = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    if set(metadata) != set(URLS):
        raise ValueError("El manifiesto debe identificar los cinco originales de la evaluación final.")
    content = {}
    for name, url in URLS.items():
        original = (folder / name).read_bytes()
        info = metadata[name]
        if (info["url"] != url or info["bytes"] != len(original)
                or info["sha256"] != sha256(original).hexdigest()):
            raise ValueError(f"El original {name} difiere del manifiesto de evaluación.")
        content[name] = original
    return content, metadata


def cache_final_originals(root: Path) -> None:
    """Archivar la primera descarga completa y conservarla para la reproducción."""
    folder = root / ORIGINALS
    if folder.exists():
        _read_originals(root)
        return
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fuentes-finales-", dir=folder.parent) as temporary:
        stage = Path(temporary) / "originales"
        stage.mkdir()
        manifest = {}
        for name, url in URLS.items():
            content, info = _download_original(name, url)
            if not 0 < len(content) <= 10 * 1024 * 1024:
                raise ValueError(f"Tamaño inesperado en {name}")
            (stage / name).write_bytes(content)
            manifest[name] = {**info, "bytes": len(content), "sha256": sha256(content).hexdigest()}
        (stage / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        stage.rename(folder)


def _parse_fred_table(content: bytes, series: str) -> pd.DataFrame:
    """Leer la tabla oficial y el bloque de observaciones que añade su página."""
    html = content.decode("utf-8-sig")
    if not re.search(rf">Series ID</th>\s*<td>{series}</td>", html):
        raise ValueError(f"La tabla de FRED no corresponde a {series}")
    table = re.search(r'<table\s+id="data-table-observations"[^>]*>(.*?)</table>', html, re.S)
    if table is None:
        raise ValueError(f"Falta la tabla de observaciones de FRED para {series}")
    rows = re.findall(r'<th[^>]+>(\d{4}-\d{2}-\d{2})</th>\s*<td[^>]*>([^<]*)</td>', table[1])
    extra = re.search(r'<div\b[^>]*\bid="extra-rows"[^>]*>(.*?)</div>', html, re.S)
    if extra is not None:
        rows += re.findall(r'#(\d{4}-\d{2}-\d{2})\|([^#\r\n]*)', extra[1])
    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(["observation_date", series])
    writer.writerows(rows)
    return parse_fred_yield(output.getvalue().encode(), series, start=END, end=FINAL_END,
                            allow_earlier_end=True)


def _shiller_coverage(content: bytes) -> tuple[pd.DataFrame, str]:
    table, _ = normalize_shiller(content, history_start=HISTORY_START, end=FINAL_END)
    valid = np.isfinite(table[["price_monthly_mean", "dividend_annualized"]]).all(axis=1)
    valid &= table.price_monthly_mean.gt(0) & table.dividend_annualized.ge(0)
    last = table.loc[valid, "period"].max()
    if pd.isna(last) or last < FINAL_START:
        raise ValueError("Shiller carece de precios y dividendos completos en la evaluación.")
    complete = table.loc[table.period.le(last)].reset_index(drop=True)
    _require_months(complete, HISTORY_START, last, "Shiller")
    if not valid.loc[table.period.le(last)].all():
        raise ValueError("Shiller contiene un precio o dividendo inválido antes de su último mes completo.")
    return complete, last


def _require_months(table: pd.DataFrame, first: str, last: str, name: str) -> None:
    if table.period.tolist() != pd.period_range(first, last, freq="M").astype(str).tolist():
        raise ValueError(f"{name} tiene meses ausentes, repetidos o desordenados entre {first} y {last}.")


def _join_vintages(development: pd.DataFrame, updated: pd.DataFrame, last: str, name: str) -> pd.DataFrame:
    later = updated.loc[updated.period.between(FINAL_START, last), development.columns]
    _require_months(later, FINAL_START, last, name)
    return pd.concat([development, later], ignore_index=True)


def _coverage_cutoff(source_end: dict[str, str]) -> str:
    # Las variables de contexto observan el mes objetivo menos dos meses.
    limits = [FINAL_END, source_end["shiller"], source_end["rf"]]
    limits.extend(str(pd.Period(source_end[name], "M") + 2) for name in ("industries", "BAA", "AAA"))
    end = min(limits)
    if end < FINAL_BREAK:
        raise ValueError("La cobertura común no llega al segundo subperiodo fijado en el protocolo.")
    return end


def prepare_final_inputs(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Fijar primero el corte por cobertura y verificar la historia de ajuste."""
    from tfm.data import load_french_rf, load_monthly, read_result
    from tfm.diagnostics import load_context_sources

    raw, manifest = _read_originals(root)
    shiller_new, shiller_end = _shiller_coverage(raw["shiller.xls"])
    rf_new, _ = normalize_french_rf(raw["french_factors.zip"], start=END, end=FINAL_END,
                                     allow_earlier_end=True)
    industries = parse_industry_returns(raw["12_industries.zip"], end=FINAL_END, allow_earlier_end=True)
    context = {"industries": industries, **{series: _parse_fred_table(raw[f"{series.lower()}.html"], series)
                                          for series in ("BAA", "AAA")}}
    availability = {"shiller": shiller_end, "rf": rf_new.period.iloc[-1],
                    **{name: data.period.iloc[-1] for name, data in context.items()}}
    end = _coverage_cutoff(availability)
    old_monthly = load_monthly(root)
    last_price = shiller_new.loc[shiller_new.period.eq(END), "price_monthly_mean"].item()
    if old_monthly.price_monthly_mean.iloc[-1] != last_price:
        raise ValueError("El precio de Shiller de diciembre de 1989 difiere entre los dos originales.")
    monthly = _join_vintages(old_monthly, shiller_new, end, "Shiller")
    old_rf, _ = load_french_rf(root)
    rf = _join_vintages(old_rf, rf_new, end, "RF")
    old_context = load_context_sources(root)
    context_end = str(pd.Period(end, "M") - 2)
    factors = {name: _join_vintages(old_context[name], data, context_end, name)
               for name, data in context.items()}
    features = build_monthly_features(monthly, factors["industries"], factors["BAA"], factors["AAA"], end=end)
    old_features, _ = read_result(root, "monthly_features")
    pd.testing.assert_frame_equal(features.loc[features.target_period.le(END)].reset_index(drop=True),
                                  old_features, check_exact=True)
    return monthly, features, rf, {
        "requested_cutoff": FINAL_END, "actual_cutoff": end, "coverage": availability,
        "originals": manifest, "development_features_reproduced": len(old_features),
    }
