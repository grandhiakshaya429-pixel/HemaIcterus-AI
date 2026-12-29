"""Download and verify all real medical datasets for Anemia & Jaundice AI."""
from __future__ import annotations

import json
import socket
from pathlib import Path
import zipfile

import urllib3.util.connection as urllib3_cn

# Force IPv4 on Windows networks where IPv6 stalls Python/httpx/urllib3 sockets
urllib3_cn.allowed_gai_family = lambda: socket.AF_INET

from huggingface_hub import hf_hub_download, snapshot_download
import pandas as pd
import requests


ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"


def download_file(url: str, dest: Path, timeout: int = 120) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Downloading {url} ...", flush=True)
    try:
        with requests.get(
            url,
            timeout=timeout,
            stream=True,
            headers={"User-Agent": "AnemiaJaundiceAI-DatasetFetcher/1.0"},
        ) as resp:
            resp.raise_for_status()
            total = 0
            with dest.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
                        total += len(chunk)
        print(f"[OK] Saved {total:,} bytes -> {dest}", flush=True)
        return True
    except Exception as exc:
        print(f"[WARN] Failed downloading {url}: {exc}", flush=True)
        return False


def fetch_anemia_cbc_csv() -> dict:
    dest = RAW_DIR / "anemia_cbc.csv"
    url = "https://raw.githubusercontent.com/maladeep/anemia-detection-with-machine-learning/main/anemia%20data%20from%20Kaggle.csv"
    if not download_file(url, dest):
        raise RuntimeError("Could not download Anemia CBC CSV dataset.")
    df = pd.read_csv(dest)
    print(f"[OK] Anemia CBC dataset: {len(df)} rows, cols={list(df.columns)}", flush=True)
    return {
        "name": "Anemia CBC Clinical Dataset (anemia data from Kaggle.csv)",
        "source": url,
        "origin": "Kaggle Anemia Dataset (Biswa Ranjan Rao) via maladeep/anemia-detection-with-machine-learning",
        "records": int(len(df)),
        "columns": list(df.columns),
        "class_distribution": {str(k): int(v) for k, v in df["Result"].value_counts().to_dict().items()},
        "local_path": str(dest.relative_to(ROOT_DIR)),
    }


def fetch_anemia_dss_csv() -> dict:
    dest = RAW_DIR / "anemia_dss.csv"
    url = "https://raw.githubusercontent.com/pjbk/anemia-DSS/main/dataset.csv"
    if not download_file(url, dest):
        return {}
    df = pd.read_csv(dest)
    print(f"[OK] Anemia DSS dataset: {len(df)} rows, cols={list(df.columns)}", flush=True)
    return {
        "name": "Anemia Decision Support Clinical CBC Dataset (pjbk/anemia-DSS)",
        "source": url,
        "origin": "GitHub pjbk/anemia-DSS clinical CBC dataset",
        "records": int(len(df)),
        "columns": list(df.columns),
        "local_path": str(dest.relative_to(ROOT_DIR)),
    }


def fetch_ilpd_jaundice_csv() -> dict:
    dest = RAW_DIR / "indian_liver_patient.csv"
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00225/Indian%20Liver%20Patient%20Dataset%20(ILPD).csv"
    cols = [
        "Age",
        "Gender",
        "Total_Bilirubin",
        "Direct_Bilirubin",
        "Alkaline_Phosphotase",
        "Alamine_Aminotransferase",
        "Aspartate_Aminotransferase",
        "Total_Protiens",
        "Albumin",
        "Albumin_and_Globulin_Ratio",
        "Dataset",
    ]
    if not download_file(url, dest):
        raise RuntimeError("Could not download UCI ILPD dataset.")
    sample = pd.read_csv(dest, nrows=2)
    if "Total_Bilirubin" in sample.columns or "Age" in sample.columns:
        df = pd.read_csv(dest)
    else:
        df = pd.read_csv(dest, header=None, names=cols)
    df.columns = cols
    df.to_csv(dest, index=False)
    print(f"[OK] UCI ILPD dataset: {len(df)} rows", flush=True)
    return {
        "name": "Indian Liver Patient Dataset (ILPD)",
        "source": url,
        "origin": "UCI Machine Learning Repository (ID 225, Andhra Pradesh, India)",
        "records": int(len(df)),
        "columns": cols,
        "class_distribution": {str(k): int(v) for k, v in df["Dataset"].value_counts().to_dict().items()},
        "local_path": str(dest.relative_to(ROOT_DIR)),
    }


def fetch_anemia_eyes() -> dict:
    target = RAW_DIR / "hf_anemia_eyes"
    target.mkdir(parents=True, exist_ok=True)
    splits = ["train", "validation", "test"]
    split_counts: dict[str, int] = {}
    for split in splits:
        split_dir = target / split
        zip_path = target / f"{split}.zip"
        url = f"https://huggingface.co/datasets/Yahaira/anemia-eyes/resolve/main/data/{split}.zip"
        if not split_dir.exists() or not any(split_dir.rglob("*.jpg")):
            if not zip_path.exists():
                if not download_file(url, zip_path, timeout=300):
                    raise RuntimeError(f"Failed downloading {url}")
            print(f"[INFO] Extracting {zip_path} -> {split_dir} ...", flush=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(split_dir)
            zip_path.unlink(missing_ok=True)
        imgs = [p for p in split_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
        split_counts[split] = len(imgs)
        print(f"[OK] Anemia eyes {split}: {len(imgs)} images", flush=True)

    return {
        "name": "Eyes-Defy-Anemia Conjunctiva Image Dataset (Yahaira/anemia-eyes)",
        "source": "https://huggingface.co/datasets/Yahaira/anemia-eyes",
        "origin": "Dimauro et al. (2022) Eyes-Defy-Anemia (IEEE DataPort DOI: 10.21227/t5s2-4j73)",
        "split_counts": split_counts,
        "total_images": sum(split_counts.values()),
        "local_path": str(target.relative_to(ROOT_DIR)),
    }


def fetch_jaundice_eyes() -> dict:
    target = RAW_DIR / "hf_jaundice_eyes"
    target.mkdir(parents=True, exist_ok=True)
    print("[INFO] Listing Bleachcarte/Jaundice_Dataset files ...", flush=True)
    api_resp = requests.get(
        "https://huggingface.co/api/datasets/Bleachcarte/Jaundice_Dataset",
        timeout=30,
    )
    api_resp.raise_for_status()
    siblings = api_resp.json().get("siblings", [])
    image_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    files_to_get = [
        s["rfilename"]
        for s in siblings
        if Path(s["rfilename"]).suffix.lower() in image_exts or s["rfilename"] == "README.md"
    ]
    print(f"[INFO] Downloading {len(files_to_get)} files from Bleachcarte/Jaundice_Dataset ...", flush=True)
    for rel in files_to_get:
        dest = target / rel
        if dest.exists() and dest.stat().st_size > 0:
            continue
        url = f"https://huggingface.co/datasets/Bleachcarte/Jaundice_Dataset/resolve/main/{rel}"
        download_file(url, dest, timeout=60)

    counts = {}
    for split in ["train", "test"]:
        for cls in ["Healthy", "Jaundice"]:
            d = target / split / cls
            n = len([p for p in d.glob("*") if p.suffix.lower() in image_exts]) if d.exists() else 0
            counts[f"{split}/{cls}"] = n
    print(f"[OK] Jaundice eye dataset counts: {counts}", flush=True)
    return {
        "name": "Diverse Jaundice Eye Sclera Dataset (Bleachcarte/Jaundice_Dataset)",
        "source": "https://huggingface.co/datasets/Bleachcarte/Jaundice_Dataset",
        "origin": "Hugging Face Diverse Jaundice Eye Dataset (healthy vs scleral icterus, CC-BY-NC-4.0)",
        "split_counts": counts,
        "total_images": sum(counts.values()),
        "local_path": str(target.relative_to(ROOT_DIR)),
    }


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {}

    manifest["anemia_cbc_lab"] = fetch_anemia_cbc_csv()
    dss = fetch_anemia_dss_csv()
    if dss:
        manifest["anemia_dss_lab"] = dss
    manifest["jaundice_liver_lab"] = fetch_ilpd_jaundice_csv()
    manifest["jaundice_eye_images"] = fetch_jaundice_eyes()
    manifest["anemia_eye_images"] = fetch_anemia_eyes()

    manifest_path = ROOT_DIR / "data" / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Saved manifest to {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
