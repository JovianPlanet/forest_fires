"""
generar_analisis_cvae.py
------------------------
Script standalone que ejecuta el pipeline del CVAE hasta obtener el conjunto
sintetico postprocesado y genera el reporte PDF de verificacion estadistica
(estadisticas descriptivas, KS-test por variable, MMD global, histogramas
y boxplots) llamando directamente a analyze_and_report().

Salida por defecto:
    data/processed/argelia/<YYYY-MM-DD>/<HH-MM-SS>/analisis_sinteticos_*.pdf
    data/processed/argelia/<YYYY-MM-DD>/<HH-MM-SS>/dataset_train_final.csv
    data/processed/argelia/<YYYY-MM-DD>/<HH-MM-SS>/dataset_val_real.csv
    data/processed/argelia/<YYYY-MM-DD>/<HH-MM-SS>/dataset_test_real.csv

Ejecutar desde forest_fires/:
    python generar_analisis_cvae.py

Opciones (por linea de comandos):
    --out DIR           Carpeta base de salida (por defecto data/processed/argelia)
    --n-per-class N     Muestras sinteticas por clase (por defecto 4000)
    --epochs E          Epocas del CVAE (por defecto 200)
    --latent D          Dimension latente (por defecto 4)
    --batch B           Tamano de lote (por defecto 32)
    --skip-csv          No guardar los CSV, solo el PDF
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

# Asegurar que src/ sea importable ejecutando desde forest_fires/
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

import pandas as pd

# Backend no interactivo (evita errores desde hilos secundarios)
import matplotlib
matplotlib.use("Agg")

from src.Sinteticos.Data_Augmentation import (
    CVAE,
    analyze_and_report,
    fit_scaler_on_train,
    generate_synthetic,
    make_dataloaders,
    plot_cvae_loss,
    postprocess_synthetics,
    train_cvae,
    train_val_split_balanced_real,
)
from src.utils import utils


FEATURE_COLS = [
    "temperature", "rh", "ws", "rain",
    "FFMC", "DMC", "DC", "ISI",
]
CLASS_COL = "Classes"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(BASE / "data" / "processed" / "argelia"),
                    help="Carpeta base de salida (default: data/processed/argelia)")
    ap.add_argument("--n-per-class", type=int, default=4000,
                    help="Muestras sinteticas por clase (default: 4000)")
    ap.add_argument("--epochs", type=int, default=200,
                    help="Epocas maximas del CVAE (default: 200)")
    ap.add_argument("--latent", type=int, default=4,
                    help="Dimension del espacio latente (default: 4)")
    ap.add_argument("--batch", type=int, default=32,
                    help="Tamano de lote (default: 32)")
    ap.add_argument("--patience", type=int, default=25,
                    help="Paciencia de early stopping (default: 25)")
    ap.add_argument("--kl-weight", type=float, default=1.0,
                    help="Peso beta de la divergencia KL (default: 1.0)")
    ap.add_argument("--lr", type=float, default=1e-3,
                    help="Tasa de aprendizaje Adam (default: 1e-3)")
    ap.add_argument("--skip-csv", action="store_true",
                    help="No guardar los CSV de train/val/test, solo el PDF")
    return ap.parse_args()


def prepare_output_dir(base_out: str) -> Path:
    """Crea data/processed/argelia/<fecha>/<hora>/ y la devuelve."""
    now = datetime.now()
    out_dir = Path(base_out) / now.strftime("%Y-%m-%d") / now.strftime("%H-%M-%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def build_train_real_and_synth(args):
    """
    Reproduce los pasos 1-6 de Data_Augmentation() y devuelve:
        train_real  (DataFrame real de entrenamiento)
        df_synth_post (DataFrame sintetico post-procesado)
        df_train, df_val, df_test (particiones originales, para guardar CSVs)
    """
    # 1) Cargar CSVs de entrenamiento/validacion/test
    df_train, df_val, df_test = utils.cargar_datos_csv()
    df = pd.concat([df_train, df_val], axis=0)
    df = utils.prepare_dataframe(df_algeria=df)
    print(f"Total reales (train + val): {len(df)}")
    print(df[CLASS_COL].value_counts().to_dict())

    # 2) Split train_real / val_real balanceado
    train_real, val_real = train_val_split_balanced_real(
        df, class_col=CLASS_COL, val_frac=0.2, seed=42
    )
    print(f"Train reales: {len(train_real)}  |  Val reales: {len(val_real)}")

    # 3) Fit scaler MinMax solo con train_real (para el CVAE)
    scaler = fit_scaler_on_train(train_real, FEATURE_COLS)

    # 4) Escalar y crear dataloaders
    train_real_scaled = train_real.copy()
    val_real_scaled = val_real.copy()
    train_real_scaled[FEATURE_COLS] = scaler.transform(train_real[FEATURE_COLS])
    val_real_scaled[FEATURE_COLS] = scaler.transform(val_real[FEATURE_COLS])

    train_loader, val_loader = make_dataloaders(
        train_real_scaled, val_real_scaled, FEATURE_COLS,
        class_col=CLASS_COL, batch_size=args.batch,
    )

    # 5) Instanciar y entrenar el CVAE
    model = CVAE(x_dim=len(FEATURE_COLS), cond_dim=1, latent_dim=args.latent)
    model, history = train_cvae(
        model, train_loader, val_loader,
        lr=args.lr, epochs=args.epochs,
        kl_weight=args.kl_weight, patience=args.patience,
    )
    plot_cvae_loss(
        history,
        save_path=str(BASE / "reports" / "CVAE" / "cvae_loss_curve.png"),
    )

    # 6) Generar sinteticos balanceados y postprocesarlos
    df_synth_raw = generate_synthetic(
        model, scaler, FEATURE_COLS, n_per_class=args.n_per_class,
    )
    df_synth_post = postprocess_synthetics(df_synth_raw, train_real, FEATURE_COLS)
    print(f"Sinteticos generados (post): {len(df_synth_post)}")
    print(df_synth_post[CLASS_COL].value_counts().to_dict())

    return train_real, df_synth_post, df_train, df_val, df_test


def maybe_save_csvs(out_dir: Path, train_real, df_synth_post, df_train, df_val, df_test):
    """Guarda los CSV de train_final (real + sintetico) / val_real / test_real."""
    # train_final = df_train real + sinteticos (equivalente a add_synthetic_to_training)
    df_train_real = utils.prepare_dataframe(df_algeria=df_train)
    df_val_final = utils.prepare_dataframe(df_algeria=df_val)
    df_test_final = utils.prepare_dataframe(df_algeria=df_test)

    df_train_final = utils.add_synthetic_to_training(
        df_train_real=df_train_real,
        df_synth=df_synth_post,
        class_col=CLASS_COL,
        seed=42,
    )
    df_train_final.to_csv(out_dir / "dataset_train_final.csv", index=False)
    df_val_final.to_csv(out_dir / "dataset_val_real.csv", index=False)
    df_test_final.to_csv(out_dir / "dataset_test_real.csv", index=False)
    print(f"CSVs guardados en {out_dir}")


def main():
    args = parse_args()

    print("\n=== 1. Preparando datos y entrenando CVAE ===")
    train_real, df_synth_post, df_train, df_val, df_test = build_train_real_and_synth(args)

    print("\n=== 2. Creando carpeta de salida ===")
    out_dir = prepare_output_dir(args.out)
    print(f"Carpeta de salida: {out_dir}")

    print("\n=== 3. Generando reporte PDF de verificacion estadistica ===")
    pdf_path = analyze_and_report(
        train_real=train_real,
        df_synth=df_synth_post,
        feature_cols=FEATURE_COLS,
        output_root=str(out_dir),
        filename_prefix="analisis_sinteticos",
    )
    pdf_path = os.path.normpath(pdf_path)
    print(f"[OK] Reporte PDF generado: {pdf_path}")

    if not args.skip_csv:
        print("\n=== 4. Guardando CSVs ===")
        maybe_save_csvs(out_dir, train_real, df_synth_post, df_train, df_val, df_test)

    print("\n[DONE] Proceso completo.")
    print(f"      PDF: {pdf_path}")
    print(f"      Carpeta: {out_dir}")


if __name__ == "__main__":
    main()
