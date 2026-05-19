import argparse
import os
import sys
import time
import random
import numpy as np
import torch
from pathlib import Path

from src.config import CFG

def set_seed(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

def parse_args():
    parser = argparse.ArgumentParser(description="BirdCLEF 2026 / Pantanal Bioacoustics Pipeline")
    parser.add_argument(
        "--mode",
        type=str,
        default="infer",
        choices=["train", "infer", "train_sed", "train_ssm"],
        help="Pipeline mode: 'train' (Stage 1 + Stage 2), 'infer' (ensembled inference), 'train_sed' (Stage 1 only), 'train_ssm' (Stage 2 only)."
    )
    parser.add_argument("--epochs-sed", type=int, default=None, help="Override SED training epochs.")
    parser.add_argument("--epochs-ssm", type=int, default=None, help="Override ProtoSSM training epochs.")
    parser.add_argument("--folds", type=int, default=None, help="Override number of cross-validation folds.")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode (smaller batch, fewer epochs).")
    return parser.parse_args()

def main():
    args = parse_args()
    set_seed(CFG["seed"])

    print("=" * 70)
    print("      BIRDCLEF 2026 / PANTANAL BIOACOUSTICS DUAL-PIPELINE SYSTEM      ")
    print("=" * 70)
    print(f"Mode:  {args.mode.upper()}")
    print(f"Debug: {args.debug}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")

    # Apply optional overrides
    if args.debug:
        CFG["sed"]["epochs"] = 1
        CFG["sed"]["batch_size"] = 16
        CFG["sed"]["warmup_epochs"] = 0
        CFG["proto_ssm"]["epochs"] = 5
        CFG["proto_ssm"]["patience"] = 3

    if args.epochs_sed is not None:
        CFG["sed"]["epochs"] = args.epochs_sed
    if args.epochs_ssm is not None:
        CFG["proto_ssm"]["epochs"] = args.epochs_ssm
    if args.folds is not None:
        CFG["sed"]["n_folds"] = args.folds

    print("=" * 70)
    start_time = time.time()

    try:
        if args.mode == "train_sed":
            from src.train_sed import run_train_sed
            print("\n>>> Stage 1: Distilled SED Training...")
            run_train_sed()

        elif args.mode == "train_ssm":
            from src.train_ssm import run_train_ssm
            print("\n>>> Stage 2: ProtoSSM + MLP Probes Training...")
            run_train_ssm()

        elif args.mode == "train":
            from src.train_sed import run_train_sed
            from src.train_ssm import run_train_ssm
            print("\n>>> Full Dual-Stage Training (Stage 1 + Stage 2)...")
            print("\n--- STAGE 1: SED ---")
            run_train_sed()
            print("\n--- STAGE 2: ProtoSSM ---")
            run_train_ssm()

        elif args.mode == "infer":
            from src.inference import run_inference
            print("\n>>> Ensembled Inference...")
            run_inference()

    except Exception as e:
        print("\n" + "!" * 70)
        print(f"PIPELINE ERROR: {e}")
        print("!" * 70)
        import traceback
        traceback.print_exc()
        sys.exit(1)

    duration = time.time() - start_time
    print(f"\nPipeline completed in {duration:.1f}s.")
    print("=" * 70)

if __name__ == "__main__":
    main()
