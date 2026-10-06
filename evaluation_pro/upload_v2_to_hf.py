"""
Archive le modele v2 (et, en option, les resultats) sur le repo HuggingFace
hakim78/Cancer_pathos. A lancer EN LOCAL apres avoir telecharge final_model.pth
depuis l'Output Kaggle (evaluation_pro/results/final_model.pth).

Pre-requis :
    pip install huggingface_hub
    huggingface-cli login          # ou variable d'env HF_TOKEN (write)

Usage :
    python upload_v2_to_hf.py --pth models/final_model_v2_locked.pth
    python upload_v2_to_hf.py --pth models/final_model_v2_locked.pth --results evaluation_pro/results
"""
import argparse
import os
from huggingface_hub import upload_file

REPO = "hakim78/Cancer_pathos"
RESULT_FILES = ["cv_results.json", "test_results.json", "recap_table.csv", "tta_significance.json"]


def main():
    ap = argparse.ArgumentParser(description="Upload v2 model (+ optional results) to HuggingFace")
    ap.add_argument("--pth", required=True, help="chemin local du final_model.pth (v2)")
    ap.add_argument("--results", default=None, help="dossier local des resultats v2 (json/csv) : optionnel")
    ap.add_argument("--repo", default=REPO, help="repo HF cible")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"),
                    help="token HF write (sinon huggingface-cli login / variable HF_TOKEN)")
    args = ap.parse_args()

    if not os.path.exists(args.pth):
        raise FileNotFoundError(f"Introuvable : {args.pth}")

    # 1) modele v2 (LFS gere automatiquement par huggingface_hub)
    upload_file(
        path_or_fileobj=args.pth,
        path_in_repo="models/final_model_v2_locked.pth",
        repo_id=args.repo,
        repo_type="model",
        token=args.token,
        commit_message="Add v2 model (rigorous locked-test evaluation)",
    )
    print("[OK] models/final_model_v2_locked.pth")

    # 2) resultats v2 (optionnel)
    if args.results:
        for f in RESULT_FILES:
            p = os.path.join(args.results, f)
            if os.path.exists(p):
                upload_file(
                    path_or_fileobj=p,
                    path_in_repo=f"results_v2/{f}",
                    repo_id=args.repo,
                    repo_type="model",
                    token=args.token,
                    commit_message=f"Add v2 result: {f}",
                )
                print(f"[OK] results_v2/{f}")
            else:
                print(f"[SKIP] absent : {p}")

    print(f"\nTermine -> https://huggingface.co/{args.repo}/tree/main")


if __name__ == "__main__":
    main()
