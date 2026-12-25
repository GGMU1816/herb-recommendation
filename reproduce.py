"""Reproduce the final competition submission from the official course inputs."""
import argparse
import hashlib
from pathlib import Path
import torch
import data
import transfer_rank
from transfer_candidates import symptom_ratio

ROOT = Path(__file__).resolve().parent
EXPECTED = "364c5be6eab8453710728f35c7b06b605f46e2b66595b6daff34c6b73c725920"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT, help="Folder containing data/ and features/")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "result_transfer")
    args = parser.parse_args()
    out = args.output_dir / "submission.csv"
    if out.exists():
        raise FileExistsError(f"{out} exists. Choose a new --output-dir.")
    torch.set_num_threads(4)
    x, y, test, herbs, symptoms = data.load_data(args.input_dir / "data")
    names = data.load_name_vectors(args.input_dir / "features/symptom_bge.npz",
                                   symptoms, "symptom_ids", "symptom_names")
    train, query = sorted(y), sorted(test)
    ratio = symptom_ratio(x, train, test, len(symptoms))
    print(f"Training: {len(train)}, testing: {len(query)}. Fitting diversity_mixed ...", flush=True)
    _, rows, items, base, signals = transfer_rank.evidence(x, y, train, query, names, len(herbs), ratio)
    weights = transfer_rank.fit(x, y, train, names, len(herbs), ratio)
    top5 = transfer_rank.rankers(rows, items, base, signals, weights)["diversity_mixed"]
    predictions = {uid: row.tolist() for uid, row in zip(query, top5, strict=True)}
    out.parent.mkdir(parents=True, exist_ok=True)
    data.write_submission(out, predictions)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(out, digest)
    if digest != EXPECTED:
        raise SystemExit("Mismatch. Check the input data, dependencies and CPU environment.")
    print("PASS: exact match to the competition CSV.")


if __name__ == "__main__":
    main()
