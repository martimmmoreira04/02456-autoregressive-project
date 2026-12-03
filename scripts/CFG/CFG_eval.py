import hydra
from hydra.core.hydra_config import HydraConfig

import torch
import pandas as pd
from pathlib import Path

from protgen.data import total_tokens, FAMILIES
from protgen.models.transformer_freeze import load_frozen_transformer
from protgen.models.classification_guidance import FamilyHead
from protgen.metrics import NearestFinder, is_valid


@hydra.main(
    version_base=None,
    config_path="../../config",
    config_name="CFG_eval",
)

def main(cfg):

    hardware=cfg.hardware
    out_dir = Path(HydraConfig.get().runtime.output_dir)

    files=sorted(Path(cfg.samples_dir).glob("guidance_*/sequences.csv"))

    if not files:
        raise FileNotFoundError("No generated sequences found")

    samples = pd.concat([pd.read_csv(file, keep_default_na=False) for file in files], ignore_index=True)

    best = torch.load(cfg.weights, map_location=hardware)
    frozen_transformer = load_frozen_transformer(best["frozen_weights"], hardware)

    model = FamilyHead(frozen_transformer,
                       best["embedding_size"],
                       best["hidden_units"],
                       best["num_families"],
                       best["dropout"])

    model.head.load_state_dict(best["weights"])
    model.to(hardware)
    model.eval()


    train = pd.read_csv("data/train.csv")
    finder = NearestFinder(train["sequence"].tolist())
    families = train["family"].tolist()

    vocab= dict(zip(total_tokens, range(len(total_tokens))))

    results = []

    for _, row in samples.iterrows():

        sequence = row["sequence"]
        target_family=row["family"]
        w = row["guidance_strength"]

        classifier_family = None
        nearest_family=None
        ident = float("nan")

        if is_valid(sequence):

            tokens = [vocab["<BOS>"]]
            tokens += [vocab[aa] for aa in sequence]

            tensor=torch.tensor([tokens], device=hardware)

            with torch.no_grad():
                output = model(tensor)
                last = output[:, -1]
                pred = torch.max(last, 1)[1].item()

            classifier_family = FAMILIES[pred]

            index, ident = finder.nearest(sequence)

            if index is not None:
                nearest_family = families[index]

        results.append({
            "sequence": sequence,
            "family": target_family,
            "guidance_strength": w,
            "length": len(sequence),
            "classifier_family": classifier_family,
            "classifier_match": classifier_family == target_family,
            "nearest_family": nearest_family,
            "nearest_match": nearest_family == target_family,
            "nearest_identity": ident,
            "setting": f"{target_family}_w{w}",
        })


    results_df=pd.DataFrame(results)
    results_df.to_csv(out_dir / "sequences_eval.csv", index=False)

    summary = results_df.groupby(["family", "guidance_strength"]).agg(
        num_samples=("sequence", "size"),
        classifier_accuracy=("classifier_match", "mean"),
        nearest_accuracy=("nearest_match", "mean"),
        mean_identity=("nearest_identity", "mean"),
        mean_length=("length", "mean")
    ).reset_index()

    summary["classifier_accuracy"] *= 100
    summary["nearest_accuracy"] *= 100

    summary.to_csv(out_dir / "summary.csv", index=False)

    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()