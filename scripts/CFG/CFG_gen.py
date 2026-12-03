

import hydra
from hydra.core.hydra_config import HydraConfig

import torch

from protgen.models.CLG_model import Transformer
from protgen.data import total_tokens, FAMILIES
from pathlib import Path
import pandas as pd
from omegaconf import OmegaConf

@hydra.main(
    version_base=None,
    config_path="../../config",
    config_name="CFG_gen",
)
def main(cfg):
    torch.manual_seed(cfg.training_parameters.seed)
    device = torch.device(cfg.hardware)
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    weights = torch.load(cfg.weights, map_location=device, weights_only=True)
    train_cfg = OmegaConf.load(Path(cfg.weights).parent / ".hydra/config.yaml")
    n_labels = weights["label_embedding.weight"].shape[0] - 1

    model = Transformer(
        num_heads=train_cfg.model_layout.num_heads,
        num_layers=train_cfg.model_layout.num_layers,
        vocabulary_size=23,
        embedding_size=train_cfg.model_layout.embedding_size,
        n_labels=n_labels)
    model = model.to(device)

    model.load_state_dict(weights)
    model.eval()
    def generate(family_id, w):

        # start with BOS
        seq = torch.tensor([[1]], device=device)
        family = torch.tensor([family_id], device=device)
        null = torch.tensor([n_labels], device=device)

        with torch.no_grad():
            for i in range(cfg.training_parameters.max_length):

                cond = model(seq, family)
                uncond = model(seq, null)

                # last positon
                cond = cond[:, -1, :]
                uncond = uncond[:, -1, :]

                # CFG
                logits = uncond + w * (cond - uncond)
                logits = logits / cfg.training_parameters.temperature

                #  avoid PAD and BOS
                logits[0,0] = -float("inf")
                logits[0,1] = -float("inf")

                probs = torch.softmax(logits, dim=1)
                next_aa = torch.multinomial(probs, 1)

                seq = torch.cat((seq, next_aa), dim=1)

                if next_aa.item() == 2:
                    break

        # translate back to aminoacids
        numbers = seq[0].tolist()
        protein = ""

        for number in numbers:
            if number > 2:
                protein = protein + total_tokens[number]

        return protein

    sequences = []

    w = cfg.training_parameters.guideance_single_run

    for family_id in range(len(FAMILIES)):
        for _ in range(cfg.training_parameters.num_samples):
            protein = generate(family_id, w)
            sequences.append([FAMILIES[family_id], w, protein])

    pd.DataFrame(
        sequences,
        columns=["family", "guidance_strength", "sequence"],
    ).to_csv(out_dir / "sequences.csv", index=False)


if __name__ == "__main__":
    main()
