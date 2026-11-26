
import os
os.environ.setdefault("DGLBACKEND", "pytorch")

import ast
from pathlib import Path

import numpy as np
import deepchem as dc

from openpom.feat.graph_featurizer import (
    GraphFeaturizer,
    GraphConvConstants
)
from openpom.models.mpnn_pom import MPNNPOMModel


# Project paths
PROJECT_DIR = Path(__file__).resolve().parent
OPENPOM_DIR = PROJECT_DIR / "openpom-lfs"
MODEL_DIR = OPENPOM_DIR / "models" / "ensemble_models"
SOURCE_FILE = OPENPOM_DIR / "predict_odors.py"

N_MODELS = 10

# Load the original OpenPOM odour labels
def load_odor_labels():
    with open(SOURCE_FILE, "r") as file:
        tree = ast.parse(file.read())

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            if any(
                isinstance(target, ast.Name) and target.id == "TASKS"
                for target in node.targets
            ):
                labels = ast.literal_eval(node.value)
                if len(labels) != 138:
                    raise ValueError("Expected 138 OpenPOM labels.")
                return labels

    raise ValueError("Could not find TASKS in predict_odors.py")


TASKS = load_odor_labels()


class SmellPredictor:

    def __init__(self):
        self.featurizer = GraphFeaturizer()
        self.models = []

        print("Loading OpenPOM ensemble...")

        for i in range(1, N_MODELS + 1):

            checkpoint = (
                MODEL_DIR
                / f"experiments_{i}"
                / "checkpoint2.pt"
            )

            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f"Checkpoint missing: {checkpoint}"
                )

            model = MPNNPOMModel(
                n_tasks=138,
                batch_size=128,
                class_imbalance_ratio=None,
                loss_aggr_type="sum",
                node_out_feats=100,
                edge_hidden_feats=75,
                edge_out_feats=100,
                num_step_message_passing=5,
                mpnn_residual=True,
                message_aggregator_type="sum",
                mode="classification",
                number_atom_features=GraphConvConstants.ATOM_FDIM,
                number_bond_features=GraphConvConstants.BOND_FDIM,
                n_classes=1,
                readout_type="set2set",
                num_step_set2set=3,
                num_layer_set2set=2,
                ffn_hidden_list=[392, 392],
                ffn_embeddings=256,
                ffn_activation="relu",
                ffn_dropout_p=0.12,
                ffn_dropout_at_input_no_act=False,
                weight_decay=1e-5,
                self_loop=False,
                optimizer_name="adam",
                log_frequency=32,
                model_dir=str(checkpoint.parent),
                device_name="cpu"
            )

            model.restore(str(checkpoint))
            self.models.append(model)

            print(f"Loaded model {i}/{N_MODELS}")

        print("All 10 OpenPOM models loaded!")

    def predict(self, smiles, top_n=10):

        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError("Please provide a non-empty SMILES string.")

        if not isinstance(top_n, int) or top_n < 1:
            raise ValueError("top_n must be a positive integer.")

        features = self.featurizer.featurize([smiles])

        if len(features) != 1 or features[0] is None:
            raise ValueError("Invalid SMILES or unable to featurize molecule.")

        dataset = dc.data.NumpyDataset(features)

        predictions = []

        for model in self.models:
            prediction = model.predict(dataset)
            predictions.append(np.asarray(prediction).reshape(1, -1))

        ensemble_predictions = np.mean(
            np.stack(predictions, axis=0),
            axis=0
        )[0]

        ranked_indices = np.argsort(ensemble_predictions)[::-1]

        top_results = [
            {
                "rank": rank,
                "odor": TASKS[index],
                "score": float(ensemble_predictions[index])
            }
            for rank, index in enumerate(
                ranked_indices[:min(top_n, len(TASKS))],
                start=1
            )
        ]

        return {
            "smiles": smiles,
            "model_count": len(self.models),
            "descriptor_count": len(TASKS),
            "top_odors": top_results,
            "all_predictions": {
                TASKS[i]: float(ensemble_predictions[i])
                for i in range(len(TASKS))
            }
        }


# Load models only when explicitly requested
_predictor = None


def get_predictor():
    global _predictor

    if _predictor is None:
        _predictor = SmellPredictor()

    return _predictor


def predict_odors(smiles, top_n=10):
    return get_predictor().predict(smiles, top_n)
