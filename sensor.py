
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors


# Locate the project data
PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "samples.json"


def load_samples():
    """Load the simulated aroma mixture dataset."""
    with open(DATA_FILE, "r") as file:
        data = json.load(file)

    return data["samples"]


def smiles_to_molecule(smiles):
    """Convert a SMILES string into an RDKit molecule."""
    molecule = Chem.MolFromSmiles(smiles)

    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    return molecule


def extract_molecular_features(smiles):
    """Extract chemical descriptors used by the sensor simulator."""

    mol = smiles_to_molecule(smiles)

    features = {
        "molecular_weight": Descriptors.MolWt(mol),
        "logp": Descriptors.MolLogP(mol),
        "tpsa": Descriptors.TPSA(mol),
        "hbd": rdMolDescriptors.CalcNumHBD(mol),
        "hba": rdMolDescriptors.CalcNumHBA(mol),
        "rotatable_bonds": Descriptors.NumRotatableBonds(mol),
        "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "heavy_atoms": Descriptors.HeavyAtomCount(mol),
        "oxygen_atoms": sum(
            atom.GetSymbol() == "O" for atom in mol.GetAtoms()
        ),
        "sulfur_atoms": sum(
            atom.GetSymbol() == "S" for atom in mol.GetAtoms()
        )
    }

    return features

# Eight simulated electronic nose channels

def calculate_sensor_response(features):
    """
    Generate eight simulated sensor responses
    from molecular chemical descriptors.

    Returns values between 0 and 1.
    """

    responses = np.zeros(8, dtype=float)

    # S1: Molecular size sensitivity
    responses[0] = np.tanh(
        features["molecular_weight"] / 250
    )

    # S2: Lipophilicity sensitivity
    responses[1] = 1 / (
        1 + np.exp(-features["logp"])
    )

    # S3: Polarity sensitivity
    responses[2] = np.tanh(
        features["tpsa"] / 80
    )

    # S4: Oxygen-containing groups
    responses[3] = min(
        features["oxygen_atoms"] / 4, 1
    )

    # S5: Sulfur-containing groups
    responses[4] = min(
        features["sulfur_atoms"] / 2, 1
    )

    # S6: Hydrogen bonding
    responses[5] = min(
        (features["hbd"] + features["hba"]) / 6, 1
    )

    # S7: Aromatic structures
    responses[6] = min(
        features["aromatic_rings"] / 3, 1
    )

    # S8: Molecular flexibility
    responses[7] = min(
        features["rotatable_bonds"] / 8, 1
    )

    return responses
def simulate_smell_mixture(sample):
    """
    Simulate the eight-channel sensor fingerprint
    for a complete smell mixture.
    """

    mixture_response = np.zeros(8, dtype=float)

    for molecule in sample["molecules"]:

        features = extract_molecular_features(
            molecule["smiles"]
        )

        responses = calculate_sensor_response(features)

        weight = molecule["simulation_weight"]

        mixture_response += responses * weight

    return mixture_response

def simulate_sensor_reading(
    sample,
    humidity=None,
    rng=None,
    humidity_range=(30, 80),
    noise_scale=0.015
):
    """
    Generate one simulated sensor reading with
    configurable humidity and sensor noise.
    """

    if rng is None:
        rng = np.random.default_rng()

    # Generate base eight-channel fingerprint
    base_response = simulate_smell_mixture(sample)

    # Simulate humidity
    if humidity is None:
        humidity = rng.uniform(*humidity_range)

    humidity_factor = humidity / 100

    # Humidity sensitivity of each channel
    humidity_effect = np.array([
        0.02, 0.03, 0.08, 0.10,
        0.02, 0.12, 0.03, 0.02
    ]) * humidity_factor

    # Apply humidity influence
    response = base_response + humidity_effect

    # Add configurable random sensor noise
    noise = rng.normal(
        loc=0,
        scale=noise_scale,
        size=8
    )

    response += noise

    # Keep responses within the valid range
    response = np.clip(response, 0, 1)

    return response
