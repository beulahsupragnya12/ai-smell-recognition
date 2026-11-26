
from smell_model import get_predictor

# Five molecules with different molecular structures
MOLECULES = {
    "Ethanol": "CCO",
    "Vanillin": "COc1cc(C=O)ccc1O",
    "Limonene": "CC1=CCC(CC1)C(=C)C",
    "Menthol": "CC(C)C1CCC(C)CC1O",
    "Benzaldehyde": "O=Cc1ccccc1"
}


def main():
    print("=" * 60)
    print("       OPENPOM MULTI-MOLECULE ODOUR EVALUATION")
    print("=" * 60)

    # Load all 10 models once
    predictor = get_predictor()

    results = {}

    for name, smiles in MOLECULES.items():

        print(f"\nMolecule: {name}")
        print(f"SMILES: {smiles}")
        print("-" * 45)

        try:
            result = predictor.predict(smiles, top_n=10)
            results[name] = result

            for item in result["top_odors"]:
                print(
                    f'{item["rank"]:2}. '
                    f'{item["odor"]:20} '
                    f'{item["score"]:.4f}'
                )

        except Exception as error:
            print(f"Prediction failed: {error}")

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    for name, result in results.items():
        top = result["top_odors"][0]
        print(
            f"{name:15} | "
            f"Top descriptor: {top['odor']:15} | "
            f"Score: {top['score']:.4f}"
        )

    print(f"\nSuccessful predictions: {len(results)}/5")


if __name__ == "__main__":
    main()
