"""Lightweight CI smoke checks with no dataset or checkpoint requirements."""

from importlib import import_module


MODULES = [
    "src.config",
    "src.data.datasets",
    "src.data.splits",
    "src.inference.audio_pipeline",
    "src.inference.behavioral_pipeline",
    "src.inference.inference",
    "src.models.audio_encoder",
    "src.models.behavioral_encoder",
    "src.models.fusion",
    "src.models.vision_encoder",
    "src.training.train_all",
]


def main():
    for module_name in MODULES:
        import_module(module_name)
        print(f"[ok] imported {module_name}")

    print("CI smoke checks passed.")


if __name__ == "__main__":
    main()
