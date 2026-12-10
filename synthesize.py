from pathlib import Path

import hydra
import torch
import torchaudio
from hydra.utils import instantiate
from tqdm.auto import tqdm

from src.utils.init_utils import set_random_seed


@torch.inference_mode()
def synthesize(config):
    mode = config.synthesis.mode
    if mode not in ("text", "resynthesize"):
        raise ValueError(f"Unknown synthesis mode: {mode}")

    set_random_seed(config.seed)
    device = config.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    generator = instantiate(config.model).to(device)
    checkpoint = torch.load(
        config.checkpoint, map_location="cpu", weights_only=False, mmap=True
    )
    state_dict = checkpoint.get("state_dict", checkpoint)
    generator_state = {
        key.removeprefix("generator."): value
        for key, value in state_dict.items()
        if key.startswith("generator.")
    }
    generator.load_state_dict(generator_state or state_dict)
    del checkpoint, state_dict, generator_state
    generator.eval()
    generator.remove_weight_norm()

    dataset = (
        [{"text": config.text, "name": "prompt"}]
        if mode == "text" and config.text is not None
        else instantiate(config.synthesis.dataset)
    )
    sample_rate = config.mel_spectrogram.config.sr
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if mode == "text":
        acoustic_model = instantiate(config.synthesis.acoustic_model, device=device)
        acoustic_model.eval()
    else:
        mel_transform = instantiate(config.mel_spectrogram).to(device).eval()

    for item in tqdm(dataset, total=len(dataset), desc="Synthesizing"):
        if mode == "text":
            output = acoustic_model(item["text"])
            spectrogram = output["spectrogram"][
                ..., : int(output["spectrogram_length"][0])
            ]
        else:
            spectrogram = mel_transform(item["audio"].to(device))

        generated_audio = generator(spectrogram.to(device))

        torchaudio.save(
            output_dir / f"{item['name']}.wav",
            generated_audio[0].cpu(),
            sample_rate,
            encoding="PCM_F",
            bits_per_sample=32,
        )


@hydra.main(version_base=None, config_path="src/configs", config_name="synthesize")
def main(config):
    synthesize(config)


if __name__ == "__main__":
    main()
