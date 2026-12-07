import torch
from torch.nn.utils.rnn import pad_sequence


def collate_fn(dataset_items: list[dict]):
    """
    Collate and pad fields in the dataset items.
    Converts individual items into a batch.

    Args:
        dataset_items (list[dict]): list of objects from
            dataset.__getitem__.
    Returns:
        result_batch (dict[Tensor]): dict, containing batch-version
            of the tensors.
    """

    audio = [item["audio"].squeeze(0) for item in dataset_items]
    return {
        "audio": pad_sequence(audio, batch_first=True, padding_value=0),
        "audio_length": torch.tensor([waveform.shape[-1] for waveform in audio]),
        "text": [item["text"] for item in dataset_items],
        "audio_path": [item["audio_path"] for item in dataset_items],
        "name": dataset_items[0]["name"],
        "sample_rate": dataset_items[0]["sample_rate"],
    }
