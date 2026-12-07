from pathlib import Path

import pandas as pd
import torch

from src.logger.utils import plot_spectrogram
from src.metrics.tracker import MetricTracker
from src.metrics.utils import calc_cer, calc_wer
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def process_batch(self, batch, metrics: MetricTracker, preprocess_batch):
        """
        Run batch through the model, compute metrics, compute loss,
        and do training step (during training stage).

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type of
                the partition (train or inference).
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        batch = self.move_batch_to_device(batch)
        batch = preprocess_batch(batch, self.acoustic_model)
        batch = self.transform_batch(batch)

        metric_funcs = self.metrics["inference"]
        if self.is_train:
            metric_funcs = self.metrics["train"]
            self.optimizer.zero_grad(set_to_none=True)

        generated_audio = self.model["generator"](batch["spectrogram"])
        batch.update(preprocess_batch.process_generated_audio(generated_audio))

        discriminator_losses = self.criterion(
            audio=batch["audio"],
            generated_audio=batch["generated_audio"],
            mpd=self.model["mpd"],
            msd=self.model["msd"],
            step="discriminator",
        )
        batch.update(discriminator_losses)

        if self.is_train:
            discriminator_losses["loss"].backward()
            self._clip_grad_norm()
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

        generator_losses = self.criterion(
            audio=batch["audio"],
            generated_audio=batch["generated_audio"],
            mpd=self.model["mpd"],
            msd=self.model["msd"],
            step="generator",
            spectrogram=batch["target_spectrogram"],
            generated_spectrogram=batch["generated_spectrogram"],
        )
        batch.update(generator_losses)

        if self.is_train:
            generator_losses["loss"].backward()
            self._clip_grad_norm()
            self.optimizer.step()
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

        # update metrics for each loss (in case of multiple losses)
        for loss_name in self.config.writer.loss_names:
            metrics.update(loss_name, batch[loss_name].item())

        for met in metric_funcs:
            metrics.update(met.name, met(**batch))
        return batch

    def _log_batch(self, batch_idx, batch, mode="train"):
        """
        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.

        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train or inference. Defines which logging
                rules to apply.
        """
        # method to log data from you batch
        # such as audio, text or images, for example

        # logging scheme might be different for different partitions
        self.log_spectrogram(batch["spectrogram"][0])
        # self.log_predictions(**batch)
        self.log_audio(
            audio=batch["audio"][0],
            audio_length=batch["audio_length"][0],
            sample_rate=batch["sample_rate"],
            name=batch["name"],
        )
        self.log_text(batch["text"][0])

        self.log_audio(
            audio=batch["generated_audio"][0],
            audio_length=batch["audio_length"][0],
            sample_rate=batch["sample_rate"],
            name=f"{batch['name']}_generated",
        )

    @torch.no_grad()
    def log_audio(self, audio, audio_length, sample_rate, name):
        waveform = audio[..., :int(audio_length)].detach().cpu()
        self.writer.add_audio(name, waveform, sample_rate=int(sample_rate))

    @torch.no_grad()
    def log_text(self, text, name="text"):
        self.writer.add_text(name, text)

    @torch.no_grad()
    def log_spectrogram(self, spectrogram, name="spectrogram"):
        spectrogram_for_plot = spectrogram.detach().cpu()
        image = plot_spectrogram(spectrogram_for_plot)
        self.writer.add_image(name, image)

    # @torch.no_grad()
    # def log_predictions(
    #     self, text, log_probs, log_probs_length, audio_path, examples_to_log=10, **batch
    # ):
    #     # TODO add beam search
    #     # Note: by improving text encoder and metrics design
    #     # this logging can also be improved significantly

    #     argmax_inds = log_probs.cpu().argmax(-1).numpy()
    #     argmax_inds = [
    #         inds[: int(ind_len)]
    #         for inds, ind_len in zip(argmax_inds, log_probs_length.numpy())
    #     ]
    #     argmax_texts_raw = [self.text_encoder.decode(inds) for inds in argmax_inds]
    #     argmax_texts = [self.text_encoder.ctc_decode(inds) for inds in argmax_inds]
    #     tuples = list(zip(argmax_texts, text, argmax_texts_raw, audio_path))

    #     rows = {}
    #     for pred, target, raw_pred, audio_path in tuples[:examples_to_log]:
    #         target = self.text_encoder.normalize_text(target)
    #         wer = calc_wer(target, pred) * 100
    #         cer = calc_cer(target, pred) * 100

    #         rows[Path(audio_path).name] = {
    #             "target": target,
    #             "raw prediction": raw_pred,
    #             "predictions": pred,
    #             "wer": wer,
    #             "cer": cer,
    #         }
    #     self.writer.add_table(
    #         "predictions", pd.DataFrame.from_dict(rows, orient="index")
    #     )
