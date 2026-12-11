# HiFi-GAN

HiFi-GAN V1 для синтеза по тексту.
Для инференса используется результат обучения **five_seconds, эпоха 322**.


## Веса и логи

```bash
python download.py checkpoint --url https://disk.yandex.ru/d/PLFilvCRrvjs-Q \
  --output saved/checkpoint-epoch322.pth
```

Веса сохраняются в `saved/checkpoint-epoch322.pth`.
Tacotron2 и NISQA скачиваются автоматически при первом использовании.
Ссылка на чекпоинт в demo задаётся прямо в `CHECKPOINT_URL`.

Логи обучения: [first_run](https://www.comet.com/roman-agarev/tts-hifigan/38ky5x1n5wsnkebvqnwhn6vtfnoj8fkm),
[five_seconds](https://www.comet.com/roman-agarev/tts-hifigan/mjlwxsmocw0weshoai654vgjth3jmqjc).

## Синтез

Текстовый датасет:

```text
dataset/
└── transcriptions/
    ├── sample_1.txt
    └── sample_2.txt
```

```bash
python synthesize.py synthesis=text \
  checkpoint=saved/checkpoint-epoch322.pth \
  input_dir=/path/to/dataset output_dir=data/generated/text
```

Отдельный текст:

```bash
python synthesize.py synthesis=text \
  checkpoint=saved/checkpoint-epoch322.pth \
  'text="This is a short speech synthesis example."' \
  output_dir=data/generated/prompt
```

Восстановление из mel исходного аудио; `input_dir` содержит только аудиофайлы:

```bash
python synthesize.py synthesis=resynthesize \
  checkpoint=saved/checkpoint-epoch322.pth \
  input_dir=/path/to/audio output_dir=data/generated/resynthesize
```

Результат — полные WAV 22050 Гц.

## Neural MOS

```bash
python evaluate.py --audio-dir data/generated/text \
  --output data/generated/text/nisqa.json
```

Выводит MOS от NISQA-TTS по каждой записи и среднее, сохраняет JSON. 

