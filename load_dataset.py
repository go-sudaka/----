import os
import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence

# Speech Commands データセットをダウンロード
train_dataset = torchaudio.datasets.SPEECHCOMMANDS("./data", url="speech_commands_v0.01", download=True, subset="training")
test_dataset = torchaudio.datasets.SPEECHCOMMANDS("./data", url="speech_commands_v0.01", download=True, subset="validation")
