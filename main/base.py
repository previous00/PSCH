import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor

from model.simple_tokenizer import SimpleTokenizer as Tokenizer


SPECIAL_TOKEN = {
    "CLS_TOKEN": "<|startoftext|>",
    "SEP_TOKEN": "<|endoftext|>",
}


class BaseDataset(Dataset):
    def __init__(
        self,
        captions,
        indexs,
        labels,
        prompts,
        is_train=True,
        tokenizer=None,
        maxWords=32,
        imageResolution=224,
        npy=False,
    ):
        self.captions = captions
        self.indexs = indexs
        self.labels = labels
        self.prompts = prompts
        self.npy = npy
        self.maxWords = maxWords
        self.tokenizer = tokenizer or Tokenizer()
        # Use the same deterministic CLIP preprocessing for all splits.
        self.transform = Compose(
            [
                Resize(imageResolution, interpolation=Image.BICUBIC),
                CenterCrop(imageResolution),
                ToTensor(),
                Normalize(
                    (0.48145466, 0.4578275, 0.40821073),
                    (0.26862954, 0.26130258, 0.27577711),
                ),
            ]
        )

    def __len__(self):
        return len(self.indexs)

    def _load_image(self, index):
        if self.npy:
            image = Image.fromarray(self.indexs[index]).convert("RGB")
        else:
            image_path = self.indexs[index]
            while hasattr(image_path, "__len__") and not isinstance(image_path, str):
                image_path = image_path[0]
            image = Image.open(str(image_path).strip()).convert("RGB")
        return self.transform(image)

    @staticmethod
    def _caption_list(captions):
        if isinstance(captions, str) or np.asarray(captions).ndim == 0:
            return [str(captions)]
        return list(captions)

    def _load_text(self, index):
        captions = self._caption_list(self.captions[index])
        caption_index = random.randrange(len(captions))
        use_caption = str(captions[caption_index]).strip()

        words = [SPECIAL_TOKEN["CLS_TOKEN"]] + self.tokenizer.tokenize(use_caption)
        words = words[: self.maxWords - 1] + [SPECIAL_TOKEN["SEP_TOKEN"]]
        token_ids = self.tokenizer.convert_tokens_to_ids(words)
        token_ids.extend([0] * (self.maxWords - len(token_ids)))
        caption = torch.tensor(token_ids, dtype=torch.long)

        prompt = self.prompts[index][caption_index]
        prompt_dtype = getattr(prompt, "dtype", None)
        if isinstance(prompt, str) or (
            prompt_dtype is not None and prompt_dtype.kind in {"U", "S", "O"}
        ):
            prompt = str(prompt).strip()
        else:
            prompt = torch.as_tensor(prompt, dtype=torch.long)
        return caption, prompt

    def _load_label(self, index):
        return torch.as_tensor(self.labels[index], dtype=torch.float32)

    def get_all_label(self):
        return torch.as_tensor(np.asarray(self.labels), dtype=torch.float32)

    def __getitem__(self, index):
        caption, prompt = self._load_text(index)
        return (
            self._load_image(index),
            caption,
            self._load_label(index),
            prompt,
            index,
        )
