from .base import BaseDataset
import numpy as np
import scipy.io as scio


def split_data(captions, indexs, labels, prompts, query_num=5000, train_num=10000, seed=None):
    if query_num <= 0 or train_num <= 0:
        raise ValueError("query_num and train_num must be positive")
    if query_num + train_num > len(indexs):
        raise ValueError(
            f"requested {query_num} query and {train_num} training samples "
            f"from a dataset containing only {len(indexs)} samples"
        )
    random_index = np.random.default_rng(seed).permutation(len(indexs))
    query_index = random_index[: query_num]
    train_index = random_index[query_num: query_num + train_num]
    retrieval_index = random_index[query_num:]

    query_indexs = indexs[query_index]
    query_captions = captions[query_index]
    query_labels = labels[query_index]
    query_prompts = prompts[query_index]
    
    train_indexs = indexs[train_index]
    train_captions = captions[train_index]
    train_labels = labels[train_index]
    train_prompts = prompts[train_index]

    retrieval_indexs = indexs[retrieval_index]
    retrieval_captions = captions[retrieval_index]
    retrieval_labels = labels[retrieval_index]
    retrieval_prompts = prompts[retrieval_index]
    
    split_indexs = (query_indexs, train_indexs, retrieval_indexs)
    split_captions = (query_captions, train_captions, retrieval_captions)
    split_labels = (query_labels, train_labels, retrieval_labels)
    split_prompts = (query_prompts, train_prompts, retrieval_prompts)
    return split_indexs, split_captions, split_labels, split_prompts


def _load_prompts(promptFile, maxWords):
    prompts = np.load(promptFile, allow_pickle=True)
    if prompts.dtype.kind in {"U", "S", "O"}:
        if prompts.ndim == 1:
            prompts = prompts[:, np.newaxis]
        if prompts.ndim != 2:
            raise ValueError(
                f"prompt texts must have shape [samples, captions], got {prompts.shape}"
            )
        return prompts

    if prompts.ndim == 2:
        prompts = prompts[:, np.newaxis, :]
    return prompts.astype(np.int64, copy=False)

def dataloader(captionFile: str,
                indexFile: str,
                labelFile: str,
                promptFile: str,
                maxWords=32,
                imageResolution=224,
                query_num=5000, 
                train_num=10000, 
                seed=None,
                npy=False,
                ):
    if captionFile.endswith("mat"):
        captions = scio.loadmat(captionFile)["caption"]
        captions = captions[0] if captions.shape[0] == 1 else captions
    elif captionFile.endswith("txt"):
        with open(captionFile, "r", encoding="utf-8") as f:
            captions = f.readlines()
        captions = np.asarray([[item.strip()] for item in captions])
    else:
        raise ValueError("the format of 'captionFile' doesn't support, only support [txt, mat] format.")
    if not npy:
        indexs = scio.loadmat(indexFile)["index"]
    else:
        indexs = np.load(indexFile, allow_pickle=True)
    labels = scio.loadmat(labelFile)["category"]
    prompts = _load_prompts(promptFile, maxWords)
    prompt_is_text = prompts.dtype.kind in {"U", "S", "O"}
    if prompt_is_text and prompts.ndim != 2:
        raise ValueError(
            f"prompt texts must have shape [samples, captions], got {prompts.shape}"
        )
    if not prompt_is_text and prompts.ndim != 3:
        raise ValueError(
            f"prompt tokens must have shape [samples, captions, words], got {prompts.shape}"
        )
    if len(prompts) != len(captions):
        raise ValueError(
            f"prompt/data length mismatch: {len(prompts)} != {len(captions)}"
        )
    if captions.ndim == 1:
        # MATLAB cell arrays with a variable number of captions per sample
        # (e.g. COCO has 5--7 captions) become a one-dimensional object
        # array after removing the leading singleton dimension.  In this
        # case there is no global captions.shape[1]; validate the available
        # prompt slots against every sample instead.
        caption_counts = np.asarray([
            1 if isinstance(item, str) or np.asarray(item).ndim == 0
            else len(item)
            for item in captions
        ])
        max_caption_count = int(caption_counts.max()) if len(caption_counts) else 0
        if prompts.shape[1] < max_caption_count:
            raise ValueError(
                "prompt/caption count mismatch: "
                f"prompts provide {prompts.shape[1]} slots, but a sample has "
                f"{max_caption_count} captions"
            )
    elif prompts.shape[1] != captions.shape[1]:
        raise ValueError(
            f"prompt/caption count mismatch: {prompts.shape[1]} != {captions.shape[1]}"
        )
    if not prompt_is_text and prompts.shape[2] != maxWords:
        raise ValueError(
            f"prompt length {prompts.shape[2]} does not match maxWords {maxWords}"
        )

    
    split_indexs, split_captions, split_labels, split_prompts = split_data(
        captions, indexs, labels, prompts,
        query_num=query_num, train_num=train_num, seed=seed
    )
    
    query_data = BaseDataset(captions=split_captions[0], indexs=split_indexs[0], labels=split_labels[0],
                                prompts=split_prompts[0],
                                maxWords=maxWords, imageResolution=imageResolution, is_train=False, npy=npy)
    train_data = BaseDataset(captions=split_captions[1], indexs=split_indexs[1], labels=split_labels[1],
                                prompts=split_prompts[1],
                                maxWords=maxWords, imageResolution=imageResolution, npy=npy)
    retrieval_data = BaseDataset(captions=split_captions[2], indexs=split_indexs[2], labels=split_labels[2],
                                prompts=split_prompts[2],
                                maxWords=maxWords, imageResolution=imageResolution, is_train=False, npy=npy)
    
    return train_data, query_data, retrieval_data
    
