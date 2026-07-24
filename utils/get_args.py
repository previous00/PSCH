import argparse


DATASET_DEFAULTS = {
    "flickr25k": {"numclass": 24, "query_num": 2000, "train_num": 10000},
    "nuswide": {"numclass": 21, "query_num": 2100, "train_num": 10500},
    "coco": {"numclass": 80, "query_num": 5000, "train_num": 10000},
}


def get_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Prompt Semantic Compensation Hashing (PSCH)"
    )
    parser.add_argument("--save-dir", default="./result/flickr25k/64-bit")
    parser.add_argument(
        "--clip-path",
        required=True,
        help="Path to the pretrained CLIP ViT-B/32 checkpoint.",
    )
    parser.add_argument("--pretrained", default="")
    parser.add_argument(
        "--dataset",
        choices=sorted(DATASET_DEFAULTS),
        default="flickr25k",
    )
    parser.add_argument("--data-root", default="./dataset")
    parser.add_argument("--prompt-root", default="./pseudo_label")
    parser.add_argument(
        "--prompt-file",
        default="",
        help="Optional prompt .npy path; inferred from --prompt-root when omitted.",
    )
    parser.add_argument("--index-file", default="index.mat")
    parser.add_argument("--caption-file", default="caption.mat")
    parser.add_argument("--label-file", default="label.mat")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output-dim", "--output_dim", dest="output_dim", type=int, default=64)
    parser.add_argument("--numclass", type=int, default=None)
    parser.add_argument("--num-views", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--max-words", "--max_words", dest="max_words", type=int, default=77)
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--map-query-chunk",
        type=int,
        default=64,
        help="Number of queries per GPU mAP chunk.",
    )
    parser.add_argument("--query-num", type=int, default=None)
    parser.add_argument("--train-num", type=int, default=None)
    parser.add_argument("--display-step", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1814)

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--clip-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.2)
    parser.add_argument("--warmup-proportion", type=float, default=0.1)

    parser.add_argument("--is-train", action="store_true")
    parser.add_argument(
        "--save-embeddings",
        action="store_true",
        help="Save full query/retrieval codes as .mat files (can require substantial disk space).",
    )
    parser.add_argument("--margin", type=float, default=0.25)
    parser.add_argument("--tau", type=float, default=0.07)
    parser.add_argument("--semantic-weight", type=float, default=100.0)
    # MSRL relation weights reported in the paper.
    parser.add_argument("--w-i2i", type=float, default=0.6)
    parser.add_argument("--w-t2t", type=float, default=0.8)
    parser.add_argument("--w-i2t", type=float, default=2.1)
    parser.add_argument("--w-t2i", type=float, default=1.5)

    args = parser.parse_args(argv)
    defaults = DATASET_DEFAULTS[args.dataset]
    if args.numclass is None:
        args.numclass = defaults["numclass"]
    if args.query_num is None:
        args.query_num = defaults["query_num"]
    if args.train_num is None:
        args.train_num = defaults["train_num"]
    if args.num_views <= 0:
        parser.error("--num-views must be positive")
    return args
