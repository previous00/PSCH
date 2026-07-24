import math
import torch
import numpy as np
from typing import Union
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics.pairwise import euclidean_distances


# class MultiViewSemanticRankingLoss(nn.Module):
#     """Single-view ablation of Multi-View Semantic Ranking Loss.

#     Accepted inputs:
#         image_hash: [B, K, D] or [B, D]
#         text_hash:  [B, K, D] or [B, D]
#         labels:     [B, C]

#     When K views are provided, each view is first L2-normalized. The views
#     are then averaged and normalized again, producing one hash vector per
#     sample. The original four semantic ranking relations are retained.
#     """

#     def __init__(
#         self,
#         margin=0.25,
#         temperature=0.07,
#         scale=100.0,
#         w_i2i=0.5,
#         w_t2t=0.5,
#         w_i2t=1.0,
#         w_t2i=1.0,
#     ):
#         super().__init__()

#         if margin < 0:
#             raise ValueError("margin must be non-negative")
#         if temperature <= 0:
#             raise ValueError("temperature must be positive")
#         if scale <= 0:
#             raise ValueError("scale must be positive")

#         weights = (w_i2i, w_t2t, w_i2t, w_t2i)
#         if any(weight < 0 for weight in weights):
#             raise ValueError("relation weights must be non-negative")
#         if sum(weights) == 0:
#             raise ValueError("at least one relation weight must be positive")

#         self.margin = margin
#         # Retained for constructor compatibility with MSRL. For K=1, the
#         # temperature-scaled log-sum-exp reduces exactly to cosine similarity.
#         self.temperature = temperature
#         self.scale = scale
#         self.relation_weights = weights

#     @staticmethod
#     def _prepare_single_hash(features, name):
#         if features.dim() == 3:
#             # Preserve the original per-view normalization before pooling.
#             features = F.normalize(features, p=2, dim=-1)
#             features = features.mean(dim=1)
#         elif features.dim() != 2:
#             raise ValueError(
#                 f"{name} must be [B, D] or [B, K, D], "
#                 f"but received {tuple(features.shape)}"
#             )

#         return F.normalize(features, p=2, dim=-1)

#     @staticmethod
#     def _single_view_similarity(query, candidate):
#         """Return the pairwise cosine-similarity matrix [Bq, Bc]."""
#         return query @ candidate.t()

#     def _relation_term(
#         self,
#         query,
#         candidate,
#         labels,
#         exclude_self,
#     ):
#         similarity = self._single_view_similarity(query, candidate)

#         positive_mask = (labels.float() @ labels.float().t()) > 0
#         negative_mask = ~positive_mask

#         if exclude_self:
#             positive_mask = positive_mask.clone()
#             positive_mask.fill_diagonal_(False)

#         # [B, positive candidate, negative candidate]
#         ranking_gap = (
#             self.margin
#             - similarity.unsqueeze(2)
#             + similarity.unsqueeze(1)
#         )

#         valid_triplets = (
#             positive_mask.unsqueeze(2)
#             & negative_mask.unsqueeze(1)
#         )
#         active_triplets = valid_triplets & (ranking_gap > 0)

#         if not active_triplets.any():
#             # Keep the zero connected to the computation graph.
#             return similarity.sum() * 0.0

#         return ranking_gap[active_triplets].mean()

#     def forward(self, image_hash, text_hash, labels):
#         image_single = self._prepare_single_hash(
#             image_hash,
#             "image_hash",
#         )
#         text_single = self._prepare_single_hash(
#             text_hash,
#             "text_hash",
#         )

#         if image_single.size(0) != text_single.size(0):
#             raise ValueError("image and text batch sizes must be equal")
#         if image_single.size(-1) != text_single.size(-1):
#             raise ValueError("image and text hash dimensions must be equal")
#         if labels.dim() != 2:
#             raise ValueError("labels must have shape [B, C]")
#         if labels.size(0) != image_single.size(0):
#             raise ValueError("label batch size must match hash batch size")

#         relation_inputs = (
#             (image_single, image_single, True),   # I-to-I
#             (text_single, text_single, True),     # T-to-T
#             (image_single, text_single, False),   # I-to-T
#             (text_single, image_single, False),   # T-to-I
#         )

#         relation_terms = torch.stack([
#             self._relation_term(
#                 query,
#                 candidate,
#                 labels,
#                 exclude_self,
#             )
#             for query, candidate, exclude_self in relation_inputs
#         ])

#         weights = relation_terms.new_tensor(self.relation_weights)
#         unified_ranking = (
#             relation_terms * weights
#         ).sum() / weights.sum()

#         # Keep the original MSRL magnitude for a controlled ablation.
#         return self.scale * 3.0 * unified_ranking


#MSRL
class MultiViewSemanticRankingLoss(nn.Module):
    """
    Setwise Hash Ranking Objective (SHRO).

    Inputs:
        image_hash: [B, K, D] or [B, D]
        text_hash:  [B, K, D] or [B, D]
        labels:     [B, C]

    Each sample is treated as a set of K hash views. Similarity between
    two samples is obtained by smoothly aggregating all K-by-K view pairs.
    """

    def __init__(
        self,
        margin=0.25,
        temperature=0.07,
        scale=100.0,
        w_i2i=0.5,
        w_t2t=0.5,
        w_i2t=1.0,
        w_t2i=1.0,
    ):
        super().__init__()

        if margin < 0:
            raise ValueError("margin must be non-negative")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if scale <= 0:
            raise ValueError("scale must be positive")

        weights = (w_i2i, w_t2t, w_i2t, w_t2i)
        if any(weight < 0 for weight in weights):
            raise ValueError("relation weights must be non-negative")
        if sum(weights) == 0:
            raise ValueError("at least one relation weight must be positive")

        self.margin = margin
        self.temperature = temperature
        self.scale = scale
        self.relation_weights = weights

    @staticmethod
    def _prepare_hash_set(features, name):
        if features.dim() == 2:
            features = features[:, None, :]

        if features.dim() != 3:
            raise ValueError(
                f"{name} must be [B, D] or [B, K, D], "
                f"but received {tuple(features.shape)}"
            )

        return F.normalize(features, p=2, dim=-1)

    def _setwise_similarity(self, query_set, candidate_set):
        """
        query_set:     [Bq, Kq, D]
        candidate_set: [Bc, Kc, D]
        returns:       [Bq, Bc]
        """

        view_scores = torch.einsum(
            "qkd,rld->qrkl",
            query_set,
            candidate_set,
        )

        number_of_pairs = (
            view_scores.size(-2) * view_scores.size(-1)
        )

        return self.temperature * torch.logsumexp(
            view_scores / self.temperature,
            dim=(-1, -2),
        ) - self.temperature * math.log(number_of_pairs)

    def _relation_term(
        self,
        query_set,
        candidate_set,
        labels,
        exclude_self,
    ):
        similarity = self._setwise_similarity(
            query_set,
            candidate_set,
        )

        positive_mask = (
            labels.float() @ labels.float().t()
        ) > 0

        # This must be computed before removing self-positive entries.
        negative_mask = ~positive_mask

        if exclude_self:
            positive_mask = positive_mask.clone()
            positive_mask.fill_diagonal_(False)

        # [B, positive candidate, negative candidate]
        ranking_gap = (
            self.margin
            - similarity.unsqueeze(2)
            + similarity.unsqueeze(1)
        )

        valid_triplets = (
            positive_mask.unsqueeze(2)
            & negative_mask.unsqueeze(1)
        )

        active_triplets = valid_triplets & (ranking_gap > 0)

        if not active_triplets.any():
            # Preserve a differentiable zero.
            return similarity.sum() * 0.0

        return ranking_gap[active_triplets].mean()

    def forward(self, image_hash, text_hash, labels):
        image_set = self._prepare_hash_set(
            image_hash,
            "image_hash",
        )
        text_set = self._prepare_hash_set(
            text_hash,
            "text_hash",
        )

        if image_set.size(0) != text_set.size(0):
            raise ValueError(
                "image and text batch sizes must be equal"
            )

        if image_set.size(-1) != text_set.size(-1):
            raise ValueError(
                "image and text hash dimensions must be equal"
            )

        if labels.dim() != 2:
            raise ValueError("labels must have shape [B, C]")

        if labels.size(0) != image_set.size(0):
            raise ValueError(
                "label batch size must match hash batch size"
            )

        relation_inputs = (
            (image_set, image_set, True),   # I-to-I
            (text_set, text_set, True),     # T-to-T
            (image_set, text_set, False),   # I-to-T
            (text_set, image_set, False),   # T-to-I
        )

        relation_terms = torch.stack([
            self._relation_term(
                query_set,
                candidate_set,
                labels,
                exclude_self,
            )
            for query_set, candidate_set, exclude_self
            in relation_inputs
        ])

        weights = relation_terms.new_tensor(
            self.relation_weights
        )

        unified_ranking = (
            relation_terms * weights
        ).sum() / weights.sum()

        return self.scale * 3.0 * unified_ranking


def compute_metrics(x):
    sx = np.sort(-x, axis=1)
    d = np.diag(-x)
    d = d[:, np.newaxis]
    ind = sx - d
    ind = np.where(ind == 0)
    ind = ind[1]
    metrics = {}
    metrics['R1'] = float(np.sum(ind == 0)) * 100 / len(ind)
    metrics['R5'] = float(np.sum(ind < 5)) * 100 / len(ind)
    metrics['R10'] = float(np.sum(ind < 10)) * 100 / len(ind)
    metrics['MR'] = np.median(ind) + 1
    metrics["MedianR"] = metrics['MR']
    metrics["MeanR"] = np.mean(ind) + 1
    metrics["cols"] = [int(i) for i in list(ind)]
    return metrics


def calc_neighbor(a: torch.Tensor, b: torch.Tensor):
    return (a.matmul(b.transpose(0, 1)) > 0).float()


def euclidean_similarity(a: Union[torch.Tensor, np.ndarray], b: Union[torch.Tensor, np.ndarray]):
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        similarity = torch.cdist(a, b, p=2.0)
    elif isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        similarity = euclidean_distances(a, b)
    else:
        raise ValueError("input value must in [torch.Tensor, numpy.ndarray], but it is %s, %s"%(type(a), type(b)))
    return similarity


def euclidean_dist_matrix(tensor1: torch.Tensor, tensor2: torch.Tensor):
    dim1 = tensor1.shape[0]
    dim2 = tensor2.shape[0]
    multi = torch.matmul(tensor1, tensor2.t())
    a2 = torch.sum(torch.pow(tensor1, 2), dim=1, keepdim=True).expand(dim1, dim2)
    b2 = torch.sum(torch.pow(tensor2, 2), dim=1, keepdim=True).t().expand(dim1, dim2)
    dist = torch.sqrt(a2 + b2 - 2 * multi)
    return dist


def cosine_similarity(a: Union[torch.Tensor, np.ndarray], b: Union[torch.Tensor, np.ndarray]):
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        a = a / a.norm(dim=-1, keepdim=True) if len(torch.where(a != 0)[0]) > 0 else a
        b = b / b.norm(dim=-1, keepdim=True) if len(torch.where(b != 0)[0]) > 0 else b
        return torch.matmul(a, b.t())
    elif isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        a = a / np.linalg.norm(a, axis=-1, keepdims=True) if len(np.where(a != 0)[0]) > 0 else a
        b = b / np.linalg.norm(b, axis=-1, keepdims=True) if len(np.where(b != 0)[0]) > 0 else b
        return np.matmul(a, b.T)
    else:
        raise ValueError("input value must in [torch.Tensor, numpy.ndarray], but it is %s, %s"%(type(a), type(b)))


def calc_map_k(qB, rB, query_L, retrieval_L, k=None, rank=7):
    num_query = query_L.shape[0]
    qB = torch.sign(qB)
    rB = torch.sign(rB)
    map = 0
    if k is None:
        k = retrieval_L.shape[0]
    for iter in range(num_query):
        q_L = query_L[iter]
        if len(q_L.shape) < 2:
            q_L = q_L.unsqueeze(0)
        gnd = (q_L.mm(retrieval_L.transpose(0, 1)) > 0).squeeze().type(torch.float32)
        tsum = torch.sum(gnd)
        if tsum == 0:
            continue
        hamm = calcHammingDist(qB[iter, :], rB)
        _, ind = torch.sort(hamm)
        ind.squeeze_()
        gnd = gnd[ind]
        total = min(k, int(tsum))
        count = torch.arange(1, total + 1).type(torch.float32)
        tindex = torch.nonzero(gnd)[:total].squeeze().type(torch.float32) + 1.0
        if tindex.is_cuda:
            count = count.to(rank)
        map = map + torch.mean(count / tindex)
    map = map / num_query
    return map


def calcHammingDist(B1, B2):
    if len(B1.shape) < 2:
        B1.view(1, -1)
    if len(B2.shape) < 2:
        B2.view(1, -1)
    q = B2.shape[1]
    if isinstance(B1, torch.Tensor):
        distH = 0.5 * (q - torch.matmul(B1, B2.t()))
    elif isinstance(B1, np.ndarray):
        distH = 0.5 * (q - np.matmul(B1, B2.transpose()))
    else:
        raise ValueError("B1, B2 must in [torch.Tensor, np.ndarray]")
    return distH
