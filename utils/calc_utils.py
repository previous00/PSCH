import torch


def calc_hammingDist(B1, B2):
    q = B2.shape[1]
    if len(B1.shape) < 2:
        B1 = B1.unsqueeze(0)
    distH = 0.5 * (q - B1.mm(B2.transpose(0, 1)))
    return distH

@torch.no_grad()
def mean_average_precision(
        qB, rB, qL, rL, topk=None, rank=None, query_chunk=64):
    """Compute multi-view mAP on GPU in query chunks."""
    if query_chunk <= 0:
        raise ValueError("query_chunk must be a positive integer")

    if qB.dim() == 2:
        qB = qB.unsqueeze(1)
    if rB.dim() == 2:
        rB = rB.unsqueeze(1)
    if qB.dim() != 3 or rB.dim() != 3:
        raise ValueError("qB and rB must have shape [N, D] or [N, K, D]")
    if qB.size(2) != rB.size(2):
        raise ValueError("query and retrieval hash dimensions must match")

    if qB.is_cuda:
        device = qB.device
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("GPU mAP requires CUDA, but CUDA is unavailable")
        device = torch.device(f"cuda:{0 if rank is None else rank}")

    qB = qB.to(device=device, dtype=torch.float32, non_blocking=True)
    rB = rB.to(device=device, dtype=torch.float32, non_blocking=True)
    qL = qL.to(device=device, dtype=torch.float32, non_blocking=True)
    rL = rL.to(device=device, dtype=torch.float32, non_blocking=True)

    num_query = qB.size(0)
    num_retrieval = rB.size(0)
    topk = num_retrieval if topk is None else min(int(topk), num_retrieval)
    if topk <= 0:
        raise ValueError("topk must be positive")

    retrieval_views = rB.size(1)
    hash_dim = qB.size(2)
    flat_retrieval = rB.reshape(-1, hash_dim)
    retrieval_labels_t = rL.transpose(0, 1).contiguous()
    rank_positions = torch.arange(
        1, topk + 1, device=device, dtype=torch.float32
    ).unsqueeze(0)
    total_ap = torch.zeros((), device=device, dtype=torch.float64)

    for start in range(0, num_query, query_chunk):
        stop = min(start + query_chunk, num_query)
        query_codes = qB[start:stop]
        chunk_size, query_views, _ = query_codes.shape

        all_view_sim = query_codes.reshape(-1, hash_dim) @ flat_retrieval.T
        similarity = all_view_sim.view(
            chunk_size, query_views, num_retrieval, retrieval_views
        ).amax(dim=(1, 3))
        del all_view_sim

        relevant = (qL[start:stop] @ retrieval_labels_t) > 0
        order = torch.argsort(
            similarity, dim=1, descending=True, stable=True
        )[:, :topk]
        ranked_relevant = relevant.gather(1, order)
        ranked_float = ranked_relevant.to(torch.float32)

        relevant_count = ranked_float.sum(dim=1)
        precision = ranked_float.cumsum(dim=1) / rank_positions
        ap = (precision * ranked_float).sum(dim=1) / relevant_count.clamp_min(1)
        ap = torch.where(relevant_count > 0, ap, torch.zeros_like(ap))
        total_ap += ap.to(torch.float64).sum()

    return (total_ap / max(1, num_query)).item()

def calc_map_k_matrix(qB, rB, query_L, retrieval_L, k=None, rank=7):
    
    num_query = query_L.shape[0]
    if qB.is_cuda:
        qB = qB.cpu()
        rB = rB.cpu()
    map = 0
    if k is None:
        k = retrieval_L.shape[0]
    for iter in range(num_query):
        gnd = (query_L[iter].unsqueeze(0).mm(retrieval_L.t()) > 0).type(torch.float).squeeze()
        tsum = torch.sum(gnd)
        if tsum == 0:
            continue
        hamm = calc_hammingDist(qB[iter, :], rB)
        _, ind = torch.sort(hamm)
        ind.squeeze_()
        gnd = gnd[ind]
        total = min(k, int(tsum))
        count = torch.arange(1, total + 1).type(torch.float).to(gnd.device)
        tindex = torch.nonzero(gnd)[:total].squeeze().type(torch.float) + 1.0
        map += torch.mean(count / tindex)
    map = map / num_query
    return map


def calc_neighbor(label1, label2):
    # calculate the similar matrix
    Sim = label1.matmul(label2.transpose(0, 1)) > 0
    return Sim.float()


def norm_max_min(x: torch.Tensor, dim=None):
    if dim is None:
        max = torch.max(x)
        min = torch.min(x)
    if dim is not None:
        max = torch.max(x, dim=dim)[0]
        min = torch.min(x, dim=dim)[0]
        if dim > 0:
            max = max.unsqueeze(len(x.shape) - 1)
            min = min.unsqueeze(len(x.shape) - 1)
    norm = (x - min) / (max - min)
    return norm


def norm_mean(x: torch.Tensor, dim=None):
    if dim is None:
        mean = torch.mean(x)
        std = torch.std(x)
    if dim is not None:
        mean = torch.mean(x, dim=dim)
        std = torch.std(x, dim=dim)
        if dim > 0:
            mean = mean.unsqueeze(len(x.shape) - 1)
            std = std.unsqueeze(len(x.shape) - 1)
    norm = (x - mean) / std
    return norm


def norm_abs_mean(x: torch.Tensor, dim=None):
    if dim is None:
        mean = torch.mean(x)
        std = torch.std(x)
    if dim is not None:
        mean = torch.mean(x, dim=dim)
        std = torch.std(x, dim=dim)
        if dim > 0:
            mean = mean.unsqueeze(len(x.shape) - 1)
            std = std.unsqueeze(len(x.shape) - 1)
    norm = torch.abs(x - mean) / std
    return norm


def factorial(n):
    if n == 0:
        return 1
    else:
        return n * factorial(n - 1)


def calc_IF(all_bow):
    word_num = torch.sum(all_bow, dim=0)
    total_num = torch.sum(word_num)
    IF = word_num / total_num
    return IF
