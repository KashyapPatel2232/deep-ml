import numpy as np

def pack_pair(a_ids, b_ids, cls_id, sep_id):
    if len(b_ids) == 0:
        ids = [cls_id] + list(a_ids) + [sep_id]
        segment_ids =  [0]*len(ids)
    else:
        ids = [cls_id] + list(a_ids) + [sep_id] + list(b_ids) + [sep_id]
        segment_ids = [0]*len([cls_id] + list(a_ids) + [sep_id]) + [1]*len(list(b_ids) + [sep_id])
    positions = list(range(len(ids)))
    return ids, segment_ids, positions
    


def bert_embed(ids, segment_ids, positions, E_tok, E_seg, E_pos):
    return E_tok[ids] + E_seg[segment_ids] + E_pos[positions]

def mlm_loss(H, E_tok, targets, mask):
    # return (loss, accuracy)
    if not np.any(mask):
        return (0.0, 0.0)
    H_m = H[mask]
    t_m = np.asarray(targets)[mask]
    logits = H_m @ E_tok.T
    shifted_logits = logits - np.max(logits, axis = -1, keepdims = True)
    log_probs = shifted_logits - np.log(np.sum(np.exp(shifted_logits), axis=1, keepdims=True))
    nll = -log_probs[np.arange(len(t_m)), t_m]
    loss = float(np.mean(nll))
    preds = np.argmax(logits, axis =1)
    accuracy = float(np.mean(preds == t_m))
    return loss, accuracy
