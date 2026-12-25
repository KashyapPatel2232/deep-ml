def bert_params(L, H, A, vocab=30000, max_positions=512, segments=2):
    """Return the parameter breakdown of a BERT encoder with L layers, hidden size H and A heads."""
    
    if A <= 0 or H % A != 0:
        raise ValueError()
    
    head_dim = H // A

    ffn_dim = 4 * H

    emb = (vocab + max_positions + segments) * H

    attn = 4 * (H * H + H)

    ffn = 2 * (H * ffn_dim) + ffn_dim + H

    ln = 2 * (H + H)

    per_layer = attn + ffn + ln

    encoder = per_layer * L

    total = emb + encoder
    
    return {'head_dim': head_dim, 'ffn_dim': ffn_dim, 'embeddings': emb, 'attention': attn, 'ffn': ffn, 'layer_norm': ln, 'per_layer': per_layer, 'encoder': encoder, 'total': total}
