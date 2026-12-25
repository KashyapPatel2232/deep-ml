def wordpiece_tokenize(words, vocab, unk_token="[UNK]", max_chars=100):
    """Return the flat list of WordPiece tokens for the given words."""
    out = []
    for word in words:
        max_len = len(word)
        start = 0
        initials = "##"
        if len(word) > max_chars:
            out.append(unk_token)
            continue

        pieces = []
        failed = False
        while start < max_len:
            found = False
            for end in range(max_len, start, -1):
                sub = word[start: end] if start == 0 else initials + word[start:end]
                if sub in vocab:
                    pieces.append(sub)
                    start = end
                    found = True
                    break
            if not found:
                failed = True
                break
        if failed:
            out.append(unk_token)
        else:
            out.extend(pieces)
            
    return out

