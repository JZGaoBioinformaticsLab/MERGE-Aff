def make_batch_indices(indices, batch_size, training=False):
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    indices = list(indices)
    if training and (batch_size < 2 or len(indices) < 2):
        raise ValueError('Training requires batch_size >= 2 and at least two samples')
    batches = [indices[i:i+batch_size] for i in range(0, len(indices), batch_size)]
    if training and len(batches[-1]) == 1:
        # BatchNorm requires at least two samples per training batch.
        tail = batches.pop()
        batches[-1].extend(tail)
    return batches
