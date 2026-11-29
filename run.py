"""Prepare the training, validation and test subsets for the experiments."""

from data import load, stratified_indices


def tensors(dataset, n_train, n_val, n_test):
    """Split a jointly balanced training pool and select a separate test set."""
    if n_train < 0 or n_val < 0:
        raise ValueError("Training and validation sizes must be nonnegative.")
    images, labels = load(dataset, train=True)
    rows = stratified_indices(labels, n_train + n_val, 2208)
    fit, val = rows[:n_train], rows[n_train:]

    test_images, test_labels = load(dataset, train=False)
    test = stratified_indices(test_labels, n_test, 2026)
    return (
        (images[fit], labels[fit]),
        (images[val], labels[val]),
        (test_images[test].float() / 255, test_labels[test]),
        test,
    )
