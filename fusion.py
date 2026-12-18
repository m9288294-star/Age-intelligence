import numpy as np


def distribution(candidate, face):
    network = candidate._engine.age
    chips = candidate._ensure_frontend().crop_chips(np.ascontiguousarray(face), (64,))
    return network.probabilities(chips)[0].astype(float)


def features(cnn, other, probabilities):
    center = .6 * cnn + .4 * other
    spread = np.sqrt(probabilities @ (np.arange(81) - other)**2)
    return np.r_[1, center/40, (cnn-other)/10, spread/10,
                 probabilities.cumsum()[4::5], probabilities]


def fit(inputs, residual, penalty):
    weights = np.ones(len(inputs))
    for iteration in range(15):
        weighted = inputs.T * weights
        coefficients = np.linalg.solve(weighted @ inputs + penalty*np.eye(inputs.shape[1]),
                                       weighted @ residual)
        weights = 1 / np.sqrt(1 + ((inputs @ coefficients - residual)/3)**2)
    return coefficients


if __name__ == "__main__":
    with np.load("features81.npz") as archive:
        for index in range(2):
            ages, cnn, other, *probs = archive[f"arr_{index}"]
            inputs = np.array([features(*row) for row in zip(cnn, other, np.array(probs).T)])
            residual = ages - .6*cnn - .4*other
            if index == 0:
                folds = np.random.default_rng(35).permutation(len(ages)) % 5
                def score(penalty):
                    predictions = np.zeros_like(residual)
                    for fold in range(5):
                        train = folds != fold
                        predictions[~train] = inputs[~train] @ fit(inputs[train], residual[train], penalty)
                    return abs(residual-predictions).mean()
                best = min([.1, 1, 5, 20, 100], key=score)
                print(best, score(best), abs(residual).mean())
                coefficients = fit(inputs, residual, best)
                np.save("models/fusion.npy", coefficients)
            else:
                for errors in (abs(residual), abs(residual-inputs @ coefficients)):
                    print(errors.mean(), sum(errors<=5), sum(errors<=10))
