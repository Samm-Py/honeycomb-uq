"""Tutorial 3: supply normalized jets and control prediction buffers."""
import numpy as np
import sparrow_srom as ss


def main():
    # [coefficients]
    # f(x0, x1) = 1 + x0 + 2*x1 + x0^2 + x0*x1 + 2*x1^2
    support = ss.InputSROM([[0.0, 0.0]], [1.0])
    layout = ss.multi_indices(2, 2)
    coefficients = [[1.0, 1.0, 2.0, 1.0, 1.0, 2.0]]
    surrogate = ss.SROM.from_jets(support, coefficients, order=2)
    # [/coefficients]

    # [buffers]
    queries = np.array([[0.0, 0.0], [1.0, 1.0], [-1.0, 2.0]], dtype=np.float64)
    output = np.empty(len(queries), dtype=np.float64)
    cell_ids = np.empty(len(queries), dtype=np.uintp)
    distances = np.empty(len(queries), dtype=np.float64)
    scratch = surrogate.make_scratch()
    surrogate.predict_into(
        queries, output, scratch=scratch,
        cell_ids=cell_ids, squared_distances=distances,
    )
    np.testing.assert_allclose(output, [1.0, 8.0, 11.0])
    np.testing.assert_array_equal(cell_ids, [0, 0, 0])
    # [/buffers]

    print("Multi-indices:", layout.tolist())
    print("Predictions:", output.tolist())
    print("Cell IDs:", cell_ids.tolist())
    print("Squared distances:", distances.tolist())


if __name__ == "__main__":
    main()
