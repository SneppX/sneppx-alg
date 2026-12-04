"""Comprehensive tests for Tensor operations (pure NumPy or C backend)."""

import numpy as np
import pytest
from SneppX_ALG.interface_bindings import Tensor, Dtype, Device, Layout, _HAS_C_BACKEND
from SneppX_ALG.interface_bindings.tensor import DTYPE_MAP


def test_dtype_and_device_enum_contract():
    expected_dtype_names = (
        "FLOAT32",
        "FLOAT64",
        "FLOAT16",
        "BFLOAT16",
        "FLOAT8",
        "INT32",
        "INT64",
        "INT16",
        "INT8",
        "UINT8",
        "BOOL",
        "COMPLEX64",
        "COMPLEX128",
    )
    assert all(hasattr(Dtype, name) for name in expected_dtype_names)
    assert all(
        hasattr(Device, name)
        for name in ("CPU", "CUDA", "METAL", "VULKAN", "TPU", "NPU")
    )
    assert all(
        hasattr(Layout, name)
        for name in ("ROW_MAJOR", "COL_MAJOR", "CHANNELS_LAST", "TILED")
    )
    if not _HAS_C_BACKEND:
        assert Layout.DENSE == Layout.ROW_MAJOR
        assert [getattr(Dtype, name) for name in expected_dtype_names] == list(
            range(13)
        )
        assert [
            getattr(Device, name)
            for name in ("CPU", "CUDA", "METAL", "VULKAN", "TPU", "NPU")
        ] == list(range(6))
        assert [
            getattr(Layout, name)
            for name in ("ROW_MAJOR", "COL_MAJOR", "CHANNELS_LAST", "TILED")
        ] == list(range(4))


def test_item_requires_exactly_one_element():
    scalar = Tensor([4.5])
    assert scalar.item() == 4.5

    multi = Tensor([1.0, 2.0])
    try:
        multi.item()
    except ValueError:
        pass
    else:
        raise AssertionError("Tensor.item() must reject multi-element tensors")

    try:
        float(multi.data)
    except TypeError:
        pass
    else:
        raise AssertionError("float() must reject multi-element tensor data")


def test_complex_scalar_construction():
    value = 2.5 - 3.0j
    tensor = Tensor(value, dtype="complex64")
    assert tensor.shape == (1,)
    assert tensor.data.dtype == np.complex64
    assert np.allclose(tensor.data, np.array([value], dtype=np.complex64))
    assert tensor.item() == np.complex64(value)


def test_float8_storage_roundtrip():
    assert DTYPE_MAP["float8"][1] == 1
    values = np.array([0, 1, 127, 255], dtype=np.uint8)
    tensor = Tensor(values, dtype="float8")
    assert tensor.dtype_name == "float8"
    assert tensor.data.dtype == np.uint8
    assert np.array_equal(tensor.data, values)


def test_numpy_construction_infers_dtype_when_unspecified():
    cases = (
        (np.array([1.25, 2.5], dtype=np.float64), "float64"),
        (np.array([1, 2], dtype=np.int64), "int64"),
        (np.array([1.25 + 2j, 3.5 - 4j], dtype=np.complex128), "complex128"),
    )
    for values, expected_dtype in cases:
        tensor = Tensor(values)
        assert tensor.dtype_name == expected_dtype
        assert tensor.data.dtype == values.dtype
        np.testing.assert_array_equal(tensor.data, values)

        from_numpy = Tensor.from_numpy(values)
        assert from_numpy.dtype_name == expected_dtype
        np.testing.assert_array_equal(from_numpy.data, values)


def test_tensor_constructor_preserves_dtype_and_alias_contract():
    source = Tensor(np.array([1.5, 2.5], dtype=np.float64))
    alias = Tensor(source)

    assert alias.dtype_name == "float64"
    assert alias.data.dtype == np.float64
    source.fill_(7.0)
    np.testing.assert_array_equal(alias.data, [7.0, 7.0])

    converted = Tensor(source, dtype="float32")
    assert converted.dtype_name == "float32"
    assert converted.data.dtype == np.float32
    source.fill_(9.0)
    np.testing.assert_array_equal(converted.data, [7.0, 7.0])


def test_copy_casts_to_destination_dtype_and_preserves_storage_size():
    destination = Tensor(np.zeros(2, dtype=np.float32))
    source = Tensor(np.array([1.25, 2.5], dtype=np.float64))

    returned = destination.copy_(source)

    assert returned is destination
    assert destination.dtype_name == "float32"
    assert destination.data.dtype == np.float32
    np.testing.assert_allclose(destination.data, [1.25, 2.5])
    assert len(destination._data._data) == destination._data.nbytes == 8


def test_copy_rejects_shape_mismatch_without_mutating_destination():
    destination = Tensor(np.array([1.0, 2.0], dtype=np.float32))
    before = destination.data.copy()

    with pytest.raises(ValueError, match="matching shapes"):
        destination.copy_(Tensor([3.0, 4.0, 5.0]))

    np.testing.assert_array_equal(destination.data, before)


def test_data_setter_preserves_tensor_dtype_invariant():
    tensor = Tensor.zeros((2,), dtype="float32")
    tensor.data = np.array([1.25, 2.5], dtype=np.float64)

    assert tensor.dtype_name == "float32"
    assert tensor.data.dtype == np.float32
    np.testing.assert_allclose(tensor.data, [1.25, 2.5])
    assert len(tensor._data._data) == tensor._data.nbytes


def test_create():
    t = Tensor([2, 3])
    assert t.shape == (2,), f"Expected (2,), got {t.shape}"
    print("  test_create PASS")


def test_scatter_add_forward_and_gradients():
    base_values = np.ones((2, 3), dtype=np.float32)
    source_values = np.array([[2, 3], [4, 5]], dtype=np.float32)
    indices = np.array([[2, 0], [1, 1]], dtype=np.int64)

    base = Tensor(base_values)
    source = Tensor(source_values)
    result = base.scatter_add(1, indices, source)
    expected = np.array([[4, 1, 3], [1, 10, 1]], dtype=np.float32)
    assert np.array_equal(result.data, expected)

    tracked_base = Tensor(base_values, requires_grad=True)
    tracked_source = Tensor(source_values, requires_grad=True)
    tracked_base.scatter_add(1, indices, tracked_source).sum().backward()
    assert np.array_equal(tracked_base.grad.data, np.ones_like(base_values))
    assert np.array_equal(tracked_source.grad.data, np.ones_like(source_values))


def test_scatter_add_rejects_invalid_inputs():
    base = Tensor(np.zeros((2, 3), dtype=np.float32))
    source = Tensor(np.ones((2, 2), dtype=np.float32))
    invalid = (
        (2, np.zeros((2, 2), dtype=np.int64), source),
        (1, np.zeros((2, 2), dtype=np.float32), source),
        (1, np.full((2, 2), 3, dtype=np.int64), source),
        (
            1,
            np.zeros((2, 2), dtype=np.int64),
            Tensor(np.ones((2, 2), dtype=np.float64), dtype="float64"),
        ),
    )
    for dim, index, values in invalid:
        try:
            base.scatter_add(dim, index, values)
        except (IndexError, ValueError, TypeError):
            pass
        else:
            raise AssertionError("invalid scatter_add input accepted")


def test_gather_forward_and_duplicate_index_gradients():
    values = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
    indices = np.array([[2, 0], [1, 1]], dtype=np.int64)
    tensor = Tensor(values)
    gathered = tensor.gather(1, indices)
    assert np.array_equal(gathered.data, np.array([[3, 1], [5, 5]], dtype=np.float32))

    tracked = Tensor(values, requires_grad=True)
    tracked.gather(1, indices).sum().backward()
    expected_grad = np.array([[1, 0, 1], [0, 2, 0]], dtype=np.float32)
    assert np.array_equal(tracked.grad.data, expected_grad)


def test_gather_rejects_invalid_indices():
    tensor = Tensor(np.arange(6, dtype=np.float32).reshape(2, 3))
    invalid_inputs = (
        (2, np.array([[0], [0]])),
        (1, np.array([[0.5], [1.0]])),
        (1, np.array([[3], [0]], dtype=np.int64)),
        (1, np.array([[0], [0], [0]], dtype=np.int64)),
    )
    for dim, index in invalid_inputs:
        try:
            tensor.gather(dim, index)
        except (IndexError, ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"invalid gather input accepted: {(dim, index)!r}")


def test_index_select_forward_and_duplicate_index_gradients():
    values = np.arange(6, dtype=np.float32).reshape(2, 3)
    tensor = Tensor(values)
    selected = tensor.index_select(1, [2, 0, 2])
    assert np.array_equal(selected.data, values[:, [2, 0, 2]])

    tracked = Tensor(values, requires_grad=True)
    tracked.index_select(1, [2, 0, 2]).sum().backward()
    expected_grad = np.array([[1, 0, 2], [1, 0, 2]], dtype=np.float32)
    assert np.array_equal(tracked.grad.data, expected_grad)


def test_index_select_rejects_invalid_indices():
    tensor = Tensor(np.arange(6, dtype=np.float32).reshape(2, 3))
    for dim, index in ((2, [0]), (1, [[0, 1]]), (1, [3]), (1, [-1]), (1, [1.5])):
        try:
            tensor.index_select(dim, index)
        except (IndexError, ValueError, TypeError):
            pass
        else:
            raise AssertionError(
                f"invalid index_select input accepted: {(dim, index)!r}"
            )


def test_flip_roll_and_triangular_tensor_ops():
    values = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
    tensor = Tensor(values)

    assert np.array_equal(tensor.flip((1,)).data, np.flip(values, axis=1))
    assert np.array_equal(tensor.roll(1, dims=1).data, np.roll(values, 1, axis=1))
    assert np.array_equal(tensor.roll(2).data, np.roll(values, 2))
    assert np.array_equal(tensor.tril().data, np.tril(values))
    assert np.array_equal(tensor.triu().data, np.triu(values))
    assert np.array_equal(tensor.tril(diagonal=-1).data, np.tril(values, k=-1))
    assert np.array_equal(tensor.triu(diagonal=1).data, np.triu(values, k=1))


def test_flip_roll_and_triangular_ops_autograd():
    values = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
    weights = Tensor(np.arange(1, 7, dtype=np.float32).reshape(2, 3))

    x = Tensor(values, requires_grad=True)
    (x.flip((1,)) * weights).sum().backward()
    assert np.array_equal(x.grad.data, np.flip(weights.data, axis=1))

    x = Tensor(values, requires_grad=True)
    (x.roll(1, dims=1) * weights).sum().backward()
    assert np.array_equal(x.grad.data, np.roll(weights.data, -1, axis=1))

    x = Tensor(values, requires_grad=True)
    (x.tril() * weights).sum().backward()
    assert np.array_equal(x.grad.data, weights.data * np.tril(np.ones_like(values)))


def test_numpy_array_protocol_shares_storage_and_converts_dtype():
    tensor = Tensor([1.0, 2.0, 3.0])
    view = np.asarray(tensor)
    view[0] = 9.0
    assert tensor.data[0] == 9.0

    converted = np.asarray(tensor, dtype=np.float64)
    assert converted.dtype == np.float64
    assert np.allclose(converted, [9.0, 2.0, 3.0])

    independent = np.array(tensor, copy=True)
    independent[1] = 77.0
    assert tensor.data[1] == 2.0


def test_numpy_roundtrip():
    arr = np.random.randn(3, 4).astype(np.float32)
    t = Tensor.from_numpy(arr)
    out = t.data
    assert np.allclose(arr, out), "Roundtrip mismatch"
    print("  test_numpy_roundtrip PASS")


def test_factory_zeros():
    t = Tensor.zeros((2, 3))
    assert t.shape == (2, 3)
    assert np.all(t.data == 0)
    print("  test_factory_zeros PASS")


def test_factory_ones():
    t = Tensor.ones((2, 3))
    assert t.shape == (2, 3)
    assert np.all(t.data == 1)
    print("  test_factory_ones PASS")


def test_factory_eye():
    t = Tensor.eye(3)
    assert t.shape == (3, 3)
    assert np.allclose(t.data, np.eye(3))
    print("  test_factory_eye PASS")


def test_factory_arange():
    t = Tensor.arange(0, 5, 1)
    assert t.shape == (5,)
    assert np.allclose(t.data, [0, 1, 2, 3, 4])
    print("  test_factory_arange PASS")


def test_factory_full():
    t = Tensor.full((2, 3), 3.14)
    assert np.allclose(t.data, 3.14)
    print("  test_factory_full PASS")


def test_factory_randn():
    t = Tensor.randn((1000,))
    assert t.shape == (1000,)
    assert abs(t.data.mean()) < 0.1
    assert abs(t.data.std() - 1.0) < 0.1
    print("  test_factory_randn PASS")


def test_list_construction():
    t = Tensor([[1, 2, 3], [4, 5, 6]])
    assert t.shape == (2, 3)
    print("  test_list_construction PASS")


def test_scalar_construction():
    t = Tensor(42.0)
    assert t.shape == (1,)
    assert abs(t.data[0] - 42.0) < 1e-5
    print("  test_scalar_construction PASS")


def test_arithmetic_add():
    a = Tensor.ones((3,))
    b = Tensor.ones((3,))
    c = a + b
    assert np.allclose(c.data, 2.0)
    print("  test_arithmetic_add PASS")


def test_arithmetic_sub():
    a = Tensor.full((3,), 5.0)
    b = Tensor.full((3,), 3.0)
    c = a - b
    assert np.allclose(c.data, 2.0)
    print("  test_arithmetic_sub PASS")


def test_arithmetic_mul():
    a = Tensor.full((3,), 4.0)
    b = Tensor.full((3,), 2.0)
    c = a * b
    assert np.allclose(c.data, 8.0)
    print("  test_arithmetic_mul PASS")


def test_arithmetic_div():
    a = Tensor.full((3,), 10.0)
    b = Tensor.full((3,), 2.0)
    c = a / b
    assert np.allclose(c.data, 5.0)
    print("  test_arithmetic_div PASS")


def test_arithmetic_neg():
    a = Tensor.full((3,), 5.0)
    c = -a
    assert np.allclose(c.data, -5.0)
    print("  test_arithmetic_neg PASS")


def test_matmul():
    a = Tensor.eye(3)
    b = Tensor.full((3,), 2.0).reshape(3, 1)
    c = a @ b
    assert c.shape == (3, 1)
    assert np.allclose(c.data.flatten(), 2.0)
    print("  test_matmul PASS")


def test_activations():
    x = Tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    assert np.allclose(x.relu().data, [0, 0, 0, 1, 2])
    assert np.allclose(x.sigmoid().data, 1 / (1 + np.exp(-x.data)))
    assert np.allclose(x.tanh_act().data, np.tanh(x.data))
    assert np.allclose(x.exp().data, np.exp(x.data))
    assert np.allclose(x.abs().data, [2, 1, 0, 1, 2])
    print("  test_activations PASS")


def test_softmax():
    x = Tensor([[1.0, 2.0, 3.0]])
    sm = x.softmax(-1)
    assert np.allclose(sm.data.sum(axis=1), [1.0])
    print("  test_softmax PASS")


def test_sum_mean():
    x = Tensor.ones((2, 3))
    assert np.allclose(x.sum(0).data, [2, 2, 2])
    assert np.allclose(x.mean(0).data, [1, 1, 1])
    print("  test_sum_mean PASS")


def test_transpose():
    x = Tensor.ones((2, 3))
    xt = x.transpose(0, 1)
    assert xt.shape == (3, 2)
    print("  test_transpose PASS")


def test_reshape():
    x = Tensor.ones((12,))
    y = x.reshape(3, 4)
    assert y.shape == (3, 4)
    print("  test_reshape PASS")


def test_clone():
    x = Tensor.ones((3,))
    y = x.clone()
    assert np.allclose(y.data, 1.0)
    y.data[0] = 99
    assert x.data[0] == 1.0
    print("  test_clone PASS")


def test_item():
    x = Tensor([3.14])
    assert abs(x.item() - 3.14) < 1e-5
    print("  test_item PASS")


def test_getitem():
    x = Tensor([[1, 2, 3], [4, 5, 6]])
    assert x[0].data[0] == 1
    row = x[0]
    assert row.shape == (3,), f"Expected (3,), got {row.shape}"
    val = x[1, 2]
    assert abs(val.item() - 6) < 1e-5, f"Expected 6, got {val.item()}"
    print("  test_getitem PASS")


def test_fill():
    x = Tensor.zeros((3,))
    x.fill_(5.0)
    assert np.allclose(x.data, 5.0)
    print("  test_fill PASS")


def test_data_setter():
    x = Tensor.zeros((3,))
    x.data = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert np.allclose(x.data, [1.0, 2.0, 3.0])
    print("  test_data_setter PASS")


def test_losses():
    pred = Tensor.ones((3,))
    target = Tensor.zeros((3,))
    mse = pred.mse_loss(target)
    assert mse.item() > 0
    mae = pred.mae_loss(target)
    assert mae.item() > 0
    print("  test_losses PASS")


def test_broadcasting():
    a = Tensor.ones((3, 4))
    b = Tensor.ones((4,))
    c = a + b
    assert c.shape == (3, 4)
    print("  test_broadcasting PASS")


if __name__ == "__main__":
    test_create()
    test_list_construction()
    test_scalar_construction()
    test_numpy_roundtrip()
    test_factory_zeros()
    test_factory_ones()
    test_factory_eye()
    test_factory_arange()
    test_factory_full()
    test_factory_randn()
    test_arithmetic_add()
    test_arithmetic_sub()
    test_arithmetic_mul()
    test_arithmetic_div()
    test_arithmetic_neg()
    test_matmul()
    test_activations()
    test_softmax()
    test_sum_mean()
    test_transpose()
    test_reshape()
    test_clone()
    test_item()
    test_getitem()
    test_fill()
    test_data_setter()
    test_losses()
    test_broadcasting()
    print("\nAll tensor tests passed!")
