use allstats_tensor::{JsonValue, Tensor};
use std::path::PathBuf;

fn assert_close(actual: &Tensor, expected: &Tensor, atol: f32, name: &str) {
    assert_eq!(actual.shape, expected.shape, "shape mismatch on {name}");
    assert_eq!(actual.data.len(), expected.data.len());
    for (idx, (&a, &e)) in actual.data.iter().zip(expected.data.iter()).enumerate() {
        let diff = (a - e).abs();
        assert!(
            diff <= atol,
            "{name} mismatch at idx {idx}: actual={a}, expected={e}, diff={diff} > atol={atol}"
        );
    }
}

fn field_tensor(case: &JsonValue, key: &str) -> Tensor {
    Tensor::from_json(case.get(key).unwrap()).unwrap()
}

#[test]
fn test_numerical_parity_with_pytorch() {
    let fixture_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tensor_parity.json");
    let raw = std::fs::read_to_string(&fixture_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", fixture_path.display()));
    let root = JsonValue::parse(&raw).unwrap();
    let atol = 1e-5_f32;

    let c = root.get("broadcast_add").unwrap();
    assert_close(
        &field_tensor(c, "a").add(&field_tensor(c, "b")).unwrap(),
        &field_tensor(c, "out"),
        atol,
        "broadcast_add",
    );

    let c = root.get("broadcast_sub").unwrap();
    assert_close(
        &field_tensor(c, "a").sub(&field_tensor(c, "b")).unwrap(),
        &field_tensor(c, "out"),
        atol,
        "broadcast_sub",
    );

    let c = root.get("broadcast_mul").unwrap();
    assert_close(
        &field_tensor(c, "a").mul(&field_tensor(c, "b")).unwrap(),
        &field_tensor(c, "out"),
        atol,
        "broadcast_mul",
    );

    let c = root.get("broadcast_div").unwrap();
    assert_close(
        &field_tensor(c, "a").div(&field_tensor(c, "b")).unwrap(),
        &field_tensor(c, "out"),
        atol,
        "broadcast_div",
    );

    let c = root.get("reshape").unwrap();
    let target_shape: Vec<usize> = c
        .get("target_shape")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_usize().unwrap())
        .collect();
    assert_close(
        &field_tensor(c, "x").reshape(target_shape).unwrap(),
        &field_tensor(c, "out"),
        atol,
        "reshape",
    );

    let c = root.get("transpose_2d").unwrap();
    assert_close(
        &field_tensor(c, "x").t().unwrap(),
        &field_tensor(c, "out"),
        atol,
        "transpose_2d",
    );

    let c = root.get("transpose_3d").unwrap();
    let d0 = c.get("dim0").unwrap().as_usize().unwrap();
    let d1 = c.get("dim1").unwrap().as_usize().unwrap();
    assert_close(
        &field_tensor(c, "x").transpose(d0, d1).unwrap(),
        &field_tensor(c, "out"),
        atol,
        "transpose_3d",
    );

    let c = root.get("matmul_2d").unwrap();
    assert_close(
        &field_tensor(c, "a").matmul(&field_tensor(c, "b")).unwrap(),
        &field_tensor(c, "out"),
        atol,
        "matmul_2d",
    );

    let c = root.get("matmul_batched_broadcast").unwrap();
    assert_close(
        &field_tensor(c, "a").matmul(&field_tensor(c, "b")).unwrap(),
        &field_tensor(c, "out"),
        atol,
        "matmul_batched_broadcast",
    );

    let c = root.get("sum_axis1_keepdim").unwrap();
    assert_close(
        &field_tensor(c, "x").sum_axis(1, true).unwrap(),
        &field_tensor(c, "out"),
        atol,
        "sum_axis1_keepdim",
    );

    let c = root.get("mean_axis2_drop").unwrap();
    assert_close(
        &field_tensor(c, "x").mean_axis(2, false).unwrap(),
        &field_tensor(c, "out"),
        atol,
        "mean_axis2_drop",
    );

    let c = root.get("var_axis1_unbiased").unwrap();
    assert_close(
        &field_tensor(c, "x").var_axis(1, true, true).unwrap(),
        &field_tensor(c, "out"),
        atol,
        "var_axis1_unbiased",
    );

    let c = root.get("var_axis1_biased").unwrap();
    assert_close(
        &field_tensor(c, "x").var_axis(1, false, false).unwrap(),
        &field_tensor(c, "out"),
        atol,
        "var_axis1_biased",
    );

    let c = root.get("exp").unwrap();
    assert_close(
        &field_tensor(c, "x").exp(),
        &field_tensor(c, "out"),
        atol,
        "exp",
    );

    let c = root.get("ln").unwrap();
    assert_close(
        &field_tensor(c, "x").ln(),
        &field_tensor(c, "out"),
        atol,
        "ln",
    );

    let c = root.get("sqrt").unwrap();
    assert_close(
        &field_tensor(c, "x").sqrt(),
        &field_tensor(c, "out"),
        atol,
        "sqrt",
    );

    let c = root.get("softmax_axis1").unwrap();
    assert_close(
        &field_tensor(c, "x").softmax(1).unwrap(),
        &field_tensor(c, "out"),
        atol,
        "softmax_axis1",
    );

    let c = root.get("log_softmax_axis1").unwrap();
    assert_close(
        &field_tensor(c, "x").log_softmax(1).unwrap(),
        &field_tensor(c, "out"),
        atol,
        "log_softmax_axis1",
    );

    let c = root.get("gelu_tanh").unwrap();
    assert_close(
        &field_tensor(c, "x").gelu(),
        &field_tensor(c, "out"),
        atol,
        "gelu_tanh",
    );

    let c = root.get("silu").unwrap();
    assert_close(
        &field_tensor(c, "x").silu(),
        &field_tensor(c, "out"),
        atol,
        "silu",
    );
}
