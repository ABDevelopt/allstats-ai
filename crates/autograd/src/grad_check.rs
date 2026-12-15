use crate::var::{no_grad, Var};

/// Verifies analytical gradients of `inputs` against central finite differences.
pub fn check_gradients<F>(
    name: &str,
    inputs: &[&Var],
    loss_fn: F,
    eps: f32,
    atol: f32,
    rtol: f32,
) -> Result<(), String>
where
    F: Fn() -> Var,
{
    for inp in inputs {
        inp.zero_grad();
    }
    let loss = loss_fn();
    loss.backward();

    let analytical: Vec<Vec<f32>> = inputs
        .iter()
        .map(|inp| {
            inp.grad()
                .unwrap_or_else(|| panic!("{name}: missing analytical gradient"))
                .data
        })
        .collect();

    no_grad(|| {
        for (param_idx, inp) in inputs.iter().enumerate() {
            let numel = inp.numel();
            for elem_idx in 0..numel {
                let orig = inp.data().data[elem_idx];

                inp.with_data_mut(|t| t.data[elem_idx] = orig + eps);
                let l_plus = loss_fn().data().item().expect("scalar loss +eps");

                inp.with_data_mut(|t| t.data[elem_idx] = orig - eps);
                let l_minus = loss_fn().data().item().expect("scalar loss -eps");

                inp.with_data_mut(|t| t.data[elem_idx] = orig);

                let num_grad = (l_plus - l_minus) / (2.0 * eps);
                let ana_grad = analytical[param_idx][elem_idx];
                let diff = (ana_grad - num_grad).abs();
                let tol = atol + rtol * ana_grad.abs().max(num_grad.abs());

                if !diff.is_finite() || diff > tol {
                    return Err(format!(
                        "{name}: grad check failed at input[{param_idx}][{elem_idx}]: \
                         analytical={ana_grad}, numerical={num_grad}, diff={diff}, tol={tol}"
                    ));
                }
            }
        }
        Ok(())
    })
}
